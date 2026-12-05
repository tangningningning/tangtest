"""离线检查冻结多机目标直积，使用资源松弛上界和原贪心KKT精评。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from analyze_archived_uav_candidates import EPSILON, initialize, json_lines, read_control_cases, restore_evaluator
from uav_screening_proxy import PreparedProxy, _HIT_PROBABILITY


def track_options(evaluator, case):
    initial = {n: tuple(p) for n, p in case['current_positions'].items()}
    rounds = case['rounds']
    if len(rounds) != 1 or any(tuple(p) != initial[n] for n, p in rounds[0]['initial_targets'].items()):
        raise ValueError('当前归档联合分析要求单轮原地基准')
    screening = rounds[0]['screening']
    if any(row['feasible'] is False for row in screening):
        raise ValueError('存在单机不可行记录，需要重建逐机候选域以免漏掉联合可行方向')
    nodes = tuple(sorted(initial))
    targets, paths, distances = [], [], []
    for node in nodes:
        choices = [initial[node]]
        choices.extend(tuple(row['target']) for row in screening
                       if row['feasible'] is True and row['uav_id'] == node)
        if len(set(choices)) != len(choices):
            raise ValueError('合法单机目标集合重复')
        tracks, lengths = [], []
        for target in choices:
            valid, reason, path, vel = evaluator.trajectory(initial | {node: target})
            if not valid:
                raise ValueError(reason)
            tracks.append([p[node] for p in path])
            lengths.append(math.fsum(math.hypot(*step[node])*evaluator.motion.slot_duration_s
                                     for step in vel[:evaluator.demand.horizon]))
        targets.append(tuple(choices))
        paths.append(np.asarray(tracks, dtype=np.float64))
        distances.append(np.asarray(lengths, dtype=np.float64))
    return nodes, targets, paths, distances


def pair_feasibility(left, right, min_distance):
    """相对位移在单个运动区间内是线性的，检查该线段到原点的最近点。"""
    diff = left[:, None] - right[None, :]
    min_sq = (min_distance - 1e-9)**2
    endpoints = (np.square(diff).sum(axis=-1) >= min_sq).all(axis=-1)
    start = diff[:, :, :-1]
    direction = diff[:, :, 1:] - start
    length_sq = np.square(direction).sum(axis=-1)
    projection = np.divide(-(start*direction).sum(axis=-1), length_sq,
                           out=np.zeros_like(length_sq), where=length_sq > 0)
    closest = start + np.clip(projection, 0., 1.)[..., None]*direction
    continuous = (np.square(closest).sum(axis=-1) >= min_sq).all(axis=-1)
    return endpoints, endpoints & continuous


def resource_prices(proxy, baselines, evaluator):
    """从原地方案取非负拉格朗日价格。价格只影响上界松紧。"""
    prices = []
    for step, inp in enumerate(proxy.steps, 1):
        targets = (*evaluator.slot.rsus, *evaluator.slot.uavs)
        by_node = {}
        for node in targets:
            solo, _ = inp.node(node)
            upload = (solo-inp.cycles/node.compute_capacity_cycle_per_s)/inp.references
            signal = signal_ratio(inp, upload)
            band_prices, cpu_prices = [], []
            for scenario in range(len(inp.services)):
                assignment = baselines[step, scenario]
                indices = [i for i, n in enumerate(assignment) if n == node.node_id]
                k = len(indices)
                if not k:
                    band_prices.append(0.)
                    cpu_prices.append(0.)
                    continue
                rates = rate_by_count(inp, signal[scenario, indices, None], np.array([k, k + 1]))
                latency = (inp.bits/inp.references)[scenario, indices, None]/rates
                band_prices.append(float(np.maximum(0, latency[:, 1]-latency[:, 0]).mean()*k*k))
                roots = np.sqrt((inp.cycles/inp.references)[scenario, indices]/node.compute_capacity_cycle_per_s)
                cpu_prices.append(float(roots.sum()**2))
            by_node[node.node_id] = (np.asarray(band_prices)[:, None], np.asarray(cpu_prices)[:, None])
        prices.append(by_node)
    return prices


def signal_ratio(inp, normalized_upload):
    bandwidth = 20e6
    cap = inp.model.parameters.max_spectral_efficiency_bps_hz
    eta = np.divide(inp.bits/inp.references, bandwidth*normalized_upload,
                    out=np.zeros_like(normalized_upload), where=np.isfinite(normalized_upload))
    # 全带宽已经达到上限时，所有更小的等分带宽仍按谱效率上限估计。
    return np.where(eta >= cap*(1.-1e-12), np.inf, np.expm1(np.log(2.)*eta)*(1.+1e-12))


def rate_by_count(inp, signal, counts):
    cap = inp.model.parameters.max_spectral_efficiency_bps_hz
    return 20e6/counts*np.minimum(np.log1p(signal*counts)/np.log(2.), cap)


def node_terms(inp, node, prices):
    seconds, mask = inp.node(node)
    solo = seconds/inp.references
    if not np.isfinite(solo).any():
        return solo, solo, mask
    cpu = (inp.cycles/inp.references)/node.compute_capacity_cycle_per_s
    signal = signal_ratio(inp, solo-cpu)
    band, cpu_price = prices[node.node_id]
    counts = np.arange(1, len(inp.vehicles)+1, dtype=np.float64)
    rates = rate_by_count(inp, signal[..., None], counts)
    bits = (inp.bits/inp.references)[..., None]
    uploads = np.divide(bits, rates, out=np.full(rates.shape, np.inf), where=rates > 0)
    dual = np.min(uploads+band[..., None]/counts, axis=-1) + 2.*np.sqrt(cpu*cpu_price)
    return solo, np.where(np.isfinite(solo), dual, np.inf), mask


def prepare_bounds(evaluator, paths):
    base_assignments = {}

    def record(step, scenario, snapshot, result):
        tasks = sorted(snapshot.environment.tasks, key=lambda task: task.vehicle_id)
        base_assignments[step, scenario] = tuple(result.assignments[t.task_id] for t in tasks)

    initial = {n.node_id: n.position_xy_m for n in evaluator.slot.uavs}
    baseline = evaluator.evaluate(initial, observe=record)
    proxy = PreparedProxy(evaluator)
    prices = resource_prices(proxy, base_assignments, evaluator)
    prepared = []
    for step, (inp, by_node) in enumerate(zip(proxy.steps, prices, strict=True), 1):
        static = [node_terms(inp, n, by_node) for n in evaluator.slot.rsus]
        solo = np.minimum.reduce([row[0] for row in static])
        dual = np.minimum.reduce([row[1] for row in static])
        uavs = []
        for node, tracks in zip(evaluator.slot.uavs, paths, strict=True):
            unique = {}
            rows = []
            for track in tracks:
                xy = tuple(track[step])
                if xy not in unique:
                    unique[xy] = node_terms(inp, replace(node, position_xy_m=xy, fixed_position=False), by_node)
                rows.append(unique[xy])
            uavs.append(tuple(np.stack(column) for column in zip(*rows, strict=True)))
        penalty = sum((band+cpu)[:, 0] for band, cpu in by_node.values())
        cloud_up = np.sqrt(inp.bits/inp.references/inp.cloud.shared_upload_capacity_bit_per_s)
        cloud_cpu = np.sqrt(inp.cycles/inp.references/inp.cloud.shared_cpu_capacity_cycle_per_s)
        prepared.append((solo, dual, inp.fixed_hits, uavs, penalty, cloud_up, cloud_cpu))
    return baseline, prepared


def evaluate_bounds(evaluator, choices, prepared, movement, *, by_step=False):
    weight = evaluator.parameters.utility_weights
    hit_by_mask = np.asarray(_HIT_PROBABILITY)
    indices = choices.T
    rows, total = [], np.zeros(len(choices), dtype=np.float64)
    for static_solo, static_dual, static_hits, uavs, price, up, cpu in prepared:
        solo, dual, hits = static_solo, static_dual, static_hits
        for (node_solo, node_dual, node_hits), idx in zip(uavs, indices, strict=True):
            solo = np.minimum(solo, node_solo[idx])
            dual = np.minimum(dual, node_dual[idx])
            hits = hits | node_hits[idx]
        cloud = np.isinf(solo)
        cloud_cost = (cloud*up).sum(-1)**2 + (cloud*cpu).sum(-1)**2
        delay_solo = np.sum(solo, axis=-1, where=~cloud)
        delay_dual = np.sum(dual, axis=-1, where=~cloud)-price
        delay = ((np.maximum(delay_solo, delay_dual)+cloud_cost)/up.shape[-1]).mean(-1)
        step_score = weight.alpha_hit*hit_by_mask[hits].mean(-1)-weight.alpha_delay*delay
        total += step_score
        if by_step:
            rows.append((step_score, hit_by_mask[hits].mean(-1)))
    return total-weight.beta_movement*movement, rows


class BelowIncumbent(Exception):
    """剩余各步使用上界也不能改进。"""


def evaluate_candidate(evaluator, targets, prepared, choices, raw_cost, incumbent):
    from uav_mobility_controller import movement_cost

    _, steps = evaluate_bounds(evaluator, choices[None, :], prepared, raw_cost, by_step=True)
    ok, reason, _, velocity = evaluator.trajectory(targets)
    if not ok:
        raise ValueError(reason)
    cumulative = 0.
    upper = [v[0][0] for v in steps]
    delay_sum = 0.
    weights = evaluator.parameters.utility_weights
    horizon, scenarios = evaluator.demand.horizon, evaluator.parameters.scenario_count

    def observe(step, scenario, snapshot, result):
        nonlocal delay_sum, cumulative
        delay_sum += result.objective_value
        if scenario != scenarios-1:
            return
        contribution = weights.alpha_hit*steps[step-1][1][0]-weights.alpha_delay*delay_sum/scenarios
        if contribution > upper[step-1]+EPSILON:
            raise ValueError('联合候选的逐步评价超过上界')
        cumulative += contribution
        delay_sum = 0.
        bound = cumulative + math.fsum(upper[step:])-weights.beta_movement*raw_cost
        if step != horizon and bound < incumbent-EPSILON:
            raise BelowIncumbent

    try:
        utility = evaluator.evaluate(targets, observe=observe)
    except BelowIncumbent:
        return None
    key = tuple(sorted(targets.items()))
    detail = evaluator.evaluation_details[key]
    observed_cost = math.fsum(movement_cost(v, evaluator.motion) for v in velocity[:horizon])
    if not math.isclose(detail['cumulative_movement_cost'], raw_cost, rel_tol=1e-10, abs_tol=EPSILON):
        raise ValueError('联合预测轨迹的移动成本不一致')
    if not math.isclose(observed_cost, raw_cost, rel_tol=1e-10, abs_tol=EPSILON):
        raise ValueError('按机汇总的移动成本不一致')
    return utility, detail


def audit(pair, single, max_attempts, previous=None, proof_only=False):
    started = perf_counter()
    case, snapshot = pair
    evaluator = restore_evaluator(case, snapshot)
    if evaluator.parameters.communication_model.parameters.max_spectral_efficiency_bps_hz is None:
        raise ValueError('联合资源界要求归档中的谱效率上限')
    nodes, targets, paths, distances = track_options(evaluator, case)
    if nodes != tuple(n.node_id for n in evaluator.slot.uavs) or len(nodes) != 3:
        raise ValueError('联合回放要求三个具有固定顺序的UAV')
    shape = tuple(map(len, targets))
    costs = [d*evaluator.motion.energy_j_per_meter_by_node[n]/evaluator.motion.energy_reference_j_by_node[n]
             for n, d in zip(nodes, distances, strict=True)]
    all_choices = np.indices(shape, dtype=np.int16).reshape(3, -1).T
    n_moved = np.count_nonzero(all_choices, axis=1)
    discretely_feasible = np.ones(len(all_choices), dtype=np.bool_)
    continuously_feasible = discretely_feasible.copy()
    for i, j in combinations(range(3), 2):
        endpoint, continuous = pair_feasibility(paths[i], paths[j], evaluator.motion.minimum_separation_m)
        indices = all_choices[:, i], all_choices[:, j]
        discretely_feasible &= endpoint[indices]
        continuously_feasible &= continuous[indices]
    baseline, prepared = prepare_bounds(evaluator, paths)
    if not math.isclose(baseline, single['baseline_utility'], rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError('原地基准不匹配')
    initial = {n: p[0] for n, p in zip(nodes, targets, strict=True)}
    base_detail = evaluator.evaluation_details[tuple(sorted(initial.items()))]
    by_class = {}
    for k in (1, 2, 3):
        prior = previous['classes'][str(k)] if previous else None
        if prior is not None and not prior['unresolved']:
            by_class[str(k)] = prior
            continue
        mask = n_moved == k
        choices = all_choices[mask & continuously_feasible]
        raw_mov = sum(c[choices[:, i]] for i, c in enumerate(costs))
        minima = np.empty(len(choices))
        for start in range(0, len(choices), 512):
            part = slice(start, start + 512)
            minima[part], _ = evaluate_bounds(evaluator, choices[part], prepared, raw_mov[part])
        klass = {'generated': int(mask.sum()), 'endpoint': int((mask & discretely_feasible).sum()),
                 'feasible': len(choices), 'possibly_positive': int((minima >= baseline-EPSILON).sum()),
                 'max_bound': float(max(minima)) if len(minima) else None}
        by_class[str(k)] = klass
        if k == 1:
            existing = {tuple(tuple(row['targets'][n]) for n in nodes): row for row in single['candidates']}
            rows = [existing[tuple(targets[i][v] for i, v in enumerate(option))] for option in choices]
            if any(r['utility'] > bound+EPSILON for r, bound in zip(rows, minima, strict=True)):
                raise ValueError('单机归档精评违反联合资源上界')
            best = max(rows, key=lambda row: row['utility'])
            klass.update(best=best, exact=len(rows), partial=0, unresolved=0, unresolved_positive=0,
                         positive_exact=sum(row['utility'] > baseline for row in rows))
            continue
        best = prior['best'] if prior else None
        exact = prior['exact'] if prior else 0
        partial = prior['partial'] if prior else 0
        positive_exact = prior['positive_exact'] if prior else 0
        order = np.argsort(-minima, kind='stable')
        if prior and (prior['feasible'] != len(choices) or prior['max_bound'] != klass['max_bound']):
            raise ValueError('续算要求原可行域和候选上界顺序一致')
        # 先按上界高低精评。只有数学上界证明劣势时才跳过。
        for p in order[exact+partial:]:
            incumbent = best['utility'] if best else -math.inf
            cutoff = baseline if proof_only else min(incumbent, baseline)
            if minima[p] < cutoff-EPSILON:
                break
            if max_attempts is not None and exact+partial >= max_attempts:
                break
            option = choices[p]
            trial = {n: targets[i][option[i]] for i, n in enumerate(nodes)}
            outcome = evaluate_candidate(evaluator, trial, prepared, option, float(raw_mov[p]), cutoff)
            if outcome is None:
                partial += 1
                continue
            exact += 1
            utility, detail = outcome
            if utility > minima[p]+EPSILON:
                raise ValueError('联合精确评价超过上界')
            positive_exact += utility > baseline
            if best is None or utility > best['utility']:
                best = {'targets': trial, 'utility': utility, 'net_gain': utility-baseline,
                        'distance_m_by_uav': {n: float(distances[i][option[i]]) for i, n in enumerate(nodes)},
                        'movement_cost_raw': detail['cumulative_movement_cost'],
                        'weighted_hit_delta': detail['weighted_hit']-base_detail['weighted_hit'],
                        'weighted_delay_delta': base_detail['weighted_delay']-detail['weighted_delay']}
        remaining = minima[order[exact+partial:]]
        unsettled = min(best['utility'] if best else -math.inf, baseline)-EPSILON
        unresolved = None if proof_only else int((remaining >= unsettled).sum())
        klass.update(best=best, exact=exact, partial=partial, unresolved=unresolved,
                     unresolved_positive=int((remaining >= baseline-EPSILON).sum()), positive_exact=positive_exact)
    return {'episode_id': case['episode_id'], 'slot': case['slot'], 'source_time_s': case['source_time_s'],
            'snapshot_content_hash': case['snapshot_content_hash'], 'options_including_stay': shape,
            'baseline_targets': initial, 'baseline_utility': baseline,
            'baseline_components': base_detail, 'classes': by_class,
            'proof_only': proof_only,
            'solver_snapshots': evaluator.greedy_work.snapshots + (previous['solver_snapshots'] if previous else 0),
            'wall_s': perf_counter()-started + (previous['wall_s'] if previous else 0.)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--single-results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-attempts', type=int)
    parser.add_argument('--case', type=int)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--resume-only', action='store_true')
    parser.add_argument('--proof-only', action='store_true')
    args = parser.parse_args()
    if args.resume_only and args.resume_from is None:
        parser.error('--resume-only 需要 --resume-from')
    root = Path(__file__).resolve().parent
    config = root/'config/project_config.final_candidate.json'
    identity = json.loads((args.run_dir/'configuration_snapshot.json').read_text(encoding='utf-8'))
    if hashlib.sha256(config.read_bytes()).hexdigest() != identity['source_files']['project']['sha256']:
        raise ValueError('正式候选配置已偏离归档运行')
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'
    singles = {r['snapshot_content_hash']: r for r in json_lines(args.single_results)}
    previous = {r['snapshot_content_hash']: r for r in json_lines(args.resume_from)} if args.resume_from else {}
    pairs = list(read_control_cases(args.run_dir))
    if args.case is not None:
        pairs = [pairs[args.case-1]]
    with args.output.open('x', encoding='utf-8', newline='\n') as output, ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize, initargs=(root, config)) as pool:
        pending = []
        for pair in pairs:
            key = pair[0]['snapshot_content_hash']
            prior = previous.get(key)
            if args.resume_only and prior is None:
                continue
            if prior and prior.get('proof_only'):
                raise ValueError('仅用于正收益证明的结果不能作为分类最优值搜索进度')
            unresolved_key = 'unresolved_positive' if args.proof_only else 'unresolved'
            if prior and not any(row[unresolved_key] for row in prior['classes'].values()):
                output.write(json.dumps(prior, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
                continue
            pending.append(pool.submit(audit, pair, singles[key], args.max_attempts, prior, args.proof_only))
        output.flush()
        for future in as_completed(pending):
            row = future.result()
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
            output.flush()
            print(row['episode_id'], row['slot'], round(row['wall_s'], 2),
                  [(v['exact'], v['partial'], v['unresolved'], v['unresolved_positive'])
                   for v in row['classes'].values()], flush=True)


if __name__ == '__main__':
    main()
