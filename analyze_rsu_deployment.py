"""使用既有训练与校准记录分析 RSU 部署，不执行 GA 或训练。"""

import argparse
import csv
import gzip
import json
import math
from statistics import fmean
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from analyze_cache_capacity import diversified_cache, distribution, ema_trigger, slot_means, task_metrics
from cache_lstm_mappo import cache_update_cost, hit_rates, node_demand_loads
from communication_model import CommunicationModel
from offloading_ga import GAParameters, ga_snapshot_identity
from prepare_run_inputs import FrozenCalibrationTaskSource, frozen_calibration_inputs, load_inputs
from project_configuration import DEFAULT_PROJECT_CONFIG
from simulation_environment import (A1TrajectoryReplay, CacheManager, EnvironmentSlot, ObservationWindowReplay,
                                    VehicleState, calculate_vehicle_reachability)
from solve_snapshot import build_solve_snapshot, content_hash
from system_configuration import load_ga_randomness, load_ga_reference_policy, load_task_reference_provider
from task_generation import TASK_TYPES, ZIPF_PROBABILITIES, Task
from uav_mobility_controller import load_imbalance
from uav_predictive_greedy import GreedyWork, solve_greedy_snapshot


PROB = np.asarray(ZIPF_PROBABILITIES, dtype=np.float64)


def bounds(xy):
    return [xy.min(axis=0).tolist(), xy.max(axis=0).tolist()]


def geometry(xy, nodes):
    centers = np.asarray([n.position_xy_m for n in nodes])
    dx, dy = (xy[:, None, :] - centers).transpose(2, 0, 1)
    ground = np.hypot(dx, dy)
    return np.hypot(ground, [0 if n.kind == 'rsu' else n.fixed_altitude_m for n in nodes])


def limits(nodes):
    return np.asarray([n.communication_radius_m if n.kind == 'rsu' else n.max_3d_communication_distance_m for n in nodes])


def xy_by_task(slots):
    return np.asarray([vehicles[t.vehicle_id].position_xy_m for _, _, vehicles, tasks in slots for t in tasks])


def calibration_slots(inputs):
    split = inputs['splits']['calibration_1h']
    settings = inputs['docs']['system']['reference_calibration']
    _, records, manifest = frozen_calibration_inputs(inputs, settings['task_seed'], [split])
    meta = inputs['metadata']
    raw = A1TrajectoryReplay(inputs['trajectory'], inputs['vehicle_count'],
        start_time_s=meta['observation_time_start_s'], end_time_s=meta['observation_time_end_s'],
        step_length_s=1, observation_timestamp_count=meta['observation_timestamp_count'])
    window = ObservationWindowReplay(raw, split['start_time_s'], split['end_time_s'])
    source = FrozenCalibrationTaskSource(records, split['id'])
    try:
        slots = []
        for i in range(1, window.num_slots + 1):
            time, states = window.read_slot(i)
            vehicles = {v.vehicle_id: v for v in states}
            if len(vehicles) != len(states):
                raise ValueError(f'重复车辆位置 {time}')
            slots.append((i, time, vehicles, source.read_slot(i, time, vehicles)))
        if source.stream.read(1) or source.digest.hexdigest() != manifest['canonical_task_batch_sha256']:
            raise ValueError('校准任务流与冻结清单不符')
    finally:
        source.close()
        window.close()
    return slots, manifest


def training_geometry(inputs):
    train = inputs['splits']['train_6h']
    rows = []
    with inputs['trajectory'].open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            time = int(row['time'])
            if time > train['end_time_s']:
                break
            if time >= train['start_time_s']:
                rows.append((float(row['x_model2']), float(row['y_model2'])))
    if len(rows) != train['statistics']['vehicle_time_rows']:
        raise ValueError('训练划分的轨迹统计不符')
    return np.asarray(rows)


def training_records(run, inputs, *, development=False):
    def lines(stream):
        return (json.loads(line) for line in stream)

    boundary_file = 'model_selection' if development else 'training_boundaries'
    with (run/f'{boundary_file}.jsonl').open(encoding='utf-8') as stream:
        boundaries = list(lines(stream))
    completed = sum(row['evaluation_episodes'] for row in boundaries) if development else boundaries[-1]['completed_episodes']
    prefix = 'selection-' if development else 'batch-'
    with (run/'episodes.jsonl').open(encoding='utf-8') as stream:
        declared = {r['episode_id']: r['slots'] for r in lines(stream)
                    if r['status'] == 'completed' and r['episode_id'].startswith(prefix)}
    if len(declared) != completed:
        raise ValueError('训练记录须来自已结算的完整批次')
    split = inputs['splits']['development_1h' if development else 'train_6h']
    episodes = {key: [] for key in declared}
    controls = []
    with (run/'snapshots.jsonl').open(encoding='utf-8') as snapshots, (run/'slots.jsonl').open(encoding='utf-8') as records:
        for snap, log in zip(lines(snapshots), lines(records)):
            episode = snap['episode_id']
            if episode not in episodes:
                continue
            slot, time = snap['slot'], snap['source_time_s']
            if (episode, slot, time, snap['snapshot_content_hash']) != (
                    log['episode_id'], log['slot'], log['source_time_s'], log['snapshot_content_hash']):
                raise ValueError('训练快照与逐槽日志未对齐')
            if not split['start_time_s'] <= time <= split['end_time_s'] or log['status'] != 'completed':
                raise ValueError('训练快照越界或未完成')
            ev = snap['solve_snapshot']['environment']
            vehicles = {v: VehicleState(**fields) for v, fields in ev['vehicles'].items()}
            columns = ['task_id', 'vehicle_id', 'slot', 'service_type', 'data_bits', 'cpu_cycles']
            if snap['task_columns'] != columns:
                raise ValueError('训练快照任务字段不匹配')
            tasks = tuple(Task(task_id, vehicle, service, bits, cycles, when)
                          for task_id, vehicle, when, service, bits, cycles in snap['tasks'])
            sample = (slot, time, vehicles, tasks)
            if tuple(sorted(vehicles)) != tuple(sorted(t.vehicle_id for t in tasks)):
                raise ValueError('训练任务车辆与位置未对齐')
            episodes[episode].append(sample)
            controls.append((episode, sample, log))
            if sum(map(len, episodes.values())) == sum(declared.values()):
                break
    if {key: len(v) for key, v in episodes.items()} != declared:
        raise ValueError('已完成训练窗口记录不完整')
    return episodes, controls


def subset_choice(distances, count, radius):
    """训练位置上优先最大覆盖，再最少冗余，最后按最近站负载变异系数排序。"""
    # 压缩几何覆盖组合，枚举时避免为每个候选重复处理所有轨迹行。
    patterns, weights = np.unique(distances <= radius, axis=0, return_counts=True)
    candidates = []
    for combo in combinations(range(distances.shape[1]), count):
        multiplicity = patterns[:, combo].sum(axis=1)
        candidates.append((int(weights[multiplicity == 0].sum()),
                           int(weights @ np.maximum(0, multiplicity - 1)), combo))
    best = min(candidates)[:2]
    tied = [combo for miss, redundant, combo in candidates if (miss, redundant) == best]

    def load_cv(combo):
        local = distances[:, combo]
        covered = local.min(axis=1) <= radius
        load = np.bincount(local[covered].argmin(axis=1), minlength=count)
        return load.std()/load.mean(), combo

    return min(tied, key=load_cv), dict(enumerated=len(candidates), ties_before_load_balance=len(tied))


def geometry_summary(distances, nodes):
    nr = sum(n.kind == 'rsu' for n in nodes)
    cover = distances <= limits(nodes)
    rsu = cover[:, :nr].sum(axis=1)
    uav = cover[:, nr:].any(axis=1)
    nearest = np.partition(distances[:, :nr], 1, axis=1)[:, :2]
    return dict(rsu_count=nr, rsu_radius_m=nodes[0].communication_radius_m, rsu_cover=float((rsu > 0).mean()),
        rsu_single=float((rsu == 1).mean()), rsu_multi=float((rsu >= 2).mean()), mean_rsu_nodes=float(rsu.mean()),
        rsu_cover_counts=np.bincount(np.minimum(5, rsu), minlength=6).tolist(),
        nearest_rsu_m=distribution(nearest[:, 0]), second_rsu_m=distribution(nearest[:, 1]),
        covered_rsu_m=distribution(distances[:, :nr][cover[:, :nr]]),
        covered_rsu_links_over_200_m=float((distances[:, :nr][cover[:, :nr]] > 200).mean()),
        uav_cover=float(uav.mean()), uav_and_rsu=float((uav & (rsu > 0)).mean()),
        uav_without_rsu=float((uav & (rsu == 0)).mean()),
        uav_cover_count_mean=float(cover[:, nr:].sum(axis=1).mean()))


def deployed_schemes(rsu, uavs, train_dist, evaluate_dist):
    variants = {'R1': (tuple(range(9)), 300), 'R4': (tuple(range(9)), 250), 'R5': (tuple(range(9)), 200)}
    enumeration = {}
    for name, count in [('R2', 6), ('R3', 5)]:
        combo, info = subset_choice(train_dist[:, :9], count, 300)
        variants[name] = (combo, 300)
        enumeration[name] = info
    designs = {}
    for name, (combo, radius) in sorted(variants.items()):
        nodes = tuple(replace(rsu[index], communication_radius_m=radius) for index in combo) + uavs
        columns = tuple(combo) + tuple(range(9, 12))
        training = geometry_summary(train_dist[:, columns], nodes)
        evaluation = geometry_summary(evaluate_dist[:, columns], nodes)
        designs[name] = dict(nodes=nodes, columns=columns, training=training, evaluation=evaluation,
                            enumeration=enumeration.get(name))
    # 各保留一个密度候选和一个半径候选。覆盖同为完整时优先重叠较少的方案，随后由匹配时隙检验。
    pick = lambda names: min(names, key=lambda n: (-designs[n]['training']['rsu_cover'],
                                                  designs[n]['training']['mean_rsu_nodes']))
    return designs, ('R1', pick(('R2', 'R3')), pick(('R4', 'R5')))


def cache_summary(distances, nodes, cache, services, sizes, cache_cfg):
    mask = np.array([n.kind == 'rsu' for n in nodes])
    cover = distances <= limits(nodes)
    actual = task_metrics(cover, services, cache, mask, PROB)
    metrics = slot_means(actual, sizes)
    n_eligible = cover & cache[:, services].T
    layers = slot_means({'rsu': n_eligible[:, mask].sum(axis=1), 'uav': n_eligible[:, ~mask].sum(axis=1)}, sizes)
    near = np.min(np.where(n_eligible, distances, np.inf), axis=1)
    eligible_pop = services < 3
    by_hour = np.split(metrics['actual_hit'], 6)
    delta, threshold = (cache_cfg['trigger'][k] for k in ('ema_delta', 'hit_threshold'))
    trigger, ema, active = ema_trigger(metrics['actual_hit'], delta, threshold, 1)
    trigger.pop('trigger_intervals_source_s')
    trigger.pop('run_length_counts')
    metrics.update(hit_ema=ema, trigger=active.astype(float))
    return dict(metrics={k: distribution(v) for k, v in metrics.items()},
        sampled_trigger=trigger, ten_minute_actual_hit=[float(x.mean()) for x in by_hour],
        mean_legal_nodes_by_layer={key: float(values.mean()) for key, values in layers.items()},
        slots_actual_hit_at_least_99=float((metrics['actual_hit'] >= .99).mean()),
        popular_1_to_3_mean_edges=float(actual['edge_nodes_per_task'][eligible_pop].mean()),
        eligible_links_past_200m=float((distances[n_eligible] > 200).mean()),
        eligible_rsu_links_past_200m=float((distances[:, mask][n_eligible[:, mask]] > 200).mean()),
        nearest_eligible_m=distribution(near[np.isfinite(near)]),
        services_by_node={n.node_id: (np.flatnonzero(cache[i])+1).tolist() for i, n in enumerate(nodes)}), metrics


def demand_windows(slots, nodes):
    sizes = [len(row[3]) for row in slots]
    svc = np.asarray([t.service_type-1 for row in slots for t in row[3]])
    cycles = np.asarray([t.cpu_cycles for row in slots for t in row[3]], dtype=np.float64)
    dist = geometry(xy_by_task(slots), nodes)
    assigned = dist.argmin(axis=1)
    if np.any(dist.min(axis=1) > limits(nodes)[assigned]):
        raise ValueError('需求区域诊断需为每项任务提供已验证地面接入区域')
    idx = np.repeat(np.arange(len(slots)), sizes)
    counts = np.zeros((len(slots), len(nodes), len(TASK_TYPES)), dtype=int)
    loads = np.zeros((len(slots), len(nodes)), dtype=np.float64)
    np.add.at(counts, (idx, assigned, svc), 1)
    np.add.at(loads, (idx, assigned), cycles/1e9)
    return counts, loads


def demand_statistics(counts, loads, node_ids, windows):
    groups = {'all': (counts.sum(axis=1), loads.sum(axis=1))}
    groups.update({node: (counts[:, i], loads[:, i]) for i, node in enumerate(node_ids)})
    result = {}
    for key, (votes, cpu) in groups.items():
        total = votes.sum(axis=0)
        result[key] = dict(requests=int(total.sum()), service_share=(total/total.sum()).tolist(),
                           gigacycles=float(cpu.sum()), windows={})
        for width in windows:
            chunks = len(votes)//width
            grouped = votes[:chunks*width].reshape(chunks, width, -1).sum(axis=1)
            load = cpu[:chunks*width].reshape(chunks, width).sum(axis=1)
            num = grouped.sum(axis=1)
            keep = num > 0
            shares = grouped[keep]/num[keep, None]
            if len(shares) < 2:
                continue
            nominal = (.5*np.sqrt(2/np.pi)*np.sqrt(np.outer(1/num[keep][1:] + 1/num[keep][:-1],
                                                          PROB*(1-PROB))).sum(axis=1))
            tv = np.abs(np.diff(shares, axis=0)).sum(axis=1)/2
            top = np.argsort(-shares, axis=1, kind='stable')[:, :3]
            turnover = [1-len(set(a) & set(b))/3 for a,b in zip(top, top[1:])]
            prefix = np.concatenate((np.zeros((1, len(TASK_TYPES)), dtype=int), np.cumsum(votes, axis=0)))
            rolling = prefix[width:]-prefix[:-width]
            rolling_num = rolling.sum(axis=1)
            rolling_share = rolling[rolling_num > 0]/rolling_num[rolling_num > 0, None]
            result[key]['windows'][str(width)] = dict(chunks=chunks, valid_chunks=int(keep.sum()),
                requests_per_window=distribution(num), gigacycles_per_window=distribution(load),
                adjacent_total_variation=distribution(tv), zipf_sampling_tv_scale=float(nominal.mean()),
                adjacent_top3_turnover=float(np.mean(turnover)),
                rolling_top3_sets=len(set(tuple(sorted(row)) for row in np.argsort(-rolling_share, axis=1, kind='stable')[:, :3])))
    return result


def calibration_sample(sizes, dist, xy, max_slots=24):
    nearest = np.minimum.reduce(dist[:, :9], axis=1)
    spread = np.linalg.norm(xy - np.array([263.5, 263.5]), axis=1)
    offsets = np.r_[0, sizes.cumsum()]
    link = np.array([np.quantile(nearest[a:b], .9) for a,b in zip(offsets, offsets[1:])])
    spatial = np.add.reduceat(spread, offsets[:-1])/sizes
    ranked_load = np.argsort(sizes, kind='stable')
    cases = []
    # 六个负载层，每层覆盖空间分散度两半与远链路强弱两半。
    for load in np.array_split(ranked_load, max_slots//4):
        for part in np.array_split(load[np.argsort(spatial[load], kind='stable')], 2):
            for sub in np.array_split(part[np.argsort(link[part], kind='stable')], 2):
                cases.append(int(sub[len(sub)//2]))
    return sorted(cases)


class DelayDiagnostic:
    """封装相同参考表下的只读匹配求解。"""

    def __init__(self, inputs):
        self.topology = inputs['kwargs']['topology']
        docs = inputs['docs']
        self.settings = docs['cache']
        self.weights = self.settings['utility']
        forward = docs['uav']['forward_evaluation']
        self.policy = load_ga_reference_policy(forward)
        self.provider = load_task_reference_provider(forward, self.policy, require_lookahead=True)
        self.protocol = load_ga_randomness(forward)
        self.ga = GAParameters(**docs['experiment']['ga_selection']['parameters'])
        self.comm = CommunicationModel(self.topology.communication_parameters(docs['system']['communication']))
        self.dataset = inputs['manifest']['dataset_id']
        self.provenance = dict(configuration_sha256=inputs['fingerprints'][inputs['root']/DEFAULT_PROJECT_CONFIG],
            dataset_sha256=inputs['fingerprints'][inputs['manifest_path']], purpose='rsu_deployment_diagnostic')

    def snapshot(self, frame, nodes, cache, name, *, mode='lookahead'):
        slot, time, vehicles, tasks = frame
        rsus = tuple(n for n in nodes if n.kind == 'rsu')
        uavs = tuple(n for n in nodes if n.kind == 'uav')
        topo = self.topology
        manager = CacheManager(nodes, initial_cache_by_node=cache, service_sizes_bit=topo.service_sizes_bit)
        identity = content_hash((topo.topology_id, nodes, cache))
        urban = self.comm.parameters.urban
        reach = {key: calculate_vehicle_reachability(v, nodes,
                 vehicle_antenna_height_m=urban.vehicle_antenna_m if urban else 0.) for key, v in vehicles.items()}
        env = EnvironmentSlot(slot, float(time), tuple(sorted(vehicles)), vehicles, (), (), tasks, rsus, uavs,
            topo.cloud, manager.snapshot(slot), reach, {}, (), (), topo.bounds_xy_m, topology_id=identity)
        return build_solve_snapshot(env, self.comm, mode=mode, reference_policy=self.policy,
            reference_provider=self.provider, provenance=self.provenance, identity=ga_snapshot_identity(env,
                dict(dataset_id=self.dataset, topology_id=identity, episode_id=name)),
            ga_parameters=self.ga, ga_randomness=self.protocol)

    def evaluate(self, frame, nodes, cache, name, cache_cost=0., motion_cost=0.):
        snapshot = self.snapshot(frame, nodes, cache, name)
        env = snapshot.environment
        slot, time, tasks, rsus, topo = env.slot, env.source_time_s, env.tasks, env.rsus, self.topology
        outcome = solve_greedy_snapshot(snapshot, GreedyWork())
        loads = node_demand_loads(env, outcome.assignments, 1.)
        labels = {n.node_id: n.kind for n in nodes} | {topo.cloud.node_id: 'cloud'}
        by_class = {k: sum(labels[n] == k for n in outcome.assignments.values())/len(tasks)
                    for k in ('rsu', 'uav', 'cloud')}
        expected, actual = hit_rates(env,communication=self.comm)
        w = self.weights
        utility = (w['alpha_hit']*expected - w['alpha_delay']*outcome.fitness
                   - w['beta_cache']*cache_cost - w['beta_movement']*motion_cost)
        resource_use = {}
        for node, kind in labels.items():
            ids = [key for key, value in outcome.assignments.items() if node == value]
            is_cloud = kind == 'cloud'
            cpu = (topo.cloud.shared_cpu_capacity_cycle_per_s if is_cloud else snapshot.edge_cpu_cycle_per_s[node])
            upload = (topo.cloud.shared_upload_capacity_bit_per_s if is_cloud else topo.bandwidth_hz_by_node[node])
            used_cpu = math.fsum(outcome.cpu_by_task[key].allocated_cpu_frequency_hz for key in ids)
            used_link = math.fsum((outcome.links_by_task[key].rate_bps if is_cloud
                                  else outcome.links_by_task[key].bandwidth_hz) for key in ids)
            if used_cpu > cpu*(1+1e-12) or used_link > upload*(1+1e-12):
                raise ValueError(f'{name}/{slot} 超出 {node} 资源约束')
            resource_use[node] = dict(cpu=used_cpu/cpu, uplink=used_link/upload)
        metrics = dict(source_time_s=time, slot=slot, tasks=len(tasks), by_class=by_class, node_loads=loads,
            expected_hit=expected, actual_hit=actual, mean_completion_s=outcome.mean_completion_delay_s,
            mean_upload_s=float(np.mean([d['upload_delay_s'] for d in outcome.task_delays.values()])),
            mean_compute_s=float(np.mean([d['compute_delay_s'] for d in outcome.task_delays.values()])),
            mean_normalized_delay=outcome.fitness, utility=utility, rsu_imbalance=load_imbalance(
                {key: val for key, val in loads.items() if labels[key]=='rsu'}, tuple(n.node_id for n in rsus)),
            edge_imbalance=load_imbalance(loads, loads), resource_use=resource_use,
            p95_completion_s=float(np.quantile([d['completion_delay_s'] for d in outcome.task_delays.values()],.95)),
            mean_legal_nodes=fmean(sum(n != topo.cloud.node_id for n in domain)
                                   for domain in snapshot.legal.nodes_by_task.values()),
            single_legal_fraction=fmean(sum(n != topo.cloud.node_id for n in domain)==1
                                        for domain in snapshot.legal.nodes_by_task.values()))
        return metrics, outcome


def as_config(nodes, cache, capacity, service_bits):
    return (tuple(replace(n, cache_capacity_bit=int(cap)*service_bits) for n,cap in zip(nodes, capacity)),
            {n.node_id: dict(zip(TASK_TYPES, row.astype(int).tolist())) for n,row in zip(nodes, cache)})


def paired_results(evaluator, frames, indices, nodes, capacity, configs, name, service_bits, slot_series):
    pairs = {'initial': [], 'diversified': [], 'cloud_to_edge': []}
    for i in indices:
        sample = frames[i]
        variants = {}
        for placement, cfg in configs.items():
            current_nodes, current_cache = as_config(nodes, cfg, capacity, service_bits)
            row, variants[placement] = evaluator.evaluate(sample, current_nodes, current_cache, f'{name}-{placement}')
            row['frozen_cache_trigger'] = bool(slot_series[placement]['trigger'][i])
            if any(not math.isclose(row[k], slot_series[placement][k][i], abs_tol=1e-12)
                   for k in ('expected_hit', 'actual_hit')):
                raise ValueError(f'{name}/{sample[0]} 批量覆盖和正式快照的命中口径不一致')
            pairs[placement].append(row)
        base, edited = variants['initial'], variants['diversified']
        for task in sample[3]:
            tid = task.task_id
            if base.assignments[tid] == evaluator.topology.cloud.node_id and edited.assignments[tid] != base.assignments[tid]:
                before, after = base.task_delays[tid], edited.task_delays[tid]
                link = edited.links_by_task[tid]
                node = next(n for n in nodes if n.node_id == edited.assignments[tid])
                full_noise = link.noise_power_w * link.node_vehicle_count
                solo_rate = link.node_total_bandwidth_hz * math.log1p(link.signal_power_w/full_noise)/math.log(2)
                pairs['cloud_to_edge'].append(dict(source_time_s=sample[1], task_id=tid, service=task.service_type,
                    receiver=edited.assignments[tid], distance_m=link.distance_m, rate_bps=link.rate_bps,
                    node_users=link.node_vehicle_count, before=before['completion_delay_s'], after=after['completion_delay_s'],
                    before_upload=before['upload_delay_s'], after_upload=after['upload_delay_s'],
                    before_compute=before['compute_delay_s'], after_compute=after['compute_delay_s'],
                    edge_exclusive_upload=task.data_bits/solo_rate,
                    edge_exclusive_compute=task.cpu_cycles/node.compute_capacity_cycle_per_s))
    return pairs


def observed_controls(evaluator, controls):
    logs = [log for _, _, log in controls]
    eligible = [log for log in logs if log['slot'] >= 2]
    delay = lambda row: row['normalized_mean_delay'] > 1
    stats = dict(episodes=len({e for e, _, _ in controls}), slots=len(logs), eligible_slots=len(eligible),
        tasks=sum(log['task_count'] for log in logs), events=sum(log['cache_event'] for log in eligible),
        no_trigger_slots=sum(not log['cache_event'] for log in eligible),
        high_hit_slots=sum(log['actual_hit_rate'] >= .9 for log in logs),
        delay_high=sum(delay(log) for log in logs), high_hit_and_delay=sum(
            delay(log) and log['actual_hit_rate'] >= .9 for log in logs),
        no_trigger_and_high_delay=sum(delay(log) and not log['cache_event'] for log in eligible))
    topo = evaluator.topology
    initial = {u.node_id: np.asarray(u.position_xy_m) for u in topo.uavs}
    candidates = []
    for episode, frame, log in controls:
        displacement = sum(np.linalg.norm(np.asarray(log['uav_current_positions'][key])-pos)
                           for key, pos in initial.items())
        if displacement > 1e-6:
            candidates.append((float(displacement), episode, frame, log))
    # 优先覆盖不同回合，再补不同幅度的实测位置。
    ordered = sorted(candidates, key=lambda row: (-row[0], row[1], row[2][0]))
    unique = {row[1]: row for row in reversed(ordered)}
    picked = sorted(unique.values(), key=lambda row: -row[0])[:6]
    motion = []
    for displacement, episode, frame, log in picked:
        nodes = tuple(topo.rsus) + tuple(replace(u, position_xy_m=tuple(log['uav_current_positions'][u.node_id])) for u in topo.uavs)
        cache = {node: {int(f): value for f,value in cfg.items()} for node,cfg in log['cache_by_node'].items()}
        base, _ = evaluator.evaluate(frame, topo.edge_nodes, cache, 'training-current-cache-stationary')
        moved, _ = evaluator.evaluate(frame, nodes, cache, 'training-current-cache-moved',
                                      motion_cost=log['previous_actual_movement_cost'])
        motion.append(dict(episode=episode, total_displacement_m=displacement, base=base, moved=moved,
                           preceding_movement_cost=log['previous_actual_movement_cost']))
    return stats, motion


def road_shapes(inputs):
    root = inputs['root']/'data'/'sumo'/inputs['kwargs']['scenario_name']
    grid = json.loads((root/'config/network_config.json').read_text(encoding='utf-8'))['grid']
    source = root/'network/scenario_A.net.xml'
    tree = ElementTree.parse(source)
    shift = np.asarray(grid['sumo_to_model2_coordinate_shift_xy_m'])
    lanes = [np.asarray([tuple(map(float, point.split(','))) for point in lane.attrib['shape'].split()])+shift
             for edge in tree.getroot().findall('edge') if 'function' not in edge.attrib for lane in edge.findall('lane')]
    return grid, tree.find('location').attrib['convBoundary'], lanes


def draw(output, designs, chosen, lanes, xy):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm
    from matplotlib.patches import Circle

    plt.rcParams.update({'font.family': 'serif', 'figure.dpi': 140, 'axes.spines.top': False,
                         'axes.spines.right': False, 'savefig.dpi': 240})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5), constrained_layout=True, sharey=True)
    for ax, key in zip(axes, ('R1', chosen)):
        design = designs[key]
        nodes = design['nodes']
        rsus = [n for n in nodes if n.kind == 'rsu']
        radii = limits(rsus)
        overlap = (geometry(xy, rsus) <= radii).sum(axis=1)
        for lane in lanes:
            ax.plot(*lane.T, c='.75', lw=1, zorder=0)
        for node in nodes:
            point = node.position_xy_m
            if node.kind == 'rsu':
                radius = node.communication_radius_m
                ax.add_patch(Circle(point, radius, facecolor='none', edgecolor='#2d526f', alpha=.35, lw=.65))
                ax.scatter(*point, c='#163952', marker='s', s=22, zorder=4)
                ax.annotate(node.source_id, point, xytext=(4, 4), textcoords='offset points', fontsize=8)
            else:
                radius = math.sqrt(node.max_3d_communication_distance_m**2-node.fixed_altitude_m**2)
                ax.add_patch(Circle(point, radius, facecolor='none', edgecolor='#a54d29', alpha=.7, ls='--', lw=.8))
                ax.scatter(*point, c='#a54d29', marker='^', s=23, zorder=4)
        points = ax.scatter(*xy[::8].T, c=np.minimum(5, overlap[::8]), s=4, cmap='viridis',
                            norm=BoundaryNorm(np.arange(-.5, 6.5), 256), rasterized=True, zorder=2)
        ax.set(title=f'{key}  |  {len(rsus)} RSUs, {int(radii[0])} m', xlabel='X (m)',
               xlim=(-10, 537), ylim=(-10, 537), aspect='equal')
    axes[0].set_ylabel('Y (m)')
    bar = fig.colorbar(points, ax=axes, ticks=range(6), shrink=.78, label='RSUs covering vehicle position')
    bar.ax.set_yticklabels(['0', '1', '2', '3', '4', '5+'])
    fig.savefig(output/'01_road_coverage.png', facecolor='white')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.5), constrained_layout=True)
    for i, (key, design) in enumerate(designs.items()):
        y = np.asarray(design['evaluation']['rsu_cover_counts'], dtype=float)
        ax.bar(np.arange(6)+(i-2)*.16, 100*y/y.sum(), width=.155, label=key,
               color=plt.colormaps['viridis'](.12+.18*i))
    ax.set(xticks=range(6), xticklabels=['0', '1', '2', '3', '4', '5+'], ylim=(0, 110), yticks=range(0, 101, 20),
           xlabel='RSUs covering a vehicle position', ylabel='Vehicle-time observations (%)')
    ax.grid(axis='y', color='.9', linewidth=.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=5, loc='upper center', frameon=False)
    fig.savefig(output/'02_overlap_distribution.png', facecolor='white')
    plt.close(fig)


def compare(inputs, run, output, chosen):
    topology = inputs['kwargs']['topology']
    rsus, uavs = tuple(sorted(topology.rsus, key=lambda n:n.node_id)), topology.uavs
    if len(rsus) != 9 or len(uavs) != 3 or any(node.communication_radius_m != 300 for node in rsus):
        raise ValueError('候选定义要求正式基线为 9 RSU / 300 m 和 3 架 UAV')
    train_xy = training_geometry(inputs)
    cal, manifest = calibration_slots(inputs)
    records, controls = training_records(run, inputs)
    history = [row for episode in records.values() for row in episode]
    cal_xy = xy_by_task(cal)
    nodes = rsus+uavs
    cal_dist = geometry(cal_xy, nodes)
    train_dist = geometry(train_xy, nodes)
    designs, selected = deployed_schemes(rsus, uavs, train_dist, cal_dist)
    sizes = np.array([len(row[3]) for row in cal])
    services = np.array([t.service_type-1 for row in cal for t in row[3]])
    history_dist = geometry(xy_by_task(history), nodes)
    history_services = np.array([t.service_type-1 for row in history for t in row[3]])
    service_bits, = set(topology.service_sizes_bit.values())
    grid, sumo_bounds, lanes = road_shapes(inputs)
    n_ids = [n.node_id for n in rsus]
    all_dist = geometry(np.array([n.position_xy_m for n in rsus]), rsus)
    nn = np.partition(all_dist, 1, axis=1)[:,1]
    counts, loads = demand_windows(cal, rsus)
    sorted_history = sorted(history, key=lambda row: row[1])
    contiguous = all(b[1]-a[1] == 1 for a,b in zip(sorted_history, sorted_history[1:]))
    train_counts, train_loads = demand_windows(sorted_history, rsus)
    summary = dict(frozen_calibration_batch=manifest['batch_id'], calibration_tasks=len(services),
        calibration_start_end=[cal[0][1],cal[-1][1]], train_geometry_vehicle_rows=len(train_xy),
        training_request_episodes={e:[slots[0][1], slots[-1][1]] for e, slots in records.items()},
        training_request_tasks=len(history_services), official_utility=inputs['docs']['cache']['utility'],
        road=dict(bounds=grid['model2_area_bounds_xy_m'], area_m2=grid['study_area_m2'], sumo_net_boundary=sumo_bounds,
                  train_vehicle_bounds=bounds(train_xy), calibration_vehicle_bounds=bounds(cal_xy),
                  rsus={n.node_id: dict(xy=n.position_xy_m, nearest_m=float(d), radius_over_nearest=300/float(d))
                        for n,d in zip(rsus,nn)},
                  uavs={n.node_id: dict(xy=n.position_xy_m, z=n.fixed_altitude_m, max_3d_m=n.max_3d_communication_distance_m,
                                      ground_m=math.sqrt(n.max_3d_communication_distance_m**2-n.fixed_altitude_m**2)) for n in uavs}),
        demand=dict(theoretical_zipf=PROB.tolist(), calibration=demand_statistics(counts, loads, n_ids, (120,600)),
                    training=demand_statistics(train_counts, train_loads, n_ids, (120,) if contiguous else ())),
        training_request_source_times_contiguous=contiguous,
        schemes={}, shortlisted=selected)
    indices = calibration_sample(sizes, cal_dist, cal_xy)
    summary['matched_calibration_slots'] = [cal[i][1] for i in indices]
    evaluator = DelayDiagnostic(inputs)
    summary['actual_training_trigger'], summary['motion'] = observed_controls(evaluator, controls)
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output/'slot_metrics.csv.gz', 'wt', encoding='utf-8', newline='') as stream:
        writer = None
        for name, design in designs.items():
            edges, columns = design['nodes'], design['columns']
            rsu_mask = np.array([n.kind == 'rsu' for n in edges])
            ground = [n for n in edges if n.kind == 'rsu']
            result = dict(nodes=[n.node_id for n in ground], training_geometry=design['training'],
                geometry=design['evaluation'], subset_enumeration=design['enumeration'],
                rsu_capacity_cycle_per_s=sum(n.compute_capacity_cycle_per_s for n in ground),
                rsu_capacity_bandwidth_hz=sum(topology.bandwidth_hz_by_node[n.node_id] for n in ground), caches={})
            summary['schemes'][name] = result
            for letter, ground_cap, aerial_cap in [('A',6,5), ('B',5,4)][:2 if name in selected else 1]:
                capacity = np.where(rsu_mask, ground_cap, aerial_cap)
                popular = np.arange(len(TASK_TYPES)) < capacity[:, None]
                cfg = {'initial': popular}
                entry = dict(instances=int(capacity.sum()), size_gb=float(capacity.sum()*service_bits/8e9))
                result['caches'][letter] = entry
                if name in selected:
                    cfg['diversified'], _ = diversified_cache(history_dist[:, columns] <= limits(edges), history_services,
                                                              capacity, PROB)
                    added = (cfg['diversified'] & ~popular).sum(axis=1)
                    entry['switch_instances'] = int(added.sum())
                    entry['switch_cost'] = cache_update_cost({n.node_id:int(cnt)*service_bits for n,cnt in zip(edges,added)},
                        evaluator.settings['cache_cost']['backhaul_rate_bps'], topology.cache_reference_times_s_by_node)
                slot_series = {}
                for placement, matrix in cfg.items():
                    entry[placement], slot_series[placement] = cache_summary(cal_dist[:, columns], edges, matrix,
                        services, sizes, evaluator.settings)
                    stats = slot_series[placement]
                    if writer is None:
                        writer = csv.writer(stream)
                        writer.writerow(['scheme','capacity','placement','source_time_s','tasks',*stats])
                    writer.writerows((name,letter,placement,row[1],int(sizes[i]),*(float(v[i]) for v in stats.values()))
                                     for i, row in enumerate(cal))
                if name in selected:
                    entry['matched'] = paired_results(evaluator, cal, indices, edges, capacity, cfg,
                                                       f'{name}-{letter}', service_bits, slot_series)
    draw(output, designs, chosen, lanes, cal_xy)
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-run', type=Path, default=Path('results/model2/A1_10h/20261205T034533Z-9a580bb5'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/model2/A1_10h/rsu_deployment_analysis'))
    parser.add_argument('--recommended', choices=('R1','R2','R3','R4','R5'), default='R5')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    compare(load_inputs(root, DEFAULT_PROJECT_CONFIG), root/args.training_run, root/args.output_dir, args.recommended)
