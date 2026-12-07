"""UAV 候选筛选、可证剪枝及正式精确复评。"""

from dataclasses import dataclass, replace
from itertools import combinations, product
import math
from time import perf_counter

from network.communication_model import CommunicationModelError
from training.cache_lstm_mappo import hit_rates
from optimization.offloading_ga import build_legal_node_sets
from uav.uav_mobility_controller import MotionUnavailable, joint_trajectory, movement_cost
from uav.uav_predictive_greedy import GreedyForwardEvaluator, GreedyWork
from uav.uav_screening_proxy import PreparedProxy, UtilityBound
from uav.uav_target_optimizer import (
    EvaluationUnavailable, ForwardEvaluator, TargetSelection, candidate_targets, predicted_demand,
)


@dataclass(frozen=True)
class ScreenedTarget:
    targets: dict
    ranking_utility: float
    exact_score_cached: bool
    proxy_rank: int | None = None
    bound: UtilityBound | None = None


@dataclass(frozen=True)
class ScreenedRound:
    feasible_alternatives: int
    proxy_evaluations: int
    finalists: tuple[ScreenedTarget, ...]
    joint_alternatives: int = 0


@dataclass(frozen=True)
class ExactCandidate:
    screened: ScreenedTarget
    utility: float


@dataclass(frozen=True)
class ExactRound:
    initial_targets: dict
    initial_utility: float
    screening: ScreenedRound
    proxy_seconds: float
    exact_seconds: float
    exact_candidates: tuple[ExactCandidate, ...]
    selected_targets: dict | None
    upper_bound_pruned: int = 0
    partial_pruned: int = 0


class BelowIncumbent(Exception):
    """已精评前缀加剩余上界，仍低于当前精确最优。"""


@dataclass(frozen=True)
class TopKSelection:
    selection: TargetSelection
    current_position_utility: float | None
    old_target_utility: float | None
    rounds: tuple[ExactRound, ...]
    greedy_work: GreedyWork | None = None
    diagnostic: dict | None = None


_BOUND_ERRORS = (EvaluationUnavailable, CommunicationModelError, ArithmeticError, ValueError)


def _validate_top_k(value):
    if type(value) is not int or value < 1:
        raise ValueError('Top-K must be an explicit positive integer')


def _joint_target_key(targets):
    return tuple((node, tuple(targets[node])) for node in sorted(targets))


def projected_slots(evaluator, path):
    """同一联合轨迹各预测步的覆盖和有效缓存与任务场景无关。"""
    return tuple(evaluator.state(path, tau, ()) for tau in range(1, evaluator.demand.horizon + 1))


def optimistic_target_utility(evaluator, path, velocities):
    """原命中、移动项配合单任务独占资源的乐观时延，仅用作筛选。"""
    p = evaluator.parameters
    weights = p.utility_weights
    score = 0.
    for tau, base in enumerate(projected_slots(evaluator, path), 1):
        edges = {node.node_id: node for node in (*base.rsus, *base.uavs)}
        solo_rates = {}
        scenario_means = []
        model = p.communication_model
        gains = model.precompute_channel_gains(base) if model.parameters.urban else None
        expected, _ = hit_rates(replace(base,tasks=evaluator.tasks[(0,tau)]),
            potential_rates=model.potential_solo_rates(base,gains) if model.quality_gate else None)
        for scenario in range(p.scenario_count):
            future = replace(base, tasks=evaluator.tasks[(scenario, tau)])
            legal = build_legal_node_sets(future, communication=model, gains=gains)
            if not legal.complete:
                raise EvaluationUnavailable(tuple(issue for issues in legal.unresolved_tasks.values() for issue in issues))
            reference_s = evaluator.reference_provider.resolve(future.tasks, lookahead=True)
            normalized = []
            for task in future.tasks:
                delays = []
                for node_id in legal.nodes_by_task[task.task_id]:
                    if node_id == future.cloud.node_id:
                        rate = future.cloud.shared_upload_capacity_bit_per_s
                        cpu = future.cloud.shared_cpu_capacity_cycle_per_s
                    else:
                        link = task.vehicle_id, node_id
                        if link not in solo_rates:
                            gain = gains[link] if gains is not None else model.compute_link_gain(future, *link)
                            result = model.evaluate_edge_node(future, node_id, (task,), {link: gain})
                            solo_rates[link] = result[task.vehicle_id].rate_bps
                        rate = solo_rates[link]
                        cpu = edges[node_id].compute_capacity_cycle_per_s
                    delays.append(task.data_bits / rate + task.cpu_cycles / cpu)
                normalized.append(min(delays) / reference_s[task.task_id])
            scenario_means.append(math.fsum(normalized) / len(normalized))
        score += (weights.alpha_hit * expected
                  - weights.alpha_delay * math.fsum(scenario_means) / p.scenario_count
                  - weights.beta_movement * movement_cost(velocities[tau - 1], evaluator.motion))
    if not math.isfinite(score):
        raise EvaluationUnavailable(('nonfinite_screening_utility',))
    return score


def screen_coordinate_round(evaluator, current, candidates, *, top_k, diagnostic=None):
    """全局选出 K 个尚未复评的新目标，保留可直接复用的精确分数。"""
    _validate_top_k(top_k)
    positions = {u.node_id: u.position_xy_m for u in evaluator.slot.uavs}
    known, new = [], []
    seen = {_joint_target_key(current)}
    accelerated = isinstance(evaluator, GreedyForwardEvaluator)
    if accelerated and evaluator.screening_proxy is None:
        evaluator.screening_proxy = PreparedProxy(evaluator)

    def trajectory(trial, checks=None):
        if accelerated:
            return evaluator.trajectory(trial, diagnostic=checks)
        return joint_trajectory(positions, trial, evaluator.total_slots, evaluator.slot.slot,
                                evaluator.motion, evaluator.old_targets, evaluator.demand.horizon, diagnostic=checks)

    records = {} if diagnostic is not None else None
    for node in sorted(candidates):
        for candidate_index, target in enumerate(candidates[node], 1):
            trial = {**current, node: target}
            key = _joint_target_key(trial)
            row = None
            if records is not None:
                row = dict(id=f'{node}:{candidate_index}', uav_id=node, target=target,
                           feasible=None, proxy_score=None, top_k_rank=None, checks=None, status='duplicate_joint_target')
                diagnostic['screening'].append(row)
            if key in seen:
                continue
            seen.add(key)
            checks = {} if row is not None else None
            feasible, reason, path, velocities = trajectory(trial, checks)
            if row is not None:
                records[key] = row
                row.update(feasible=feasible, reason=reason, checks=checks,
                           status='feasible' if feasible else 'infeasible')
            if not feasible:
                continue
            index = len(known) + len(new)
            if key in evaluator.cache:
                known.append((index, ScreenedTarget(trial, evaluator.cache[key], True)))
            else:
                score = (evaluator.screening_proxy.score(key, path, velocities) if accelerated
                         else optimistic_target_utility(evaluator, path, velocities))
                new.append((index, ScreenedTarget(trial, score, False)))
    ordered = sorted(new, key=lambda entry: -entry[1].ranking_utility)
    if accelerated:
        # 只对可能影响入选或名次的浮点近邻恢复原标量口径。
        start = 0
        while start < min(top_k, len(ordered)):
            end = start + 1
            while end < len(ordered) and math.isclose(ordered[end-1][1].ranking_utility,
                    ordered[end][1].ranking_utility, rel_tol=1e-12, abs_tol=1e-12):
                end += 1
            if end-start > 1:
                for j in range(start, end):
                    index, candidate = ordered[j]
                    _, _, path, velocities = trajectory(candidate.targets)
                    score = optimistic_target_utility(evaluator, path, velocities)
                    ordered[j] = (index, replace(candidate, ranking_utility=score))
            start = end
        ordered.sort(key=lambda entry: (-entry[1].ranking_utility, entry[0]))
    shortlist = ordered[:top_k]
    ranked = [(index, replace(candidate, proxy_rank=rank))
              for rank, (index, candidate) in enumerate(shortlist, 1)]
    finalists = tuple(candidate for _, candidate in sorted(known + ranked, key=lambda entry: entry[0]))
    if diagnostic is not None:
        for _, candidate in ordered:
            records[_joint_target_key(candidate.targets)]['proxy_score'] = candidate.ranking_utility
        for candidate in finalists:
            records[_joint_target_key(candidate.targets)].update(
                top_k_rank=candidate.proxy_rank, exact_score_reused=candidate.exact_score_cached)
        diagnostic.update(generated=len(diagnostic['screening']), distinct=len(records),
                          feasible=len(known)+len(new), proxy_evaluated=len(new), top_k=len(shortlist),
                          exact_reused=len(known))
    return ScreenedRound(len(known) + len(new), len(new), finalists)


def select_top_k(optimizer, slot, forecast, old_targets, *, top_k):
    """用原优化器的输入、几何及精确评价执行独立的全局 Top-K 搜索。"""
    return _select_top_k(optimizer, slot, forecast, old_targets, top_k, ForwardEvaluator)


def select_greedy_top3(optimizer, slot, forecast, old_targets):
    """保留历史 Top-3 和同一贪心 KKT 评价器供档案对照。"""
    return _select_top_k(optimizer, slot, forecast, old_targets, 3, GreedyForwardEvaluator)


def _continuous_spacing(path, separation):
    """双机换位候选还须检查直线区间内部的最小水平间距。"""
    for before, after in zip(path, path[1:]):
        for a, b in combinations(before, 2):
            start = tuple(before[a][i]-before[b][i] for i in range(2))
            relative = tuple(after[a][i]-after[b][i]-start[i] for i in range(2))
            length_sq = sum(v*v for v in relative)
            tau = -(start[0]*relative[0]+start[1]*relative[1])/length_sq if length_sq else 0.
            tau = max(0., min(1., tau))
            if math.hypot(*(s+tau*v for s,v in zip(start, relative)))+1e-9 < separation:
                return False
    return True


def _representatives(evaluator, node, candidates):
    """每机各距离层的上界领先者，另保留命中、时延、成本及空间差异代表。"""
    if not candidates:
        return ()
    position = next(u.position_xy_m for u in evaluator.slot.uavs if u.node_id == node)
    step = evaluator.motion.max_speed_by_node[node]*evaluator.motion.slot_duration_s
    midrange = step*evaluator.demand.horizon/2
    buckets = [[], [], []]
    for item in candidates:
        distance = math.dist(position, item.targets[node])
        buckets[0 if distance <= step else 1 if distance <= midrange else 2].append(item)
    chosen = [max(group, key=lambda c: (c.bound is not None, c.ranking_utility))
              for group in buckets if group]
    certified = [item for item in candidates if item.bound is not None]
    if certified:
        chosen.extend((max(certified, key=lambda c: c.bound.expected_hit),
                       min(certified, key=lambda c: c.bound.delay_lower_bound),
                       min(certified, key=lambda c: c.bound.movement_cost)))
    else:
        # 无可靠指标时三个代表名额按原候选次序补足，仍进行双机搜索。
        chosen.extend([item for item in candidates if item not in chosen][:3])
    chosen.append(max(candidates, key=lambda c: min(math.dist(c.targets[node], r.targets[node]) for r in chosen)))
    return tuple({_joint_target_key(c.targets): c for c in chosen}.values())


def screen_adaptive_round(evaluator, current, candidates, diagnostic=None):
    """扫描单机目标及代表性双机组合，按可证上界安排复评。"""
    seen = {_joint_target_key(current)}
    scored = []
    singles = {node: [] for node in candidates}
    rows = {}
    rejected = duplicates = joint = bound_attempts = 0

    def consider(targets, changed):
        nonlocal rejected, duplicates, bound_attempts
        key = _joint_target_key(targets)
        row = None
        if diagnostic is not None:
            row = dict(uav_ids=changed, targets={n: targets[n] for n in changed})
            diagnostic['screening'].append(row)
        if key in seen:
            duplicates += 1
            if row is not None:
                row.update(feasible=None, status='duplicate_joint_target')
            return None
        seen.add(key)
        checks = {} if row is not None else None
        feasible, reason, path, velocities = evaluator.trajectory(targets, diagnostic=checks)
        if feasible and len(changed) == 2 and not _continuous_spacing(path, evaluator.motion.minimum_separation_m):
            feasible, reason = False, 'unsafe_continuous_separation'
        if row is not None:
            row.update(feasible=feasible, reason=reason, checks=checks, status='feasible' if feasible else 'infeasible')
        if not feasible:
            rejected += 1
            return None
        cached = key in evaluator.cache
        bound = None
        bound_error = None
        if evaluator.screening_proxy is not None:
            bound_attempts += 1
            try:
                trial = evaluator.screening_proxy.bound(key, path, velocities)
                if (len(trial.steps) != evaluator.demand.horizon
                        or not all(math.isfinite(value) for value in
                                   (*trial.steps, trial.score, trial.expected_hit,
                                    trial.delay_lower_bound, trial.movement_cost))):
                    raise EvaluationUnavailable(('invalid_screening_bound',))
                bound = trial
            except _BOUND_ERRORS as error:
                bound_error = str(error)
        item = ScreenedTarget(targets, bound.score if bound is not None else 0., cached, bound=bound)
        if row is not None:
            rows[key] = row
            if bound is not None:
                row.update(utility_upper_bound=bound.score, expected_hit=bound.expected_hit,
                           normalized_delay_lower_bound=bound.delay_lower_bound, movement_cost=bound.movement_cost)
            else:
                row.update(utility_upper_bound=None, upper_bound_unavailable=bound_error or 'proxy_not_prepared')
        scored.append(item)
        return item

    for node in sorted(candidates):
        for target in candidates[node]:
            item = consider({**current, node: target}, (node,))
            if item is not None:
                singles[node].append(item)
    representatives = {n: _representatives(evaluator, n, group) for n, group in singles.items()}
    for a, b in combinations(sorted(representatives), 2):
        for first, second in product(representatives[a], representatives[b]):
            if consider({**current, a: first.targets[a], b: second.targets[b]}, (a, b)) is not None:
                joint += 1
    ranked = [replace(c, proxy_rank=i) for i, c in enumerate(
        sorted(scored, key=lambda c: (c.bound is None, -c.ranking_utility)), 1)]
    priority = {_joint_target_key(c.targets) for group in representatives.values() for c in group}
    finalists = sorted(ranked, key=lambda c: _joint_target_key(c.targets) not in priority)
    if diagnostic is not None:
        for item in ranked:
            rows[_joint_target_key(item.targets)]['upper_bound_rank'] = item.proxy_rank
        diagnostic.update(generated=len(diagnostic['screening']), distinct=len(seen)-1,
                          feasible=len(scored), rejected=rejected, duplicates=duplicates,
                          proxy_evaluated=bound_attempts, joint_feasible=joint,
                          representatives={n:len(group) for n, group in representatives.items()},
                          exact_reused=sum(c.exact_score_cached for c in scored))
    return ScreenedRound(len(scored), bound_attempts, tuple(finalists), joint)


def select_adaptive_targets(optimizer, slot, forecast, old_targets):
    return _select_top_k(optimizer, slot, forecast, old_targets, None, GreedyForwardEvaluator)


def _below(value, incumbent):
    # 容差只让数值接近的候选多做复评，不放宽正式净收益的采纳条件。
    return value < incumbent - 1e-9*max(1., abs(value), abs(incumbent))


def _select_top_k(optimizer, slot, forecast, old_targets, top_k, evaluator_type):
    adaptive = top_k is None
    if not adaptive:
        _validate_top_k(top_k)
    positions = {u.node_id: u.position_xy_m for u in slot.uavs}
    motion, total_slots = optimizer.motion, optimizer.total_slots
    motion.validate(positions)
    demand = predicted_demand(slot, forecast, total_slots)

    def feasible(targets):
        return joint_trajectory(positions, targets, total_slots, slot.slot, motion, old_targets, demand.horizon)[0]

    evaluator = evaluator_type(slot, demand, motion, total_slots, optimizer.forward_parameters,
                               optimizer.previous_labels, old_targets)
    rounds = []
    position_score = old_score = None
    diagnostic = None
    if getattr(optimizer, 'record_diagnostics', False) and isinstance(evaluator, GreedyForwardEvaluator):
        evaluator.evaluation_details = {}
        diagnostic = dict(current_positions=positions, previous_targets=old_targets, candidates={}, rounds=[],
            generated_by_uav=dict.fromkeys(positions,0),
            active_vehicles=len(slot.active_vehicle_ids), predicted_vehicles=len(forecast.positions_by_vehicle) if forecast else 0,
            forecast_status=forecast.status if forecast else None,
            search_mode='adaptive_shared_resource_bound' if adaptive else 'legacy_top_k')

    def result(targets, status, score):
        selection = TargetSelection(dict(targets), status, score, evaluator.ga_calls, len(evaluator.cache),
                                    evaluator.ga_seconds)
        if diagnostic is not None:
            for round_log in diagnostic['rounds']:
                for entry in round_log['exact']:
                    entry['matches_final_targets'] = entry['targets'] == targets
            diagnostic.update(final_targets=targets, final_utility=score, status=status,
                              current_position_utility=position_score, previous_target_utility=old_score)
        return TopKSelection(selection, position_score, old_score, tuple(rounds),
                             getattr(evaluator, 'greedy_work', None), diagnostic)

    def fallback(status):
        # 正式搜索在无法完成本次评价时没有新的正收益证据，保留当前实际位置。
        targets = old_targets if not adaptive and old_targets is not None and feasible(old_targets) else positions
        if not feasible(targets):
            raise MotionUnavailable('Current joint geometry is infeasible; no safe fallback can be declared')
        if diagnostic is not None:
            history_short = forecast is not None and forecast.status == 'insufficient_history_or_terminal'
            diagnostic.update(reason='insufficient_history' if history_short else status,
                search_complete=False,
                action='retain_current_position' if adaptive else
                'retain_previous_target' if targets == old_targets else 'initial_position_fallback')
        return result(targets, status, None)

    if not demand.evaluation_feasible:
        return fallback('e_eval_zero_no_search')
    try:
        evaluator.prepare()
        if diagnostic is not None:
            # 留存本次已实际使用的预测输入，回放无需重复推理或读取未来观测。
            diagnostic['evaluation_inputs'] = dict(horizon=demand.horizon,
                predicted_positions_by_step=demand.inside_by_step,
                scenarios=[dict(scenario=scenario,step=step,tasks=tasks)
                           for (scenario,step),tasks in evaluator.tasks.items()],
                previous_labels=evaluator.previous_labels)
            predicted = set(forecast.positions_by_vehicle)
            prior = set(slot.active_vehicle_ids)
            coverage = []
            for step, points in enumerate(demand.inside_by_step, 1):
                inside_now = set(points)
                coverage.append(dict(step=step, in_region=len(inside_now), predicted_outside=len(predicted-inside_now),
                                     omitted_active=len(set(slot.active_vehicle_ids)-predicted),
                                     reappearing_in_prediction=len(inside_now-prior)))
                prior = inside_now
            diagnostic['prediction_coverage'] = coverage
        if type(optimizer.rounds) is not int or optimizer.rounds < 1:
            return fallback('coordination_budget_missing')
        if not feasible(positions):
            raise MotionUnavailable('Current joint positions violate the model constraints')
        candidates = candidate_targets(slot, demand, motion, old_targets, diversify=adaptive,
                                       origins=diagnostic['candidates'] if diagnostic is not None else None)
        if diagnostic is not None:
            diagnostic['generated_by_uav'] = {node:len(points) for node,points in candidates.items()}
        if adaptive:
            baseline_assignments = {}

            def remember_assignments(step, scenario, snapshot, evaluation):
                baseline_assignments[step, scenario] = tuple(evaluation.assignments[t.task_id] for t in
                    sorted(snapshot.environment.tasks, key=lambda task: task.vehicle_id))

            position_score = evaluator.evaluate(positions, observe=remember_assignments)
            try:
                evaluator.screening_proxy = PreparedProxy(evaluator, baseline_assignments)
            except _BOUND_ERRORS as error:
                if diagnostic is not None:
                    diagnostic['upper_bound_setup_error'] = str(error)
        else:
            position_score = evaluator.evaluate(positions)
        current, score = positions, position_score
        if old_targets is not None and feasible(old_targets):
            old_score = evaluator.evaluate(old_targets)
            if old_score > score:
                current, score = dict(old_targets), old_score

        initial_targets, initial_score = current, score
        pruning_enabled = adaptive
        while len(rounds) < optimizer.rounds:
            round_log = None
            if diagnostic is not None:
                round_log = dict(initial_targets=current, baseline_utility=score, screening=[], exact=[])
                diagnostic['rounds'].append(round_log)
            started = perf_counter()
            screening = (screen_adaptive_round(evaluator, current, candidates, round_log) if adaptive else
                         screen_coordinate_round(evaluator, current, candidates, top_k=top_k, diagnostic=round_log))
            proxy_seconds = perf_counter() - started
            started = perf_counter()
            exact = []
            pruned = partial = 0
            best_target, best_score = None, score
            audit = ({_joint_target_key({**current, **row['targets']}): row
                      for row in round_log['screening'] if row['feasible']} if adaptive and round_log is not None else {})
            invalid_proof = None
            for candidate in screening.finalists:
                bound = candidate.bound if pruning_enabled else None
                row = audit.get(_joint_target_key(candidate.targets))
                if bound is not None and _below(bound.score, best_score):
                    pruned += 1
                    if row is not None:
                        row.update(evaluation='upper_bound_pruned', incumbent_utility=best_score)
                    continue
                previous_score = 0.

                def verify_prefix(step, accumulated):
                    nonlocal previous_score, invalid_proof
                    if invalid_proof is not None:
                        return
                    if not math.isfinite(accumulated) or _below(bound.steps[step-1], accumulated-previous_score):
                        invalid_proof = ('prediction_step_exceeds_upper_bound', candidate.targets, step)
                        return
                    previous_score = accumulated
                    remaining_upper = accumulated+math.fsum(bound.steps[step:])
                    if step < len(bound.steps) and _below(remaining_upper, best_score):
                        raise BelowIncumbent(step, accumulated, remaining_upper)

                try:
                    if bound is not None and not candidate.exact_score_cached:
                        value = evaluator.evaluate(candidate.targets, observe_step=verify_prefix)
                    else:
                        value = evaluator.evaluate(candidate.targets)
                except BelowIncumbent as cutoff:
                    partial += 1
                    if row is not None:
                        step, accumulated, remaining_upper = cutoff.args
                        row.update(evaluation='partial_pruned', exact_prefix_steps=step, exact_prefix_utility=accumulated,
                                   prefix_and_remaining_upper_bound=remaining_upper, incumbent_utility=best_score)
                    continue
                if not math.isfinite(value):
                    raise EvaluationUnavailable(('nonfinite_exact_candidate_utility',))
                if bound is not None and _below(bound.score, value):
                    invalid_proof = invalid_proof or ('candidate_exceeds_upper_bound', candidate.targets, None)
                if invalid_proof is not None:
                    # 发现界与精评矛盾后，撤销本次决策中所有基于该证明的剪枝。
                    # 从相同基准重走协调顺序，已完成的精评可继续复用。
                    break
                exact.append(ExactCandidate(candidate, value))
                if row is not None:
                    row['evaluation'] = 'exact_cached' if candidate.exact_score_cached else 'exact'
                if value > best_score:
                    best_target, best_score = candidate.targets, value
            if invalid_proof is not None:
                pruning_enabled = False
                rounds.clear()
                current, score = initial_targets, initial_score
                if diagnostic is not None:
                    diagnostic['upper_bound_validation_error'] = dict(zip(
                        ('reason', 'targets', 'step'), invalid_proof, strict=True))
                    diagnostic['superseded_bound_rounds'] = diagnostic['rounds']
                    diagnostic['rounds'] = []
                continue
            if round_log is not None:
                details = evaluator.evaluation_details
                base_detail = details[_joint_target_key(current)]
                position_detail = details[_joint_target_key(positions)]
                for item in exact:
                    trial = item.screened
                    detail = details[_joint_target_key(trial.targets)]
                    rank = ({'upper_bound_rank': trial.proxy_rank,
                             'utility_upper_bound': trial.bound.score if trial.bound is not None else None}
                            if adaptive else {'top_k_rank': trial.proxy_rank})
                    original_gain = item.utility-position_score
                    round_log['exact'].append(dict(targets=trial.targets, **rank,
                        reused=trial.exact_score_cached, baseline_utility=score, utility=item.utility,
                        net_gain=item.utility-score, accepted=trial.targets==best_target,
                        raw_gain=item.utility-score+detail['weighted_movement_cost']-base_detail['weighted_movement_cost'],
                        relative_to_current_gain=original_gain,
                        relative_to_current_raw_gain=original_gain+detail['weighted_movement_cost']-position_detail['weighted_movement_cost'],
                        forecast_completion_delay_delta_s=detail['mean_forecast_completion_delay_s']
                            -base_detail['mean_forecast_completion_delay_s'],
                        actual_completion_delay_delta_s=None,
                        actual_delay_reason='候选尚未执行，既有评价只求解预测任务',
                        components=detail))
                round_log.update(baseline_components=base_detail,
                    exact_evaluated=sum(not item.screened.exact_score_cached for item in exact),
                    upper_bound_pruned=pruned, partial_pruned=partial,
                    unresolved=screening.feasible_alternatives-len(exact)-pruned-partial)
            rounds.append(ExactRound(current, score, screening, proxy_seconds, perf_counter() - started,
                                     tuple(exact), best_target, pruned, partial))
            if best_target is None:
                break
            current, score = best_target, best_score
        if diagnostic is not None:
            changed = current != (old_targets if old_targets is not None else positions)
            diagnostic.update(reason='selected_new_target' if changed else
                'no_positive_gain' if any(item['feasible'] for item in diagnostic['rounds']) else 'no_feasible_candidate',
                action='selected_new_target' if changed else 'retain_previous_target' if old_targets is not None
                else 'retain_current_position', search_complete=adaptive)
            if adaptive and current == positions:
                diagnostic.update(action='retain_current_position',
                    reason='no_positive_gain' if any(item['feasible'] for item in diagnostic['rounds']) else 'no_feasible_candidate')
        return result(current, 'coordinated_target_selected', score)
    except EvaluationUnavailable as error:
        return fallback(str(error))


class GreedyUAVTargetOptimizer:
    """控制器适配层，实际时隙求解器沿用原入口。"""

    def __init__(self, motion, total_slots, forward_parameters, coordination_rounds):
        self.motion = motion
        self.total_slots = total_slots
        self.forward_parameters = forward_parameters
        self.rounds = coordination_rounds
        self.previous_labels = {}
        self.last_selection = None
        self.record_diagnostics = False

    def select(self, slot, forecast, old_targets):
        self.last_selection = select_adaptive_targets(self, slot, forecast, old_targets)
        return self.last_selection.selection
