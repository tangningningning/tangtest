"""独立调用的 UAV 全局 Top-K 候选筛选与正式精确复评。"""

from dataclasses import dataclass, replace
import math
from time import perf_counter

from cache_lstm_mappo import hit_rates
from offloading_ga import build_legal_node_sets
from uav_mobility_controller import MotionUnavailable, joint_trajectory, movement_cost
from uav_predictive_greedy import GreedyForwardEvaluator, GreedyWork
from uav_screening_proxy import PreparedProxy
from uav_target_optimizer import (
    EvaluationUnavailable, ForwardEvaluator, TargetSelection, candidate_targets, predicted_demand,
)


@dataclass(frozen=True)
class ScreenedTarget:
    targets: dict
    ranking_utility: float
    exact_score_cached: bool
    proxy_rank: int | None = None


@dataclass(frozen=True)
class ScreenedRound:
    feasible_alternatives: int
    proxy_evaluations: int
    finalists: tuple[ScreenedTarget, ...]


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


@dataclass(frozen=True)
class TopKSelection:
    selection: TargetSelection
    current_position_utility: float | None
    old_target_utility: float | None
    rounds: tuple[ExactRound, ...]
    greedy_work: GreedyWork | None = None
    diagnostic: dict | None = None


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
    """使用相同筛选流程和贪心 KKT 前瞻进行独立验证。"""
    return _select_top_k(optimizer, slot, forecast, old_targets, 3, GreedyForwardEvaluator)


def _select_top_k(optimizer, slot, forecast, old_targets, top_k, evaluator_type):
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
            forecast_status=forecast.status if forecast else None)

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
        targets = old_targets if old_targets is not None and feasible(old_targets) else positions
        if not feasible(targets):
            raise MotionUnavailable('Current joint geometry is infeasible; no safe fallback can be declared')
        if diagnostic is not None:
            history_short = forecast is not None and forecast.status == 'insufficient_history_or_terminal'
            diagnostic.update(reason='insufficient_history' if history_short else status,
                action='retain_previous_target' if targets == old_targets else 'initial_position_fallback')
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
        if type(optimizer.rounds) is not int or optimizer.rounds < 1:
            return fallback('coordination_budget_missing')
        if not feasible(positions):
            raise MotionUnavailable('Current joint positions violate the model constraints')
        candidates = candidate_targets(slot, demand, motion, old_targets,
                                       origins=diagnostic['candidates'] if diagnostic is not None else None)
        if diagnostic is not None:
            diagnostic['generated_by_uav'] = {node:len(points) for node,points in candidates.items()}
        position_score = evaluator.evaluate(positions)
        current, score = positions, position_score
        if old_targets is not None and feasible(old_targets):
            old_score = evaluator.evaluate(old_targets)
            if old_score > score:
                current, score = dict(old_targets), old_score

        for _ in range(optimizer.rounds):
            round_log = None
            if diagnostic is not None:
                round_log = dict(initial_targets=current, baseline_utility=score, screening=[], exact=[])
                diagnostic['rounds'].append(round_log)
            started = perf_counter()
            screening = screen_coordinate_round(evaluator, current, candidates, top_k=top_k, diagnostic=round_log)
            proxy_seconds = perf_counter() - started
            started = perf_counter()
            exact = []
            best_target, best_score = None, score
            for candidate in screening.finalists:
                value = evaluator.evaluate(candidate.targets)
                exact.append(ExactCandidate(candidate, value))
                if value > best_score:
                    best_target, best_score = candidate.targets, value
            if round_log is not None:
                details = evaluator.evaluation_details
                base_detail = details[_joint_target_key(current)]
                for item in exact:
                    trial = item.screened
                    detail = details[_joint_target_key(trial.targets)]
                    round_log['exact'].append(dict(targets=trial.targets, top_k_rank=trial.proxy_rank,
                        reused=trial.exact_score_cached, baseline_utility=score, utility=item.utility,
                        net_gain=item.utility-score, accepted=trial.targets==best_target,
                        forecast_completion_delay_delta_s=detail['mean_forecast_completion_delay_s']
                            -base_detail['mean_forecast_completion_delay_s'],
                        actual_completion_delay_delta_s=None,
                        actual_delay_reason='候选尚未执行，既有评价只求解预测任务',
                        components=detail))
                round_log.update(baseline_components=base_detail, exact_evaluated=len(exact)-round_log['exact_reused'])
            rounds.append(ExactRound(current, score, screening, proxy_seconds, perf_counter() - started,
                                     tuple(exact), best_target))
            if best_target is None:
                break
            current, score = best_target, best_score
        if diagnostic is not None:
            changed = current != (old_targets if old_targets is not None else positions)
            diagnostic.update(reason='selected_new_target' if changed else
                'no_positive_gain' if any(item['feasible'] for item in diagnostic['rounds']) else 'no_feasible_candidate',
                action='selected_new_target' if changed else 'retain_previous_target' if old_targets is not None
                else 'retain_current_position')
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
        self.last_selection = select_greedy_top3(self, slot, forecast, old_targets)
        return self.last_selection.selection
