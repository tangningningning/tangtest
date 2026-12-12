"""UAV 代表性联合候选、可证剪枝与贪心 KKT 前瞻。"""

from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations, islice, product
import math
from time import perf_counter
import numpy as np

from network.communication_model import CommunicationModelError
from uav.uav_mobility_controller import MotionUnavailable
from uav.uav_predictive_greedy import GreedyForwardEvaluator
from uav.uav_screening_proxy import CertifiedUtilityBound, PreparedProxy
from uav.uav_target_optimizer import (
    EvaluationUnavailable, TargetSelection, candidate_targets, predicted_demand, safe_fallback_targets,
)


_ORDER = ('single', 'pair', 'triple')
_SEARCH_SCOPE = 'coordinate_neighborhood_with_representative_pairs_and_triples'
_EVALUATION_ERRORS = (EvaluationUnavailable, CommunicationModelError, ArithmeticError)
_BOUND_ERRORS = (CommunicationModelError, ArithmeticError, ValueError)


@dataclass(frozen=True)
class ScreenedTarget:
    targets: dict
    bound: CertifiedUtilityBound | None
    single_feasible: bool = True


class BelowIncumbent(Exception):
    """已精评前缀加剩余上界，仍严格低于本轮最优实值。"""


def _joint_target_key(targets):
    return tuple((node, tuple(targets[node])) for node in sorted(targets))


def _priority(candidate):
    return (candidate.bound is None, -candidate.bound.score if candidate.bound is not None else 0.)


def _representatives(evaluator, node, candidates):
    """只用需求中心和几何选择代表，不受代理上界或认证回退影响。"""
    if not candidates:
        return ()
    uav = next(u for u in evaluator.slot.uavs if u.node_id == node)
    position = uav.position_xy_m
    step = evaluator.motion.max_speed_by_node[node]*evaluator.motion.slot_duration_s
    midrange = step*evaluator.demand.horizon/2
    buckets = [[], [], []]
    regions = [(region['center_xy_m'], region['count'])
               for step_regions in evaluator.demand.regions_by_step
               for region in step_regions.values() if region['count']]
    ranks = {}
    for item in candidates:
        target = item.targets[node]
        distance = math.dist(position, target)
        offsets = [(math.dist(target, center), count) for center, count in regions]
        covered = sum(count for offset, count in offsets if
                      math.hypot(offset, uav.fixed_altitude_m) <= uav.max_3d_communication_distance_m)
        ranks[target] = -covered, math.fsum(offset * count for offset, count in offsets), distance
        buckets[0 if distance <= step else 1 if distance <= midrange else 2].append(item)
    chosen = [min(group, key=lambda item: ranks[item.targets[node]]) for group in buckets if group]
    for index in range(3):
        chosen.append(min(candidates, key=lambda item: ranks[item.targets[node]][index]))
    # 单机因间距失败的候选仍可成为空间代表；联合轨迹需要重新核验。
    joint_only = [item for item in candidates if not item.single_feasible]
    chosen.append(max(joint_only or candidates,
                      key=lambda c: min(math.dist(c.targets[node], r.targets[node]) for r in chosen)))
    return tuple({_joint_target_key(c.targets): c for c in chosen}.values())


def _screen_round(evaluator, current, candidates, stats, *, certify):
    """单机排序后按块产出双机与三机笛卡尔积，不截断任一种组合。"""
    single_candidates = {node: [] for node in sorted(candidates)}
    seen = {_joint_target_key(current)}

    def consider(nodes, points, order):
        started = perf_counter()
        targets = current | dict(zip(nodes, points, strict=True))
        stats['generated_by_order'][order] += 1
        stats['generation_seconds'] += perf_counter()-started
        if order == 'single':
            key = _joint_target_key(targets)
            if key in seen:
                stats['duplicate_candidates'] += 1
                return None
            seen.add(key)
        started = perf_counter()
        checks = {} if order == 'single' else None
        feasible, reason, path, velocities = evaluator.trajectory(targets, diagnostic=checks)
        stats['geometry_seconds'] += perf_counter()-started
        if not feasible:
            stats['infeasible_reasons'][reason] += 1
            if checks and checks.get('safe_spacing') is False and checks.get('inside_bounds') is True:
                return ScreenedTarget(targets, None, single_feasible=False)
            return None

        stats['feasible_by_order'][order] += 1
        bound = None
        if evaluator.screening_proxy is not None:
            started = perf_counter()
            stats['proxy_evaluations'] += 1
            try:
                with np.errstate(over='raise', divide='raise', invalid='raise'):
                    trial = evaluator.screening_proxy.bound(_joint_target_key(targets), path, velocities)
                if (trial.bound_certified or len(trial.steps) != evaluator.demand.horizon
                        or not all(math.isfinite(value) for value in
                                   (*trial.steps, trial.score, trial.expected_hit,
                                    trial.delay_lower_bound, trial.movement_cost))):
                    raise EvaluationUnavailable(('invalid_screening_bound',))
                stats['uncertified_delay_bounds'] += 1
                for name, value in (('score', trial.score), ('expected_hit', trial.expected_hit),
                                    ('delay_lower_bound', trial.delay_lower_bound), ('movement_cost', trial.movement_cost)):
                    low, high = stats['uncertified_proxy_ranges'].get(name, (value, value))
                    stats['uncertified_proxy_ranges'][name] = (min(low, value), max(high, value))
                if certify:
                    bound = evaluator.certified_bound(path, velocities)
                    stats['certified_bounds'] += 1
            except _BOUND_ERRORS as error:
                stats['unavailable_bound_reasons'][str(error)] += 1
            finally:
                stats['proxy_seconds'] += perf_counter()-started
        if bound is None:
            stats['uncertified_bounds'] += 1
        return ScreenedTarget(targets, bound)

    for node in single_candidates:
        for target in candidates[node]:
            item = consider((node,), (target,), 'single')
            if item is not None:
                single_candidates[node].append(item)

    reps = {node: _representatives(evaluator, node, items) for node, items in single_candidates.items()}
    stats['representatives_by_uav'] = {n: len(group) for n, group in reps.items()}
    representative_keys = {_joint_target_key(c.targets) for group in reps.values() for c in group}
    joint_groups = {order: tuple(combinations(reps, n)) for n, order in enumerate(_ORDER[1:], 2)}
    for order, groups in joint_groups.items():
        stats['planned_by_order'][order] = sum(math.prod(len(reps[n]) for n in nodes) for nodes in groups)

    singles = [item for group in single_candidates.values() for item in group if item.single_feasible]
    yield from sorted(singles, key=lambda c: (_joint_target_key(c.targets) not in representative_keys, _priority(c)))
    for order, groups in joint_groups.items():
        for nodes in groups:
            choices = [tuple(item.targets[n] for item in reps[n]) for n in nodes]
            combinations_iter = product(*choices)
            # 分批仅改变复评顺序。每个组合都进入相同的可行性和上界检查。
            while batch := tuple(islice(combinations_iter, 64)):
                feasible = [candidate for points in batch if (candidate := consider(nodes, points, order)) is not None]
                yield from sorted(feasible, key=_priority)


def _round_stats(candidates):
    return dict(planned_by_order=dict.fromkeys(_ORDER, 0) | {'single': sum(map(len, candidates.values()))},
        generated_by_order=dict.fromkeys(_ORDER, 0), feasible_by_order=dict.fromkeys(_ORDER, 0),
        representatives_by_uav={}, duplicate_candidates=0, infeasible_reasons=Counter(),
        unavailable_bound_reasons=Counter(), proxy_evaluations=0, exact_evaluations=0, exact_reused=0,
        certified_bounds=0, uncertified_bounds=0, uncertified_delay_bounds=0, uncertified_proxy_ranges={},
        rollback_exact_evaluations=0,
        positive_exact_comparisons=0, upper_bound_pruned=0, prefix_pruned=0,
        generation_seconds=0., geometry_seconds=0., proxy_seconds=0., exact_seconds=0.,
        candidate_space_exhausted=False, superseded=False)


def select_adaptive_targets(optimizer, slot, forecast, old_targets):
    started = perf_counter()
    positions = {u.node_id: u.position_xy_m for u in slot.uavs}
    motion, total = optimizer.motion, optimizer.total_slots
    demand = predicted_demand(slot, forecast, total)
    evaluator = GreedyForwardEvaluator(slot, demand, motion, total, optimizer.forward_parameters,
                                       optimizer.previous_labels, old_targets)
    attempts = []
    settled = []
    position_score = old_score = None
    candidate_seconds = baseline_seconds = proxy_setup_seconds = 0.
    proof_error = proxy_setup_error = None
    pruned_targets = {}
    restored_pruned_targets = 0
    diagnostic = None
    if optimizer.record_diagnostics:
        diagnostic = dict(current_positions=positions, previous_targets=old_targets, candidates={},
                          forecast_status=forecast.status if forecast else None)

    def evaluate(targets, stats=None, **kwargs):
        nonlocal baseline_seconds
        t = perf_counter()
        try:
            value = evaluator.evaluate(targets, **kwargs)
            if not math.isfinite(value):
                raise EvaluationUnavailable(('nonfinite_exact_candidate_utility',))
            return value
        finally:
            elapsed = perf_counter()-t
            if stats is None:
                baseline_seconds += elapsed
            else:
                stats['exact_seconds'] += elapsed

    def finish(targets, status, score, reason):
        baseline_key = _joint_target_key(positions if old_score is None or position_score is not None
                                         and position_score >= old_score else old_targets)
        baseline_terms = evaluator.diagnostic_scores.get(baseline_key)
        baseline_keys = {_joint_target_key(positions)}
        if old_targets is not None:
            baseline_keys.add(_joint_target_key(old_targets))
        zero_cost_baseline = max((v['zero_movement_cost_utility']
            for k, v in evaluator.diagnostic_scores.items() if k in baseline_keys and v['status'] == 'complete'), default=None)
        candidate_scores = []
        for key, terms in evaluator.diagnostic_scores.items():
            item = dict(targets=dict(key), **terms)
            item['is_current_position'] = key == _joint_target_key(positions)
            item['is_previous_target'] = old_targets is not None and key == _joint_target_key(old_targets)
            item['is_selected'] = key == _joint_target_key(targets)
            if terms['status'] == 'complete' and baseline_terms and baseline_terms['status'] == 'complete':
                item.update(predicted_hit_improvement=terms['expected_hit']-baseline_terms['expected_hit'],
                    predicted_delay_improvement=baseline_terms['normalized_delay']-terms['normalized_delay'],
                    net_gain=terms['utility']-baseline_terms['utility'],
                    gain_before_movement_cost=terms['zero_movement_cost_utility']-zero_cost_baseline,
                    incremental_movement_cost=terms['movement_cost']-baseline_terms['movement_cost'])
            candidate_scores.append(item)
        active = [row for row in attempts if not row['superseded']]
        for row in attempts:
            unseen = sum(row['planned_by_order'].values())-sum(row['generated_by_order'].values())
            unresolved = (sum(row['feasible_by_order'].values())-row['exact_evaluations']-row['exact_reused']
                          -row['upper_bound_pruned']-row['prefix_pruned'])
            row.update(ungenerated_candidates=unseen, unevaluated_candidates=unseen+unresolved)

        def count(field, rows=active):
            return sum(row[field] for row in rows)

        exhausted = reason == 'no_improving_target'
        representatives_processed = bool(active) and all(row['candidate_space_exhausted'] for row in active)
        summary = dict(
            search_scope=_SEARCH_SCOPE, search_complete=exhausted, candidate_space_exhausted=exhausted,
            representative_candidates_processed=representatives_processed,
            representative_selection_is_heuristic=True,
            used_safe_pruning=bool(count('upper_bound_pruned')+count('prefix_pruned')),
            restored_pruned_targets=restored_pruned_targets,
            unrestored_pruned_targets=max(0, len(pruned_targets)-restored_pruned_targets) if proof_error else 0,
            rollback_count=int(proof_error is not None),
            certified_bounds=count('certified_bounds', attempts), uncertified_bounds=count('uncertified_bounds', attempts),
            uncertified_delay_bounds=count('uncertified_delay_bounds', attempts),
            global_optimality_certified=False, termination_reason=reason,
            stopped_by_budget=reason in ('coordination_round_limit', 'invalid_coordination_budget'),
            stopped_by_evaluation_failure=reason == 'evaluation_unavailable',
            generated_by_order={k: sum(row['generated_by_order'][k] for row in active) for k in _ORDER},
            feasible_by_order={k: sum(row['feasible_by_order'][k] for row in active) for k in _ORDER},
            candidate_count=sum(sum(row['generated_by_order'].values()) for row in active),
            proxy_evaluations=count('proxy_evaluations', attempts),
            exact_evaluations=count('exact_evaluations', attempts)+count('rollback_exact_evaluations', attempts),
            exact_reused=count('exact_reused', attempts), upper_bound_pruned=count('upper_bound_pruned'),
            prefix_pruned=count('prefix_pruned'), unevaluated_candidates=count('unevaluated_candidates'),
            exact_comparisons=count('exact_evaluations')+count('exact_reused'),
            positive_exact_comparisons=count('positive_exact_comparisons'),
            candidate_generation_seconds=candidate_seconds+count('generation_seconds', attempts),
            geometry_seconds=count('geometry_seconds', attempts),
            proxy_seconds=proxy_setup_seconds+count('proxy_seconds', attempts),
            exact_seconds=baseline_seconds+count('exact_seconds', attempts), ga_calls=evaluator.work.ga_solver_entry_calls,
            greedy_work=asdict(evaluator.greedy_work), search_seconds=perf_counter()-started,
            proxy_bound_cache_hits=evaluator.screening_proxy.bound_cache_hits if evaluator.screening_proxy else 0,
            trajectory_cache_hits=getattr(evaluator, 'trajectory_cache_hits', 0),
            current_position_utility=position_score, previous_target_utility=old_score,
            selected_target_utility=score,
            best_evaluated_candidate_utility=max((r['utility'] for r in candidate_scores
                                                if r['status'] == 'complete'), default=None),
            score_baseline_targets=dict(baseline_key),
            zero_cost_baseline_utility=zero_cost_baseline,
            candidate_scores=candidate_scores,
            candidate_search_started=bool(attempts),
            best_zero_cost_evaluated_utility=max((r['zero_movement_cost_utility'] for r in candidate_scores
                                                if r['status'] == 'complete'), default=None),
            diagnostic_scope='evaluated_targets_only_partial_prefixes_have_no_full_gain',
            search_iterations=len(attempts),
            settled_rounds=len(settled),
            ungenerated_planned_candidates=count('ungenerated_candidates'),
            comparison_scope='same_frozen_forecast_scenarios_not_actual_counterfactual',
            forecast_gain=score-max(x for x in (position_score, old_score) if x is not None) if score is not None else None,
            rounds=attempts, upper_bound_validation_error=proof_error, upper_bound_setup_error=proxy_setup_error)
        if diagnostic is not None:
            diagnostic.update(final_targets=targets, status=status, final_utility=score,
                              current_position_utility=position_score, previous_target_utility=old_score)
        return TargetSelection(dict(targets), status, score, evaluator.work.ga_solver_entry_calls, len(evaluator.cache),
                               evaluator.ga_seconds, 'greedy_kkt',
                               (slot.slot+1, slot.slot+demand.horizon) if evaluator.tasks else None,
                               summary, diagnostic, evaluator.work)

    def fallback(status, reason):
        targets = safe_fallback_targets(positions, old_targets, motion, total, slot.slot)
        return finish(targets, status, None, reason)

    if not demand.evaluation_feasible:
        return fallback('e_eval_zero_no_search', 'forecast_unavailable')
    try:
        evaluator.prepare()
        if diagnostic is not None:
            # 留存真实前瞻输入供复现。候选只输出分类计数和本轮获选目标。
            diagnostic['evaluation_inputs'] = dict(horizon=demand.horizon,
                predicted_positions_by_step=demand.inside_by_step,
                scenarios=[dict(scenario=scenario, step=step, tasks=tasks)
                           for (scenario, step), tasks in evaluator.tasks.items()],
                previous_labels=evaluator.previous_labels)
        if type(optimizer.rounds) is not int or optimizer.rounds < 1:
            return fallback('coordination_budget_missing', 'invalid_coordination_budget')
        if not evaluator.trajectory(positions)[0]:
            raise MotionUnavailable('Current joint positions violate the model constraints')

        t = perf_counter()
        candidates = candidate_targets(slot, demand, motion, old_targets, diversify=True,
                                       origins=diagnostic['candidates'] if diagnostic is not None else None)
        candidate_seconds = perf_counter()-t
        baseline_assignments = {}

        def remember_assignments(step, scenario, snapshot, evaluation):
            baseline_assignments[step, scenario] = tuple(evaluation.assignments[t.task_id] for t in
                sorted(snapshot.environment.tasks, key=lambda task: task.vehicle_id))

        position_score = evaluate(positions, observe=remember_assignments)
        t = perf_counter()
        try:
            with np.errstate(over='raise', divide='raise', invalid='raise'):
                evaluator.screening_proxy = PreparedProxy(evaluator, baseline_assignments)
        except _BOUND_ERRORS as error:
            proxy_setup_error = str(error)
        finally:
            proxy_setup_seconds = perf_counter()-t

        current, score = positions, position_score
        if old_targets == positions:
            old_score = position_score
        elif old_targets is not None and evaluator.trajectory(old_targets)[0]:
            old_score = evaluate(old_targets)
            if old_score > score:
                current, score = dict(old_targets), old_score

        baseline = current, score
        while len(settled) < optimizer.rounds:
            stats = _round_stats(candidates)
            attempts.append(stats)
            best_target, best = None, score
            invalid_proof = None
            for candidate in _screen_round(evaluator, current, candidates, stats, certify=proof_error is None):
                bound = candidate.bound
                key = _joint_target_key(candidate.targets)
                cached = key in evaluator.cache
                if bound is not None and not cached and bound.score < best:
                    stats['upper_bound_pruned'] += 1
                    pruned_targets[key] = candidate.targets
                    continue
                previous_score = 0.

                def verify_prefix(step, accumulated):
                    nonlocal previous_score, invalid_proof
                    if invalid_proof is not None:
                        return
                    if not math.isfinite(accumulated) or accumulated > previous_score + bound.steps[step-1]:
                        invalid_proof = 'prediction_step_exceeds_upper_bound', candidate.targets, step
                        return
                    previous_score = accumulated
                    remaining = bound.remaining_from(step, accumulated)
                    if step < len(bound.steps) and math.isfinite(remaining) and remaining < best:
                        raise BelowIncumbent

                try:
                    value = evaluate(candidate.targets, stats,
                                     observe_step=verify_prefix if bound is not None and not cached else None)
                except BelowIncumbent:
                    stats['prefix_pruned'] += 1
                    pruned_targets[key] = candidate.targets
                    continue
                stats['exact_reused' if cached else 'exact_evaluations'] += 1
                if bound is not None and value > bound.score:
                    invalid_proof = invalid_proof or ('candidate_exceeds_upper_bound', candidate.targets, None)
                if invalid_proof is not None:
                    break
                stats['positive_exact_comparisons'] += value > score
                if value > best:
                    best_target, best = candidate.targets, value

            if invalid_proof is not None:
                proof_error = dict(zip(('reason', 'targets', 'step'), invalid_proof, strict=True))
                for row in (*settled, stats):
                    row['superseded'] = True
                settled.clear()
                # 即使重跑选择了不同的协调路径，先完整精评旧路径上已经剪掉的目标。
                for key, targets in pruned_targets.items():
                    if key not in evaluator.cache:
                        evaluate(targets, stats)
                        stats['rollback_exact_evaluations'] += 1
                    restored_pruned_targets += 1
                pruned_targets.clear()
                current, score = baseline
                continue

            stats['candidate_space_exhausted'] = True
            if best_target is not None:
                stats['accepted'] = dict(targets=best_target, baseline_utility=score, utility=best, net_gain=best-score)
            settled.append(stats)
            if best_target is None:
                return finish(current, 'coordinated_target_selected', score, 'no_improving_target')
            current, score = best_target, best

        return finish(current, 'coordinated_target_selected', score, 'coordination_round_limit')
    except _EVALUATION_ERRORS as error:
        return fallback(str(error), 'evaluation_unavailable')


class AdaptiveGreedyUAVTargetOptimizer:
    """正式前瞻使用贪心卸载与 KKT；实际时隙 GA-B 由控制器独立调用。"""

    def __init__(self, motion, total_slots, forward_parameters, coordination_rounds):
        self.motion = motion
        self.total_slots = total_slots
        self.forward_parameters = forward_parameters
        self.rounds = coordination_rounds
        self.previous_labels = {}
        self.record_diagnostics = False

    def select(self, slot, forecast, old_targets):
        return select_adaptive_targets(self, slot, forecast, old_targets)
