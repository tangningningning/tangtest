"""未接入正式入口的 UAV 两阶段候选筛选原型。"""

from dataclasses import dataclass, replace
import math

from cache_lstm_mappo import hit_rates
from offloading_ga import build_legal_node_sets
from uav_mobility_controller import joint_trajectory, movement_cost
from uav_target_optimizer import EvaluationUnavailable


@dataclass(frozen=True)
class ScreenedTarget:
    targets: dict
    ranking_utility: float
    exact_score_cached: bool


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
        expected, _ = hit_rates(replace(base, tasks=evaluator.tasks[(0, tau)]))
        for scenario in range(p.scenario_count):
            future = replace(base, tasks=evaluator.tasks[(scenario, tau)])
            legal = build_legal_node_sets(future)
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
                            model = p.communication_model
                            gain = model.compute_link_gain(future, *link)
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


def screen_coordinate_round(evaluator, current, candidates, *, max_per_uav):
    """基准完整评价后筛选单坐标替换，按原遍历顺序返回。"""
    if type(max_per_uav) is not int or max_per_uav < 1:
        raise ValueError('max_per_uav must be an explicit positive integer')
    positions = {u.node_id: u.position_xy_m for u in evaluator.slot.uavs}
    ranked = []
    current_key = _joint_target_key(current)
    for node in sorted(candidates):
        known, new = [], []
        seen = {current_key}
        for index, target in enumerate(candidates[node]):
            trial = {**current, node: target}
            key = _joint_target_key(trial)
            if key in seen:
                continue
            seen.add(key)
            feasible, _, path, velocities = joint_trajectory(positions, trial, evaluator.total_slots,
                evaluator.slot.slot, evaluator.motion, evaluator.old_targets, evaluator.demand.horizon)
            if not feasible:
                continue
            if key in evaluator.cache:
                known.append((index, ScreenedTarget(trial, evaluator.cache[key], True)))
            else:
                score = optimistic_target_utility(evaluator, path, velocities)
                new.append((index, ScreenedTarget(trial, score, False)))
        selected = sorted(new, key=lambda entry: -entry[1].ranking_utility)[:max_per_uav]
        ranked.extend(candidate for _, candidate in sorted(known + selected, key=lambda entry: entry[0]))
    return tuple(ranked)
