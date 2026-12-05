"""供独立 UAV 前瞻使用的增量贪心与正式 KKT 评价。"""

from dataclasses import dataclass, field, replace
import math

from cache_lstm_mappo import hit_rates
from offloading_ga import (
    EvaluationUnavailable as OffloadingUnavailable, FitnessEvaluator, GARandomness, ga_snapshot_identity,
)
from solve_snapshot import build_solve_snapshot
from uav_mobility_controller import MotionUnavailable, joint_trajectory, movement_cost
from uav_target_optimizer import EvaluationUnavailable, ForwardEvaluator, stream_seed


@dataclass
class GreedyWork:
    snapshots: int = 0
    incremental_costs: int = 0
    initial_node_costs: int = 0
    edge_link_reprices: int = 0
    complete_kkt_evaluations: int = 0
    warm_selected: int = 0


@dataclass
class _EdgeGroup:
    members: list = field(default_factory=list)
    root_sum: float = 0.
    cost: float = 0.


class _PreparedReferences:
    def __init__(self, provider):
        self.provider = provider
        self.mode = provider.mode
        self.service_reference_times_s = provider.service_reference_times_s
        self.values = {}

    def resolve(self, tasks, *, episode_id=None, lookahead=False):
        tasks = tuple(tasks)
        key = (lookahead, tuple((t.task_id, t.service_type) for t in tasks))
        if key not in self.values:
            self.values[key] = self.provider.resolve(tasks, episode_id=episode_id, lookahead=lookahead)
        return self.values[key]


def _complete_assignment(evaluator, seed, ordered_tasks, roots, work):
    assignments = dict(seed)
    groups = {node: _EdgeGroup() for node in evaluator.edge_frequency}
    for task_id, node in assignments.items():
        if node in groups:
            groups[node].members.append(evaluator.tasks[task_id])

    def node_cost(node, members, root_sum):
        links = evaluator.communication.evaluate_edge_node(evaluator.slot, node, members, evaluator.gains)
        work.edge_link_reprices += len(members)
        upload = math.fsum(links[task.vehicle_id].upload_delay_s / evaluator.references[task.task_id]
                           for task in members)
        return upload + root_sum**2 / evaluator.edge_frequency[node]

    for node, group in groups.items():
        if group.members:
            group.root_sum = math.fsum(roots[task.task_id] for task in group.members)
            group.cost = node_cost(node, group.members, group.root_sum)
            work.initial_node_costs += 1

    for task_id in ordered_tasks:
        if task_id in assignments:
            continue
        task = evaluator.tasks[task_id]
        proposals = []
        for node in evaluator.legal.nodes_by_task[task_id]:
            group = groups[node]
            root_sum = group.root_sum + roots[task_id]
            cost = node_cost(node, [*group.members, task], root_sum)
            proposals.append((cost - group.cost, node, cost, root_sum))
            work.incremental_costs += 1
        _, node, cost, root_sum = min(proposals)
        assignments[task_id] = node
        group = groups[node]
        group.members.append(task)
        group.root_sum, group.cost = root_sum, cost
    return assignments


def solve_greedy_snapshot(snapshot, work):
    """固定唯一资格节点，再比较冷启动贪心与合法历史标签补全方案。"""
    if snapshot.mode != 'lookahead' or snapshot.reference_policy.raw:
        raise OffloadingUnavailable(('greedy_requires_normalized_lookahead_snapshot',))
    evaluator = FitnessEvaluator(snapshot)
    evaluator.prepare()
    work.snapshots += 1
    legal = evaluator.legal
    fixed = {**legal.fixed_edge_tasks, **legal.fixed_cloud_tasks}
    roots = {task_id: math.sqrt(evaluator.tasks[task_id].cpu_cycles / evaluator.references[task_id])
             for task_id in legal.task_ids}
    ordered = sorted(legal.variable_task_ids, key=lambda task_id: (
        len(legal.nodes_by_task[task_id]), -roots[task_id],
        -evaluator.tasks[task_id].data_bits / evaluator.references[task_id], task_id))

    cold = _complete_assignment(evaluator, fixed, ordered, roots, work)
    best = evaluator.evaluate(cold)
    warm = dict(fixed)
    for task_id in ordered:
        vehicle = evaluator.tasks[task_id].vehicle_id
        node = snapshot.previous_labels_by_vehicle.get(vehicle)
        if node in legal.nodes_by_task[task_id]:
            warm[task_id] = node
    if len(warm) > len(fixed) and warm != cold:
        warm = _complete_assignment(evaluator, warm, ordered, roots, work)
        if warm != cold:
            alternative = evaluator.evaluate(warm)
            if alternative.objective_value < best.objective_value:
                best = alternative
                work.warm_selected += 1
    work.complete_kkt_evaluations += evaluator.full_evaluations
    return best


class GreedyForwardEvaluator(ForwardEvaluator):
    """继承共同场景和预测几何，逐步用可行贪心卸载计算原累计效用。"""

    def __init__(self, slot, demand, motion, total_slots, parameters, previous_labels, old_targets):
        super().__init__(slot, demand, motion, total_slots, parameters, previous_labels, old_targets)
        self.greedy_work = GreedyWork()
        self.track_cache = {}
        self.link_cache = {}
        self.geometry_cache = {}
        self.gain_cache = {}
        self.screening_proxy = None
        self.evaluation_details = None

    def prepare(self):
        super().prepare()
        self.reference_provider = _PreparedReferences(self.reference_provider)
        self.references_by_step = {key: self.reference_provider.resolve(tasks, lookahead=True)
                                   for key, tasks in self.tasks.items()}

    def trajectory(self, targets, *, diagnostic=None):
        positions = {node.node_id: node.position_xy_m for node in self.slot.uavs}
        return joint_trajectory(positions, targets, self.total_slots, self.slot.slot, self.motion,
                                self.old_targets, self.demand.horizon, track_cache=self.track_cache,
                                diagnostic=diagnostic)

    def state(self, path, tau, tasks):
        return super().state(path, tau, tasks, link_geometry_cache=self.geometry_cache)

    def evaluate(self, targets, *, observe=None):
        key = tuple((node, tuple(targets[node])) for node in sorted(targets))
        if key in self.cache and observe is None:
            return self.cache[key]
        feasible, reason, path, velocities = self.trajectory(targets)
        if not feasible:
            raise MotionUnavailable(reason)

        p = self.parameters
        warm = [dict(self.previous_labels) for _ in range(p.scenario_count)]
        score = 0.
        detail = [] if self.evaluation_details is not None else None
        for step in range(1, self.demand.horizon + 1):
            geometry = self.state(path, step, ())
            delays = []
            completion_seconds = []
            for scenario in range(p.scenario_count):
                future = replace(geometry, tasks=self.tasks[(scenario, step)])
                context = dict(p.ga_identity_context or {})
                identity = None
                if context:
                    context.update(control_slot=self.slot.slot, scenario=scenario, prediction_step=step)
                    identity = ga_snapshot_identity(future, context)
                parameters, randomness = p.ga_parameters, p.ga_randomness
                if randomness is not None and randomness.protocol == 'snapshot_sha256_v2':
                    randomness = replace(randomness, namespace=randomness.namespace + '.lookahead')
                else:
                    seed = stream_seed(p.random_seed, self.slot.slot, scenario, step, 'GA')
                    parameters = replace(parameters, random_seed=seed)
                    randomness = randomness or GARandomness()
                snapshot = build_solve_snapshot(
                    future, p.communication_model, mode='lookahead', reference_policy=p.reference_policy,
                    reference_provider=self.reference_provider, provenance=p.snapshot_provenance,
                    identity=identity, previous_by_vehicle=warm[scenario], cache_update_cost=0.,
                    ga_parameters=parameters, ga_randomness=randomness, lookahead_link_cache=self.link_cache,
                    lookahead_geometry_cache=self.geometry_cache, lookahead_gain_cache=self.gain_cache,
                    uav_motion={
                        'velocities_m_per_s': velocities[step] if step < len(velocities) else None,
                        'next_positions_xy_m': path[step + 1] if step + 1 < len(path) else None,
                        'previous_velocities_m_per_s': velocities[step - 1], 'targets_xy_m': targets,
                    })
                try:
                    result = solve_greedy_snapshot(snapshot, self.greedy_work)
                    delays.append(result.objective_value)
                    if detail is not None:
                        completion_seconds.append(result.mean_completion_delay_s)
                except OffloadingUnavailable as error:
                    raise EvaluationUnavailable(error.issues) from error
                warm[scenario] = {task.vehicle_id: result.assignments[task.task_id] for task in future.tasks}
                if observe is not None:
                    observe(step, scenario, snapshot, result)
            expected, _ = hit_rates(replace(geometry,tasks=self.tasks[(0,step)]),communication=p.communication_model)
            weights = p.utility_weights
            hit_term = weights.alpha_hit * expected
            delay_term = weights.alpha_delay * sum(delays) / p.scenario_count
            interval_cost = movement_cost(velocities[step - 1], self.motion)
            move_term = weights.beta_movement * interval_cost
            score += (hit_term - delay_term - move_term)
            if detail is not None:
                detail.append(dict(step=step, expected_hit=expected, normalized_delay=sum(delays)/p.scenario_count,
                    forecast_completion_delay_s=sum(completion_seconds)/p.scenario_count,
                    weighted_hit=hit_term, weighted_delay=delay_term, weighted_cache_cost=0.,
                    movement_cost=interval_cost, weighted_movement_cost=move_term))
        if detail is not None:
            self.evaluation_details[key] = dict(steps=detail,
                mean_forecast_completion_delay_s=math.fsum(row['forecast_completion_delay_s'] for row in detail)/len(detail),
                cumulative_movement_cost=math.fsum(row['movement_cost'] for row in detail),
                weighted_hit=math.fsum(row['weighted_hit'] for row in detail),
                weighted_delay=math.fsum(row['weighted_delay'] for row in detail),
                weighted_cache_cost=0., weighted_movement_cost=math.fsum(row['weighted_movement_cost'] for row in detail))
        self.cache[key] = score
        return score
