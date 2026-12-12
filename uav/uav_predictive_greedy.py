"""供独立 UAV 前瞻使用的增量贪心与正式 KKT 评价。"""

from dataclasses import dataclass, field, replace
import math

from training.cache_lstm_mappo import hit_rates
from optimization.offloading_ga import (
    EvaluationUnavailable as OffloadingUnavailable, FitnessEvaluator,
)
from optimization.offloading_inputs import GARandomness, ga_snapshot_identity
from optimization.solve_snapshot import build_solve_snapshot, prepare_lookahead_geometry, prepare_lookahead_tasks
from uav.uav_mobility_controller import MotionUnavailable, joint_trajectory, movement_cost
from uav.uav_screening_proxy import CertifiedUtilityBound
from uav.uav_target_optimizer import EvaluationUnavailable, ForwardEvaluator, stream_seed


@dataclass
class GreedyWork:
    snapshots: int = 0
    incremental_costs: int = 0
    initial_node_costs: int = 0
    edge_link_reprices: int = 0
    edge_link_recomputations: int = 0
    edge_rate_cache_hits: int = 0
    exact_target_cache_hits: int = 0
    exact_step_cache_hits: int = 0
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
        rates_before = len(evaluator.edge_rate_cache)
        links = evaluator.communication.evaluate_edge_node(evaluator.slot, node, members, evaluator.gains,
                                                            edge_rate_cache=evaluator.edge_rate_cache)
        new_rates = len(evaluator.edge_rate_cache) - rates_before
        work.edge_link_reprices += len(members)
        work.edge_link_recomputations += new_rates
        work.edge_rate_cache_hits += len(members) - new_rates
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


def solve_greedy_snapshot(snapshot, work, *, task_terms=None, solver_work=None):
    """固定唯一资格节点，再比较冷启动贪心与合法历史标签补全方案。"""
    if snapshot.mode != 'lookahead' or snapshot.reference_policy.raw:
        raise OffloadingUnavailable(('greedy_requires_normalized_lookahead_snapshot',))
    evaluator = FitnessEvaluator(snapshot)
    if solver_work is not None:
        evaluator.work = solver_work
    evaluator.prepare()
    # 节点原有成员和拟加入任务共用同一快照的链路及人数速率。
    evaluator.edge_rate_cache = {}
    work.snapshots += 1
    legal = evaluator.legal
    fixed = {**legal.fixed_edge_tasks, **legal.fixed_cloud_tasks}
    terms = {}
    for task_id in legal.task_ids:
        task, reference = evaluator.tasks[task_id], evaluator.references[task_id]
        key = task, reference
        term = task_terms.get(key) if task_terms is not None else None
        if term is None:
            term = math.sqrt(task.cpu_cycles / reference), task.data_bits / reference
            if task_terms is not None:
                task_terms[key] = term
        terms[task_id] = term
    roots = {task_id: value[0] for task_id, value in terms.items()}
    ordered = sorted(legal.variable_task_ids, key=lambda task_id: (
        len(legal.nodes_by_task[task_id]), -roots[task_id], -terms[task_id][1], task_id))

    cold = _complete_assignment(evaluator, fixed, ordered, roots, work)
    best = evaluator.evaluate(cold)
    work.complete_kkt_evaluations += 1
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
            work.complete_kkt_evaluations += 1
            if alternative.objective_value < best.objective_value:
                best = alternative
                work.warm_selected += 1
    return best


class GreedyForwardEvaluator(ForwardEvaluator):
    """继承共同场景和预测几何，逐步用可行贪心卸载计算原累计效用。"""

    def __init__(self, slot, demand, motion, total_slots, parameters, previous_labels, old_targets):
        super().__init__(slot, demand, motion, total_slots, parameters, previous_labels, old_targets)
        self.greedy_work = GreedyWork()
        self.track_cache = {}
        self.trajectory_results = {}
        self.trajectory_cache_hits = 0
        self.link_cache = {}
        self.geometry_cache = {}
        self.gain_cache = {}
        self.fingerprint_cache = {}
        self.prepared_tasks = {}
        self.predictive_step_inputs = {}
        self.task_terms = {}
        self.step_results = {}
        self.expected_hit_cache = {}
        self.screening_proxy = None
        self.evaluation_details = None
        # Compact diagnostic totals only; never read by scoring, bounds or selection.
        self.diagnostic_scores = {}

    def prepare(self):
        super().prepare()
        self.reference_provider = _PreparedReferences(self.reference_provider)
        self.references_by_step = {key: self.reference_provider.resolve(tasks, lookahead=True)
                                   for key, tasks in self.tasks.items()}

    def trajectory(self, targets, *, diagnostic=None):
        # 此 evaluator 的位置、运动约束、旧目标与时域固定；只缓存完整相同目标。
        key = tuple((node, tuple(targets[node])) for node in sorted(targets))
        if diagnostic is None and key in self.trajectory_results:
            self.trajectory_cache_hits += 1
            return self.trajectory_results[key]
        positions = {node.node_id: node.position_xy_m for node in self.slot.uavs}
        result = joint_trajectory(positions, targets, self.total_slots, self.slot.slot, self.motion,
                                self.old_targets, self.demand.horizon, track_cache=self.track_cache,
                                diagnostic=diagnostic)
        if diagnostic is None:
            self.trajectory_results[key] = result
        return result

    def step_inputs(self, tau):
        if tau not in self.predictive_step_inputs:
            self.predictive_step_inputs[tau] = super().step_inputs(tau)
        return self.predictive_step_inputs[tau]

    def state(self, path, tau, tasks):
        return super().state(path, tau, tasks, link_geometry_cache=self.geometry_cache)

    def _solve_step(self, geometry, step, scenario, tasks, previous_labels, path, velocities, targets, *,
                    prepared_geometry=None):
        p = self.parameters
        future = replace(geometry, tasks=tasks)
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
        prepared_tasks = None
        if prepared_geometry is not None:
            if geometry is not prepared_geometry.source:
                raise EvaluationUnavailable(('prepared_lookahead_geometry_changed',))
            case = scenario, step
            cached = self.prepared_tasks.get(case)
            if cached is None or cached[0] is not tasks:
                cached = self.prepared_tasks[case] = tasks, prepare_lookahead_tasks(tasks)
            prepared_tasks = cached[1]
        snapshot = build_solve_snapshot(
            prepared_geometry.environment if prepared_geometry is not None else future,
            p.communication_model, mode='lookahead', reference_policy=p.reference_policy,
            reference_provider=self.reference_provider, provenance=p.snapshot_provenance,
            identity=identity, previous_by_vehicle=previous_labels, cache_update_cost=0.,
            ga_parameters=parameters, ga_randomness=randomness, lookahead_link_cache=self.link_cache,
            lookahead_geometry_cache=self.geometry_cache, lookahead_gain_cache=self.gain_cache,
            lookahead_fingerprint_cache=self.fingerprint_cache, lookahead_geometry=prepared_geometry,
            lookahead_scenario_tasks=prepared_tasks,
            uav_motion={
                'velocities_m_per_s': velocities[step] if step < len(velocities) else None,
                'next_positions_xy_m': path[step + 1] if step + 1 < len(path) else None,
                'previous_velocities_m_per_s': velocities[step - 1], 'targets_xy_m': targets,
            })
        try:
            return snapshot, solve_greedy_snapshot(snapshot, self.greedy_work, task_terms=self.task_terms,
                                                   solver_work=self.work)
        except OffloadingUnavailable as error:
            raise EvaluationUnavailable(error.issues) from error

    def _nondelay_terms(self, geometry, step, interval, prepared=None):
        p = self.parameters
        key = step, tuple((u.node_id, u.position_xy_m) for u in geometry.uavs)
        if key not in self.expected_hit_cache:
            if p.communication_model.quality_gate:
                if prepared is None:
                    prepared = prepare_lookahead_geometry(geometry, p.communication_model,
                        geometry_cache=self.geometry_cache, gain_cache=self.gain_cache)
                potential = p.communication_model.potential_solo_rates(geometry, gains=prepared.channel_gains)
            else:
                potential = None
            expected, _ = hit_rates(replace(geometry, tasks=self.tasks[(0, step)]),
                                    communication=p.communication_model, potential_rates=potential)
            self.expected_hit_cache[key] = expected
        expected = self.expected_hit_cache[key]
        cost = movement_cost(interval, self.motion)
        return expected, cost, p.utility_weights.alpha_hit * expected, p.utility_weights.beta_movement * cost

    def certified_bound(self, path, velocities):
        # 精评逐步执行 (hit - 非负 delay) - move。相同 hit、move 下省略 delay，
        # 每一步的浮点减法和同顺序累加均单调，无需为代理的速率与对偶舍入加经验裕量。
        weights = self.parameters.utility_weights
        if not math.isfinite(weights.alpha_delay) or weights.alpha_delay < 0:
            raise EvaluationUnavailable(('uncertified_delay_weight',))
        steps = []
        for step in range(1, self.demand.horizon + 1):
            _, _, hit, move = self._nondelay_terms(self.state(path, step, ()), step, velocities[step - 1])
            steps.append(hit - move)
        bound = CertifiedUtilityBound(tuple(steps))
        if not all(math.isfinite(value) for value in (*bound.steps, bound.score)):
            raise EvaluationUnavailable(('nonfinite_certified_bound',))
        return bound

    def evaluate(self, targets, *, observe=None, observe_step=None):
        key = tuple((node, tuple(targets[node])) for node in sorted(targets))
        if key in self.cache and observe is None and observe_step is None:
            self.greedy_work.exact_target_cache_hits += 1
            return self.cache[key]
        feasible, reason, path, velocities = self.trajectory(targets)
        if not feasible:
            raise MotionUnavailable(reason)

        p = self.parameters
        warm = [dict(self.previous_labels) for _ in range(p.scenario_count)]
        score = 0.
        totals = dict(status='partial', completed_steps=0, expected_hit=0., normalized_delay=0.,
                      distance_m=0., movement_energy_j=0., movement_cost=0.,
                      weighted_hit=0., weighted_delay=0., weighted_movement_cost=0.)
        self.diagnostic_scores[key] = totals
        detail = [] if self.evaluation_details is not None else None
        for step in range(1, self.demand.horizon + 1):
            geometry = self.state(path, step, ())
            positions = tuple((u.node_id, u.position_xy_m) for u in geometry.uavs)
            prepared = None
            delays = []
            completion_seconds = []
            for scenario in range(p.scenario_count):
                tasks = self.tasks[(scenario, step)]
                # The evaluator fixes demand, references, cache and radio inputs.
                # Greedy KKT uses current-task labels, not motion metadata.
                key_step = (step, scenario, positions,
                            tuple(warm[scenario].get(t.vehicle_id) for t in tasks))
                cached_step = self.step_results.get(key_step)
                if cached_step is not None and observe is None and detail is None:
                    delay, warm[scenario] = cached_step
                    delays.append(delay)
                    self.greedy_work.exact_step_cache_hits += 1
                    continue
                if prepared is None:
                    prepared = prepare_lookahead_geometry(geometry, p.communication_model,
                        geometry_cache=self.geometry_cache, gain_cache=self.gain_cache)
                snapshot, result = self._solve_step(
                    geometry, step, scenario, tasks, warm[scenario], path, velocities, targets,
                    prepared_geometry=prepared)
                delays.append(result.objective_value)
                if detail is not None:
                    completion_seconds.append(result.mean_completion_delay_s)
                warm[scenario] = {t.vehicle_id: result.assignments[t.task_id] for t in tasks}
                self.step_results[key_step] = result.objective_value, warm[scenario]
                if observe is not None:
                    observe(step, scenario, snapshot, result)
            expected, interval_cost, hit_term, move_term = self._nondelay_terms(
                geometry, step, velocities[step - 1], prepared)
            total_delay = sum(delays)
            delay_term = p.utility_weights.alpha_delay * total_delay / p.scenario_count
            if not math.isfinite(delay_term) or delay_term < 0:
                raise EvaluationUnavailable(('invalid_normalized_delay_cost',))
            score += (hit_term - delay_term - move_term)
            distances = {n: math.dist(path[step-1][n], point) for n, point in path[step].items()}
            energy = math.fsum(self.motion.energy_j_per_meter_by_node[n]*distance
                               for n, distance in distances.items() if distance)
            normalized_delay = total_delay / p.scenario_count
            for name, value in dict(expected_hit=expected, normalized_delay=normalized_delay,
                    distance_m=math.fsum(distances.values()), movement_energy_j=energy, movement_cost=interval_cost,
                    weighted_hit=hit_term, weighted_delay=delay_term, weighted_movement_cost=move_term).items():
                totals[name] += value
            totals.update(completed_steps=step, utility=score)
            if observe_step is not None:
                observe_step(step, score)
            if detail is not None:
                detail.append(dict(step=step, expected_hit=expected, normalized_delay=normalized_delay,
                    scenario_utilities=[hit_term - p.utility_weights.alpha_delay*delay - move_term for delay in delays],
                    forecast_completion_delay_s=sum(completion_seconds)/p.scenario_count,
                    weighted_hit=hit_term, weighted_delay=delay_term, weighted_cache_cost=0.,
                    movement_energy_j=energy, movement_cost=interval_cost, weighted_movement_cost=move_term))
        if detail is not None:
            self.evaluation_details[key] = dict(steps=detail,
                mean_forecast_completion_delay_s=math.fsum(row['forecast_completion_delay_s'] for row in detail)/len(detail),
                cumulative_movement_cost=math.fsum(row['movement_cost'] for row in detail),
                movement_energy_j=math.fsum(row['movement_energy_j'] for row in detail),
                scenario_utilities=[math.fsum(row['scenario_utilities'][s] for row in detail)
                                    for s in range(p.scenario_count)],
                weighted_hit=math.fsum(row['weighted_hit'] for row in detail),
                weighted_delay=math.fsum(row['weighted_delay'] for row in detail),
                weighted_cache_cost=0., weighted_movement_cost=math.fsum(row['weighted_movement_cost'] for row in detail))
        totals.update(status='complete', zero_movement_cost_utility=score+totals['weighted_movement_cost'])
        self.cache[key] = score
        return score
