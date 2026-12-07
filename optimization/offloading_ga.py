"""模型2IV-C式(94)—(108)：当前时隙GA-KKT卸载。

仅使用明确场景参数；资格未知时阻止搜索，评价参数缺失不转成惩罚适应度。
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from collections import Counter, OrderedDict
from collections.abc import Mapping
from types import MappingProxyType
import math
import random
import hashlib
import json

from network.communication_model import CommunicationModel
from optimization.cpu_kkt import ReferenceTimePolicy, solve_snapshot_kkt
from simulation.simulation_environment import EnvironmentSlot, UAVState
from optimization.solve_snapshot import SolveSnapshot, build_solve_snapshot, content_hash


def frozen(values):
    return MappingProxyType(dict(values))


class OffloadingInputError(ValueError):
    pass


class EvaluationUnavailable(ValueError):
    def __init__(self, issues):
        self.issues = tuple(dict.fromkeys(issues))
        super().__init__('; '.join(self.issues))


@dataclass(frozen=True)
class GARandomness:
    """独立GA随机域；旧逐调用协议仅为显式兼容保留。"""
    protocol: str = 'per_call_v1'
    namespace: str = 'model2.ga.actual'

    def issues(self):
        issues = []
        if self.protocol not in ('per_call_v1', 'snapshot_sha256_v2'):
            issues.append('ga_randomness.protocol')
        if not isinstance(self.namespace, str) or not self.namespace.startswith('model2.ga.') or not self.namespace[10:]:
            issues.append('ga_randomness.namespace')
        return tuple(issues)


def ga_snapshot_identity(slot, context):
    """用数据、拓扑、回合及当期时空编号标识快照，不读取未来轨迹。"""
    validate_ga_identity_context(context)
    identity = dict(context)
    identity.update(slot=slot.slot, source_time_s=slot.source_time_s)
    _validate_snapshot_identity(identity)
    return identity


def validate_ga_identity_context(context):
    """在推进环境或生成前瞻任务之前核对随机流身份前缀。"""
    if not isinstance(context, Mapping):
        raise OffloadingInputError('GA snapshot identity context is required')
    if any(not isinstance(context.get(k), str) or not context[k].strip()
           for k in ('dataset_id', 'topology_id', 'episode_id')):
        raise OffloadingInputError('GA identity requires dataset_id, topology_id and episode_id')


def _validate_snapshot_identity(identity):
    validate_ga_identity_context(identity)
    slot, timestamp = identity.get('slot'), identity.get('source_time_s')
    if isinstance(slot, bool) or not isinstance(slot, int) or slot < 1:
        raise OffloadingInputError('GA identity slot must be a positive integer')
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
        raise OffloadingInputError('GA identity source_time_s must be finite')
    try:
        json.dumps(dict(identity), sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise OffloadingInputError('GA identity must be canonical JSON data') from error


def derive_ga_seed(master_seed, snapshot_identity, randomness):
    """从主种子与快照身份派生随机流，不按性能筛选种子。"""
    if isinstance(master_seed, bool) or not isinstance(master_seed, int):
        raise OffloadingInputError('GA master seed must be an explicit integer')
    if not isinstance(randomness, GARandomness) or randomness.issues():
        raise OffloadingInputError('Invalid GA randomness protocol')
    if randomness.protocol == 'per_call_v1':
        return master_seed
    _validate_snapshot_identity(snapshot_identity)
    # 统一时间戳数值表示，避免同一秒的601和601.0产生两种身份。
    identity = dict(snapshot_identity)
    identity['source_time_s'] = float(identity['source_time_s'])
    payload = {'protocol': randomness.protocol, 'namespace': randomness.namespace,
               'master_seed': master_seed, 'snapshot': identity}
    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'big')


@dataclass(frozen=True)
class GAParameters:
    population_size: int | None = None
    max_generations: int | None = None
    crossover_probability: float | None = None
    random_mutation_probability: float | None = None
    directed_mutation_probability: float | None = None
    elite_count: int | None = None
    directed_candidate_budget: int | None = None
    directed_gene_budget: int | None = None
    no_improvement_generations: int | None = None
    random_seed: int | None = None

    def issues(self):
        issues = []
        for item in fields(self):
            value = getattr(self, item.name)
            if value is None:
                issues.append('GAParameters.' + item.name)
                continue
            if 'probability' in item.name:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    issues.append('invalid GAParameters.' + item.name)
            elif isinstance(value, bool) or not isinstance(value, int) or (item.name != 'random_seed' and value < 1):
                issues.append('invalid GAParameters.' + item.name)
        if isinstance(self.population_size, int) and self.population_size < 2:
            issues.append('population_size must be >= 2')
        if isinstance(self.elite_count, int) and isinstance(self.population_size, int) and self.elite_count >= self.population_size:
            issues.append('elite_count must be < population_size')
        return tuple(dict.fromkeys(issues))


@dataclass(frozen=True)
class LegalNodeSets:
    slot: int
    task_ids: tuple
    nodes_by_task: Mapping
    fixed_edge_tasks: Mapping
    fixed_cloud_tasks: Mapping
    variable_task_ids: tuple
    unresolved_tasks: Mapping
    candidate_edges_by_task: Mapping

    @property
    def complete(self):
        return not self.unresolved_tasks


def validate_current_tasks(slot):
    def reject(vehicle_id, task_id, problems):
        fields = ', '.join(problems)
        reasons = ', '.join(problems.values())
        raise OffloadingInputError(
            f'slot_id={slot.slot} source_time_s={slot.source_time_s} vehicle_id={vehicle_id!r} '
            f'task_id={task_id!r} missing_or_invalid_fields=[{fields}] reason={reasons}')

    active = set(slot.active_vehicle_ids)
    tasks, task_by_vehicle = {}, {}
    for task in slot.tasks:
        vehicle_id, task_id = task.vehicle_id, task.task_id
        if not isinstance(vehicle_id, str) or not vehicle_id.strip() or vehicle_id not in active:
            reject(vehicle_id, task_id, {'vehicle_id': '车辆标识缺失或未出现在当前活动集合'})
        if not isinstance(task_id, str) or not task_id.strip() or task_id in tasks:
            reject(vehicle_id, task_id, {'task_id': '任务标识缺失或重复'})
        if task.slot != slot.slot or vehicle_id in task_by_vehicle:
            reject(vehicle_id, task_id, {'task': '任务时隙不一致或车辆有多条当槽任务'})
        tasks[task_id], task_by_vehicle[vehicle_id] = task, task_id

    if len(active) != len(slot.active_vehicle_ids) or set(slot.vehicles) - active:
        raise OffloadingInputError(f'slot_id={slot.slot} source_time_s={slot.source_time_s} '
                                   '活动车辆集合存在重复标识或混入非活动车辆')
    for vehicle_id in slot.active_vehicle_ids:
        task_id = task_by_vehicle.get(vehicle_id)
        vehicle = slot.vehicles.get(vehicle_id)
        problems = {}
        if not isinstance(vehicle_id, str) or not vehicle_id.strip() or vehicle is None:
            problems['vehicle_id'] = '当前活动车辆无有效状态记录'
        elif vehicle.vehicle_id != vehicle_id or vehicle.slot != slot.slot or vehicle.time_s != slot.source_time_s:
            problems['vehicle_state'] = '车辆标识或当前时隙、源时间不一致'
        for name in ('x_m', 'y_m'):
            value = getattr(vehicle, name, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                problems[name] = f'当前坐标须为有限实数（{getattr(vehicle, "coordinate_error", None) or value}）'
        if slot.coordinate_frame != 'model2_xy_m':
            problems['coordinate_frame'] = f'需要 model2_xy_m，实为 {slot.coordinate_frame!r}'
        if slot.coordinate_unit != 'm':
            problems['coordinate_unit'] = f'需要 m，实为 {slot.coordinate_unit!r}'
        if task_id is None:
            problems['task_id'] = '活动车辆缺少当前任务'
        if problems:
            reject(vehicle_id, task_id, problems)
    return tasks


def build_legal_node_sets(slot: EnvironmentSlot, *, communication=None, gains=None) -> LegalNodeSets:
    tasks = validate_current_tasks(slot)
    edges = (*slot.rsus, *slot.uavs)
    ids = [node.node_id for node in edges] + [slot.cloud.node_id]
    if len(ids) != len(set(ids)):
        raise OffloadingInputError('Node IDs must be unique across types')
    legal, fixed_edge, fixed_cloud, unresolved = {}, {}, {}, {}
    candidate_edges = {}
    variable = []
    for task_id, task in tasks.items():
        candidates, issues, possible = [], [], []
        relation = slot.reachability_by_vehicle.get(task.vehicle_id)
        for node in edges:
            reachable = relation.within_coverage.get(node.node_id) if relation else None
            cache = slot.cache_state.get(node.node_id)
            if cache is not None and (cache.node_id != node.node_id or cache.applies_to_slot != slot.slot):
                raise OffloadingInputError('Cache snapshot ID or slot mismatch')
            cached = cache.service_instances.get(task.service_type) if cache and cache.service_instances is not None else None
            if cached is not None and cached not in (0, 1):
                raise OffloadingInputError('Cache entries must be binary')
            if reachable is False or cached == 0:
                continue
            if reachable is True and communication is not None and communication.quality_gate:
                link = gains[task.vehicle_id, node.node_id]
                if link.channel_gain is None:
                    issues.append(f'接入质量未确定 {task.vehicle_id}->{node.node_id}')
                    continue
                if not communication.qualifies(task.vehicle_id, node.node_id, link.channel_gain):
                    continue
            possible.append(node.node_id)
            if reachable is not True:
                issues.append(f'reachability[{task.vehicle_id},{node.node_id}]')
                if isinstance(node, UAVState):
                    if node.fixed_altitude_m is None:
                        issues.append(f'{node.node_id}.fixed_altitude_m')
                    if node.max_3d_communication_distance_m is None:
                        issues.append(f'{node.node_id}.max_3d_communication_distance_m')
            if cached is None:
                issues.append(f'cache[{node.node_id},{task.service_type}]')
            if reachable is True and cached == 1:
                candidates.append(node.node_id)
        candidate_edges[task_id] = tuple(possible)
        if issues:
            unresolved[task_id] = tuple(dict.fromkeys(issues))
            # 不得将不完整候选域解码为正式方案。
            legal[task_id] = ()
            continue
        legal[task_id] = tuple(candidates) if candidates else (slot.cloud.node_id,)
        if len(legal[task_id]) > 1:
            variable.append(task_id)
        elif candidates:
            fixed_edge[task_id] = candidates[0]
        else:
            fixed_cloud[task_id] = slot.cloud.node_id
    return LegalNodeSets(slot.slot, tuple(tasks), frozen(legal), frozen(fixed_edge),
                         frozen(fixed_cloud), tuple(variable), frozen(unresolved), frozen(candidate_edges))


def decode_chromosome(legal, chromosome):
    if not legal.complete:
        raise EvaluationUnavailable(issue for issues in legal.unresolved_tasks.values() for issue in issues)
    if len(chromosome) != len(legal.variable_task_ids):
        raise OffloadingInputError('Chromosome length does not match variable tasks')
    assignments = dict(legal.fixed_edge_tasks) | dict(legal.fixed_cloud_tasks)
    for task_id, node_id in zip(legal.variable_task_ids, chromosome):
        if node_id not in legal.nodes_by_task[task_id]:
            raise OffloadingInputError(f'Illegal gene for {task_id}: {node_id}')
        assignments[task_id] = node_id
    return frozen({task_id: assignments[task_id] for task_id in legal.task_ids})


def initialize_population(slot, legal, parameters, previous_by_vehicle, rng):
    tasks = validate_current_tasks(slot)
    def random_chromosome():
        return tuple(rng.choice(legal.nodes_by_task[t]) for t in legal.variable_task_ids)
    population = []
    if previous_by_vehicle:
        population.append(tuple(
            previous_by_vehicle[tasks[t].vehicle_id]
            if previous_by_vehicle.get(tasks[t].vehicle_id) in legal.nodes_by_task[t]
            else rng.choice(legal.nodes_by_task[t]) for t in legal.variable_task_ids
        ))
    while len(population) < parameters.population_size:
        population.append(random_chromosome())
    return population


def uniform_crossover(first, second, probability, rng):
    a, b = list(first), list(second)
    if rng.random() < probability:
        for i in range(len(a)):
            if rng.random() < 0.5:
                a[i], b[i] = b[i], a[i]
    return tuple(a), tuple(b)


def random_feasible_mutation(chromosome, legal, probability, rng):
    result = list(chromosome)
    for i, task_id in enumerate(legal.variable_task_ids):
        if rng.random() < probability:
            result[i] = rng.choice([n for n in legal.nodes_by_task[task_id] if n != result[i]])
    return tuple(result)


@dataclass(frozen=True)
class NodeEvaluation:
    node_id: str
    task_ids: tuple
    received_power_w: float
    A_m: float | None
    cost: float | None
    raw_R_m: float | None = None
    raw_cost_s: float = 0.0


@dataclass(frozen=True)
class FitnessEvaluation:
    assignments: Mapping
    fitness: float | None
    task_delays: Mapping
    nodes: Mapping
    cloud_cost: float | None
    cpu_by_task: Mapping
    mean_completion_delay_s: float = 0.0
    cloud_raw_cost_s: float = 0.0
    objective_scale: str = 'normalized_mean_completion_delay'
    links_by_task: Mapping = field(default_factory=lambda: frozen({}))
    snapshot_content_hash: str | None = None

    @property
    def objective_value(self):
        """返回带显式尺度标识的搜索值；fitness始终保持归一化含义。"""
        value = self.mean_completion_delay_s if self.objective_scale == 'mean_completion_delay_s' else self.fitness
        if value is None or not math.isfinite(value):
            raise EvaluationUnavailable(('search_objective_unavailable',))
        return value


@dataclass(frozen=True)
class MutationDelta:
    task_id: str
    source_node: str
    target_node: str
    delta_fitness: float | None
    nodes: Mapping
    task_delays: Mapping
    cpu_by_task: Mapping
    original_members: Mapping
    accepted: bool = False
    delta_mean_delay_s: float = 0.0
    objective_scale: str = 'normalized_mean_completion_delay'
    links_by_task: Mapping = field(default_factory=lambda: frozen({}))
    snapshot_content_hash: str | None = None

    @property
    def objective_delta(self):
        """使用与完整评价相同的目标尺度比较候选。"""
        return self.delta_mean_delay_s if self.objective_scale == 'mean_completion_delay_s' else self.delta_fitness


@dataclass
class SolverWork:
    ga_solver_entry_calls: int = 0
    ga_evolution_runs: int = 0
    ga_population_evaluations: int = 0
    kkt_evaluations: int = 0
    ga_unique_assignment_shortcuts: int = 0
    kkt_node_evaluations: int = 0
    ga_population_cache_hits: int = 0

    def add(self, other):
        for name, count in vars(other).items():
            setattr(self, name, getattr(self, name) + count)


class FitnessEvaluator:
    """使用统一求解快照评价固定时隙的候选方案。"""
    def __init__(self, slot, communication=None, reference_times_s=None,
                 edge_cpu_frequency_hz=None, cloud_cpu_frequency_hz=None, *, reference_policy=None):
        if isinstance(slot, SolveSnapshot):
            if any(value is not None for value in (communication, reference_times_s, edge_cpu_frequency_hz,
                                                   cloud_cpu_frequency_hz, reference_policy)):
                raise OffloadingInputError('Evaluator inputs must come from its SolveSnapshot')
            self.snapshot = slot
        else:
            self.snapshot = build_solve_snapshot(
                slot, communication, reference_times_s, reference_policy=reference_policy,
                edge_cpu_frequency_hz=edge_cpu_frequency_hz, cloud_cpu_frequency_hz=cloud_cpu_frequency_hz)
        self.slot = self.snapshot.environment
        self.communication = CommunicationModel(self.snapshot.communication_parameters)
        self.tasks = {task.task_id: task for task in self.slot.tasks}
        self.legal = self.snapshot.legal
        self.policy = self.snapshot.reference_policy
        self.references = self.snapshot.reference_times_s
        self.edge_frequency = self.snapshot.edge_cpu_cycle_per_s
        allocation = self.snapshot.cloud_allocation
        self.cloud_links = (self.communication.cloud_link_results(self.slot, allocation)
                            if allocation is not None and allocation.ready else frozen({}))
        rows = () if allocation is None else tuple(allocation.by_task.values())
        self.cloud_cost = math.fsum((r.upload_delay_s + r.compute_delay_s)/r.reference_s for r in rows)
        self.cloud_raw_cost_s = math.fsum(r.upload_delay_s + r.compute_delay_s for r in rows)
        self.gains = frozen({key: link['gain'] for key, link in self.snapshot.candidate_links.items()
                             if link['gain'] is not None and link['gain'].status == 'computed'})
        self.full_evaluations = 0
        self.delta_evaluations = 0
        self.full_cache_hits = self.node_cache_hits = 0
        self.edge_rate_cache = None
        self.work = SolverWork()

    def parameter_issues(self):
        return self.snapshot.readiness_issues

    def prepare(self):
        if self.snapshot.readiness_issues:
            raise EvaluationUnavailable(self.snapshot.readiness_issues)

    def _validate(self, assignments):
        self.snapshot.validate_assignment(assignments)

    def _assemble(self, task_ids, rates, cpu):
        delays = {}
        for task_id in task_ids:
            task = self.tasks[task_id]
            upload = rates[task.vehicle_id].upload_delay_s
            compute = cpu[task_id].compute_delay_s
            if compute is None:
                raise EvaluationUnavailable((f'compute_delay[{task_id}]',))
            total = upload + compute
            reference = self.references.get(task_id)
            normalized = total / reference if reference is not None else None
            if not math.isfinite(total) or (normalized is not None and not math.isfinite(normalized)):
                raise OffloadingInputError(f'Non-finite completion delay for {task_id}')
            delays[task_id] = frozen({'upload_delay_s': upload, 'compute_delay_s': compute,
                'completion_delay_s': total, 'normalized_completion_delay': normalized})
        return delays

    def _node_summary(self, node_id, task_ids, rates, cpu_nodes, cpu_tasks):
        if not task_ids:
            return self._empty_node(node_id)
        total_power = math.fsum(self.communication.received_link_power_w(
            self.tasks[t].vehicle_id, node_id, self.gains) for t in task_ids)
        A = cpu_nodes[node_id].A_m
        upload_s = math.fsum(rates[self.tasks[t].vehicle_id].upload_delay_s for t in task_ids)
        R = cpu_nodes[node_id].raw_R_m
        if self.policy.raw:
            raw_cost = upload_s + R * R / self.edge_frequency[node_id]
            T0 = self.uniform_reference_time_s
            normalized_cost = raw_cost / T0 if T0 is not None else None
        else:
            communication_cost = math.fsum(rates[self.tasks[t].vehicle_id].upload_delay_s / self.references[t] for t in task_ids)
            normalized_cost = communication_cost + A*A / self.edge_frequency[node_id]
            raw_cost = upload_s + math.fsum(cpu_tasks[t].compute_delay_s for t in task_ids)
        if not math.isfinite(raw_cost) or (normalized_cost is not None and not math.isfinite(normalized_cost)):
            raise OffloadingInputError('Non-finite node cost')
        return NodeEvaluation(node_id, tuple(task_ids), total_power, A,
                              normalized_cost, R, raw_cost)

    @property
    def uniform_reference_time_s(self):
        """仅原始统一模式可使用同一个已验证参考值。"""
        return next(iter(self.references.values()), None) if self.policy.raw else None

    def _empty_node(self, node_id):
        available = not self.policy.raw or self.uniform_reference_time_s is not None
        return NodeEvaluation(node_id, (), 0.0, 0.0 if available else None,
                              0.0 if available else None, 0.0 if self.policy.raw else None, 0.0)

    def mutation_check_issues(self):
        """没有明确数值规范时，阻止定向搜索而不静默跳过检查。"""
        if not self.policy.raw:
            return ()
        rule = self.policy.raw_aggregate_check
        if self.uniform_reference_time_s is not None:
            return () if rule == 'normalized_equivalent' else ('raw_aggregate_check requires normalized_equivalent with known T0',)
        return () if rule == 'raw_membership_exact' else ('raw_aggregate_check requires an explicit raw_membership_exact specification without T0',)

    def evaluate(self, assignments, *, population=False):
        self.prepare()
        self._validate(assignments)
        vehicle_assignment = {task.vehicle_id: assignments[t] for t, task in self.tasks.items()}
        rates = self.communication.evaluate_assignment(self.slot, vehicle_assignment, self.gains,
            cloud_links=self.cloud_links, edge_rate_cache=self.edge_rate_cache if self.communication.parameters.urban else None)
        self.work.kkt_evaluations += 1
        cpu = solve_snapshot_kkt(self.snapshot, assignments)
        delays = self._assemble(self.tasks, rates, cpu.task_results)
        nodes = {node: self._node_summary(node, ids, rates, cpu.node_results, cpu.task_results)
                 for node, ids in cpu.edge_task_ids_by_node.items()}
        links = {t: rates[task.vehicle_id] for t, task in self.tasks.items()}
        state = _fitness_state(assignments, delays, nodes, self.cloud_cost, cpu.task_results, self.cloud_raw_cost_s,
            'mean_completion_delay_s' if self.policy.raw else 'normalized_mean_completion_delay',
            links, self.snapshot.snapshot_content_hash)
        self.full_evaluations += 1
        if population:
            self.work.ga_population_evaluations += 1
        return state

    def node_evaluation(self, node_id, task_ids):
        tasks = tuple(self.tasks[t] for t in task_ids)
        if not tasks:
            return self._empty_node(node_id), {}, {}, {}
        assignments = {task.task_id: node_id for task in tasks}
        rates = self.communication.evaluate_edge_node(self.slot, node_id, tasks, self.gains,
                                                      edge_rate_cache=self.edge_rate_cache)
        self.work.kkt_node_evaluations += 1
        cpu = solve_snapshot_kkt(self.snapshot, assignments, task_ids=task_ids, edge_node_id=node_id)
        summary = self._node_summary(node_id, task_ids, rates, cpu.node_results, cpu.task_results)
        links = {task.task_id: rates[task.vehicle_id] for task in tasks}
        return summary, self._assemble(task_ids, rates, cpu.task_results), cpu.task_results, links

    def task_root(self, task_id, *, normalized=False):
        cycles = self.tasks[task_id].cpu_cycles
        return math.sqrt(cycles / self.references[task_id] if normalized else cycles)

    def link_power(self, task_id, node_id):
        return self.communication.received_link_power_w(self.tasks[task_id].vehicle_id, node_id, self.gains)


class _CachedActualEvaluator(FitnessEvaluator):
    """实际时隙缓存精确评价，保留成员次序与原数值口径。"""

    def __init__(self, snapshot):
        super().__init__(snapshot)
        self.edge_rate_cache = (self.communication.precompute_edge_rates(self.slot, self.legal, self.gains)
                                if snapshot.ready_for_solve and self.communication.parameters.urban else {})
        self.node_cache = OrderedDict()
        self.assignment_cache = OrderedDict()
        self.roots, self.powers = {}, {}
        self.fixed_cloud_result = None

    def task_root(self, task_id, *, normalized=False):
        key = task_id, normalized
        if key not in self.roots:
            self.roots[key] = super().task_root(task_id, normalized=normalized)
        return self.roots[key]

    def link_power(self, task_id, node_id):
        key = task_id, node_id
        if key not in self.powers:
            self.powers[key] = super().link_power(task_id, node_id)
        return self.powers[key]

    def evaluate(self, assignments, *, population=False):
        self.prepare()
        self._validate(assignments)
        key = tuple(assignments[t] for t in self.tasks)
        if key in self.assignment_cache:
            self.assignment_cache.move_to_end(key)
            self.full_cache_hits += 1
            self.full_evaluations += 1
            if population:
                self.work.ga_population_cache_hits += 1
            return self.assignment_cache[key]
        if self.fixed_cloud_result is None:
            state = super().evaluate(assignments, population=population)
            self.fixed_cloud_result = tuple({t: group[t] for t in self.legal.fixed_cloud_tasks}
                                            for group in (state.task_delays, state.cpu_by_task, state.links_by_task))
        else:
            by_node = {n: [] for n in self.edge_frequency}
            for task_id, node in zip(self.tasks, key):
                if node in by_node:
                    by_node[node].append(task_id)
            delays, cpus, links = (dict(group) for group in self.fixed_cloud_result)
            nodes = {}
            for node, ids in by_node.items():
                summary, node_delays, node_cpu, node_links = self.node_evaluation(node, tuple(ids))
                nodes[node] = summary
                delays.update(node_delays)
                cpus.update(node_cpu)
                links.update(node_links)
            state = _fitness_state(assignments, delays, nodes, self.cloud_cost, cpus, self.cloud_raw_cost_s,
                                   'normalized_mean_completion_delay', links, self.snapshot.snapshot_content_hash)
            self.full_evaluations += 1
            if population:
                self.work.ga_population_evaluations += 1
        self.assignment_cache[key] = state
        if len(self.assignment_cache) > 128:
            self.assignment_cache.popitem(last=False)
        return state

    def node_evaluation(self, node_id, task_ids):
        key = node_id, task_ids
        if key in self.node_cache:
            self.node_cache.move_to_end(key)
            self.node_cache_hits += 1
            return self.node_cache[key]
        value = super().node_evaluation(node_id, task_ids)
        self.node_cache[key] = value
        if len(self.node_cache) > 2048:
            self.node_cache.popitem(last=False)
        return value


def _fitness_state(assignments, delays, nodes, cloud_cost, cpu, cloud_raw, scale, links, snapshot_hash):
    """完整评价和增量提交共用汇总，保留Cloud及两种单位。"""
    normalized_available = cloud_cost is not None and all(n.cost is not None for n in nodes.values())
    fitness = (math.fsum(n.cost for n in nodes.values()) + cloud_cost) / len(assignments) if normalized_available else None
    raw_mean = (math.fsum(n.raw_cost_s for n in nodes.values()) + cloud_raw) / len(assignments)
    if not math.isfinite(raw_mean) or (fitness is not None and not math.isfinite(fitness)):
        raise OffloadingInputError('Non-finite mean completion delay')
    return FitnessEvaluation(frozen(assignments), fitness, frozen(delays), frozen(nodes), cloud_cost,
                             frozen(cpu), raw_mean, cloud_raw, scale, frozen(links), snapshot_hash)


def evaluate_fitness(evaluator, assignments):
    return evaluator.evaluate(assignments)


def evaluate_directed_mutation_delta(evaluator, state, task_id, target_node):
    evaluator.prepare()
    if state.snapshot_content_hash != evaluator.snapshot.snapshot_content_hash:
        raise OffloadingInputError('Mutation evaluation requires the original solve snapshot')
    issues = evaluator.mutation_check_issues()
    if issues:
        raise EvaluationUnavailable(issues)
    expected_scale = 'mean_completion_delay_s' if evaluator.policy.raw else 'normalized_mean_completion_delay'
    if state.objective_scale != expected_scale:
        raise OffloadingInputError('Mutation and full evaluation objective scales differ')
    source = state.assignments[task_id]
    if task_id not in evaluator.legal.variable_task_ids or target_node == source or target_node not in evaluator.legal.nodes_by_task[task_id]:
        raise OffloadingInputError('Directed mutation requires another legal edge node')
    source_ids = tuple(t for t in state.nodes[source].task_ids if t != task_id)
    target_ids = state.nodes[target_node].task_ids + (task_id,)
    # 完整重算两个接收端组，复用无关分组结果。
    nodes, delays, cpu, links = {}, {}, {}, {}
    for node, ids in ((source, source_ids), (target_node, target_ids)):
        summary, node_delays, node_cpu, node_links = evaluator.node_evaluation(node, ids)
        nodes[node] = summary
        delays.update(node_delays)
        cpu.update(node_cpu)
        links.update(node_links)
    # 式(104)—(105)：重建节点汇总，避免重复相减累积舍入误差；
    # 同时用这些恒等式核对缓存聚合量的一致性。
    raw_weight = evaluator.task_root(task_id)
    for node, sign in ((source, -1), (target_node, 1)):
        expected_power = state.nodes[node].received_power_w + sign * evaluator.link_power(task_id, node)
        if not math.isclose(nodes[node].received_power_w, expected_power, rel_tol=1e-10, abs_tol=1e-12):
            raise OffloadingInputError('Stale node aggregates in mutation state')
        if not evaluator.policy.raw:
            weight = evaluator.task_root(task_id, normalized=True)
            expected_A = state.nodes[node].A_m + sign * weight
            valid = math.isclose(nodes[node].A_m, expected_A, rel_tol=1e-10, abs_tol=1e-10)
        elif evaluator.uniform_reference_time_s is not None:
            # 将原A尺度的绝对容差转换到R尺度，不沿用相同数值冒充等价。
            absolute = 1e-10 * math.sqrt(evaluator.uniform_reference_time_s)
            valid = math.isclose(nodes[node].raw_R_m,
                state.nodes[node].raw_R_m + sign * raw_weight, rel_tol=1e-10, abs_tol=absolute)
        else:
            # 显式批准的原始规范：按成员重建并精确比较，不引入绝对误差常数。
            valid = all(summary.raw_R_m == math.fsum(
                math.sqrt(evaluator.tasks[t].cpu_cycles) for t in summary.task_ids)
                for summary in (state.nodes[node], nodes[node]))
        if not valid:
            raise OffloadingInputError('Stale CPU aggregate in mutation state')
    delta_raw = math.fsum((nodes[source].raw_cost_s, nodes[target_node].raw_cost_s,
        -state.nodes[source].raw_cost_s, -state.nodes[target_node].raw_cost_s)) / len(evaluator.tasks)
    costs = (nodes[source].cost, nodes[target_node].cost,
             state.nodes[source].cost, state.nodes[target_node].cost)
    delta = math.fsum((costs[0], costs[1], -costs[2], -costs[3])) / len(evaluator.tasks) if all(c is not None for c in costs) else None
    evaluator.delta_evaluations += 1
    return MutationDelta(task_id, source, target_node, delta, frozen(nodes), frozen(delays), frozen(cpu),
                         frozen({source: state.nodes[source].task_ids, target_node: state.nodes[target_node].task_ids}),
                         delta_mean_delay_s=delta_raw, objective_scale=expected_scale, links_by_task=frozen(links),
                         snapshot_content_hash=state.snapshot_content_hash)


def commit_directed_mutation(state, candidate):
    if state.snapshot_content_hash != candidate.snapshot_content_hash:
        raise OffloadingInputError('Mutation commit requires the original solve snapshot')
    if candidate.objective_scale != state.objective_scale:
        raise OffloadingInputError('Cannot commit a mutation with another objective scale')
    if state.assignments[candidate.task_id] != candidate.source_node:
        raise OffloadingInputError('Mutation candidate is stale')
    if any(state.nodes[node].task_ids != members for node, members in candidate.original_members.items()):
        raise OffloadingInputError('Mutation candidate receiver membership is stale')
    assignments = dict(state.assignments)
    assignments[candidate.task_id] = candidate.target_node
    nodes = dict(state.nodes) | dict(candidate.nodes)
    delays = dict(state.task_delays) | dict(candidate.task_delays)
    cpu = dict(state.cpu_by_task) | dict(candidate.cpu_by_task)
    links = dict(state.links_by_task) | dict(candidate.links_by_task)
    return _fitness_state(assignments, delays, nodes, state.cloud_cost, cpu,
                          state.cloud_raw_cost_s, state.objective_scale, links, state.snapshot_content_hash)


def directed_mutation(evaluator, state, parameters, rng):
    if rng.random() >= parameters.directed_mutation_probability:
        return state
    genes = evaluator.legal.variable_task_ids
    for task_id in rng.sample(genes, min(len(genes), parameters.directed_gene_budget)):
        alternatives = [n for n in evaluator.legal.nodes_by_task[task_id] if n != state.assignments[task_id]]
        improving, fallback = None, None
        for count, node in enumerate(rng.sample(alternatives, min(len(alternatives), parameters.directed_candidate_budget)), 1):
            candidate = evaluate_directed_mutation_delta(evaluator, state, task_id, node)
            if candidate.objective_delta < 0 and (improving is None or candidate.objective_delta < improving.objective_delta):
                improving = candidate
            # 蓄水池抽样在已评价备选项之间保持均匀，
            # 只保留一个回退项，不保存K份节点状态。
            if rng.randrange(count) == 0:
                fallback = candidate
        chosen = improving if improving is not None else fallback
        state = commit_directed_mutation(state, replace(chosen, accepted=True))
    return state


@dataclass(frozen=True)
class GAResult:
    status: str
    legal_sets: LegalNodeSets
    best_assignments: Mapping | None
    best_fitness: float | None
    evaluation: FitnessEvaluation | None
    iterations: int
    full_evaluations: int
    delta_evaluations: int
    stop_reason: str
    best_fitness_history: tuple
    next_by_vehicle: Mapping
    missing_parameters: tuple
    best_mean_completion_delay_s: float | None = None
    objective_scale: str = 'normalized_mean_completion_delay'
    objective_history: tuple = ()
    mean_delay_history_s: tuple = ()
    normalization_missing_parameters: tuple = ()
    random_seed_protocol: str = 'per_call_v1'
    master_random_seed: int | None = None
    effective_random_seed: int | None = None
    snapshot_identity: object = None
    snapshot_content_hash: str | None = None
    best_individual_id: str | None = None
    best_link_records: Mapping = field(default_factory=lambda: frozen({}))
    full_cache_hits: int = 0
    node_cache_hits: int = 0
    work: SolverWork = field(default_factory=SolverWork)

    @property
    def best_objective_value(self):
        """显式尺度下的最优搜索值，不改变best_fitness的归一化单位。"""
        return self.best_mean_completion_delay_s if self.objective_scale == 'mean_completion_delay_s' else self.best_fitness


def normalized_fitness_for_system(result):
    """只有已归一化的GA结果可进入前瞻效用、日志及MAPPO奖励。"""
    value = result.best_fitness
    state = result.evaluation
    if (value is None or state is None or state.fitness is None
            or not math.isfinite(value) or value < 0
            or any(d['normalized_completion_delay'] is None for d in state.task_delays.values())):
        raise EvaluationUnavailable(result.missing_parameters or result.normalization_missing_parameters
                                    or ('normalized_mean_delay_requires_T0',))
    for task_id, delay in state.task_delays.items():
        cpu = state.cpu_by_task.get(task_id)
        reference = cpu.reference_time_s if cpu is not None else None
        if reference is None or not math.isfinite(reference) or reference <= 0:
            raise EvaluationUnavailable((f'reference_times_s[{task_id}]',))
        if not math.isclose(delay['completion_delay_s'] / reference,
                            delay['normalized_completion_delay'], rel_tol=1e-9, abs_tol=1e-9):
            raise OffloadingInputError('Raw task seconds were mislabeled as normalized delay')
    actual = math.fsum(d['normalized_completion_delay'] for d in state.task_delays.values()) / len(state.task_delays)
    if not math.isclose(actual, value, rel_tol=1e-9, abs_tol=1e-9):
        raise OffloadingInputError('Normalized system delay differs from GA result')
    return value


def _best_link_records(snapshot, state):
    """保存最佳评价已用的通信结果，并核验与任务、分配及时延的关联。"""
    if state.snapshot_content_hash != snapshot.snapshot_content_hash:
        raise OffloadingInputError('Best evaluation use of the solve snapshot cannot be verified')
    if set(state.links_by_task) != set(state.assignments):
        raise OffloadingInputError('Best link records do not cover the selected assignments')
    best_id = content_hash((snapshot.snapshot_content_hash, state.assignments))
    node_counts = Counter(state.assignments.values())
    density = snapshot.communication_parameters.noise_power_spectral_density_w_per_hz
    rows = {}
    for task in snapshot.environment.tasks:
        task_id = task.task_id
        node = state.assignments[task_id]
        link = state.links_by_task[task_id]
        delay = state.task_delays[task_id]
        if ((link.vehicle_id, link.node_id, link.slot, link.data_bits) !=
                (task.vehicle_id, node, snapshot.environment.slot, task.data_bits)):
            raise OffloadingInputError(f'Best link does not match assignment of {task_id}')
        if (not math.isfinite(link.rate_bps) or link.rate_bps <= 0
                or not math.isclose(link.upload_delay_s, task.data_bits / link.rate_bps, rel_tol=1e-9)
                or not math.isclose(link.upload_delay_s, delay['upload_delay_s'], rel_tol=1e-9)
                or not math.isclose(delay['completion_delay_s'],
                                    delay['upload_delay_s'] + delay['compute_delay_s'], rel_tol=1e-9)):
            raise OffloadingInputError(f'Best link does not match completion delay of {task_id}')
        if node == snapshot.environment.cloud.node_id:
            if any(value is not None for value in (link.sinr, link.interference_w, link.channel_gain,
                    link.distance_m, link.transmit_power_w, link.signal_power_w, link.noise_power_w,
                    link.bandwidth_hz, link.node_total_bandwidth_hz, link.node_vehicle_count)):
                raise OffloadingInputError(f'Cloud result has wireless link values for {task_id}')
        else:
            total = snapshot.candidate_links[(link.vehicle_id, node)]['node_total_bandwidth_hz']
            if (link.node_vehicle_count != node_counts[node] or link.node_total_bandwidth_hz != total
                    or not math.isclose(link.bandwidth_hz, total / node_counts[node], rel_tol=1e-12)
                    or link.bandwidth_hz * node_counts[node] > total or link.interference_w != 0.0
                    or not math.isclose(link.noise_power_w, density * link.bandwidth_hz, rel_tol=1e-12)
                    or not math.isclose(link.signal_power_w, link.transmit_power_w * link.channel_gain, rel_tol=1e-9)
                    or not math.isclose(link.sinr, link.signal_power_w / link.noise_power_w, rel_tol=1e-9)):
                raise OffloadingInputError(f'Best orthogonal link does not match the selected assignment of {task_id}')
        rows[task_id] = frozen({'slot': link.slot, 'task_id': task_id, 'vehicle_id': task.vehicle_id,
                                'transmitter_id': task.vehicle_id, 'receiver_id': node,
                                'snapshot_content_hash': snapshot.snapshot_content_hash,
                                'best_individual_id': best_id, 'link': link})
    return best_id, frozen(rows)


def solve_task_offloading_ga(slot, communication_model=None, reference_times_s=None,
        ga_parameters=None, previous_by_vehicle=None,
        edge_cpu_frequency_hz=None, cloud_cpu_frequency_hz=None,
        *, reference_policy=None, randomness=None, snapshot_identity=None, reuse_actual_evaluations=True):
    if (reuse_actual_evaluations and isinstance(slot, SolveSnapshot) and (slot.mode == 'dynamic_joint'
            or (slot.mode == 'static_initial' and slot.communication_parameters.urban is not None))
            and not slot.reference_policy.raw and all(v is None for v in (
                communication_model, reference_times_s, edge_cpu_frequency_hz, cloud_cpu_frequency_hz, reference_policy))):
        evaluator = _CachedActualEvaluator(slot)
    else:
        evaluator = FitnessEvaluator(slot, communication_model, reference_times_s,
                                  edge_cpu_frequency_hz, cloud_cpu_frequency_hz,
                                  reference_policy=reference_policy)
    evaluator.work.ga_solver_entry_calls += 1
    snapshot = evaluator.snapshot
    if isinstance(slot, SolveSnapshot):
        if any(value is not None for value in (ga_parameters, previous_by_vehicle, randomness, snapshot_identity)):
            raise OffloadingInputError('GA state, parameters and identity must come from its SolveSnapshot')
        previous_by_vehicle = snapshot.previous_labels_by_vehicle
        snapshot_identity = snapshot.ga_identity
        ga_parameters, randomness = snapshot.ga_parameters, snapshot.ga_randomness
    slot = snapshot.environment
    legal = evaluator.legal
    random_policy = GARandomness() if randomness is None else randomness
    effective_seed = None
    def result(status, state=None, iterations=0, reason=None, history=(), missing=(), mapping=None,
               normalized_history=(), raw_history=()):
        assignments = state.assignments if state else mapping
        best_id, link_records = _best_link_records(snapshot, state) if state else (None, frozen({}))
        scale = state.objective_scale if state else ('mean_completion_delay_s' if isinstance(evaluator.policy, ReferenceTimePolicy) and evaluator.policy.raw else 'normalized_mean_completion_delay')
        return GAResult(status, legal, assignments, state.fitness if state else None, state,
            iterations, evaluator.full_evaluations, evaluator.delta_evaluations,
            reason or status, tuple(normalized_history), frozen({evaluator.tasks[t].vehicle_id: n for t, n in assignments.items()})
            if assignments is not None else frozen({}), tuple(missing),
            best_mean_completion_delay_s=state.mean_completion_delay_s if state else None,
            objective_scale=scale, objective_history=tuple(history), mean_delay_history_s=tuple(raw_history),
            normalization_missing_parameters=('T0',) if state is not None and state.fitness is None else (),
            random_seed_protocol=getattr(random_policy, 'protocol', 'invalid'),
            master_random_seed=getattr(ga_parameters, 'random_seed', None),
            effective_random_seed=effective_seed,
            snapshot_identity=frozen(snapshot_identity) if isinstance(snapshot_identity, Mapping) else None,
            snapshot_content_hash=snapshot.snapshot_content_hash, best_individual_id=best_id,
            best_link_records=link_records, full_cache_hits=evaluator.full_cache_hits,
            node_cache_hits=evaluator.node_cache_hits, work=evaluator.work)
    if not snapshot.ready_for_solve:
        return result('snapshot_not_ready', missing=evaluator.parameter_issues() or ('formal_solve_snapshot_required',))
    issues = evaluator.parameter_issues()
    if not legal.variable_task_ids:
        mapping = decode_chromosome(legal, ())
        if issues:
            return result('unique_assignment_unevaluated', mapping=mapping, missing=issues)
        evaluator.work.ga_unique_assignment_shortcuts += 1
        state = evaluator.evaluate(mapping)
        return result('evaluated' if state.fitness is not None else 'evaluated_raw_delay', state,
            reason='no_variable_genes', history=(state.objective_value,),
            normalized_history=(state.fitness,) if state.fitness is not None else (),
            raw_history=(state.mean_completion_delay_s,))
    parameter_issues = (ga_parameters or GAParameters()).issues()
    parameter_issues += random_policy.issues() if isinstance(random_policy, GARandomness) else ('ga_randomness',)
    if not parameter_issues and ga_parameters.directed_mutation_probability > 0:
        parameter_issues += evaluator.mutation_check_issues()
    if issues or parameter_issues:
        return result('parameters_missing', missing=tuple(dict.fromkeys(issues + parameter_issues)))
    p = ga_parameters
    try:
        effective_seed = derive_ga_seed(p.random_seed, snapshot_identity, random_policy)
    except OffloadingInputError as error:
        return result('parameters_missing', missing=(str(error),))
    rng = random.Random(effective_seed)
    population = []
    best = None
    for chromosome in initialize_population(slot, legal, p, previous_by_vehicle, rng):
        state = evaluator.evaluate(decode_chromosome(legal, chromosome), population=True)
        population.append((chromosome, state.objective_value))
        if best is None or state.objective_value < best.objective_value:
            best = state
    history, stagnant, reason = [best.objective_value], 0, 'max_generations'
    normalized_history = [best.fitness] if best.fitness is not None else []
    raw_history = [best.mean_completion_delay_s]
    for generation in range(1, p.max_generations + 1):
        if generation == 1:
            evaluator.work.ga_evolution_runs += 1
        population.sort(key=lambda individual: individual[1])
        children = population[:p.elite_count]
        generation_best = best
        def tournament():
            return min(rng.sample(population, 2), key=lambda x: x[1])[0]
        while len(children) < p.population_size:
            offspring = uniform_crossover(tournament(), tournament(), p.crossover_probability, rng)
            for chromosome in offspring:
                if len(children) == p.population_size:
                    break
                chromosome = random_feasible_mutation(chromosome, legal, p.random_mutation_probability, rng)
                state = evaluator.evaluate(decode_chromosome(legal, chromosome), population=True)
                state = directed_mutation(evaluator, state, p, rng)
                chromosome = tuple(state.assignments[t] for t in legal.variable_task_ids)
                children.append((chromosome, state.objective_value))
                if state.objective_value < generation_best.objective_value:
                    generation_best = state
        stagnant = 0 if generation_best.objective_value < best.objective_value else stagnant + 1
        best, population = generation_best, children
        history.append(best.objective_value)
        if best.fitness is not None:
            normalized_history.append(best.fitness)
        raw_history.append(best.mean_completion_delay_s)
        if stagnant >= p.no_improvement_generations:
            reason = 'no_improvement'
            break
    return result('optimized' if best.fitness is not None else 'optimized_raw_delay', best,
                  generation, reason, history, normalized_history=normalized_history, raw_history=raw_history)

