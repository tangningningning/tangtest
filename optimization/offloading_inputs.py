"""任务卸载的合法输入域、随机身份及不可变求解快照。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, fields, is_dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import TYPE_CHECKING

from network.communication_model import CommunicationParameters, LinkGainResult
from simulation.simulation_environment import EnvironmentSlot, UAVState

if TYPE_CHECKING:
    from optimization.cloud_kkt import CloudAllocation
    from optimization.cpu_kkt import ReferenceTimePolicy


FORMAL_MODES = ('static_initial', 'dynamic_joint', 'lookahead')


def frozen(values):
    return MappingProxyType(dict(values))


class OffloadingInputError(ValueError):
    pass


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
    """Use slot state in RSU/UAV order; Cloud is the sole fallback when no edge qualifies."""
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
                link = gains.get((task.vehicle_id, node.node_id)) if gains is not None else None
                if link is None or link.channel_gain is None:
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


def _json_value(value):
    value_type = type(value)
    if value_type is float:
        return 0.0 if value == 0 else value
    if value_type in (str, int, bool, type(None)):
        return value
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if is_dataclass(value):
        optional = ('urban', 'max_spectral_efficiency_bps_hz') if isinstance(value, CommunicationParameters) else (
            ('is_los', 'path_loss_db') if isinstance(value, LinkGainResult) else ())
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)
                if field.name not in optional or getattr(value, field.name) is not None}
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            name = json.dumps(key, ensure_ascii=False, separators=(',', ':')) if isinstance(key, tuple) else str(key)
            if name in result:
                raise ValueError(f'Ambiguous snapshot key: {name}')
            result[name] = _json_value(item)
        return result
    return value


def content_hash(value):
    """以排序后的紧凑 JSON 和 UTF-8 字节计算 SHA-256。"""
    return _canonical_hash(_json_value(value))


def _canonical_hash(canonical):
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


@dataclass(frozen=True, slots=True)
class SolveSnapshot:
    schema_version: int
    environment: EnvironmentSlot
    mode: str
    ga_identity: Mapping
    previous_labels_by_vehicle: Mapping
    ga_parameters: object
    ga_randomness: object
    provenance: Mapping
    position_validation: Mapping
    cache_before: Mapping
    cache_event_triggered: bool
    cache_update_cost: float | None
    uav_motion: Mapping
    communication_parameters: CommunicationParameters
    candidate_links: Mapping
    edge_cpu_cycle_per_s: Mapping
    cloud_cpu_cycle_per_s: float | None
    cloud_resources: Mapping
    cloud_allocation: CloudAllocation | None
    legal: LegalNodeSets
    reference_service_s: Mapping
    reference_provider_id: str | None
    reference_source: Mapping
    reference_policy: ReferenceTimePolicy
    reference_times_s: Mapping
    fingerprints: Mapping
    readiness_issues: tuple[str, ...]
    snapshot_content_hash: str = field(init=False)
    _canonical_parts: InitVar[Mapping | None] = None

    def __post_init__(self, _canonical_parts):
        payload = self._payload()
        if _canonical_parts is None:
            digest = content_hash(payload)
        else:
            digest = _canonical_hash({key: _canonical_parts[key] if key in _canonical_parts else _json_value(value)
                                      for key, value in payload.items()})
        object.__setattr__(self, 'snapshot_content_hash', digest)

    @property
    def ready_for_solve(self):
        return self.mode in FORMAL_MODES and not self.reference_policy.raw and not self.readiness_issues

    def _payload(self):
        return {field.name: getattr(self, field.name) for field in fields(self)
                if field.name != 'snapshot_content_hash'}

    def to_record(self):
        """导出与内容指纹对应的输入及派生的就绪状态。"""
        return {**_json_value(self._payload()), 'snapshot_content_hash': self.snapshot_content_hash,
                'ready_for_solve': self.ready_for_solve, 'diagnostic_snapshot': not self.ready_for_solve}

    def validate_assignment(self, assignments, task_ids=None):
        """核验完整方案，或核验显式限定的局部任务域。"""
        ids = self.legal.task_ids if task_ids is None else tuple(task_ids)
        expected = set(ids)
        if (len(expected) != len(ids) or not expected <= self.legal.nodes_by_task.keys()
                or not isinstance(assignments, Mapping) or set(assignments) != expected):
            raise OffloadingInputError('Assignment must cover exactly its current snapshot task domain')
        for task_id in ids:
            if task_id in self.legal.unresolved_tasks:
                raise OffloadingInputError(f'Unresolved legal domain for task {task_id}')
            if assignments[task_id] not in self.legal.nodes_by_task[task_id]:
                raise OffloadingInputError(f'Illegal execution node for {task_id}: {assignments[task_id]}')
        return ids
