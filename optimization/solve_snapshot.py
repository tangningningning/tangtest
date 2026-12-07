"""当前时隙的不可变求解输入和内容指纹。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field, fields, is_dataclass, replace
import hashlib
import json
import math
from types import MappingProxyType
from typing import TYPE_CHECKING

from network.communication_model import CommunicationModel, CommunicationParameters, LinkGainResult
from optimization.cloud_kkt import CloudAllocation, allocate_cloud
from optimization.cpu_kkt import CPUParameterValidationError, ReferenceTimePolicy, check_cpu_parameters, reference_context
from simulation.simulation_environment import EnvironmentSlot, calculate_vehicle_reachability
from simulation.task_generation import TASK_TYPES

if TYPE_CHECKING:
    from optimization.offloading_ga import LegalNodeSets


FORMAL_MODES = ('static_initial', 'dynamic_joint', 'lookahead')


def _freeze(value):
    value_type = type(value)
    if value_type in (str, int, float, bool, type(None)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if is_dataclass(value):
        return replace(value, **{field.name: _freeze(getattr(value, field.name)) for field in fields(value)})
    return value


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
        return self.mode in FORMAL_MODES and not self.readiness_issues

    def _payload(self):
        return {field.name: getattr(self, field.name) for field in fields(self)
                if field.name != 'snapshot_content_hash'}

    def to_record(self):
        """导出与内容指纹对应的输入及派生的就绪状态。"""
        return {**_json_value(self._payload()), 'snapshot_content_hash': self.snapshot_content_hash,
                'ready_for_solve': self.ready_for_solve, 'diagnostic_snapshot': not self.ready_for_solve}

    def validate_assignment(self, assignments, task_ids=None):
        """核验完整方案，或核验显式限定的局部任务域。"""
        from optimization.offloading_ga import OffloadingInputError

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


def _candidate_links(slot, model, legal, link_cache=None, gain_cache=None, precomputed=None):
    links, issues = {}, []
    parameters = model.parameters
    nodes = {node.node_id: node for node in (*slot.rsus, *slot.uavs)} if link_cache is not None else {}
    for task in slot.tasks:
        vehicle = task.vehicle_id
        for node in legal.candidate_edges_by_task[task.task_id]:
            key = (vehicle, node)
            cache_key = None
            if link_cache is not None:
                relation = slot.reachability_by_vehicle[vehicle]
                cache_key = (id(parameters), slot.slot, vehicle, slot.vehicles[vehicle].position_xy_m,
                             nodes[node], relation.distances_m[node], relation.within_coverage[node])
            if cache_key is not None and cache_key in link_cache:
                readiness, gain = link_cache[cache_key]
            else:
                readiness = model.check_parameters(slot, vehicle, node)
                gain = precomputed[key] if precomputed is not None else model.compute_link_gain(
                    slot, vehicle, node, gain_cache=gain_cache)
                if cache_key is not None:
                    link_cache[cache_key] = readiness, gain
            links[key] = MappingProxyType({
                'gain': gain, 'readiness': readiness,
                'transmit_power_w': parameters._lookup('vehicle_transmit_power_w', vehicle)[0],
                'node_total_bandwidth_hz': parameters._lookup('edge_bandwidth_hz', key)[0],
                'node_full_band_noise_w': parameters._lookup('noise_power_w', key)[0],
                'noise_power_spectral_density_w_per_hz': parameters.noise_power_spectral_density_w_per_hz,
            })
            if not readiness.rate_ready:
                issues.extend(readiness.missing_parameters or (f'{task.task_id}->{node}: {readiness.status}',))
            elif gain.status != 'computed':
                issues.extend(gain.missing_parameters or (f'{task.task_id}->{node}: {gain.status}',))
        if task.task_id in legal.fixed_cloud_tasks:
            node = slot.cloud.node_id
            readiness = model.check_parameters(slot, vehicle, node)
            links[(vehicle, node)] = MappingProxyType({'gain': None, 'readiness': readiness,
                'transmit_power_w': None, 'node_total_bandwidth_hz': None,
                'node_full_band_noise_w': None, 'noise_power_spectral_density_w_per_hz': None})
            issues.extend(readiness.missing_parameters)
    return MappingProxyType(links), issues


def _verify_reachability(slot, communication, geometry_cache):
    from optimization.offloading_ga import OffloadingInputError

    nodes = (*slot.rsus, *slot.uavs)
    urban = communication.parameters.urban
    active = set(slot.active_vehicle_ids)
    if set(slot.vehicles) != active or set(slot.reachability_by_vehicle) != active or any(
            slot.reachability_by_vehicle.get(vehicle) != calculate_vehicle_reachability(
                state, nodes, link_geometry_cache=geometry_cache,
                vehicle_antenna_height_m=urban.vehicle_antenna_m if urban else 0.)
            for vehicle, state in slot.vehicles.items()):
        raise OffloadingInputError(f'slot_id={slot.slot}: reachability does not match current actual coordinates')


@dataclass(frozen=True, slots=True)
class PreparedLookaheadGeometry:
    source: EnvironmentSlot
    environment: EnvironmentSlot
    parameters: CommunicationParameters
    channel_gains: Mapping | None
    canonical_environment: Mapping


def prepare_lookahead_geometry(slot, communication, *, geometry_cache, gain_cache):
    """同一候选预测步的三组任务共享经核对的物理环境。"""
    geometry = _freeze(replace(slot, tasks=(), position_history_by_vehicle={}, history_eligible_vehicle_ids=(),
                              rsu_popularity=None, uav_rsu_demand=None))
    _verify_reachability(geometry, communication, geometry_cache)
    parameters = communication.parameters
    gains = communication.precompute_channel_gains(geometry, gain_cache=gain_cache) if parameters.urban else None
    return PreparedLookaheadGeometry(slot, geometry, parameters, gains, _json_value(geometry))


@dataclass(frozen=True, slots=True)
class PreparedLookaheadTasks:
    tasks: tuple
    canonical_tasks: list


def prepare_lookahead_tasks(tasks):
    frozen_tasks = _freeze(tasks)
    return PreparedLookaheadTasks(frozen_tasks, _json_value(frozen_tasks))


def build_solve_snapshot(slot, communication, reference_times_s=None, *, mode='evaluation',
                         reference_policy=None, reference_provider=None, provenance=None, identity=None,
                         previous_by_vehicle=None, cache_before=None, cache_event_triggered=False,
                         cache_update_cost=None, uav_motion=None, edge_cpu_frequency_hz=None,
                         cloud_cpu_frequency_hz=None, ga_parameters=None, ga_randomness=None,
                         lookahead_link_cache=None, lookahead_geometry_cache=None, lookahead_gain_cache=None,
                         lookahead_fingerprint_cache=None, lookahead_geometry=None,
                         lookahead_scenario_tasks=None):
    """一次构造合法域、通信输入、KKT 容量和可核对的同槽来源。"""
    from optimization.offloading_ga import (GAParameters, GARandomness, OffloadingInputError,
                               build_legal_node_sets, derive_ga_seed)

    if mode not in (*FORMAL_MODES, 'evaluation'):
        raise OffloadingInputError(f'Unknown solve snapshot mode: {mode}')
    if mode != 'lookahead' and any(value is not None for value in (
            lookahead_link_cache, lookahead_geometry_cache, lookahead_gain_cache, lookahead_fingerprint_cache,
            lookahead_geometry, lookahead_scenario_tasks)):
        raise OffloadingInputError('Input reuse is scoped to one lookahead control decision')
    if mode in FORMAL_MODES and (edge_cpu_frequency_hz is not None or cloud_cpu_frequency_hz is not None):
        raise OffloadingInputError('Formal snapshots use CPU resources from the current environment slot')
    original_cache = slot.cache_state if cache_before is None else cache_before
    # 求解期间只使用当槽状态，预测与训练历史仍由环境管理。
    urban = communication.parameters.urban
    canonical_parts = None
    if lookahead_geometry is not None:
        if (slot is not lookahead_geometry.environment or communication.parameters is not lookahead_geometry.parameters
                or lookahead_scenario_tasks is None):
            raise OffloadingInputError('Prepared lookahead inputs do not match the frozen geometry and parameters')
        slot = replace(slot, tasks=lookahead_scenario_tasks.tasks)
        precomputed = lookahead_geometry.channel_gains
        canonical_parts = {'environment': dict(lookahead_geometry.canonical_environment,
                                               tasks=lookahead_scenario_tasks.canonical_tasks)}
    else:
        if lookahead_scenario_tasks is not None:
            raise OffloadingInputError('Scenario tasks require a prepared lookahead geometry')
        slot = _freeze(replace(slot, position_history_by_vehicle={}, history_eligible_vehicle_ids=(),
                               rsu_popularity=None, uav_rsu_demand=None))
        _verify_reachability(slot, communication, lookahead_geometry_cache)
        precomputed = communication.precompute_channel_gains(slot, gain_cache=lookahead_gain_cache) if urban else None
    issues = []
    if not slot.tasks:
        issues.append('no_active_tasks')
    nodes = (*slot.rsus, *slot.uavs)
    legal = build_legal_node_sets(slot, communication=communication, gains=precomputed)
    issues.extend(i for group in legal.unresolved_tasks.values() for i in group)
    edge_ids = {node.node_id for node in nodes}
    for label, cache_state in (('current', slot.cache_state), ('before', original_cache)):
        if set(cache_state) != edge_ids or any(
                cache.node_id != node or cache.applies_to_slot != slot.slot or cache.capacity_feasible is not True
                for node, cache in cache_state.items()):
            issues.append(f'{label}_edge_cache_capacity_or_state_unverified')

    source = _freeze(provenance or {})
    identity = _freeze(identity or {})
    configuration = source.get('reference_configuration') or {}
    service_values = configuration.get('by_service_s') or {}
    if reference_provider is not None:
        if reference_times_s is not None:
            raise OffloadingInputError('Conflicting task reference sources')
        verified_table = reference_provider.service_reference_times_s
        if verified_table is not None:
            if service_values and any(service_values.get(str(f), service_values.get(f)) != verified_table[f]
                                      for f in TASK_TYPES):
                raise OffloadingInputError('Service reference provider differs from configured table')
            service_values = verified_table
        reference_times_s = reference_provider.resolve(
            slot.tasks, episode_id=identity.get('episode_id'), lookahead=mode == 'lookahead')
    service_table = _freeze({f: service_values.get(f, service_values.get(str(f))) for f in TASK_TYPES})
    provider_mode = getattr(reference_provider, 'mode', None)
    reference_source = _freeze({'mode': provider_mode or configuration.get('mode'),
                                'configuration_path': source.get('configuration_path'),
                                'field': 'uav_control.forward_evaluation.task_reference' if configuration else None})
    policy = ReferenceTimePolicy() if reference_policy is None else reference_policy
    try:
        policy, references = reference_context(legal.task_ids, reference_times_s, policy)
    except CPUParameterValidationError as error:
        issues.append(str(error))
        policy, references = ReferenceTimePolicy(), {}
    edge_cpu = _freeze(edge_cpu_frequency_hz if edge_cpu_frequency_hz is not None else
                       {node.node_id: node.compute_capacity_cycle_per_s for node in nodes})
    cloud_cpu = slot.cloud.shared_cpu_capacity_cycle_per_s
    if cloud_cpu_frequency_hz is not None and cloud_cpu_frequency_hz != cloud_cpu:
        raise OffloadingInputError('Cloud pool capacity must come from the current topology')
    cloud_allocation = None
    if legal.complete:
        sample = {task_id: choices[0] for task_id, choices in legal.nodes_by_task.items()}
        cpu = check_cpu_parameters(slot, sample, references, edge_cpu, cloud_cpu, reference_policy=policy)
        cloud_allocation = allocate_cloud(slot,
            (task for task in slot.tasks if task.task_id in legal.fixed_cloud_tasks), references)
        issues.extend(cloud_allocation.issues)
        if policy.raw:
            issues.extend(cpu.allocation_missing_parameters + cpu.compute_delay_missing_parameters)
        else:
            issues.extend(cpu.missing_parameters + cpu.invalid_parameters)
    for node_id in dict.fromkeys(n for group in legal.candidate_edges_by_task.values() for n in group):
        frequency = edge_cpu.get(node_id)
        if isinstance(frequency, bool) or not isinstance(frequency, (int, float)) or not math.isfinite(frequency) or frequency <= 0:
            issues.append(f'edge_cpu_cycle_per_s[{node_id}] unavailable')
    parameters = communication.parameters
    candidate_links, link_issues = _candidate_links(slot, CommunicationModel(parameters), legal,
                                                    lookahead_link_cache, lookahead_gain_cache, precomputed)
    issues.extend(link_issues)

    if mode in FORMAL_MODES:
        if any(not source.get(k) for k in ('configuration_sha256', 'dataset_sha256')) or not slot.topology_id:
            issues.append('formal_snapshot_provenance_missing')
        if (not identity.get('dataset_id') or not identity.get('episode_id')
                or identity.get('topology_id') != slot.topology_id
                or identity.get('slot') != slot.slot or identity.get('source_time_s') != slot.source_time_s):
            issues.append('formal_snapshot_identity_missing_or_inconsistent')
        if provider_mode != 'by_service' or any(value is None for value in service_table.values()):
            issues.append('formal_by_service_reference_provider_unavailable')
        if mode == 'dynamic_joint':
            if uav_motion is None or cache_before is None or cache_update_cost is None:
                issues.append('joint_cache_or_uav_decision_state_missing')
            if slot.uav_position_version_slot != slot.slot - 1:
                issues.append('current_uav_position_has_no_preceding_interval_version')
            if uav_motion is not None:
                uav_ids = {node.node_id for node in slot.uavs}
                previous = uav_motion.get('previous_velocities_m_per_s')
                velocity = uav_motion.get('velocities_m_per_s')
                endpoint = uav_motion.get('next_positions_xy_m')
                if (previous is None or set(previous) != uav_ids or (velocity is None) != (endpoint is None)
                        or (velocity is not None and (set(velocity) != uav_ids or set(endpoint) != uav_ids))):
                    issues.append('joint_uav_motion_state_incomplete')
        if mode == 'static_initial' and (slot.uav_position_version_slot != 0 or
                any(not u.fixed_position for u in slot.uavs) or
                any(c.version_slot != 0 for c in slot.cache_state.values()) or cache_event_triggered):
            issues.append('static_initial_snapshot_contains_dynamic_state')
        if legal.variable_task_ids:
            if not isinstance(ga_parameters, GAParameters) or not isinstance(ga_randomness, GARandomness):
                issues.append('formal_ga_parameters_or_randomness_missing')
            else:
                issues.extend(ga_parameters.issues())
                issues.extend(ga_randomness.issues())
                if not ga_parameters.issues() and not ga_randomness.issues():
                    try:
                        derive_ga_seed(ga_parameters.random_seed, identity, ga_randomness)
                    except OffloadingInputError as error:
                        issues.append(str(error))
        references = {task_id: references.get(task_id) for task_id in legal.task_ids}

    cloud = _freeze({
        'node_id': slot.cloud.node_id, 'allocation_scope': 'global_shared_v2c_and_cpu',
        'upload_capacity_bit_per_s': slot.cloud.shared_upload_capacity_bit_per_s,
        'cpu_capacity_cycle_per_s': cloud_cpu, 'task_ids': tuple(legal.fixed_cloud_tasks),
        'status': ('pending_legal_domain' if cloud_allocation is None else
                   'allocated' if cloud_allocation.ready else 'pending_inputs'),
    })
    motion = _freeze({
        'velocities_m_per_s': None, 'next_positions_xy_m': None, 'previous_velocities_m_per_s': None,
        **(uav_motion or {}),
        'position_source': {'static_initial': 'configured_initial_position',
                            'dynamic_joint': 'actual_environment_position',
                            'lookahead': 'predicted_candidate_trajectory'}.get(mode, 'provided_environment_position'),
        'position_version_slot': slot.uav_position_version_slot,
        'current_positions_xy_m': {u.node_id: u.position_xy_m for u in slot.uavs},
        'altitude_m': {u.node_id: u.fixed_altitude_m for u in slot.uavs},
    })
    positions = _freeze({'status': 'complete', 'coordinate_frame': slot.coordinate_frame,
                         'unit': slot.coordinate_unit,
                         'source': ('informer_prediction' if mode == 'lookahead' else
                                    source.get('trajectory_path', 'provided_environment_slot'))})
    communication_input = parameters, slot.cloud.shared_upload_capacity_bit_per_s
    if lookahead_fingerprint_cache is None:
        communication_hash = content_hash(communication_input)
    else:
        # 通信参数不可变，按对象身份和 Cloud 容量复用完整指纹。保留参数对象以避免身份重用。
        key = id(parameters), communication_input[1]
        if key not in lookahead_fingerprint_cache:
            canonical_communication = _json_value(parameters)
            digest = _canonical_hash([canonical_communication, _json_value(communication_input[1])])
            lookahead_fingerprint_cache[key] = parameters, digest, canonical_communication
        _, communication_hash, canonical_communication = lookahead_fingerprint_cache[key]
        if canonical_parts is not None:
            canonical_parts['communication_parameters'] = canonical_communication
    fingerprints = _freeze({
        'configuration_sha256': source.get('configuration_sha256'),
        'dataset_sha256': source.get('dataset_sha256'),
        'topology_id': slot.topology_id,
        'cache_content_sha256': content_hash({node: state.service_instances for node, state in slot.cache_state.items()}),
        'uav_position_sha256': content_hash((motion['current_positions_xy_m'], motion['altitude_m'])),
        'communication_parameters_sha256': communication_hash,
        'reference_table_sha256': content_hash(service_table),
    })
    return SolveSnapshot(
        schema_version=3, environment=slot, mode=mode, ga_identity=identity,
        previous_labels_by_vehicle=_freeze(previous_by_vehicle or {}),
        ga_parameters=ga_parameters, ga_randomness=ga_randomness, provenance=source,
        position_validation=positions, cache_before=_freeze(original_cache),
        cache_event_triggered=cache_event_triggered, cache_update_cost=cache_update_cost, uav_motion=motion,
        communication_parameters=parameters, candidate_links=candidate_links, edge_cpu_cycle_per_s=edge_cpu,
        cloud_cpu_cycle_per_s=cloud_cpu,
        cloud_resources=cloud, cloud_allocation=cloud_allocation, legal=legal, reference_service_s=service_table,
        reference_provider_id=f'TaskReferenceProvider:{provider_mode}' if provider_mode else None,
        reference_source=reference_source, reference_policy=policy, reference_times_s=_freeze(references),
        fingerprints=fingerprints, readiness_issues=tuple(dict.fromkeys(issues)),
        _canonical_parts=canonical_parts)
