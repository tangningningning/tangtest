"""统一基础设施拓扑；复用现有节点、背包和CacheManager，不创建第二套节点管理。"""
from dataclasses import dataclass, asdict
from pathlib import Path
from types import MappingProxyType
import hashlib
import json
import math

from simulation.simulation_environment import RSUState, UAVState, CloudState, CacheManager
from simulation.task_generation import TASK_TYPES, ZIPF_PROBABILITIES
from core.project_configuration import DEFAULT_PROJECT_CONFIG, read_project_config


class TopologyConfigurationError(ValueError):
    """拓扑错误包含可定位的配置字段。"""


@dataclass(frozen=True)
class NetworkTopology:
    """不可变初始节点集合；文档属性返回副本，不能覆盖运行中位置。"""
    rsus: tuple
    uavs: tuple
    cloud: CloudState
    initial_cache_by_node: object
    service_sizes_bit: object
    bandwidth_hz_by_node: object
    noise_power_w_by_node: object
    vehicle_transmit_power_w: object
    energy_j_per_meter_by_node: object
    energy_reference_j_by_node: object
    cache_reference_times_s_by_node: object
    minimum_separation_m: float | None
    bounds_xy_m: tuple
    missing_parameters: tuple
    topology_id: str
    serialized_document: str

    @property
    def edge_nodes(self):
        return (*self.rsus, *self.uavs)

    @property
    def node_ids(self):
        return tuple(n.node_id for n in (*self.edge_nodes, self.cloud))

    @property
    def node_index_by_id(self):
        return MappingProxyType({n: i for i, n in enumerate(self.node_ids)})

    @property
    def edge_index_by_id(self):
        return MappingProxyType({n.node_id: i for i, n in enumerate(self.edge_nodes)})

    @property
    def document(self):
        return json.loads(self.serialized_document)

    def __deepcopy__(self, memo):
        return self

    def require_complete(self):
        if self.missing_parameters:
            raise TopologyConfigurationError('\n'.join(self.missing_parameters))
        return self

    def communication_parameters(self, propagation, *, project_root=None):
        """逐接收节点带宽/噪声适用于任意当前车辆，不读取未来车辆ID。"""
        from network.communication_model import CommunicationParameters
        propagation = dict(propagation)
        urban_path = propagation.pop('urban_scenario_path', None)
        scenario_digest = propagation.pop('urban_scenario_sha256',None)
        buildings_digest = propagation.pop('urban_buildings_sha256',None)
        if urban_path is not None:
            from network.urban_propagation import load_candidate
            if project_root is None:
                raise TopologyConfigurationError('Urban propagation needs the project root')
            root = Path(project_root)
            candidate = root/urban_path
            metadata = json.loads(candidate.read_text(encoding='utf-8'))
            for path,digest in ((candidate,scenario_digest),(root/metadata['buildings_path'],buildings_digest)):
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise TopologyConfigurationError(f'Urban scenario input differs from the pinned configuration: {path.name}')
            _, _, urban = load_candidate(root,candidate)
            propagation['urban'] = urban
        reference = propagation.pop('air_to_ground_reference', None)
        if reference is not None:
            try:
                carrier = reference['carrier_frequency_hz']
                free_space = (299792458 / (4 * math.pi * carrier)) ** 2
                for field, loss in (('beta_L', 'los_excess_loss_db'), ('beta_N', 'nlos_excess_loss_db')):
                    expected = free_space * 10 ** (-reference[loss] / 10)
                    if not math.isclose(propagation[field], expected, rel_tol=1e-12):
                        raise ValueError(f'{field} differs from its 1 m reference gain')
                if not math.isfinite(carrier) or carrier <= 0:
                    raise ValueError('carrier_frequency_hz must be finite and positive')
            except (KeyError, TypeError, ValueError, ArithmeticError) as error:
                raise TopologyConfigurationError(f'system.communication.air_to_ground_reference: {error}') from error
        allowed = ('beta_g', 'alpha_g', 'beta_L', 'alpha_L', 'beta_N', 'alpha_N', 'eta_1', 'eta_2',
                   'noise_power_spectral_density_w_per_hz', 'max_spectral_efficiency_bps_hz', 'urban')
        if set(propagation)-set(allowed):
            raise TopologyConfigurationError('system.communication: node/vehicle values must be configured only in the project network section')
        return CommunicationParameters(**propagation,
            vehicle_transmit_power_w=self.vehicle_transmit_power_w,
            edge_bandwidth_hz_by_node=self.bandwidth_hz_by_node,
            noise_power_w_by_node=self.noise_power_w_by_node)


def load_topology(project_root, config_path=DEFAULT_PROJECT_CONFIG, *,
                  service_sizes_bit, configuration=None, require_complete=False):
    """缺失资源保留None并报告；非法值/几何/ID始终拒绝，不用默认值掩盖。"""
    from core.parameter_initialization import generate_initial_cache
    root = Path(project_root).resolve()
    if configuration is None:
        _, project, _ = read_project_config(root, config_path)
        document = project['network']
    else:
        document = json.loads(json.dumps(configuration))
    if not isinstance(document, dict):
        raise TopologyConfigurationError('topology: expected a JSON object')
    errors, missing = [], []

    def fail(field, reason):
        errors.append(f'{field}: {reason}')

    def number(value, field, *, zero=False, integer=False, required=True):
        if value is None:
            if required:
                missing.append(f'{field}: missing/null')
            return None
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or (value < 0 if zero else value <= 0) or (integer and not isinstance(value, int))):
            fail(field, 'invalid finite nonnegative integer' if integer and zero else 'invalid positive resource value')
            return None
        return value

    if document.get('schema_version') != '1.0':
        fail('schema_version', 'expected 1.0')
    coordinate = document.get('coordinate_system', {})
    if not isinstance(coordinate, dict):
        raise TopologyConfigurationError('coordinate_system: object required')
    if coordinate.get('unit') != 'm' or coordinate.get('frame') != 'model2_xy_m':
        fail('coordinate_system', 'must use the existing model2_xy_m metre frame')
    if not isinstance(document.get('topology_name'), str) or not document['topology_name'].strip():
        fail('topology_name', 'nonempty name required')
    scene = document.get('scenario_name')
    network_path = root/'data/sumo'/str(scene)/'config/network_config.json'
    try:
        network = json.loads(network_path.read_text(encoding='utf-8-sig'))
        bounds = tuple(tuple(float(v) for v in point) for point in network['grid']['model2_area_bounds_xy_m'])
        if len(bounds) != 2 or any(len(p) != 2 for p in bounds) or any(not math.isfinite(v) for p in bounds for v in p) or any(bounds[1][i] <= bounds[0][i] for i in (0, 1)):
            raise ValueError('invalid bounds')
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise TopologyConfigurationError(f'scenario_name/coordinate_system: {error}') from error
    sizes = {int(f): value for f, value in service_sizes_bit.items()}
    if set(sizes) != set(TASK_TYPES) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in sizes.values()):
        fail('service_sizes_bit', 'must match existing positive bit sizes for services 1..10')
    groups = document.get('node_groups', {})
    if not isinstance(groups, dict) or set(groups) != {'rsu', 'uav', 'cloud'}:
        raise TopologyConfigurationError('node_groups: Model 2 supports exactly rsu/uav/cloud; ordinary vehicles are not service nodes')
    identities = set()
    active = {'rsu': [], 'uav': [], 'cloud': []}
    for kind, group in groups.items():
        nodes = group.get('nodes') if isinstance(group, dict) else None
        count = group.get('count') if isinstance(group, dict) else None
        if isinstance(count, bool) or not isinstance(count, int) or count < 0 or not isinstance(nodes, list) or count != len(nodes):
            fail(f'node_groups.{kind}.count', 'count must equal the configured nodes array length, including disabled nodes')
            continue
        for index, node in enumerate(nodes):
            label = f'node_groups.{kind}.nodes[{index}]'
            if not isinstance(node, dict):
                fail(label, 'node must be an object')
                continue
            identifier = node.get('id')
            if (not isinstance(identifier, str) or not identifier.startswith(kind.upper()+':')
                or not identifier.partition(':')[2] or '.' in identifier or identifier.strip() != identifier):
                fail(label+'.id', f'explicit {kind.upper()}:name ID required; dots are incompatible with Actor ModuleDict')
                continue
            if identifier in identities:
                fail(label+'.id', 'duplicate global node ID')
            identities.add(identifier)
            if not isinstance(node.get('enabled'), bool):
                fail(label+'.enabled', 'explicit boolean required')
            elif node['enabled']:
                active[kind].append((label, node))
    if errors:
        raise TopologyConfigurationError('\n'.join(errors))
    for kind, entries in active.items():
        for label, node in entries:
            fields = ('compute', 'storage', 'communication') if kind == 'cloud' else ('position', 'compute', 'storage', 'communication', 'mobility', 'energy', 'cache_update')
            for field in fields:
                if field in node and not isinstance(node[field], dict):
                    fail(label+'.'+field, 'object required; missing numeric fields must be null')
    constraints = groups['uav'].get('constraints', {})
    if not isinstance(constraints, dict):
        fail('node_groups.uav.constraints', 'object required')
    if errors:
        raise TopologyConfigurationError('\n'.join(errors))
    if not active['rsu']:
        fail('node_groups.rsu', 'at least one active RSU is required by Model 2 statistical regions')
    if groups['cloud'].get('count') != 1 or len(active['cloud']) != 1:
        fail('node_groups.cloud', 'Model 2 has one enabled logical cloud resource pool')
    separation = number(groups['uav'].get('constraints', {}).get('minimum_horizontal_separation_m'),
                        'node_groups.uav.constraints.minimum_horizontal_separation_m', zero=True, required=bool(active['uav']))
    rsus, uavs, capacities, initial, bandwidth, noise = [], [], {}, {}, {}, {}
    energy, energy_ref, cache_ref, plans, initial_labels = {}, {}, {}, {}, {}
    for kind in ('rsu', 'uav'):
        for label, node in active[kind]:
            identifier = node['id']
            position = node.get('position', {})
            xy = (position.get('x_m'), position.get('y_m'))
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in xy):
                fail(label+'.position', 'finite x_m/y_m are required even for partial initialization')
                continue
            if any(not bounds[0][i] <= xy[i] <= bounds[1][i] for i in (0, 1)):
                fail(label+'.position', 'outside the unchanged study/flight bounds')
            compute = number(node.get('compute', {}).get('cpu_capacity_cycle_per_s'), label+'.compute.cpu_capacity_cycle_per_s')
            storage = node.get('storage', {})
            capacity = number(storage.get('service_cache_capacity_bit'), label+'.storage.service_cache_capacity_bit', zero=True, integer=True)
            total = number(storage.get('total_capacity_bit'), label+'.storage.total_capacity_bit', zero=True, integer=True, required=False)
            if total is not None and capacity is not None and capacity > total:
                fail(label+'.storage', 'service-cache budget exceeds configured physical total capacity')
            capacities[identifier] = capacity
            communication = node.get('communication', {})
            bandwidth[identifier] = number(communication.get('uplink_bandwidth_hz'), label+'.communication.uplink_bandwidth_hz')
            noise[identifier] = number(communication.get('uplink_noise_power_w'), label+'.communication.uplink_noise_power_w')
            number(communication.get('node_transmit_power_w'), label+'.communication.node_transmit_power_w', required=False)
            cache_ref[identifier] = number(node.get('cache_update', {}).get('reference_time_s'), label+'.cache_update.reference_time_s')
            plan = node.get('initial_cache')
            initial_labels[identifier] = label+'.initial_cache'
            if not isinstance(plan, dict) or plan.get('strategy') not in ('zipf_knapsack', 'explicit_service_ids'):
                missing.append(label+'.initial_cache: explicit zipf_knapsack or explicit_service_ids strategy required')
            else:
                plans[identifier] = plan
                if plan['strategy'] == 'explicit_service_ids':
                    services = plan.get('service_ids')
                    if (not isinstance(services, list) or any(isinstance(f, bool) or not isinstance(f, int) or f not in TASK_TYPES for f in services)
                        or len(set(services)) != len(services)):
                        fail(label+'.initial_cache.service_ids', 'must be unique service IDs from 1..10; an explicit empty list is allowed')
                    else:
                        initial[identifier] = {f: int(f in services) for f in TASK_TYPES}
            if kind == 'rsu':
                field = label+'.communication.coverage_radius_m'
                radius = communication.get('coverage_radius_m')
                if (type(radius) not in (int, float) or radius != 300.0):
                    fail(field, f'formal RSU coverage must be a finite 300 m, got {radius!r}')
                else:
                    rsus.append(RSUState(identifier, identifier.partition(':')[2], xy, float(radius), capacity, compute))
            else:
                height = number(position.get('z_m'), label+'.position.z_m')
                maximum_range = number(communication.get('max_3d_distance_m'), label+'.communication.max_3d_distance_m')
                if height is not None and maximum_range is not None and maximum_range <= height:
                    fail(label+'.communication.max_3d_distance_m', 'must exceed fixed flight altitude')
                speed = number(node.get('mobility', {}).get('maximum_horizontal_speed_m_per_s'), label+'.mobility.maximum_horizontal_speed_m_per_s')
                energy[identifier] = number(node.get('energy', {}).get('movement_j_per_meter'), label+'.energy.movement_j_per_meter')
                energy_ref[identifier] = number(node.get('energy', {}).get('reference_energy_j'), label+'.energy.reference_energy_j')
                uavs.append(UAVState(identifier, identifier.partition(':')[2], xy, height, maximum_range,
                                     speed, separation, capacity, compute))
    heights = {u.fixed_altitude_m for u in uavs if u.fixed_altitude_m is not None}
    if len(heights) > 1:
        fail('node_groups.uav.nodes[].position.z_m', 'Model 2 requires one common fixed H, not heterogeneous flight altitudes')
    if separation is not None:
        for i, a in enumerate(uavs):
            for b in uavs[i+1:]:
                if math.dist(a.position_xy_m, b.position_xy_m) < separation:
                    fail('node_groups.uav.nodes[].position', f'initial separation violation: {a.node_id}/{b.node_id}')
    cloud = None
    for label, node in active['cloud']:
        if node.get('storage', {}).get('service_ids') != 'all':
            fail(label+'.storage.service_ids', 'the logical cloud must store all services')
        if set(node.get('compute', {}))-{'shared_cpu_capacity_cycle_per_s'}:
            fail(label+'.compute', 'only the shared cloud CPU capacity is defined')
        if set(node.get('communication', {}))-{'shared_upload_capacity_bit_per_s'}:
            fail(label+'.communication', 'only the shared V2C upload capacity is defined')
        cloud = CloudState(node['id'], TASK_TYPES,
            number(node.get('communication', {}).get('shared_upload_capacity_bit_per_s'), label+'.communication.shared_upload_capacity_bit_per_s'),
            number(node.get('compute', {}).get('shared_cpu_capacity_cycle_per_s'), label+'.compute.shared_cpu_capacity_cycle_per_s'))
        number(node.get('storage', {}).get('total_capacity_bit'), label+'.storage.total_capacity_bit', zero=True, integer=True, required=False)
    uplink = document.get('vehicle_uplink', {})
    if not isinstance(uplink, dict):
        raise TopologyConfigurationError('vehicle_uplink: object required')
    power = uplink.get('transmit_power_w')
    if isinstance(power, dict):
        power = {v: number(p, f'vehicle_uplink.transmit_power_w.{v}') for v, p in power.items()}
        if not power or any(not isinstance(v, str) or not v for v in power):
            fail('vehicle_uplink.transmit_power_w', 'nonempty vehicle-ID map required')
    else:
        power = number(power, 'vehicle_uplink.transmit_power_w')
    if errors:
        raise TopologyConfigurationError('\n'.join(errors))
    known = {n: k for n, k in capacities.items() if k is not None}
    if known:
        generated = generate_initial_cache(dict(zip(TASK_TYPES, ZIPF_PROBABILITIES)), sizes, known, tuple(known))
        for n, plan in plans.items():
            if plan['strategy'] == 'zipf_knapsack' and n in known:
                initial[n] = generated.initial_cache_by_node[n]
    for n, vector in initial.items():
        if capacities[n] is not None and sum(sizes[f]*vector[f] for f in TASK_TYPES) > capacities[n]:
            raise TopologyConfigurationError(initial_labels[n]+': selected services exceed cache capacity')
    CacheManager((*rsus, *uavs), initial_cache_by_node=initial, service_sizes_bit=sizes)
    semantics = {'coordinate_system': {k: coordinate[k] for k in ('unit', 'frame')}, 'bounds': bounds, 'rsus': [asdict(n) for n in rsus],
        'uavs': [asdict(n) for n in uavs], 'cloud': asdict(cloud), 'cache': initial, 'sizes': sizes,
        'bandwidth': bandwidth, 'noise': noise, 'power': power, 'energy': energy,
        'energy_ref': energy_ref, 'cache_ref': cache_ref}
    identity = hashlib.sha256(json.dumps(semantics, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    topology = NetworkTopology(tuple(rsus), tuple(uavs), cloud,
        MappingProxyType({n: MappingProxyType(dict(v)) for n, v in initial.items()}), MappingProxyType(sizes),
        MappingProxyType(bandwidth), MappingProxyType(noise), MappingProxyType(power) if isinstance(power, dict) else power,
        MappingProxyType(energy), MappingProxyType(energy_ref), MappingProxyType(cache_ref), separation,
        bounds, tuple(dict.fromkeys(missing)), identity, json.dumps(document, ensure_ascii=False))
    return topology.require_complete() if require_complete else topology
