"""统一基础设施拓扑；复用现有节点、背包和CacheManager，不创建第二套节点管理。"""
from dataclasses import dataclass, asdict
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
import hashlib
import json
import math

from core.project_configuration import DEFAULT_PROJECT_CONFIG, read_project_config


class TopologyConfigurationError(ValueError):
    """拓扑错误包含可定位的配置字段。"""


def project_rsu_geometry(root):
    """交通制备复用唯一正式拓扑；返回兼容轨迹坐标转换的几何视图。"""
    _, project, _ = read_project_config(root)
    network = project['network']
    dx, dy = network['coordinate_system']['sumo_shift_xy_m']
    group = network['node_groups']['rsu']
    nodes = [node for node in group['nodes'] if node.get('enabled', True)]
    if group['count'] != 6 or len(nodes) != 6 or any(
            node['communication']['coverage_radius_m'] != 300 for node in nodes):
        raise TopologyConfigurationError('Traffic preparation requires the formal six RSUs at 300 m')
    return {
        'count': len(nodes), 'coordinate_unit': 'm',
        'communication_radius_m': nodes[0]['communication']['coverage_radius_m'],
        'sumo_to_model2_coordinate_shift_xy_m': [dx, dy],
        'source_config_path': str(Path(root) / DEFAULT_PROJECT_CONFIG),
        'rsus': [dict(id=n['id'].split(':')[-1], junction_id='J'+n['id'].split(':')[-1][1:],
                      x_m=n['position']['x_m'] - dx, y_m=n['position']['y_m'] - dy,
                      model2_x_m=n['position']['x_m'], model2_y_m=n['position']['y_m'])
                 for n in nodes],
    }


@dataclass(frozen=True, slots=True)
class RSUConfig:
    node_id: str
    source_id: str
    position_xy_m: tuple[float, float]
    communication_radius_m: float
    cache_capacity_bit: int | None
    compute_capacity_cycle_per_s: float | None


@dataclass(frozen=True, slots=True)
class UAVConfig:
    node_id: str
    source_id: str
    position_xy_m: tuple[float, float]
    fixed_altitude_m: float | None
    max_3d_communication_distance_m: float | None
    max_horizontal_speed_m_per_s: float | None
    minimum_horizontal_separation_m: float | None
    cache_capacity_bit: int | None
    compute_capacity_cycle_per_s: float | None


@dataclass(frozen=True, slots=True)
class CloudConfig:
    node_id: str
    stored_service_ids: tuple[int, ...]
    shared_upload_capacity_bit_per_s: float | None
    shared_cpu_capacity_cycle_per_s: float | None


@dataclass(frozen=True)
class NetworkTopology:
    """不可变初始节点集合；文档属性返回副本，不能覆盖运行中位置。"""
    rsus: tuple[RSUConfig, ...]
    uavs: tuple[UAVConfig, ...]
    cloud: CloudConfig
    initial_cache_by_node: object
    zipf_cache_nodes: tuple[str, ...]
    service_sizes_bit: object
    bandwidth_hz_by_node: object
    noise_power_w_by_node: object
    vehicle_transmit_power_w: object
    energy_j_per_meter_by_node: object
    energy_reference_j_by_node: object
    cache_reference_times_s_by_node: object
    minimum_separation_m: float | None
    bounds_xy_m: tuple
    sumo_shift_xy_m: tuple[float, float]
    step_length_s: float
    missing_parameters: tuple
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

    @cached_property
    def topology_id(self):
        """保持既有初始拓扑的规范序列化格式及身份。"""
        document = self.document
        coordinate = document['coordinate_system']
        semantics = {
            'coordinate_system': {key: coordinate[key] for key in ('unit', 'frame')},
            'bounds': self.bounds_xy_m,
            'rsus': [dict(asdict(node), fixed_position=True, kind='rsu') for node in self.rsus],
            'uavs': [dict(asdict(node), fixed_position=True, kind='uav') for node in self.uavs],
            'cloud': dict(asdict(self.cloud), kind='cloud'),
            'cache': {node: dict(vector) for node, vector in self.initial_cache_by_node.items()},
            'sizes': dict(self.service_sizes_bit),
            'bandwidth': dict(self.bandwidth_hz_by_node),
            'noise': dict(self.noise_power_w_by_node),
            'power': dict(self.vehicle_transmit_power_w) if isinstance(self.vehicle_transmit_power_w, MappingProxyType)
                     else self.vehicle_transmit_power_w,
            'energy': dict(self.energy_j_per_meter_by_node),
            'energy_ref': dict(self.energy_reference_j_by_node),
            'cache_ref': dict(self.cache_reference_times_s_by_node),
        }
        return hashlib.sha256(json.dumps(semantics, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def __deepcopy__(self, memo):
        return self

    def require_complete(self):
        if self.missing_parameters:
            raise TopologyConfigurationError('\n'.join(self.missing_parameters))
        return self


def load_topology(project_root, config_path=DEFAULT_PROJECT_CONFIG, *,
                  service_sizes_bit, service_ids, configuration=None, require_complete=False):
    """缺失资源保留None并报告；非法值/几何/ID始终拒绝，不用默认值掩盖。"""
    service_ids = tuple(service_ids)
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
    if not isinstance(document.get('scenario_name'), str) or not document['scenario_name'].strip():
        fail('scenario_name', '场景名称不能为空')

    def point_xy(value, field):
        if (not isinstance(value, list) or len(value) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)):
            raise TopologyConfigurationError(f'{field} 必须是两个有限坐标')
        return tuple(map(float, value))

    # 场景边界和 SUMO 平移量统一使用米，不能从车辆轨迹的极值估算。
    area = coordinate.get('bounds_xy_m')
    if not isinstance(area, list) or len(area) != 2:
        raise TopologyConfigurationError('bounds_xy_m 必须包含左下角和右上角')
    bounds = tuple(point_xy(p, 'bounds_xy_m') for p in area)
    if any(lo >= hi for lo, hi in zip(*bounds)):
        fail('bounds_xy_m', '场景上界必须大于下界')
    shift = point_xy(coordinate.get('sumo_shift_xy_m'), 'sumo_shift_xy_m')
    step = document.get('step_length_s')
    if type(step) not in (int, float) or not math.isfinite(step) or step <= 0:
        fail('step_length_s', '基础时隙长度必须是有限正数')
    sizes = {int(f): value for f, value in service_sizes_bit.items()}
    if set(sizes) != set(service_ids) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in sizes.values()):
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
                    if (not isinstance(services, list) or any(isinstance(f, bool) or not isinstance(f, int) or f not in service_ids for f in services)
                        or len(set(services)) != len(services)):
                        fail(label+'.initial_cache.service_ids', 'must be unique service IDs from 1..10; an explicit empty list is allowed')
                    else:
                        initial[identifier] = {f: int(f in services) for f in service_ids}
            if kind == 'rsu':
                field = label+'.communication.coverage_radius_m'
                radius = number(communication.get('coverage_radius_m'), field)
                if radius is None:
                    fail(field, 'a positive coverage radius is required')
                elif rsus and radius != rsus[0].communication_radius_m:
                    fail(field, 'active RSUs must share the same configured coverage radius')
                else:
                    rsus.append(RSUConfig(identifier, identifier.partition(':')[2], xy, float(radius), capacity, compute))
            else:
                height = number(position.get('z_m'), label+'.position.z_m')
                maximum_range = number(communication.get('max_3d_distance_m'), label+'.communication.max_3d_distance_m')
                if height is not None and maximum_range is not None and maximum_range <= height:
                    fail(label+'.communication.max_3d_distance_m', 'must exceed fixed flight altitude')
                speed = number(node.get('mobility', {}).get('maximum_horizontal_speed_m_per_s'), label+'.mobility.maximum_horizontal_speed_m_per_s')
                energy[identifier] = number(node.get('energy', {}).get('movement_j_per_meter'), label+'.energy.movement_j_per_meter')
                energy_ref[identifier] = number(node.get('energy', {}).get('reference_energy_j'), label+'.energy.reference_energy_j')
                uavs.append(UAVConfig(identifier, identifier.partition(':')[2], xy, height, maximum_range,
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
        cloud = CloudConfig(node['id'], service_ids,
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
    for n, vector in initial.items():
        if capacities[n] is not None and sum(sizes[f]*vector[f] for f in service_ids) > capacities[n]:
            raise TopologyConfigurationError(initial_labels[n]+': selected services exceed cache capacity')
    topology = NetworkTopology(
        rsus=tuple(rsus), uavs=tuple(uavs), cloud=cloud,
        initial_cache_by_node=MappingProxyType({n: MappingProxyType(dict(v)) for n, v in initial.items()}),
        zipf_cache_nodes=tuple(n for n, plan in plans.items() if plan['strategy'] == 'zipf_knapsack'),
        service_sizes_bit=MappingProxyType(sizes),
        bandwidth_hz_by_node=MappingProxyType(bandwidth),
        noise_power_w_by_node=MappingProxyType(noise),
        vehicle_transmit_power_w=MappingProxyType(power) if isinstance(power, dict) else power,
        energy_j_per_meter_by_node=MappingProxyType(energy),
        energy_reference_j_by_node=MappingProxyType(energy_ref),
        cache_reference_times_s_by_node=MappingProxyType(cache_ref),
        minimum_separation_m=separation,
        bounds_xy_m=bounds,
        sumo_shift_xy_m=shift,
        step_length_s=float(step),
        missing_parameters=tuple(dict.fromkeys(missing)),
        serialized_document=json.dumps(document, ensure_ascii=False),
    )
    return topology.require_complete() if require_complete else topology
