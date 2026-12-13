"""模型2基础环境及逐时隙轨迹回放。

负责场景加载、逐时隙车辆状态、节点状态、受验证的缓存事件、任务生成及几何覆盖。
缓存动作选择、通信速率、卸载优化和UAV目标控制由外部算法模块负责。
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Deque, Iterable, Mapping, Sequence

from core.geometry import interval_separation_is_safe
from network.network_topology import CloudConfig, NetworkTopology, RSUConfig, UAVConfig
from simulation import EnvironmentConfigurationError
from simulation.cache_manager import CacheManager, CacheSnapshot
from simulation.trajectory_replay import (
    A1TrajectoryReplay, Grid3TrajectoryReplay, HISTORY_WINDOW_SAMPLES, ObservationWindowReplay, TrajectoryDataError, VehicleState,
)
from simulation.request_prewarm import HISTORY_SOURCE, generate_request_history
from simulation.task_generation import Task, TaskGenerator
from simulation.rsu_service_popularity import (
    NEAREST_COVERED_RSU, VERIFIED_ASSOCIATION_ONLY, RSUPopularitySnapshot, RSUServicePopularity,
    UAVRegionalDemand,
)


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Required scenario file not found: {path}")
    with path.open("r", encoding="utf-8-sig") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise EnvironmentConfigurationError(f"Expected a JSON object in {path}")
    return payload


def _finite_number(value: object, field: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise EnvironmentConfigurationError(f"{field} must be numeric") from error
    if not math.isfinite(number):
        raise EnvironmentConfigurationError(f"{field} must be finite")
    return number


def _optional_positive_float(value: object, field: str) -> float | None:
    if value is None:
        return None
    number = _finite_number(value, field)
    if number <= 0:
        raise EnvironmentConfigurationError(f"{field} must be positive")
    return number


@dataclass(frozen=True, slots=True)
class RSUState(RSUConfig):
    fixed_position: bool = True
    kind: str = "rsu"


@dataclass(frozen=True, slots=True)
class UAVState(UAVConfig):
    fixed_position: bool = True
    kind: str = "uav"

    @property
    def position_xyz_m(self) -> tuple[float, float, float] | None:
        if self.fixed_altitude_m is None:
            return None
        return (*self.position_xy_m, self.fixed_altitude_m)


@dataclass(frozen=True, slots=True)
class CloudState(CloudConfig):
    kind: str = "cloud"


EdgeNodeState = RSUState | UAVState


@dataclass(frozen=True, slots=True)
class PositionSample:
    slot: int
    time_s: float
    x_m: float | None
    y_m: float | None

    @property
    def valid(self) -> bool:
        return (
            self.x_m is not None
            and self.y_m is not None
            and math.isfinite(self.x_m)
            and math.isfinite(self.y_m)
        )


@dataclass(frozen=True, slots=True)
class CoordinateAnomaly:
    vehicle_id: str
    slot: int
    time_s: float
    detail: str


@dataclass(frozen=True, slots=True)
class VehicleReachability:
    vehicle_id: str
    reachable_edge_node_ids: tuple[str, ...]
    unknown_edge_node_ids: tuple[str, ...]
    distances_m: Mapping[str, float | None]
    within_coverage: Mapping[str, bool | None]

    @property
    def complete(self) -> bool:
        return not self.unknown_edge_node_ids


@dataclass(frozen=True, slots=True)
class EnvironmentSlot:
    slot: int
    source_time_s: float
    active_vehicle_ids: tuple[str, ...]
    vehicles: Mapping[str, VehicleState]
    entered_vehicle_ids: tuple[str, ...]
    departed_vehicle_ids: tuple[str, ...]
    tasks: tuple[Task, ...]
    rsus: tuple[RSUState, ...]
    uavs: tuple[UAVState, ...]
    cloud: CloudState
    cache_state: Mapping[str, CacheSnapshot]
    reachability_by_vehicle: Mapping[str, VehicleReachability]
    position_history_by_vehicle: Mapping[str, tuple[PositionSample, ...]]
    history_eligible_vehicle_ids: tuple[str, ...]
    coordinate_anomalies: tuple[CoordinateAnomaly, ...]
    region_bounds_xy_m: tuple[tuple[float, float], tuple[float, float]]
    topology_id: str | None = None
    rsu_popularity: RSUPopularitySnapshot | None = None
    uav_rsu_demand: Mapping[str, UAVRegionalDemand] | None = None
    coordinate_frame: str = 'model2_xy_m'
    coordinate_unit: str = 'm'
    uav_position_version_slot: int = 0

    def edge_view(self, node_id, tasks):
        """通信和 CPU 局部评价共用同一节点及其当前任务，保留任务顺序。"""
        tasks = tuple(tasks)
        rsus = tuple(node for node in self.rsus if node.node_id == node_id)
        uavs = tuple(node for node in self.uavs if node.node_id == node_id)
        if len(rsus) + len(uavs) != 1:
            raise EnvironmentConfigurationError(f"无法唯一确定边缘节点 {node_id}")
        return replace(self, rsus=rsus, uavs=uavs, tasks=tasks,
                       active_vehicle_ids=tuple(task.vehicle_id for task in tasks))


class VehicleManager:
    """维护当前活动集合及仅含过去和当前样本的位置窗口。"""

    def __init__(self, history_limit: int = HISTORY_WINDOW_SAMPLES) -> None:
        if history_limit <= 0:
            raise ValueError("history_limit must be positive")
        self.history_limit = history_limit
        self._previous_ids: set[str] = set()
        self._history: dict[str, Deque[PositionSample]] = {}

    def seed_history(self, observations):
        """只预置轨迹历史，首正式槽仍按本回合报告车辆进入。"""
        for slot, time_s, states in observations:
            if slot > 0:
                raise TrajectoryDataError("Seeded history must precede the first episode slot")
            self.update(slot, float(time_s), states)
        self._previous_ids.clear()

    def update(
        self, slot: int, time_s: float, states: Iterable[VehicleState]
    ) -> tuple[
        dict[str, VehicleState],
        tuple[str, ...],
        tuple[str, ...],
        dict[str, tuple[PositionSample, ...]],
        tuple[str, ...],
    ]:
        current: dict[str, VehicleState] = {}
        for state in states:
            if state.slot != slot or state.time_s != time_s:
                raise TrajectoryDataError(f"Vehicle state timing differs for {state.vehicle_id!r} at slot {slot}")
            if state.vehicle_id in current:
                raise TrajectoryDataError(f"Duplicate active vehicle ID {state.vehicle_id!r} at slot {slot}")
            current[state.vehicle_id] = state
        current_ids = set(current)
        entered = tuple(sorted(current_ids - self._previous_ids))
        departed = tuple(sorted(self._previous_ids - current_ids))
        for vehicle_id in self._history.keys() - current_ids:
            self._history.pop(vehicle_id, None)
        ordered_ids = sorted(current_ids)
        for vehicle_id in ordered_ids:
            history = self._history.setdefault(vehicle_id, deque(maxlen=self.history_limit))
            if history and (history[-1].slot + 1 != slot or history[-1].time_s + 1 != time_s):
                history.clear()
            state = current[vehicle_id]
            history.append(PositionSample(slot, time_s, state.x_m, state.y_m))
        self._previous_ids = current_ids

        histories = {vehicle_id: tuple(self._history[vehicle_id]) for vehicle_id in ordered_ids}
        eligible = tuple(
            vehicle_id
            for vehicle_id, samples in histories.items()
            if len(samples) == self.history_limit
            and all(sample.valid for sample in samples)
            and all(
                samples[index].slot + 1 == samples[index + 1].slot
                for index in range(len(samples) - 1)
            )
        )
        return current, entered, departed, histories, eligible


def calculate_vehicle_reachability(
    vehicle: VehicleState,
    edge_nodes: Sequence[EdgeNodeState],
    *,
    link_geometry_cache=None,
    vehicle_antenna_height_m=0.,
) -> VehicleReachability:
    """返回全部已知几何链路，未知输入不能当作超出范围。"""

    distances: dict[str, float | None] = {}
    covered: dict[str, bool | None] = {}
    position = vehicle.position_xy_m
    reachable: list[str] = []
    unknown: list[str] = []
    for node in edge_nodes:
        cache_key = (position, node, vehicle_antenna_height_m) if link_geometry_cache is not None else None
        if cache_key is not None and cache_key in link_geometry_cache:
            distance, is_covered = link_geometry_cache[cache_key]
        elif position is None:
            distance: float | None = None
            is_covered: bool | None = None
        elif isinstance(node, RSUState):
            distance = math.hypot(position[0] - node.position_xy_m[0], position[1] - node.position_xy_m[1])
            is_covered = distance <= node.communication_radius_m
        else:
            # 基线使用地面高度，城市候选使用车辆天线高度。
            position_xyz = node.position_xyz_m
            distance = math.dist((*position, vehicle_antenna_height_m), position_xyz) if position_xyz is not None else None
            maximum_range = node.max_3d_communication_distance_m
            is_covered = distance <= maximum_range if distance is not None and maximum_range is not None else None
        if cache_key is not None:
            link_geometry_cache[cache_key] = distance, is_covered
        distances[node.node_id] = distance
        covered[node.node_id] = is_covered
        if is_covered is True:
            reachable.append(node.node_id)
        elif is_covered is None:
            unknown.append(node.node_id)
    return VehicleReachability(
        vehicle_id=vehicle.vehicle_id,
        reachable_edge_node_ids=tuple(reachable),
        unknown_edge_node_ids=tuple(unknown),
        distances_m=MappingProxyType(distances),
        within_coverage=MappingProxyType(covered),
    )


def initial_runtime_nodes(topology: NetworkTopology) -> tuple[tuple[RSUState, ...], tuple[UAVState, ...], CloudState]:
    """从已装配的拓扑生成回合起点的节点状态。"""
    rsus = tuple(RSUState(**asdict(node)) for node in topology.rsus)
    uavs = tuple(UAVState(**asdict(node)) for node in topology.uavs)
    return rsus, uavs, CloudState(**asdict(topology.cloud))


class Model2Environment:
    """逐秒回放轨迹，首槽加载给定节点和初始缓存。"""

    def __init__(
        self,
        *,
        reader: A1TrajectoryReplay | Grid3TrajectoryReplay | ObservationWindowReplay,
        task_generator: TaskGenerator | None,
        rsus: Sequence[RSUState],
        uavs: Sequence[UAVState],
        cloud: CloudState,
        cache_manager: CacheManager,
        region_bounds_xy_m: tuple[tuple[float, float], tuple[float, float]],
        source_dataset_status: str,
        topology=None,
        popularity_window_slots: int | None = None,
        rsu_request_association_strategy: str = VERIFIED_ASSOCIATION_ONLY,
        rsu_association_provider: Callable[[EnvironmentSlot], Mapping[str, str | None]] | None = None,
        frozen_task_source=None,
        urban_propagation=None,
        request_history=(),
        request_history_source=None,
    ) -> None:
        if (task_generator is None) == (frozen_task_source is None):
            raise EnvironmentConfigurationError('Configure exactly one current task source')
        self.topology = topology
        self.topology_id = topology.topology_id if topology is not None else None
        coordinates = topology.document['coordinate_system'] if topology is not None else {}
        self.coordinate_frame = coordinates.get('frame', 'model2_xy_m')
        self.coordinate_unit = coordinates.get('unit', 'm')
        self.node_index_by_id = (topology.node_index_by_id if topology is not None else
                                 MappingProxyType({n.node_id: i for i, n in enumerate((*rsus, *uavs, cloud))}))
        self.edge_index_by_id = (topology.edge_index_by_id if topology is not None else
                                 MappingProxyType({n.node_id: i for i, n in enumerate((*rsus, *uavs))}))
        self._reader = reader
        self._task_generator = task_generator
        self._frozen_task_source = frozen_task_source
        self.urban_propagation = urban_propagation
        self._vehicle_manager = VehicleManager()
        self.preloaded_history_slots = reader.history_slots if isinstance(reader, ObservationWindowReplay) else 0
        if self.preloaded_history_slots:
            self._vehicle_manager.seed_history(reader.read_history())
        self.rsus = tuple(rsus)
        self.uavs = tuple(uavs)
        self.edge_nodes: tuple[EdgeNodeState, ...] = (*self.rsus, *self.uavs)
        self.cloud = cloud
        self._cache_manager = cache_manager
        self.region_bounds_xy_m = region_bounds_xy_m
        self.source_dataset_status = source_dataset_status
        self.step_length_s = reader.step_length_s
        self._rsu_popularity = RSUServicePopularity(
            popularity_window_slots, self.step_length_s, strategy=rsu_request_association_strategy)
        if request_history or request_history_source is not None:
            self._rsu_popularity.seed_history(request_history, reader.start_time_s, self.rsus,
                                              source=request_history_source)
        if rsu_request_association_strategy == NEAREST_COVERED_RSU and rsu_association_provider is not None:
            raise EnvironmentConfigurationError('Nearest covered RSU statistics cannot use an external provider')
        self._rsu_association_provider = rsu_association_provider
        self.num_slots = reader.num_slots
        self.current_slot = 0
        self._last_motion_slot = 0
        self._closed = False

    @property
    def rsu_popularity_metadata(self):
        """实际配置与基础时隙共同决定统计窗口的物理时长。"""
        return self._rsu_popularity.configuration_metadata(len(self.rsus))

    @classmethod
    def from_sources(cls, *, reader, topology, **settings):
        """用同一拓扑装配节点、初始缓存与回放范围，数据来源由调用方显式指定。"""
        rsus, uavs, cloud = initial_runtime_nodes(topology)
        manager = CacheManager((*rsus, *uavs), initial_cache_by_node=topology.initial_cache_by_node,
                               service_sizes_bit=topology.service_sizes_bit)
        return cls(reader=reader, topology=topology, rsus=rsus, uavs=uavs, cloud=cloud,
                   cache_manager=manager, region_bounds_xy_m=topology.bounds_xy_m, **settings)

    @classmethod
    def from_project(
        cls,
        project_root: str | Path,
        *,
        seed: int = 0,
        scenario_name: str = "scenario_A_3x3",
        traffic_name: str = "A1_10h",
        topology: NetworkTopology,
        observation_window_time_s: tuple[int, int] | None = None,
        history_split_start_time_s: int | None = None,
        popularity_window_slots: int | None = None,
        rsu_request_association_strategy: str = VERIFIED_ASSOCIATION_ONLY,
        rsu_association_provider: Callable[[EnvironmentSlot], Mapping[str, str | None]] | None = None,
        frozen_task_source=None,
        urban_propagation=None,
        request_history=(),
        request_prewarm_identity=None,
    ) -> "Model2Environment":
        """Historical A1 replay only. Formal Grid3 uses from_sources via grid3_episode_environment."""
        root = Path(project_root).resolve()
        if request_history and (history_split_start_time_s is None or request_history[0][0] < history_split_start_time_s):
            raise EnvironmentConfigurationError('需求预热必须位于本回合所在的既有数据划分')
        scenario_root = root / "data" / "sumo" / scenario_name
        traffic_root = scenario_root / "traffic" / traffic_name
        metadata = _read_json(traffic_root / "run_metadata.json")

        try:
            step_length_s = topology.step_length_s
            start_time_s = metadata["observation_time_start_s"]
            end_time_s = metadata["observation_time_end_s"]
            observation_count = metadata["observation_timestamp_count"]
            metadata_step = _finite_number(metadata["step_length_s"], "run_metadata.step_length_s")
        except (KeyError, TypeError, ValueError) as error:
            raise EnvironmentConfigurationError("A1/scenario metadata is missing required timing fields") from error
        if not math.isclose(step_length_s, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise EnvironmentConfigurationError("A1_10h replay requires the configured 1-second base slot")
        if (any(type(value) is not int for value in (start_time_s, end_time_s, observation_count))
            or not math.isclose(metadata_step, step_length_s, rel_tol=0.0, abs_tol=1e-12)):
            raise EnvironmentConfigurationError("A1 observation timing must match the declared base slot and integer range")
        if topology.document['scenario_name'] != scenario_name:
            raise EnvironmentConfigurationError('Topology scenario mismatch')
        def open_trajectory():
            return A1TrajectoryReplay(
                traffic_root / "trajectories" / "vehicle_trajectories_10h.csv",
                traffic_root / "statistics" / "vehicle_count_per_second.csv",
                start_time_s=start_time_s, end_time_s=end_time_s,
                step_length_s=step_length_s, observation_timestamp_count=observation_count)

        reader = open_trajectory()
        try:
            history_source = None
            if request_prewarm_identity is not None:
                if (request_history or observation_window_time_s is None or history_split_start_time_s is None
                        or rsu_request_association_strategy != NEAREST_COVERED_RSU):
                    raise EnvironmentConfigurationError('合成预热需独立配置同一划分内的回合和最近覆盖RSU归属')
                history_reader = open_trajectory()
                try:
                    history_rsus, _, _ = initial_runtime_nodes(topology)
                    request_history = generate_request_history(history_reader, history_rsus, identity=request_prewarm_identity,
                        split_start_s=history_split_start_time_s, episode_start_s=observation_window_time_s[0],
                        window_slots=popularity_window_slots, calculate_reachability=calculate_vehicle_reachability)
                finally:
                    history_reader.close()
                history_source = HISTORY_SOURCE
            task_generator = (TaskGenerator(seed=seed, slot_duration_s=step_length_s)
                              if frozen_task_source is None else None)
            if observation_window_time_s is not None:
                reader = ObservationWindowReplay(reader, *observation_window_time_s,
                                                 history_split_start_time_s=history_split_start_time_s)
            elif history_split_start_time_s is not None:
                raise EnvironmentConfigurationError("Preloading history requires a declared observation window")
            formal_ready = metadata.get("formal_10h_ready_in_source_config")
            if formal_ready is False:
                status = "development_candidate (formal_10h_ready_in_source_config=false)"
            elif formal_ready is True:
                status = "formal_ready"
            else:
                status = "unknown"
            return cls.from_sources(
                reader=reader,
                task_generator=task_generator,
                source_dataset_status=status,
                topology=topology,
                popularity_window_slots=popularity_window_slots,
                rsu_request_association_strategy=rsu_request_association_strategy,
                rsu_association_provider=rsu_association_provider,
                frozen_task_source=frozen_task_source,
                urban_propagation=urban_propagation,
                request_history=request_history,
                request_history_source=history_source,
            )
        except BaseException:
            reader.close()
            raise

    def step(self) -> EnvironmentSlot:
        """推进一个基础时隙，返回仅含当前实际状态的快照。"""

        if self._closed:
            raise RuntimeError("Environment is closed")
        slot = self.current_slot + 1
        if slot > self.num_slots:
            raise StopIteration
        source_time_s, states = self._reader.read_slot(slot)
        vehicles, entered, departed, histories, eligible = self._vehicle_manager.update(
            slot, float(source_time_s), states
        )
        active_ids = tuple(histories)
        if self._frozen_task_source is None:
            tasks = tuple(self._task_generator.generate_slot_tasks(active_ids, slot))
        else:
            tasks = self._frozen_task_source.read_slot(slot, source_time_s, vehicles)
        reachability = {
            vehicle_id: calculate_vehicle_reachability(vehicles[vehicle_id], self.edge_nodes,
                vehicle_antenna_height_m=self.urban_propagation.vehicle_antenna_m if self.urban_propagation else 0.)
            for vehicle_id in active_ids
        }
        anomalies = tuple(
            CoordinateAnomaly(
                vehicle_id=vehicle_id,
                slot=slot,
                time_s=float(source_time_s),
                detail=vehicles[vehicle_id].coordinate_error or "invalid coordinate",
            )
            for vehicle_id in active_ids
            if vehicles[vehicle_id].position_xy_m is None
        )
        snapshot = EnvironmentSlot(
            slot=slot,
            source_time_s=float(source_time_s),
            active_vehicle_ids=active_ids,
            vehicles=MappingProxyType(dict(vehicles)),
            entered_vehicle_ids=entered,
            departed_vehicle_ids=departed,
            tasks=tasks,
            rsus=self.rsus,
            uavs=self.uavs,
            cloud=self.cloud,
            cache_state=self._cache_manager.snapshot(slot),
            reachability_by_vehicle=MappingProxyType(reachability),
            position_history_by_vehicle=MappingProxyType(dict(histories)),
            history_eligible_vehicle_ids=eligible,
            coordinate_anomalies=anomalies,
            region_bounds_xy_m=self.region_bounds_xy_m,
            topology_id=self.topology_id,
            coordinate_frame=self.coordinate_frame,
            coordinate_unit=self.coordinate_unit,
            uav_position_version_slot=self._last_motion_slot,
        )
        associations = (self._rsu_association_provider(snapshot)
                        if self._rsu_association_provider is not None else None)
        popularity = self._rsu_popularity.advance(snapshot, associations)
        self.current_slot = slot
        # 前瞻使用预测车辆坐标。未来 RSU 关联权重留给显式离线诊断。
        return replace(snapshot, rsu_popularity=popularity)

    def close(self) -> None:
        self._reader.close()
        if self._frozen_task_source is not None:
            self._frozen_task_source.close()
        self._closed = True

    def _require_current_cache(self, snapshot):
        if self._closed or snapshot.slot != self.current_slot:
            raise EnvironmentConfigurationError('Cache action must use the current open environment slot')
        if snapshot.cache_state != self._cache_manager.snapshot(snapshot.slot):
            raise EnvironmentConfigurationError('Stale pre-action cache snapshot')

    def preview_cache_event(self, snapshot: EnvironmentSlot, configurations):
        self._require_current_cache(snapshot)
        candidate, added = self._cache_manager.preview_event(snapshot.slot, configurations)
        return replace(snapshot, cache_state=candidate), added

    def apply_cache_event(self, snapshot: EnvironmentSlot, configurations):
        """返回当前同槽的新有效缓存快照及新增bit数。"""
        self._require_current_cache(snapshot)
        added = self._cache_manager.apply_event(snapshot.slot, configurations)
        return replace(snapshot, cache_state=self._cache_manager.snapshot(snapshot.slot)), added

    @property
    def cache_service_sizes_bit(self):
        return self._cache_manager.service_sizes_bit

    def commit_uav_motion(self, current_snapshot: EnvironmentSlot, next_positions):
        """当前槽卸载及奖励结算后，提交受验证的t到t+1运动端点。
        
        传入快照保持实际t状态；下一次step按已提交位置重算可达性，不改动原轨迹。
        """
        if self._closed or current_snapshot.slot != self.current_slot or self.current_slot >= self.num_slots or self._last_motion_slot == self.current_slot:
            raise EnvironmentConfigurationError('UAV motion requires one current nonterminal interval')
        if tuple(current_snapshot.uavs) != tuple(self.uavs) or set(next_positions) != {u.node_id for u in self.uavs}:
            raise EnvironmentConfigurationError('Stale/incomplete current UAV motion state')
        updated = []
        for u in self.uavs:
            point = tuple(next_positions[u.node_id])
            speed = _optional_positive_float(u.max_horizontal_speed_m_per_s, f'{u.node_id}.Vmax')
            if speed is None or len(point) != 2 or any(not math.isfinite(float(v)) for v in point):
                raise EnvironmentConfigurationError('UAV speed or endpoint coordinates unavailable')
            if math.dist(point, u.position_xy_m) > speed*self.step_length_s + 1e-9:
                raise EnvironmentConfigurationError('UAV endpoint exceeds maximum interval displacement')
            if any(not self.region_bounds_xy_m[0][i] <= point[i] <= self.region_bounds_xy_m[1][i] for i in (0,1)):
                raise EnvironmentConfigurationError('UAV endpoint outside flight bounds')
            if self.urban_propagation is not None:
                from network.urban_propagation import flight_segment_blocked
                if flight_segment_blocked(u.position_xy_m, point, self.urban_propagation.flight_boxes(u.fixed_altitude_m)):
                    raise EnvironmentConfigurationError('UAV 连续飞行区间进入建筑净空区')
            updated.append(replace(u, position_xy_m=point, fixed_position=False))

        current_positions = {u.node_id: u.position_xy_m for u in self.uavs}
        for i, a in enumerate(updated):
            for b in updated[i+1:]:
                if a.minimum_horizontal_separation_m is None or b.minimum_horizontal_separation_m is None:
                    raise EnvironmentConfigurationError('Minimum UAV separation is unavailable')
                minimum = max(a.minimum_horizontal_separation_m, b.minimum_horizontal_separation_m)
                if not interval_separation_is_safe(current_positions[a.node_id], a.position_xy_m,
                                                   current_positions[b.node_id], b.position_xy_m, minimum):
                    raise EnvironmentConfigurationError('Unsafe joint UAV flight interval')
        self.uavs = tuple(updated)
        self.edge_nodes = (*self.rsus, *self.uavs)
        self._last_motion_slot = self.current_slot

    def __enter__(self) -> "Model2Environment":
        if self._closed:
            raise RuntimeError("Environment is closed")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()
