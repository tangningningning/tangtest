"""模型2基础环境及严格因果的A1_10h回放。

负责场景加载、逐时隙车辆状态、节点状态、受验证的缓存事件、任务生成及几何覆盖。
缓存动作选择、通信速率、卸载优化和UAV目标控制由外部算法模块负责。
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
import csv
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Deque, Iterable, Mapping, Sequence

from simulation.request_prewarm import HISTORY_SOURCE, generate_request_history
from simulation.task_generation import TASK_TYPES, Task, TaskGenerator
from simulation.rsu_service_popularity import (
    NEAREST_COVERED_RSU, VERIFIED_ASSOCIATION_ONLY, RSUPopularitySnapshot, RSUServicePopularity,
    UAVRegionalDemand,
)


HISTORY_WINDOW_SAMPLES = 32


class EnvironmentConfigurationError(ValueError):
    """场景输入缺失或内部不一致。"""


class TrajectoryDataError(ValueError):
    """A1时间切片无法与观察时隙对齐。"""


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


def _optional_nonnegative_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    number = _finite_number(value, field)
    if number < 0 or not number.is_integer():
        raise EnvironmentConfigurationError(f"{field} must be a nonnegative integer")
    return int(number)


def _load_position(
    entry: Mapping[str, object],
    *,
    shift_xy_m: Sequence[object],
    label: str,
) -> tuple[float, float]:
    if len(shift_xy_m) != 2:
        raise EnvironmentConfigurationError(f"{label} coordinate shift must have two values")
    if entry.get("model2_x_m") is not None and entry.get("model2_y_m") is not None:
        return (
            _finite_number(entry["model2_x_m"], f"{label}.model2_x_m"),
            _finite_number(entry["model2_y_m"], f"{label}.model2_y_m"),
        )
    return (
        _finite_number(entry.get("x_m"), f"{label}.x_m")
        + _finite_number(shift_xy_m[0], f"{label}.shift_x_m"),
        _finite_number(entry.get("y_m"), f"{label}.y_m")
        + _finite_number(shift_xy_m[1], f"{label}.shift_y_m"),
    )


def _normalise_service_map(
    values: Mapping[object, object], *, field: str, allow_bool: bool
) -> dict[int, int]:
    normalised: dict[int, int] = {}
    for raw_service, raw_value in values.items():
        try:
            service = int(raw_service)
        except (TypeError, ValueError) as error:
            raise EnvironmentConfigurationError(f"{field} has a non-integer service ID") from error
        if service in normalised:
            raise EnvironmentConfigurationError(f"{field} contains duplicate service IDs")
        if isinstance(raw_value, bool) and not allow_bool:
            raise EnvironmentConfigurationError(f"{field}[{service}] must be numeric")
        try:
            value = int(raw_value)  # type: ignore[arg-type]
            exact = float(raw_value) == value  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise EnvironmentConfigurationError(f"{field}[{service}] must be an integer") from error
        if not exact:
            raise EnvironmentConfigurationError(f"{field}[{service}] must be an integer")
        normalised[service] = value
    return normalised


@dataclass(frozen=True, slots=True)
class RSUState:
    node_id: str
    source_id: str
    position_xy_m: tuple[float, float]
    communication_radius_m: float
    cache_capacity_bit: int | None
    compute_capacity_cycle_per_s: float | None
    fixed_position: bool = True
    kind: str = "rsu"


@dataclass(frozen=True, slots=True)
class UAVState:
    node_id: str
    source_id: str
    position_xy_m: tuple[float, float]
    fixed_altitude_m: float | None
    max_3d_communication_distance_m: float | None
    max_horizontal_speed_m_per_s: float | None
    minimum_horizontal_separation_m: float | None
    cache_capacity_bit: int | None
    compute_capacity_cycle_per_s: float | None
    fixed_position: bool = True
    kind: str = "uav"

    @property
    def position_xyz_m(self) -> tuple[float, float, float] | None:
        if self.fixed_altitude_m is None:
            return None
        return (*self.position_xy_m, self.fixed_altitude_m)


@dataclass(frozen=True, slots=True)
class CloudState:
    node_id: str
    stored_service_ids: tuple[int, ...]
    shared_upload_capacity_bit_per_s: float | None
    shared_cpu_capacity_cycle_per_s: float | None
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
class VehicleState:
    vehicle_id: str
    slot: int
    time_s: float
    x_m: float | None
    y_m: float | None
    speed_m_per_s: float | None
    coordinate_error: str | None

    @property
    def position_xy_m(self) -> tuple[float, float] | None:
        if self.x_m is None or self.y_m is None:
            return None
        if not math.isfinite(self.x_m) or not math.isfinite(self.y_m):
            return None
        return (self.x_m, self.y_m)


@dataclass(frozen=True, slots=True)
class CoordinateAnomaly:
    vehicle_id: str
    slot: int
    time_s: float
    detail: str


@dataclass(frozen=True, slots=True)
class CacheSnapshot:
    node_id: str
    service_instances: Mapping[int, int] | None
    capacity_bit: int | None
    used_capacity_bit: int | None
    capacity_feasible: bool | None
    initialized_at_slot: int
    applies_to_slot: int
    status: str
    missing_parameters: tuple[str, ...]
    # 首次配置为版本 0，之后用最近全局缓存事件的实际时隙标识版本。
    version_slot: int = 0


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


def _csv_file_identity(path):
    info = path.stat()
    return path, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


@lru_cache(maxsize=4)
def _csv_time_offsets(identity):
    """只保存每个有记录时间的首行偏移，按文件身份在进程内复用。"""
    path = identity[0]
    times, offsets = [], []
    with path.open("rb") as stream:
        header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
        time_column = header.index("time")
        records = csv.reader((line.decode("utf-8") for line in stream), strict=True)
        offset = stream.tell()
        for record in records:
            if record:
                if len(record) != len(header):
                    raise TrajectoryDataError(f"A1 CSV record width differs from the header: {path}")
                time_s = A1TrajectoryReplay._parse_integer(record[time_column], "csv.time")
                if not times or time_s > times[-1]:
                    times.append(time_s)
                    offsets.append(offset)
                elif time_s < times[-1]:
                    raise TrajectoryDataError(f"A1 CSV timestamps are out of order: {path}")
            offset = stream.tell()
    if _csv_file_identity(path) != identity:
        raise TrajectoryDataError(f"A1 CSV changed while building its time index: {path}")
    return tuple(times), (*offsets, offset)


class A1TrajectoryReplay:
    """逐次读取当前A1观察槽，不暴露未来轨迹行。"""

    REQUIRED_TRAJECTORY_FIELDS = (
        "time",
        "vehicle_id",
        "x_model2",
        "y_model2",
        "speed",
    )
    REQUIRED_COUNT_FIELDS = ("time", "active_vehicle_count")

    def __init__(
        self,
        trajectory_path: Path,
        vehicle_count_path: Path,
        *,
        start_time_s: int,
        end_time_s: int,
        step_length_s: float,
        observation_timestamp_count: int,
    ) -> None:
        if not math.isfinite(step_length_s) or step_length_s <= 0:
            raise EnvironmentConfigurationError("step_length_s must be finite and positive")
        if not float(step_length_s).is_integer():
            raise EnvironmentConfigurationError("A1 replay requires integer-second timestamps")
        if observation_timestamp_count <= 0:
            raise EnvironmentConfigurationError("observation_timestamp_count must be positive")
        expected_end = start_time_s + observation_timestamp_count * int(step_length_s) - int(step_length_s)
        if end_time_s != expected_end:
            raise EnvironmentConfigurationError(
                "A1 observation start/end/count do not align to the configured base step"
            )

        self.start_time_s = start_time_s
        self.end_time_s = end_time_s
        self.step_length_s = float(step_length_s)
        self.num_slots = observation_timestamp_count
        self._next_slot = 1
        self._paths = (trajectory_path.resolve(), vehicle_count_path.resolve())
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"A1 trajectory file not found: {trajectory_path}")
        if not vehicle_count_path.is_file():
            raise FileNotFoundError(f"A1 per-slot vehicle count file not found: {vehicle_count_path}")
        self._trajectory_stream = trajectory_path.open("r", encoding="utf-8-sig", newline="")
        try:
            self._count_stream = vehicle_count_path.open("r", encoding="utf-8-sig", newline="")
        except Exception:
            self._trajectory_stream.close()
            raise
        self._trajectory_reader = csv.DictReader(self._trajectory_stream, strict=True)
        self._count_reader = csv.DictReader(self._count_stream, strict=True)
        self._pending_trajectory = self._pending_count = None

        # 仅跳过已知观察期前的车辆计数行；预热期轨迹行及
        # 车辆ID不向环境暴露。
        try:
            for reader, required, path in (
                (self._trajectory_reader, self.REQUIRED_TRAJECTORY_FIELDS, trajectory_path),
                (self._count_reader, self.REQUIRED_COUNT_FIELDS, vehicle_count_path),
            ):
                columns = reader.fieldnames or ()
                if not set(required).issubset(columns) or len(set(columns)) != len(columns):
                    raise TrajectoryDataError(f"A1 CSV has missing or duplicate columns: {path}")
            for expected_time in range(1, start_time_s):
                row = self._next_record(self._count_reader)
                if row is None:
                    raise TrajectoryDataError("A1 count file ends before the observation window")
                if self._parse_integer(row.get("time"), "vehicle_count.time") != expected_time:
                    raise TrajectoryDataError("A1 count timeline is not contiguous before observation start")
        except Exception:
            self.close()
            raise

    def seek_slot(self, slot):
        """将新窗口定位至指定源槽，随后仍按原读取器校验车辆记录。"""
        if type(slot) is not int or self._next_slot != 1 or not 1 <= slot <= self.num_slots:
            raise TrajectoryDataError("Only a fresh A1 replay can seek to a declared slot")
        if slot == 1:
            return
        time_s = self.start_time_s + (slot - 1) * int(self.step_length_s)
        def position_reader(stream, reader, path, *, exact=False):
            times, offsets = _csv_time_offsets(_csv_file_identity(path))
            index = bisect_left(times, time_s)
            if exact and (index == len(times) or times[index] != time_s):
                raise TrajectoryDataError(f"A1 count file is missing requested source time {time_s}")
            stream.seek(offsets[index])
            return csv.DictReader(stream, fieldnames=reader.fieldnames, strict=True)

        self._trajectory_reader = position_reader(self._trajectory_stream, self._trajectory_reader, self._paths[0])
        self._count_reader = position_reader(self._count_stream, self._count_reader, self._paths[1], exact=True)
        self._next_slot = slot

    @staticmethod
    def _next_record(reader):
        try:
            row = next(reader, None)
        except csv.Error as error:
            raise TrajectoryDataError(f"Malformed A1 CSV record at line {reader.line_num}") from error
        if row is not None and (None in row or any(value is None for value in row.values())):
            raise TrajectoryDataError(f"Incomplete or extra A1 CSV fields at line {reader.line_num}")
        return row

    @staticmethod
    def _parse_integer(value: object, field: str) -> int:
        try:
            number = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise TrajectoryDataError(f"{field} is not numeric: {value!r}") from error
        if not math.isfinite(number) or not number.is_integer():
            raise TrajectoryDataError(f"{field} must be a finite integer: {value!r}")
        return int(number)

    @staticmethod
    def _coordinate(value: object, field: str) -> tuple[float | None, str | None]:
        if value is None or str(value).strip() == "":
            return None, f"{field} is missing"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None, f"{field} is not numeric"
        if not math.isfinite(number):
            return None, f"{field} is not finite"
        return number, None

    @classmethod
    def _vehicle_state(cls, row: Mapping[str, str], slot: int, time_s: float) -> VehicleState:
        vehicle_id = (row.get("vehicle_id") or "").strip()
        if not vehicle_id:
            raise TrajectoryDataError(f"Empty vehicle_id at source time {time_s}")
        x_m, x_error = cls._coordinate(row.get("x_model2"), "x_model2")
        y_m, y_error = cls._coordinate(row.get("y_model2"), "y_model2")
        issues = [issue for issue in (x_error, y_error) if issue is not None]
        speed, _ = cls._coordinate(row.get("speed"), "speed")
        return VehicleState(
            vehicle_id=vehicle_id,
            slot=slot,
            time_s=time_s,
            x_m=x_m,
            y_m=y_m,
            speed_m_per_s=speed,
            coordinate_error="; ".join(issues) if issues else None,
        )

    def read_slot(self, slot: int) -> tuple[int, tuple[VehicleState, ...]]:
        if type(slot) is not int or slot != self._next_slot:
            raise TrajectoryDataError(
                f"Replay must be read sequentially: expected slot {self._next_slot}, received {slot}"
            )
        if slot > self.num_slots:
            raise StopIteration
        time_s = self.start_time_s + (slot - 1) * int(self.step_length_s)
        count_row = self._pending_count
        if count_row is None:
            count_row = self._next_record(self._count_reader)
        if count_row is None:
            raise TrajectoryDataError(f"A1 count file ended before source time {time_s}")
        count_time = self._parse_integer(count_row.get("time"), "vehicle_count.time")
        if count_time != time_s:
            raise TrajectoryDataError(
                f"A1 count time mismatch: expected {time_s}, found {count_time}"
            )
        active_count = self._parse_integer(
            count_row.get("active_vehicle_count"), "vehicle_count.active_vehicle_count"
        )
        if active_count < 0:
            raise TrajectoryDataError(f"Negative active vehicle count at source time {time_s}")

        rows: list[VehicleState] = []
        ids: set[str] = set()
        for _ in range(active_count):
            row = self._pending_trajectory
            if row is None:
                row = self._next_record(self._trajectory_reader)
            self._pending_trajectory = None
            if row is None:
                raise TrajectoryDataError(f"A1 trajectory ended inside source time {time_s}")
            row_time = self._parse_integer(row.get("time"), "trajectory.time")
            if row_time != time_s:
                raise TrajectoryDataError(
                    f"A1 trajectory/count disagreement at {time_s}: found row for {row_time}"
                )
            state = self._vehicle_state(row, slot, float(time_s))
            if state.vehicle_id in ids:
                raise TrajectoryDataError(
                    f"Duplicate vehicle_id {state.vehicle_id!r} at source time {time_s}"
                )
            ids.add(state.vehicle_id)
            rows.append(state)
        if self._pending_trajectory is None:
            self._pending_trajectory = self._next_record(self._trajectory_reader)
        self._pending_count = self._next_record(self._count_reader)
        if slot == self.num_slots:
            if self._pending_trajectory is not None or self._pending_count is not None:
                raise TrajectoryDataError(f"Extra A1 trajectory or count records after source time {time_s}")
        else:
            # 只核对缓存的下一行时间。未来坐标不会在当前槽转换为车辆状态。
            next_time = time_s + int(self.step_length_s)
            if self._pending_count is None or self._parse_integer(
                self._pending_count["time"], "vehicle_count.time"
            ) != next_time:
                raise TrajectoryDataError(f"A1 count timeline does not advance from source time {time_s} to {next_time}")
            if self._pending_trajectory is not None:
                following = self._parse_integer(self._pending_trajectory["time"], "trajectory.time")
                if not next_time <= following <= self.end_time_s or (following - next_time) % self.step_length_s:
                    raise TrajectoryDataError(f"Extra or unaligned A1 trajectory row at {following} after reading {time_s}")
        self._next_slot += 1
        return time_s, tuple(rows)

    def close(self) -> None:
        for stream_name in ("_trajectory_stream", "_count_stream"):
            stream = getattr(self, stream_name, None)
            if stream is not None and not stream.closed:
                stream.close()


class ObservationWindowReplay:
    """回放声明的回合窗口，历史前缀只提供位置观测。"""

    def __init__(self, source, start_time_s, end_time_s, *, history_split_start_time_s=None):
        step = source.step_length_s
        if (isinstance(start_time_s, bool) or isinstance(end_time_s, bool)
            or not isinstance(start_time_s, int) or not isinstance(end_time_s, int)
            or not source.start_time_s <= start_time_s < end_time_s <= source.end_time_s
            or (start_time_s-source.start_time_s) % step or (end_time_s-start_time_s) % step):
            raise EnvironmentConfigurationError('Invalid declared observation window')
        self.source = source
        self.start_time_s, self.end_time_s = start_time_s, end_time_s
        self.step_length_s = step
        self.num_slots = int((end_time_s-start_time_s)/step)+1
        self._first = int((start_time_s-source.start_time_s)/step)+1
        self._next_source_slot = self._first
        if history_split_start_time_s is not None:
            if (type(history_split_start_time_s) is not int
                or not source.start_time_s <= history_split_start_time_s <= start_time_s
                or (history_split_start_time_s-source.start_time_s) % step):
                raise EnvironmentConfigurationError("Invalid split boundary for observation history")
            available = int((start_time_s-history_split_start_time_s)/step)
            self._next_source_slot -= min(available, HISTORY_WINDOW_SAMPLES-1)
        self._next_slot = 1
        self.history_slots = self._first - self._next_source_slot
        self.source.seek_slot(self._next_source_slot)

    def read_history(self):
        while self._next_source_slot < self._first:
            slot = 1 + self._next_source_slot - self._first
            time_s, states = self.source.read_slot(self._next_source_slot)
            self._next_source_slot += 1
            yield slot, time_s, tuple(replace(state, slot=slot) for state in states)

    def read_slot(self, slot):
        if (type(slot) is not int or slot != self._next_slot or slot > self.num_slots
            or self._next_source_slot < self._first):
            raise TrajectoryDataError('Declared observation windows must be read sequentially')
        time_s, states = self.source.read_slot(self._next_source_slot)
        self._next_source_slot += 1
        self._next_slot += 1
        return time_s, tuple(replace(state, slot=slot) for state in states)

    def close(self):
        self.source.close()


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
        for vehicle_id in sorted(current_ids):
            history = self._history.setdefault(vehicle_id, deque(maxlen=self.history_limit))
            if history and (history[-1].slot + 1 != slot or history[-1].time_s + 1 != time_s):
                history.clear()
            state = current[vehicle_id]
            history.append(PositionSample(slot, time_s, state.x_m, state.y_m))
        self._previous_ids = current_ids

        histories = {vehicle_id: tuple(self._history[vehicle_id]) for vehicle_id in sorted(current_ids)}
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


class CacheManager:
    """验证c(0)，保存有效缓存，并原子地应用事件动作。"""

    def __init__(
        self,
        edge_nodes: Sequence[EdgeNodeState],
        *,
        initial_cache_by_node: Mapping[str, Mapping[object, object]] | None = None,
        service_sizes_bit: Mapping[object, object] | None = None,
    ) -> None:
        node_ids = {node.node_id for node in edge_nodes}
        raw_initial = dict(initial_cache_by_node or {})
        unknown_nodes = set(raw_initial) - node_ids
        if unknown_nodes:
            raise EnvironmentConfigurationError(
                f"Initial cache references unknown/non-edge nodes: {sorted(unknown_nodes)}"
            )
        self._service_sizes: dict[int, int] | None = None
        if service_sizes_bit is not None:
            sizes = _normalise_service_map(
                service_sizes_bit, field="service_sizes_bit", allow_bool=False
            )
            if set(sizes) != set(TASK_TYPES) or any(value <= 0 for value in sizes.values()):
                raise EnvironmentConfigurationError(
                    "service_sizes_bit must provide a positive size for each service 1..10"
                )
            self._service_sizes = sizes

        self._nodes = {node.node_id: node for node in edge_nodes}
        self._last_action_slot = 1
        self._initial: dict[
            str, tuple[dict[int, int] | None, int | None, bool | None, str, tuple[str, ...]]
        ] = {}
        for node_id, node in self._nodes.items():
            capacity = node.cache_capacity_bit
            raw_vector = raw_initial.get(node_id)
            if raw_vector is None:
                missing = ["initial_cache_by_node"]
                if capacity is None:
                    missing.append("cache_capacity_bit")
                if self._service_sizes is None:
                    missing.append("service_sizes_bit")
                self._initial[node_id] = (
                    None, None, None, "unconfigured", tuple(missing)
                )
                continue
            if not isinstance(raw_vector, Mapping):
                raise EnvironmentConfigurationError(
                    f"Initial cache for {node_id} must be a service-to-bit mapping"
                )
            vector = _normalise_service_map(
                raw_vector, field=f"initial_cache_by_node[{node_id}]", allow_bool=True
            )
            if set(vector) != set(TASK_TYPES) or any(value not in (0, 1) for value in vector.values()):
                raise EnvironmentConfigurationError(
                    f"Initial cache for {node_id} must define binary c(m,f) for every service 1..10"
                )
            used = (
                sum(self._service_sizes[service] * vector[service] for service in TASK_TYPES)
                if self._service_sizes is not None
                else None
            )
            feasible: bool | None = None
            status = "capacity_unverified"
            missing = []
            if capacity is None:
                missing.append("cache_capacity_bit")
            if self._service_sizes is None:
                missing.append("service_sizes_bit")
            if capacity is not None and used is not None:
                feasible = used <= capacity
                if not feasible:
                    raise EnvironmentConfigurationError(
                        f"Initial cache at {node_id} uses {used} bit, above capacity {capacity} bit"
                    )
                status = "valid"
            self._initial[node_id] = (vector, used, feasible, status, tuple(missing))

    def apply_event(self, slot: int, configurations: Mapping[str, Mapping[int, int]]) -> Mapping[str, int]:
        """应用一次完整全局缓存事件，返回每节点新增下载bit数。
        
        首槽仅初始化c(0)；修改前验证全部节点，删除或保留不计下载量。
        下载速率及成本参考值由算法层负责，不属于本存储管理器。
        """
        if isinstance(slot, bool) or not isinstance(slot, int) or slot <= self._last_action_slot:
            raise EnvironmentConfigurationError('Cache events require a new slot >= 2')
        if set(configurations) != set(self._nodes):
            raise EnvironmentConfigurationError('Global cache action must cover every edge node')
        if any(vector[0] is None for vector in self._initial.values()):
            raise EnvironmentConfigurationError('Cannot update unknown initial cache state')
        candidate = CacheManager(tuple(self._nodes.values()), initial_cache_by_node=configurations,
                                 service_sizes_bit=self._service_sizes)
        if any(value[2] is not True for value in candidate._initial.values()):
            raise EnvironmentConfigurationError('Event cache capacity must be fully verified')
        added = {node: sum(self._service_sizes[f] * max(candidate._initial[node][0][f] - self._initial[node][0][f], 0)
                           for f in TASK_TYPES) for node in self._nodes}
        self._initial = candidate._initial
        self._last_action_slot = slot
        return MappingProxyType(added)

    def snapshot(self, slot: int) -> Mapping[str, CacheSnapshot]:
        if self._last_action_slot > 1 and slot < self._last_action_slot:
            raise EnvironmentConfigurationError('Past cache snapshots are not retained; do not relabel current caches as past state')
        snapshots: dict[str, CacheSnapshot] = {}
        for node_id, node in self._nodes.items():
            vector, used, feasible, status, missing = self._initial[node_id]
            snapshots[node_id] = CacheSnapshot(
                node_id=node_id,
                service_instances=(
                    MappingProxyType(dict(vector)) if vector is not None else None
                ),
                capacity_bit=node.cache_capacity_bit,
                used_capacity_bit=used,
                capacity_feasible=feasible,
                initialized_at_slot=0,
                applies_to_slot=slot,
                status=status,
                missing_parameters=missing,
                version_slot=self._last_action_slot if self._last_action_slot > 1 else 0,
            )
        return MappingProxyType(snapshots)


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


class Model2Environment:
    """逐槽回放1秒A1数据，首槽加载给定节点与c(0)。"""

    def __init__(
        self,
        *,
        reader: A1TrajectoryReplay,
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
        self.node_index_by_id = MappingProxyType({n.node_id: i for i, n in enumerate((*rsus, *uavs, cloud))})
        self.edge_index_by_id = MappingProxyType({n.node_id: i for i, n in enumerate((*rsus, *uavs))})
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
    def from_project(
        cls,
        project_root: str | Path,
        *,
        seed: int = 0,
        scenario_name: str = "scenario_A_3x3",
        traffic_name: str = "A1_10h",
        initial_cache_by_node: Mapping[str, Mapping[object, object]] | None = None,
        service_sizes_bit: Mapping[object, object] | None = None,
        node_parameter_overrides: Mapping[str, Mapping[str, object]] | None = None,
        cloud_parameters: Mapping[str, object] | None = None,
        observation_window_time_s: tuple[int, int] | None = None,
        history_split_start_time_s: int | None = None,
        topology=None,
        popularity_window_slots: int | None = None,
        rsu_request_association_strategy: str = VERIFIED_ASSOCIATION_ONLY,
        rsu_association_provider: Callable[[EnvironmentSlot], Mapping[str, str | None]] | None = None,
        frozen_task_source=None,
        urban_propagation=None,
        request_history=(),
        request_prewarm_identity=None,
    ) -> "Model2Environment":
        root = Path(project_root).resolve()
        if request_history and (history_split_start_time_s is None or request_history[0][0] < history_split_start_time_s):
            raise EnvironmentConfigurationError('需求预热必须位于本回合所在的既有数据划分')
        scenario_root = root / "data" / "sumo" / scenario_name
        network_config = _read_json(scenario_root / "config" / "network_config.json")
        traffic_root = scenario_root / "traffic" / traffic_name
        metadata = _read_json(traffic_root / "run_metadata.json")

        try:
            step_length_s = _finite_number(
                network_config["time"]["step_length_s"], "network_config.time.step_length_s"  # type: ignore[index]
            )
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
        if topology is None:
            from core.parameter_initialization import build_baseline_environment_kwargs
            topology = build_baseline_environment_kwargs(root)['topology']
        if topology.document['scenario_name'] != scenario_name:
            raise EnvironmentConfigurationError('Topology scenario mismatch')
        rsus, uavs, cloud = topology.rsus, topology.uavs, topology.cloud
        # 兼容旧调用签名，但禁止旧入口再次覆盖统一配置。
        by_id = {n.node_id: n for n in topology.edge_nodes}
        for node_id, values in (node_parameter_overrides or {}).items():
            if node_id not in by_id:
                raise EnvironmentConfigurationError(f'Unknown topology node: {node_id}')
            for key, value in values.items():
                if not hasattr(by_id[node_id], key) or getattr(by_id[node_id], key) != value:
                    raise EnvironmentConfigurationError(f'Conflicting topology override: {node_id}.{key}')
        for key, value in (cloud_parameters or {}).items():
            if not hasattr(cloud, key) or getattr(cloud, key) != value:
                raise EnvironmentConfigurationError(f'Conflicting topology cloud parameter: {key}')
        if service_sizes_bit is not None and {int(k): v for k, v in service_sizes_bit.items()} != dict(topology.service_sizes_bit):
            raise EnvironmentConfigurationError('Conflicting topology service sizes')
        if initial_cache_by_node is not None and dict(initial_cache_by_node) != dict(topology.initial_cache_by_node):
            raise EnvironmentConfigurationError('Conflicting topology initial cache')
        cache_manager = CacheManager(topology.edge_nodes,
            initial_cache_by_node=topology.initial_cache_by_node, service_sizes_bit=topology.service_sizes_bit)
        region = topology.bounds_xy_m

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
                    request_history = generate_request_history(history_reader, rsus, identity=request_prewarm_identity,
                        split_start_s=history_split_start_time_s, episode_start_s=observation_window_time_s[0],
                        window_slots=popularity_window_slots, calculate_reachability=calculate_vehicle_reachability)
                finally:
                    history_reader.close()
                history_source = HISTORY_SOURCE
            task_generator = (TaskGenerator.from_project_config(root, scenario=scenario_name, seed=seed)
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
            return cls(
                reader=reader,
                task_generator=task_generator,
                rsus=rsus,
                uavs=uavs,
                cloud=cloud,
                cache_manager=cache_manager,
                region_bounds_xy_m=region,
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
        active_ids = tuple(sorted(vehicles))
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

    def apply_cache_event(self, snapshot: EnvironmentSlot, configurations):
        """返回当前同槽的新有效缓存快照及新增bit数。"""
        if self._closed or snapshot.slot != self.current_slot:
            raise EnvironmentConfigurationError('Cache action must use the current open environment slot')
        if dict(snapshot.cache_state) != dict(self._cache_manager.snapshot(snapshot.slot)):
            raise EnvironmentConfigurationError('Stale pre-action cache snapshot')
        added = self._cache_manager.apply_event(snapshot.slot, configurations)
        return replace(snapshot, cache_state=self._cache_manager.snapshot(snapshot.slot)), added

    @property
    def cache_service_sizes_bit(self):
        sizes = self._cache_manager._service_sizes
        return None if sizes is None else MappingProxyType(dict(sizes))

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
        from uav.uav_mobility_controller import interval_separation_is_safe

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
