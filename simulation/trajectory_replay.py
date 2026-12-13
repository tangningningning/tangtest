"""车辆轨迹流与观察窗口读取，独立于系统调度。"""
from __future__ import annotations

from bisect import bisect_left
import csv
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby
import math
from pathlib import Path
from typing import Mapping

from simulation import EnvironmentConfigurationError


HISTORY_WINDOW_SAMPLES = 32


class TrajectoryDataError(ValueError):
    """A1时间切片无法与观察时隙对齐。"""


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


GRID3_DIR = Path("data/sumo/data/3-3-grid/10h")
GRID3_SECONDS = 10 * 3600


def grid3_rows(trajectory, *, start_slot=1):
    """按秒读取原始 SUMO 行，任务制备和仿真回放共用同一车辆顺序。"""
    with trajectory.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or ()
        if len(fields) != len(set(fields)) or not {"time", "vehicle_id", "pos_x", "pos_y"} <= set(fields):
            raise TrajectoryDataError("3×3 轨迹字段缺失或重复")
        if start_slot != 1:
            times, offsets = _csv_time_offsets(_csv_file_identity(trajectory))
            index = bisect_left(times, start_slot)
            if index == len(times) or times[index] != start_slot:
                raise TrajectoryDataError(f"缺少第 {start_slot} 秒轨迹")
            stream.seek(offsets[index])
            reader = csv.DictReader(stream, fieldnames=fields, strict=True)
        for slot, (time, group) in enumerate(groupby(reader, lambda row: float(row["time"])), start_slot):
            if time != slot or slot > GRID3_SECONDS:
                raise TrajectoryDataError(f"轨迹时隙不连续或越界，预期 {slot}，读到 {time}")
            rows = {}
            for row in group:
                vehicle = row["vehicle_id"]
                if not vehicle or not vehicle.strip() or vehicle in rows:
                    raise TrajectoryDataError(f"时隙 {slot} 存在空白或重复车辆编号")
                rows[vehicle] = row
            yield slot, {key: rows[key] for key in sorted(rows)}


class Grid3TrajectoryReplay:
    """顺序回放一秒采样的 3×3 轨迹，仅对原生 SUMO 坐标平移一次。"""

    start_time_s = 1
    step_length_s = 1.
    num_slots = end_time_s = GRID3_SECONDS

    def __init__(self, root, topology):
        if topology.step_length_s != self.step_length_s or topology.document["scenario_name"] != "scenario_A_3x3":
            raise EnvironmentConfigurationError("3×3 回放需要对应的路网和一秒时隙")
        self._trajectory = (Path(root) / GRID3_DIR / "vehicle_simulation.csv").resolve()
        self._rows = grid3_rows(self._trajectory)
        self._fresh = True
        self._shift = topology.sumo_shift_xy_m
        self._bounds = topology.bounds_xy_m
        self._next_slot = 1

    def seek_slot(self, slot):
        """仅允许新回放定位；同一文件的秒级偏移在进程内复用。"""
        if not self._fresh or type(slot) is not int or not 1 <= slot <= self.num_slots:
            raise TrajectoryDataError("仅可将新轨迹回放定位到有效时隙")
        self._rows.close()
        self._rows = grid3_rows(self._trajectory, start_slot=slot)
        self._next_slot = slot
        self._fresh = False

    def read_slot(self, slot):
        if type(slot) is not int or slot != self._next_slot or slot > self.num_slots:
            raise TrajectoryDataError("轨迹必须从指定起点顺序回放")
        self._fresh = False
        current = next(self._rows, None)
        if current is None or current[0] != slot:
            raise TrajectoryDataError(f"缺少第 {slot} 秒轨迹")
        dx, dy = self._shift
        (left, bottom), (right, top) = self._bounds
        states = []
        for vehicle, row in current[1].items():
            x = float(row["pos_x"]) + dx
            y = float(row["pos_y"]) + dy
            if not (left <= x <= right and bottom <= y <= top):
                raise TrajectoryDataError(f"时隙 {slot} 车辆 {vehicle} 坐标无效或超界")
            # 轨迹不含速度，不从未来坐标差分补值。
            states.append(VehicleState(vehicle, slot, float(slot), x, y, None, None))
        if slot == self.num_slots and next(self._rows, None) is not None:
            raise TrajectoryDataError("轨迹超出声明时长")
        self._next_slot += 1
        return slot, tuple(states)

    def close(self):
        self._rows.close()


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
                    raise TrajectoryDataError(f"CSV record width differs from the header: {path}")
                time_s = A1TrajectoryReplay._parse_integer(record[time_column], "csv.time")
                if not times or time_s > times[-1]:
                    times.append(time_s)
                    offsets.append(offset)
                elif time_s < times[-1]:
                    raise TrajectoryDataError(f"CSV timestamps are out of order: {path}")
            offset = stream.tell()
    if _csv_file_identity(path) != identity:
        raise TrajectoryDataError(f"CSV changed while building its time index: {path}")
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
