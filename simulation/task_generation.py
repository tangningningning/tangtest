"""adaptive_cache_mec的Zipf车辆任务生成模块。

任务类型与缓存服务均采用模型2从1开始的编号1—10；源任务参数表按反序索引。
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Hashable, Iterable

import numpy as np


TASK_TYPES = tuple(range(1, 11))
ZIPF_EXPONENT = 0.8
_RANKS = np.arange(1, len(TASK_TYPES) + 1, dtype=np.float64)
ZIPF_PROBABILITIES = _RANKS ** (-ZIPF_EXPONENT)
ZIPF_PROBABILITIES /= ZIPF_PROBABILITIES.sum()
ZIPF_PROBABILITIES.setflags(write=False)


def task_parameters(task_type: int) -> tuple[int, int]:
    """返回1—10类任务的``(input_bits, computation_cycles)``。
    
    ``task_type``为模型2服务编号``f``，参考参数索引为``i = 11 - f``。
    保留原定义：``D_f = 500*i*1024*8`` bit，``L_f = (400 + 50*i)*D_f/10`` CPU cycle。
    """

    if isinstance(task_type, bool) or not isinstance(task_type, Integral):
        raise TypeError("task_type must be an integer from 1 through 10")
    task_type = int(task_type)
    if task_type not in TASK_TYPES:
        raise ValueError("task_type must be in 1..10")

    profile_index = 11 - task_type
    # 保留原大小公式，将KB换算为bit。
    input_bits = 500 * profile_index * 1024 * 8
    computation_intensity = 400 + 50 * profile_index
    computation_cycles = computation_intensity * input_bits / 10
    if not computation_cycles.is_integer():
        raise ArithmeticError("reference task formula did not produce whole CPU cycles")
    return input_bits, int(computation_cycles)


def task_type_to_service_id(task_type: int) -> int:
    """返回缓存服务编号，即模型2类型``f``。"""

    if isinstance(task_type, bool) or not isinstance(task_type, Integral):
        raise TypeError("task_type must be an integer from 1 through 10")
    if int(task_type) not in TASK_TYPES:
        raise ValueError("task_type must be in 1..10")
    return int(task_type)


def read_slot_duration_seconds(project_root: str | Path, scenario: str) -> float:
    """读取``scenario``配置的SUMO基础步长。
    
    来源为``data/sumo/<scenario>/config/network_config.json``的``time.step_length_s``；生成器不自行假定1秒时隙。
    """

    config_path = (
        Path(project_root)
        / "data"
        / "sumo"
        / scenario
        / "config"
        / "network_config.json"
    )
    if not config_path.is_file():
        raise FileNotFoundError(f"SUMO network configuration not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    try:
        slot_duration_s = float(config["time"]["step_length_s"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Missing valid time.step_length_s in {config_path}") from error
    if not math.isfinite(slot_duration_s) or slot_duration_s <= 0.0:
        raise ValueError(f"time.step_length_s must be finite and positive in {config_path}")
    return slot_duration_s


@dataclass(frozen=True, slots=True)
class Task:
    """单辆车的请求；``input_size``单位为bit，计算量单位为CPU cycle。"""

    task_id: str
    vehicle_id: Hashable
    task_type: int
    input_size: int
    computation_cycles: int
    arrival_slot: int

    @property
    def service_id(self) -> int:
        """返回此任务类型从1开始的缓存服务编号。"""

        return task_type_to_service_id(self.task_type)

    @property
    def data_size(self) -> int:
        """兼容将输入bit字段称为data_size的环境。"""

        return self.input_size

    @property
    def CPU_cycle(self) -> int:
        """兼容将计算量字段称为CPU_cycle的环境。"""

        return self.computation_cycles

    @property
    def slot(self) -> int:
        """模型2基础时隙编号，从1开始。"""

        return self.arrival_slot

    @property
    def service_type(self) -> int:
        """从1开始的任务、服务类型兼容名称。"""

        return self.task_type

    @property
    def data_bits(self) -> int:
        """任务输入大小的显式单位别名。"""

        return self.input_size

    @property
    def cpu_cycles(self) -> int:
        """任务计算需求的显式单位别名。"""

        return self.computation_cycles


class TaskGenerator:
    """为给定每辆车独立生成一个Zipf任务。"""

    def __init__(
        self,
        *,
        seed: int | None,
        slot_duration_s: float,
    ) -> None:
        if not math.isfinite(float(slot_duration_s)) or float(slot_duration_s) <= 0.0:
            raise ValueError("slot_duration_s must be finite and positive")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral)):
            raise TypeError("seed must be an integer or None")

        self.rng = np.random.default_rng(None if seed is None else int(seed))
        self.seed = None if seed is None else int(seed)
        self.slot_duration_s = float(slot_duration_s)
        self._next_task_sequence = 0
        self._last_successful_slot: int | None = None
        self.probabilities = ZIPF_PROBABILITIES.copy()
        self.probabilities.setflags(write=False)

    @classmethod
    def from_project_config(
        cls,
        project_root: str | Path,
        *,
        scenario: str,
        seed: int | None,
    ) -> "TaskGenerator":
        """按场景配置的基础时隙长度构造生成器。"""

        slot_duration_s = read_slot_duration_seconds(project_root, scenario)
        return cls(
            seed=seed,
            slot_duration_s=slot_duration_s,
        )

    def generate_slot_tasks(
        self,
        vehicle_ids: Iterable[Hashable],
        arrival_slot: int,
    ) -> list[Task]:
        """为每个车辆ID恰好生成一个任务，并保留传入顺序。
        
        同槽车辆ID必须唯一；不增加伯努利到达开关，各任务类型独立采样。
        每次调用处理完整一槽；时隙须严格递增，允许跳槽，空集合也登记。
        """

        if isinstance(arrival_slot, bool) or not isinstance(arrival_slot, Integral):
            raise TypeError("arrival_slot must be a positive integer")
        arrival_slot = int(arrival_slot)
        if arrival_slot < 1:
            raise ValueError("arrival_slot must follow the one-based Model 2 time index")

        if self._last_successful_slot is not None and arrival_slot <= self._last_successful_slot:
            raise ValueError(
                f"arrival_slot must be strictly increasing: last successful slot "
                f"is {self._last_successful_slot}, received {arrival_slot}"
            )

        vehicles = tuple(vehicle_ids)
        try:
            if len(set(vehicles)) != len(vehicles):
                raise ValueError("vehicle_ids must be unique within a slot")
        except TypeError as error:
            raise TypeError("vehicle_ids must contain hashable IDs") from error

        rng_state = deepcopy(self.rng.bit_generator.state)
        next_task_sequence = self._next_task_sequence
        try:
            sampled_types = self.rng.choice(
                np.asarray(TASK_TYPES, dtype=np.int64),
                size=len(vehicles),
                replace=True,
                p=self.probabilities,
            )
            tasks: list[Task] = []
            for vehicle_id, sampled_type in zip(vehicles, sampled_types):
                task_type = int(sampled_type)
                input_size, computation_cycles = task_parameters(task_type)
                service_id = task_type_to_service_id(task_type)
                # 保持原有时隙与单调序号组成的任务ID。
                task = Task(
                    task_id=f"{arrival_slot}:{self._next_task_sequence}",
                    vehicle_id=vehicle_id,
                    task_type=task_type,
                    input_size=input_size,
                    computation_cycles=computation_cycles,
                    arrival_slot=arrival_slot,
                )
                self._next_task_sequence += 1
                if task.service_id != service_id:
                    raise RuntimeError("task type/service index mapping is inconsistent")
                tasks.append(task)
        except BaseException:
            # 失败时恢复抽样前状态，不改变后续任务序列或任务ID。
            self.rng.bit_generator.state = rng_state
            self._next_task_sequence = next_task_sequence
            raise
        self._last_successful_slot = arrival_slot
        return tasks
