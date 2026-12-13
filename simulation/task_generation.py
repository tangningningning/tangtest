"""车辆任务生成与 Zipf 抽样。

任务类型与缓存服务均采用模型2从1开始的编号1—10；源任务参数表按反序索引。
"""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import math
from numbers import Integral
from typing import Hashable, Iterable

import numpy as np


TASK_TYPES = tuple(range(1, 11))
ZIPF_EXPONENT = 0.8
_RANKS = np.arange(1, len(TASK_TYPES) + 1, dtype=np.float64)
ZIPF_PROBABILITIES = _RANKS ** (-ZIPF_EXPONENT)
ZIPF_PROBABILITIES /= ZIPF_PROBABILITIES.sum()
ZIPF_PROBABILITIES.setflags(write=False)


def task_parameters(service_type: int) -> tuple[int, int]:
    """按原任务参数公式计算输入数据量（bit）和计算需求（CPU cycle）。"""
    if isinstance(service_type, bool) or not isinstance(service_type, Integral):
        raise TypeError("服务编号必须是整数")
    if service_type not in TASK_TYPES:
        raise ValueError("服务编号应在 1 到 10 之间")

    # 仅任务规模使用反序索引，Zipf 概率始终按服务编号从小到大排列。
    profile_index = 11 - int(service_type)
    data_bits = 500 * profile_index * 1024 * 8
    computation_intensity = 400 + 50 * profile_index
    cpu_cycles = computation_intensity * data_bits / 10
    if not cpu_cycles.is_integer():
        raise ArithmeticError("任务计算量必须为整数个 CPU 周期")
    return data_bits, int(cpu_cycles)


# 每类任务的计算需求固定，批量生成时只需查表。
_TASK_PROFILES = {service: task_parameters(service) for service in TASK_TYPES}


@dataclass(frozen=True, slots=True)
class Task:
    """单车单时隙请求，服务编号与任务类型一致。"""

    task_id: str
    vehicle_id: Hashable
    service_type: int
    data_bits: int
    cpu_cycles: int
    slot: int


class TaskGenerator:
    """为每辆在线车辆独立生成一个任务。"""

    def __init__(
        self,
        *,
        seed: int | None,
        slot_duration_s: float,
    ) -> None:
        if not math.isfinite(float(slot_duration_s)) or float(slot_duration_s) <= 0.0:
            raise ValueError("时隙长度必须是有限正数")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral)):
            raise TypeError("随机种子必须是整数或 None")

        self.rng = np.random.default_rng(None if seed is None else int(seed))
        self.seed = None if seed is None else int(seed)
        self.slot_duration_s = float(slot_duration_s)
        self._next_task_sequence = 0
        self._last_successful_slot: int | None = None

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
            raise TypeError("任务时隙必须是正整数")
        arrival_slot = int(arrival_slot)
        if arrival_slot < 1:
            raise ValueError("任务时隙从 1 开始")

        if self._last_successful_slot is not None and arrival_slot <= self._last_successful_slot:
            raise ValueError(
                f"arrival_slot must be strictly increasing: last successful slot "
                f"is {self._last_successful_slot}, received {arrival_slot}"
            )

        vehicles = tuple(vehicle_ids)
        try:
            if len(set(vehicles)) != len(vehicles):
                raise ValueError("同一时隙的车辆编号不能重复")
        except TypeError as error:
            raise TypeError("车辆编号必须可哈希") from error

        rng_state = deepcopy(self.rng.bit_generator.state)
        try:
            sampled = self.rng.choice(TASK_TYPES, size=len(vehicles), p=ZIPF_PROBABILITIES)
            tasks = []
            for sequence, (vehicle, value) in enumerate(zip(vehicles, sampled), self._next_task_sequence):
                service = int(value)
                bits, cycles = _TASK_PROFILES[service]
                tasks.append(Task(f"{arrival_slot}:{sequence}", vehicle, service, bits, cycles, arrival_slot))
        except BaseException:
            # 抽样失败时恢复随机状态，任务序号仅在整槽成功后提交。
            self.rng.bit_generator.state = rng_state
            raise

        self._next_task_sequence += len(tasks)
        self._last_successful_slot = arrival_slot
        return tasks
