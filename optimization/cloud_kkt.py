"""式（21）、（31）的固定上云任务组共享资源分配。"""
from dataclasses import dataclass
import math
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class CloudTaskAllocation:
    task_id: str
    vehicle_id: str
    data_bits: int
    cpu_cycles: int
    reference_s: float
    upload_rate_bit_per_s: float
    cpu_cycle_per_s: float
    upload_delay_s: float
    compute_delay_s: float


@dataclass(frozen=True, slots=True)
class CloudAllocation:
    slot: int
    node_id: str
    task_ids: tuple
    total_upload_bit_per_s: float | None
    total_cpu_cycle_per_s: float | None
    by_task: MappingProxyType
    issues: tuple[str, ...]

    @property
    def ready(self):
        return not self.issues


def _positive(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _split_pool(capacity, weights):
    if len(weights) == 1:
        return (float(capacity),)
    total = math.fsum(weights)
    shares = [capacity * (weight / total) for weight in weights]
    excess = math.fsum(shares) - capacity
    if excess > 0:
        largest = max(range(len(shares)), key=shares.__getitem__)
        shares[largest] = math.nextafter(shares[largest] - excess, 0.)
    if not all(_positive(share) for share in shares) or math.fsum(shares) > capacity:
        raise ValueError('Cloud resource shares are nonpositive or exceed the pool')
    return tuple(shares)


def allocate_cloud(slot, tasks, reference_times_s):
    """固定任务组一次求解两项独立容量约束，缺参考值时仅返回诊断。"""
    tasks = tuple(tasks)
    identifiers = tuple(task.task_id for task in tasks)
    if len(set(identifiers)) != len(identifiers) or any(task.slot != slot.slot for task in tasks):
        raise ValueError('Cloud allocation requires unique current task IDs')
    upload = slot.cloud.shared_upload_capacity_bit_per_s
    cpu = slot.cloud.shared_cpu_capacity_cycle_per_s
    issues = []
    if tasks:
        if not _positive(upload):
            issues.append('cloud.shared_upload_capacity_bit_per_s')
        if not _positive(cpu):
            issues.append('cloud.shared_cpu_capacity_cycle_per_s')
    refs = [reference_times_s.get(task.task_id) for task in tasks]
    for task, reference in zip(tasks, refs):
        if not _positive(task.data_bits) or not _positive(task.cpu_cycles):
            raise ValueError(f'Cloud task demand must be positive: {task.task_id}')
        if not _positive(reference):
            issues.append(f'reference_times_s[{task.task_id}]')
    rows = {}
    if tasks and not issues:
        rates = _split_pool(upload, [math.sqrt(t.data_bits) / math.sqrt(ref) for t,ref in zip(tasks,refs)])
        frequencies = _split_pool(cpu, [math.sqrt(t.cpu_cycles) / math.sqrt(ref) for t,ref in zip(tasks,refs)])
        for task, ref, rate, frequency in zip(tasks, refs, rates, frequencies):
            link_delay = task.data_bits/rate
            compute_delay = task.cpu_cycles/frequency
            if not _positive(link_delay) or not _positive(compute_delay):
                raise ValueError(f'Cloud task delays are outside the finite positive range: {task.task_id}')
            rows[task.task_id] = CloudTaskAllocation(task.task_id, task.vehicle_id, task.data_bits,
                task.cpu_cycles, float(ref), rate, frequency, link_delay, compute_delay)
    return CloudAllocation(slot.slot, slot.cloud.node_id, identifiers, upload, cpu,
                           MappingProxyType(rows), tuple(issues))


def check_cloud_allocation(slot, allocation, task_ids):
    """拒绝跨槽、跨成员或不同容量的云端结果。"""
    if (allocation.slot != slot.slot or allocation.node_id != slot.cloud.node_id
            or set(allocation.task_ids) != set(task_ids)
            or allocation.total_upload_bit_per_s != slot.cloud.shared_upload_capacity_bit_per_s
            or allocation.total_cpu_cycle_per_s != slot.cloud.shared_cpu_capacity_cycle_per_s):
        raise ValueError('Cloud allocation does not match the current cloud task group and capacity')
