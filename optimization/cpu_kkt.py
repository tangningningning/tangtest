"""模型2式(88)—(93)：独立时隙KKT CPU分配与计算时延。

评价调用方给定的完整任务节点分配，不选择或更改执行节点，不计算通信时延，也不向后续时隙延续任务。
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
import math
from types import MappingProxyType
from typing import Hashable

from simulation.simulation_environment import EnvironmentSlot
from optimization.cloud_kkt import allocate_cloud, check_cloud_allocation
from simulation.task_generation import Task


class CPUKKTError(ValueError):
    """CPU分配输入格式错误的基础异常。"""


class InvalidOffloadingAssignmentError(CPUKKTError):
    """固定分配未将当前每个任务恰好映射一次。"""


class CPUParameterValidationError(CPUKKTError):
    """CPU参数映射包含当前时隙之外的键。"""


@dataclass(frozen=True, slots=True)
class ReferenceTimePolicy:
    """显式选择一般归一化或已声明统一参考值的原始秒数模式。"""

    mode: str = 'normalized_reference'
    uniform_reference_confirmed: bool = False
    uniform_reference_evidence: str | None = None
    raw_aggregate_check: str | None = None

    @property
    def raw(self):
        return self.mode == 'uniform_raw_delay'

    def issues(self):
        issues = []
        if self.mode not in ('normalized_reference', 'uniform_raw_delay'):
            issues.append('reference_policy.mode')
        if not isinstance(self.uniform_reference_confirmed, bool):
            issues.append('reference_policy.uniform_reference_confirmed')
        if self.uniform_reference_evidence is not None and (
                not isinstance(self.uniform_reference_evidence, str)
                or not self.uniform_reference_evidence.strip()):
            issues.append('reference_policy.uniform_reference_evidence')
        if self.raw and (self.uniform_reference_confirmed is not True
                         or not isinstance(self.uniform_reference_evidence, str)
                         or not self.uniform_reference_evidence.strip()):
            issues.append('reference_policy.uniform_reference_contract')
        if self.raw_aggregate_check not in (None, 'normalized_equivalent', 'raw_membership_exact'):
            issues.append('reference_policy.raw_aggregate_check')
        if not self.raw and self.raw_aggregate_check is not None:
            issues.append('reference_policy.raw_aggregate_check_requires_raw_mode')
        return tuple(issues)


def reference_context(task_ids, reference_times_s, reference_policy=None):
    """验证模式及参考映射；缺少T0不触发模式推断或数值补齐。"""
    policy = ReferenceTimePolicy() if reference_policy is None else reference_policy
    if not isinstance(policy, ReferenceTimePolicy):
        raise CPUParameterValidationError('reference_policy must be a ReferenceTimePolicy')
    if policy.issues():
        raise CPUParameterValidationError('; '.join(policy.issues()))
    ids = tuple(task_ids)
    if reference_times_s is not None and not isinstance(reference_times_s, Mapping):
        raise CPUParameterValidationError('reference_times_s must map task_id to seconds')
    refs = dict(reference_times_s or {})
    if set(refs) - set(ids):
        raise CPUParameterValidationError('reference_times_s contains non-current task IDs')
    if policy.raw and refs:
        if set(refs) != set(ids):
            raise CPUParameterValidationError('Raw uniform mode requires all references or none')
        values = [_positive_parameter(refs[t], t) for t in ids]
        if any(v.value is None for v in values):
            raise CPUParameterValidationError('Uniform reference values must be finite and positive')
        if len({v.value for v in values}) > 1:
            raise CPUParameterValidationError('Raw mode rejects heterogeneous reference times')
        refs = {t: v.value for t, v in zip(ids, values)}
    return policy, refs


@dataclass(frozen=True, slots=True)
class CPUParameterCheck:
    """区分份额、乘子及各类时延所需参数的就绪状态。"""

    missing_parameters: tuple[str, ...]
    invalid_parameters: tuple[str, ...]
    allocation_missing_parameters: tuple[str, ...]
    lagrange_missing_parameters: tuple[str, ...]
    compute_delay_missing_parameters: tuple[str, ...]
    normalized_delay_missing_parameters: tuple[str, ...]
    allocation_ready: bool
    lagrange_multipliers_ready: bool
    compute_delays_ready: bool
    normalized_delays_ready: bool


@dataclass(frozen=True, slots=True)
class NodeCPUResult:
    """当前时隙单个边缘节点的CPU分配汇总。"""

    node_id: str
    assigned_task_ids: tuple[str, ...]
    total_cpu_share: float | None
    A_m: float | None
    lagrange_multiplier: float | None
    result_status: str
    raw_R_m: float | None = None
    raw_lagrange_multiplier: float | None = None


@dataclass(frozen=True, slots=True)
class EdgeCPUAllocation:
    """边缘CPU闭式份额及逐节点汇总。"""

    cpu_share_by_task_id: Mapping[str, float | None]
    edge_task_ids_by_node: Mapping[str, tuple[str, ...]]
    node_results: Mapping[str, NodeCPUResult]
    missing_parameters: tuple[str, ...]
    invalid_parameters: tuple[str, ...]
    allocation_ready: bool
    reference_policy: ReferenceTimePolicy | None = None


@dataclass(frozen=True, slots=True)
class TaskCPUResult:
    """任务的纯计算结果，不含上传或排队时延。"""

    task_id: str
    vehicle_id: Hashable
    node_id: str
    cpu_share: float | None
    allocated_cpu_frequency_hz: float | None
    compute_delay_s: float | None
    reference_time_s: float | None
    normalized_compute_delay: float | None
    result_status: str


@dataclass(frozen=True, slots=True)
class ComputeDelayEvaluation:
    """逐任务计算时延及尚缺参数。"""

    task_results: Mapping[str, TaskCPUResult]
    missing_parameters: tuple[str, ...]
    invalid_parameters: tuple[str, ...]
    compute_delays_ready: bool
    normalized_delays_ready: bool


@dataclass(frozen=True, slots=True)
class KKTCPUResult:
    """由:func:`solve_kkt_cpu_allocation`返回的合并结果。"""

    slot: int | None
    assignments: Mapping[str, str]
    cloud_node_id: str
    edge_task_ids_by_node: Mapping[str, tuple[str, ...]]
    cloud_task_ids: tuple[str, ...]
    task_results: Mapping[str, TaskCPUResult]
    node_results: Mapping[str, NodeCPUResult]
    parameter_check: CPUParameterCheck
    reference_mode: str = 'normalized_reference'

    @property
    def missing_parameters(self) -> tuple[str, ...]:
        return self.parameter_check.missing_parameters

    @property
    def invalid_parameters(self) -> tuple[str, ...]:
        return self.parameter_check.invalid_parameters

    def share_for(self, task_id: str, node_id: str) -> float | None:
        """返回``w_{v,m}``：未选中的边缘节点取零。
        
        云任务没有边缘CPU份额，云节点结果为``None``；已选边缘任务缺少或存在非法参考时间时，其KKT份额同样为``None``。
        """

        if task_id not in self.assignments:
            raise KeyError(f"Unknown current task ID: {task_id}")
        if node_id == self.cloud_node_id:
            return None
        if node_id not in self.node_results:
            raise KeyError(f"Unknown edge node ID: {node_id}")
        if self.assignments[task_id] != node_id:
            return 0.0
        return self.task_results[task_id].cpu_share


@dataclass(frozen=True, slots=True)
class _TaskRecord:
    task_id: str
    vehicle_id: Hashable
    cpu_cycles: float


@dataclass(frozen=True, slots=True)
class _AssignmentLayout:
    records: tuple[_TaskRecord, ...]
    assignments: Mapping[str, str]
    edge_node_ids: tuple[str, ...]
    cloud_node_id: str
    edge_task_ids_by_node: Mapping[str, tuple[str, ...]]
    cloud_task_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ParameterState:
    value: float | None
    missing: bool
    invalid: bool


def _readonly(mapping: Mapping[object, object]) -> Mapping:
    return MappingProxyType(dict(mapping))


def _positive_parameter(value: object, field: str) -> _ParameterState:
    if value is None:
        return _ParameterState(None, missing=True, invalid=False)
    if isinstance(value, bool):
        return _ParameterState(None, missing=False, invalid=True)
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return _ParameterState(None, missing=False, invalid=True)
    if not math.isfinite(number) or number <= 0.0:
        return _ParameterState(None, missing=False, invalid=True)
    return _ParameterState(number, missing=False, invalid=False)


def _task_records(tasks: Iterable[Task]) -> tuple[_TaskRecord, ...]:
    try:
        current_tasks = tuple(tasks)
    except TypeError as error:
        raise CPUKKTError("tasks must be an iterable of current-slot Task objects") from error
    records: list[_TaskRecord] = []
    seen_ids: set[str] = set()
    for task in current_tasks:
        task_id = getattr(task, "task_id", None)
        vehicle_id = getattr(task, "vehicle_id", None)
        raw_cycles = getattr(task, "cpu_cycles", None)
        if raw_cycles is None:
            raw_cycles = getattr(task, "computation_cycles", None)
        if not isinstance(task_id, str) or not task_id:
            raise CPUKKTError("every current task must have a nonempty string task_id")
        if task_id in seen_ids:
            raise CPUKKTError(f"duplicate task_id in current slot: {task_id}")
        if vehicle_id is None:
            raise CPUKKTError(f"task {task_id} has no vehicle_id")
        try:
            hash(vehicle_id)
        except TypeError as error:
            raise CPUKKTError(f"task {task_id} vehicle_id must be hashable") from error
        state = _positive_parameter(raw_cycles, f"task[{task_id}].cpu_cycles")
        if state.value is None:
            raise CPUKKTError(
                f"task {task_id} cpu_cycles must be finite and greater than zero"
            )
        records.append(_TaskRecord(task_id, vehicle_id, state.value))
        seen_ids.add(task_id)
    return tuple(records)


def _assignment_layout(
    tasks: Iterable[Task],
    assignments: Mapping[str, str],
    edge_node_ids: Iterable[str],
    cloud_node_id: str,
) -> _AssignmentLayout:
    records = _task_records(tasks)
    if not isinstance(assignments, Mapping):
        raise InvalidOffloadingAssignmentError("assignments must map task_id to node_id")
    if not isinstance(cloud_node_id, str) or not cloud_node_id:
        raise InvalidOffloadingAssignmentError("cloud_node_id must be a nonempty string")
    try:
        edge_ids = tuple(edge_node_ids)
    except TypeError as error:
        raise InvalidOffloadingAssignmentError("edge_node_ids must be iterable") from error
    if any(not isinstance(node_id, str) or not node_id for node_id in edge_ids):
        raise InvalidOffloadingAssignmentError("edge node IDs must be nonempty strings")
    if len(set(edge_ids)) != len(edge_ids):
        raise InvalidOffloadingAssignmentError("edge_node_ids contains duplicates")
    if cloud_node_id in edge_ids:
        raise InvalidOffloadingAssignmentError("cloud node ID conflicts with an edge node ID")

    task_ids = tuple(record.task_id for record in records)
    expected = set(task_ids)
    supplied = set(assignments)
    missing = expected - supplied
    extra = supplied - expected
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append(f"missing task IDs: {sorted(missing)}")
        if extra:
            details.append(f"unknown task IDs: {sorted(extra, key=str)}")
        raise InvalidOffloadingAssignmentError(
            "assignment must cover the current task set exactly (" + "; ".join(details) + ")"
        )

    known_nodes = set(edge_ids) | {cloud_node_id}
    normalized_assignments: dict[str, str] = {}
    groups: dict[str, list[str]] = {node_id: [] for node_id in edge_ids}
    cloud_tasks: list[str] = []
    for task_id in task_ids:
        node_id = assignments[task_id]
        if not isinstance(node_id, str) or node_id not in known_nodes:
            raise InvalidOffloadingAssignmentError(
                f"assignment for {task_id} references unknown node {node_id!r}"
            )
        normalized_assignments[task_id] = node_id
        if node_id == cloud_node_id:
            cloud_tasks.append(task_id)
        else:
            groups[node_id].append(task_id)
    frozen_groups = {node_id: tuple(ids) for node_id, ids in groups.items()}
    return _AssignmentLayout(
        records=records,
        assignments=_readonly(normalized_assignments),
        edge_node_ids=edge_ids,
        cloud_node_id=cloud_node_id,
        edge_task_ids_by_node=_readonly(frozen_groups),
        cloud_task_ids=tuple(cloud_tasks),
    )


def _reference_parameter_states(
    layout: _AssignmentLayout,
    reference_times_s: Mapping[str, object] | None,
) -> dict[str, _ParameterState]:
    if reference_times_s is not None and not isinstance(reference_times_s, Mapping):
        raise CPUParameterValidationError("reference_times_s must map task_id to seconds")
    if reference_times_s is None:
        supplied: Mapping[str, object] = {}
    else:
        supplied = reference_times_s
    current_ids = {record.task_id for record in layout.records}
    extras = set(supplied) - current_ids
    if extras:
        raise CPUParameterValidationError(
            f"reference_times_s contains non-current task IDs: {sorted(extras, key=str)}"
        )
    return {
        record.task_id: _positive_parameter(
            supplied.get(record.task_id), f"reference_times_s[{record.task_id}]"
        )
        for record in layout.records
    }


def _frequency_parameter_states(
    node_ids: Iterable[str],
    frequencies: Mapping[str, object] | None,
    field: str,
) -> dict[str, _ParameterState]:
    ids = tuple(node_ids)
    if frequencies is not None and not isinstance(frequencies, Mapping):
        raise CPUParameterValidationError(f"{field} must be a node_id-to-cycle/s mapping")
    if frequencies is None:
        supplied: Mapping[str, object] = {}
    else:
        supplied = frequencies
    extras = set(supplied) - set(ids)
    if extras:
        raise CPUParameterValidationError(
            f"{field} contains unknown node IDs: {sorted(extras, key=str)}"
        )
    return {
        node_id: _positive_parameter(supplied.get(node_id), f"{field}[{node_id}]")
        for node_id in ids
    }


def _merge_unique(*groups: Iterable[str]) -> tuple[str, ...]:
    merged: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for item in group:
            if item not in seen:
                merged.append(item)
                seen.add(item)
    return tuple(merged)


def build_edge_task_sets(
    tasks: Iterable[Task],
    assignments: Mapping[str, str],
    edge_node_ids: Iterable[str],
    cloud_node_id: str,
) -> Mapping[str, tuple[Task, ...]]:
    """按边缘节点对当前任务分组，云任务另行处理。
    
    验证完整任务节点映射；无线可达性与缓存资格由GA候选构造负责。
    """

    current_tasks = tuple(tasks)
    layout = _assignment_layout(current_tasks, assignments, edge_node_ids, cloud_node_id)
    task_by_id = {task.task_id: task for task in current_tasks}
    return _readonly(
        {
            node_id: tuple(task_by_id[task_id] for task_id in task_ids)
            for node_id, task_ids in layout.edge_task_ids_by_node.items()
        }
    )


def allocate_edge_cpu(
    tasks: Iterable[Task],
    assignments: Mapping[str, str],
    reference_times_s: Mapping[str, object] | None,
    edge_node_ids: Iterable[str],
    cloud_node_id: str,
    edge_cpu_frequency_hz: Mapping[str, object] | None = None,
    *, reference_policy: ReferenceTimePolicy | None = None,
) -> EdgeCPUAllocation:
    """对每个非空边缘节点独立应用式(93)。
    
    参考时间缺失或非法只影响对应节点的份额。节点CPU频率缺失时仍可给出有效份额，但乘子为``None``。
    空节点不要求参考时间或CPU频率。
    """

    current_tasks = tuple(tasks)
    layout = _assignment_layout(current_tasks, assignments, edge_node_ids, cloud_node_id)
    policy, references = reference_context(
        (r.task_id for r in layout.records), reference_times_s, reference_policy)
    if policy.raw:
        return _allocate_uniform_raw(layout, references, edge_cpu_frequency_hz, policy)
    reference_states = _reference_parameter_states(layout, reference_times_s)
    frequency_states = _frequency_parameter_states(
        layout.edge_node_ids, edge_cpu_frequency_hz, "edge_cpu_frequency_hz"
    )
    return _allocate_normalized(layout, reference_states, frequency_states, policy)


def _allocate_normalized(layout, reference_states, frequency_states, policy):
    record_by_id = {record.task_id: record for record in layout.records}

    shares: dict[str, float | None] = {record.task_id: None for record in layout.records}
    node_results: dict[str, NodeCPUResult] = {}
    missing: list[str] = []
    invalid: list[str] = []
    all_allocation_ready = True

    for node_id, task_ids in layout.edge_task_ids_by_node.items():
        if not task_ids:
            node_results[node_id] = NodeCPUResult(
                node_id=node_id,
                assigned_task_ids=(),
                total_cpu_share=None,
                A_m=None,
                lagrange_multiplier=None,
                result_status="empty",
            )
            continue

        node_reference_states = [reference_states[task_id] for task_id in task_ids]
        node_missing_refs = tuple(
            f"reference_times_s[{task_id}]"
            for task_id, state in zip(task_ids, node_reference_states)
            if state.missing
        )
        node_invalid_refs = tuple(
            f"reference_times_s[{task_id}]"
            for task_id, state in zip(task_ids, node_reference_states)
            if state.invalid
        )
        missing.extend(node_missing_refs)
        invalid.extend(node_invalid_refs)
        if node_missing_refs or node_invalid_refs:
            all_allocation_ready = False
            frequency_state = frequency_states[node_id]
            if frequency_state.missing:
                missing.append(f"edge_cpu_frequency_hz[{node_id}]")
            if frequency_state.invalid:
                invalid.append(f"edge_cpu_frequency_hz[{node_id}]")
            node_results[node_id] = NodeCPUResult(
                node_id=node_id,
                assigned_task_ids=task_ids,
                total_cpu_share=None,
                A_m=None,
                lagrange_multiplier=None,
                result_status=(
                    "invalid_reference_time"
                    if node_invalid_refs
                    else "missing_reference_time"
                ),
            )
            continue

        weights: list[float] = []
        for task_id, state in zip(task_ids, node_reference_states):
            assert state.value is not None
            cycles = record_by_id[task_id].cpu_cycles
            weight = math.sqrt(cycles) / math.sqrt(state.value)
            if not math.isfinite(weight) or weight <= 0.0:
                raise CPUKKTError(f"normalized CPU weight for task {task_id} is not finite and positive")
            weights.append(weight)
        try:
            A_m = math.fsum(weights)
        except OverflowError as error:
            raise CPUKKTError(f"A_m overflows for edge node {node_id}") from error
        if not math.isfinite(A_m) or A_m <= 0.0:
            raise CPUKKTError(f"A_m for edge node {node_id} is not finite and positive")
        for task_id, weight in zip(task_ids, weights):
            shares[task_id] = weight / A_m
        share_total = math.fsum(shares[task_id] for task_id in task_ids if shares[task_id] is not None)

        frequency_state = frequency_states[node_id]
        if frequency_state.missing:
            missing.append(f"edge_cpu_frequency_hz[{node_id}]")
        if frequency_state.invalid:
            invalid.append(f"edge_cpu_frequency_hz[{node_id}]")
        multiplier: float | None = None
        if frequency_state.value is not None:
            multiplier = (A_m * A_m) / frequency_state.value
            if not math.isfinite(multiplier) or multiplier <= 0.0:
                raise CPUKKTError(f"KKT multiplier for edge node {node_id} is not finite and positive")
            status = "complete"
        elif frequency_state.invalid:
            status = "allocation_ready_invalid_cpu_frequency"
        else:
            status = "allocation_ready_missing_cpu_frequency"
        node_results[node_id] = NodeCPUResult(
            node_id=node_id,
            assigned_task_ids=task_ids,
            total_cpu_share=share_total,
            A_m=A_m,
            lagrange_multiplier=multiplier,
            result_status=status,
        )

    return EdgeCPUAllocation(
        cpu_share_by_task_id=_readonly(shares),
        edge_task_ids_by_node=layout.edge_task_ids_by_node,
        node_results=_readonly(node_results),
        missing_parameters=_merge_unique(missing),
        invalid_parameters=_merge_unique(invalid),
        allocation_ready=all_allocation_ready,
        reference_policy=policy,
    )


def _allocate_uniform_raw(layout, references, frequencies, policy):
    """按sqrt(L)分配；R与归一化A、乘子分别返回，不虚构T0。"""
    freq = _frequency_parameter_states(layout.edge_node_ids, frequencies, 'edge_cpu_frequency_hz')
    records = {r.task_id: r for r in layout.records}
    shares = {r.task_id: None for r in layout.records}
    nodes, missing, invalid = {}, [], []
    T0 = next(iter(references.values()), None)
    for node, ids in layout.edge_task_ids_by_node.items():
        if not ids:
            nodes[node] = NodeCPUResult(node, (), None, None, None, 'empty', 0.0, None)
            continue
        weights = [math.sqrt(records[t].cpu_cycles) for t in ids]
        R = math.fsum(weights)
        if not math.isfinite(R) or R <= 0:
            raise CPUKKTError('Raw CPU aggregate must be finite and positive')
        for task, weight in zip(ids, weights):
            shares[task] = weight / R
        frequency = freq[node]
        if frequency.missing:
            missing.append(f'edge_cpu_frequency_hz[{node}]')
        if frequency.invalid:
            invalid.append(f'edge_cpu_frequency_hz[{node}]')
        raw_multiplier = R * R / frequency.value if frequency.value is not None else None
        A = R / math.sqrt(T0) if T0 is not None else None
        multiplier = raw_multiplier / T0 if T0 is not None and raw_multiplier is not None else None
        if any(v is not None and (not math.isfinite(v) or v <= 0)
               for v in (A, multiplier, raw_multiplier)):
            raise CPUKKTError('CPU aggregate or multiplier is not representable')
        nodes[node] = NodeCPUResult(node, ids, math.fsum(shares[t] for t in ids),
            A, multiplier, 'complete' if multiplier is not None else 'raw_allocation_ready',
            R, raw_multiplier)
    return EdgeCPUAllocation(_readonly(shares), layout.edge_task_ids_by_node,
        _readonly(nodes), tuple(missing), tuple(invalid), True, policy)


def evaluate_compute_delays(
    tasks: Iterable[Task],
    assignments: Mapping[str, str],
    allocation: EdgeCPUAllocation,
    edge_cpu_frequency_hz: Mapping[str, object] | None,
    cloud_node_id: str,
    cloud_cpu_frequency_hz: object | None,
    reference_times_s: Mapping[str, object] | None = None,
    *, reference_policy: ReferenceTimePolicy | None = None, cloud_allocation=None,
) -> ComputeDelayEvaluation:
    """按固定分配计算式(17)/(21)的纯CPU时延。"""

    current_tasks = tuple(tasks)
    layout = _assignment_layout(
        current_tasks,
        assignments,
        allocation.edge_task_ids_by_node.keys(),
        cloud_node_id,
    )
    if set(allocation.cpu_share_by_task_id) != {
        record.task_id for record in layout.records
    }:
        raise CPUKKTError("CPU allocation result does not match the current task set")
    if dict(allocation.edge_task_ids_by_node) != dict(layout.edge_task_ids_by_node):
        raise CPUKKTError("CPU allocation result does not match the current assignment")

    policy, references = reference_context((r.task_id for r in layout.records),
        reference_times_s, reference_policy or allocation.reference_policy)
    if allocation.reference_policy is not None and policy != allocation.reference_policy:
        raise CPUParameterValidationError('CPU allocation and delay reference policies differ')
    reference_states = _reference_parameter_states(layout, references)
    edge_frequency_states = _frequency_parameter_states(
        layout.edge_node_ids, edge_cpu_frequency_hz, "edge_cpu_frequency_hz"
    )
    return _compute_checked_delays(layout, allocation, reference_states, edge_frequency_states,
                                   cloud_cpu_frequency_hz, cloud_allocation)


def _compute_checked_delays(layout, allocation, reference_states, edge_frequency_states,
                            cloud_cpu_frequency_hz, cloud_allocation):
    cloud_node_id = layout.cloud_node_id
    cloud_rows = cloud_allocation.by_task if cloud_allocation is not None else {}
    if layout.cloud_task_ids and not cloud_rows:
        if cloud_allocation is None:
            raise CPUKKTError('Cloud compute delays require an explicit shared allocation')
        missing_cloud = cloud_allocation.issues
    else:
        missing_cloud = ()
    task_results: dict[str, TaskCPUResult] = {}
    missing: list[str] = []
    invalid: list[str] = []
    delays_ready = True
    normalized_ready = True

    for record in layout.records:
        task_id = record.task_id
        node_id = layout.assignments[task_id]
        reference_state = reference_states[task_id]
        reference_time = reference_state.value
        if reference_state.missing:
            missing.append(f"reference_times_s[{task_id}]")
        if reference_state.invalid:
            invalid.append(f"reference_times_s[{task_id}]")

        if node_id == cloud_node_id:
            row = cloud_rows.get(task_id)
            if row is None:
                missing.extend(missing_cloud)
                delays_ready = normalized_ready = False
                status = "cloud_allocation_unavailable"
                delay = allocated_frequency = None
            else:
                if (row.vehicle_id != record.vehicle_id or row.cpu_cycles != record.cpu_cycles
                        or row.reference_s != reference_time):
                    raise CPUKKTError(f'Cloud allocation inputs differ for task {task_id}')
                allocated_frequency = row.cpu_cycle_per_s
                delay = row.compute_delay_s
                status = "complete"
            normalized = (
                delay / reference_time
                if delay is not None and reference_time is not None
                else None
            )
            task_results[task_id] = TaskCPUResult(
                task_id=task_id,
                vehicle_id=record.vehicle_id,
                node_id=node_id,
                cpu_share=(allocated_frequency / cloud_cpu_frequency_hz if row is not None else None),
                allocated_cpu_frequency_hz=allocated_frequency,
                compute_delay_s=delay,
                reference_time_s=reference_time,
                normalized_compute_delay=normalized,
                result_status=status,
            )
            continue

        share = allocation.cpu_share_by_task_id[task_id]
        frequency_state = edge_frequency_states[node_id]
        if frequency_state.missing:
            missing.append(f"edge_cpu_frequency_hz[{node_id}]")
        if frequency_state.invalid:
            invalid.append(f"edge_cpu_frequency_hz[{node_id}]")
        if share is None:
            delays_ready = False
            normalized_ready = False
            status = (
                "invalid_reference_time"
                if reference_state.invalid
                else "missing_reference_time"
            )
            allocated_frequency = None
            delay = None
        elif frequency_state.value is None:
            delays_ready = False
            normalized_ready = False
            status = (
                "share_ready_invalid_edge_cpu_frequency"
                if frequency_state.invalid
                else "share_ready_missing_edge_cpu_frequency"
            )
            allocated_frequency = None
            delay = None
        else:
            allocated_frequency = share * frequency_state.value
            if not math.isfinite(allocated_frequency) or allocated_frequency <= 0.0:
                raise CPUKKTError(f"allocated CPU frequency for task {task_id} is invalid")
            delay = record.cpu_cycles / allocated_frequency
            if not math.isfinite(delay) or delay <= 0.0:
                raise CPUKKTError(f"compute delay for task {task_id} is not finite and positive")
            normalized_ready = normalized_ready and reference_time is not None
            status = "complete" if reference_time is not None else "compute_delay_ready_missing_reference_time"
        normalized = (
            delay / reference_time
            if delay is not None and reference_time is not None
            else None
        )
        task_results[task_id] = TaskCPUResult(
            task_id=task_id,
            vehicle_id=record.vehicle_id,
            node_id=node_id,
            cpu_share=share,
            allocated_cpu_frequency_hz=allocated_frequency,
            compute_delay_s=delay,
            reference_time_s=reference_time,
            normalized_compute_delay=normalized,
            result_status=status,
        )

    return ComputeDelayEvaluation(
        task_results=_readonly(task_results),
        missing_parameters=_merge_unique(missing),
        invalid_parameters=_merge_unique(invalid),
        compute_delays_ready=delays_ready,
        normalized_delays_ready=normalized_ready,
    )


def _slot_node_ids_and_frequencies(
    slot: EnvironmentSlot,
    edge_cpu_frequency_hz: Mapping[str, object] | None,
    cloud_cpu_frequency_hz: object | None,
) -> tuple[tuple[str, ...], dict[str, object], str, object | None]:
    edge_nodes = tuple((*slot.rsus, *slot.uavs))
    edge_ids = tuple(node.node_id for node in edge_nodes)
    if edge_cpu_frequency_hz is None:
        edge_frequencies: dict[str, object] = {
            node.node_id: node.compute_capacity_cycle_per_s for node in edge_nodes
        }
    else:
        if not isinstance(edge_cpu_frequency_hz, Mapping):
            raise CPUParameterValidationError(
                "edge_cpu_frequency_hz must map edge node IDs to cycle/s"
            )
        edge_frequencies = dict(edge_cpu_frequency_hz)
    cloud_node_id = slot.cloud.node_id
    cloud_frequency = cloud_cpu_frequency_hz
    if cloud_frequency is None:
        cloud_frequency = slot.cloud.shared_cpu_capacity_cycle_per_s
    return edge_ids, edge_frequencies, cloud_node_id, cloud_frequency


def check_cpu_parameters(
    slot: EnvironmentSlot,
    assignments: Mapping[str, str],
    reference_times_s: Mapping[str, object] | None,
    edge_cpu_frequency_hz: Mapping[str, object] | None = None,
    cloud_cpu_frequency_hz: object | None = None,
    *, reference_policy: ReferenceTimePolicy | None = None,
) -> CPUParameterCheck:
    """仅检查``slot``中实际任务及非空边缘节点所需参数。"""

    edge_ids, edge_frequencies, cloud_id, cloud_frequency = _slot_node_ids_and_frequencies(
        slot, edge_cpu_frequency_hz, cloud_cpu_frequency_hz
    )
    layout = _assignment_layout(slot.tasks, assignments, edge_ids, cloud_id)
    policy, references = reference_context((r.task_id for r in layout.records),
        reference_times_s, reference_policy)
    refs = _reference_parameter_states(layout, references)
    edge_freqs = _frequency_parameter_states(
        edge_ids, edge_frequencies, "edge_cpu_frequency_hz"
    )
    cloud_freq = _positive_parameter(cloud_frequency, "cloud_cpu_frequency_hz")
    return _check_layout_parameters(layout, policy, refs, edge_freqs, cloud_freq)


def _check_layout_parameters(layout, policy, refs, edge_freqs, cloud_freq):
    cloud_id = layout.cloud_node_id
    allocation_missing: list[str] = []
    allocation_invalid: list[str] = []
    lagrange_missing: list[str] = []
    lagrange_invalid: list[str] = []
    delay_missing: list[str] = []
    delay_invalid: list[str] = []
    normalized_missing: list[str] = []
    normalized_invalid: list[str] = []
    all_missing: list[str] = []
    all_invalid: list[str] = []

    for record in layout.records:
        reference = refs[record.task_id]
        ref_name = f"reference_times_s[{record.task_id}]"
        if reference.missing:
            all_missing.append(ref_name)
            normalized_missing.append(ref_name)
        if reference.invalid:
            all_invalid.append(ref_name)
            normalized_invalid.append(ref_name)
        cloud_task = layout.assignments[record.task_id] == cloud_id
        if reference.missing:
            lagrange_missing.append(ref_name)
            if cloud_task or not policy.raw:
                allocation_missing.append(ref_name)
                delay_missing.append(ref_name)
        if reference.invalid:
            lagrange_invalid.append(ref_name)
            if cloud_task or not policy.raw:
                allocation_invalid.append(ref_name)
                delay_invalid.append(ref_name)

    for node_id, task_ids in layout.edge_task_ids_by_node.items():
        if not task_ids:
            continue
        frequency = edge_freqs[node_id]
        name = f"edge_cpu_frequency_hz[{node_id}]"
        if frequency.missing:
            all_missing.append(name)
            lagrange_missing.append(name)
            delay_missing.append(name)
        if frequency.invalid:
            all_invalid.append(name)
            lagrange_invalid.append(name)
            delay_invalid.append(name)

    if layout.cloud_task_ids:
        if cloud_freq.missing:
            all_missing.append("cloud_cpu_frequency_hz")
            delay_missing.append("cloud_cpu_frequency_hz")
        if cloud_freq.invalid:
            all_invalid.append("cloud_cpu_frequency_hz")
            delay_invalid.append("cloud_cpu_frequency_hz")

    allocation_missing_all = _merge_unique(allocation_missing, allocation_invalid)
    lagrange_missing_all = _merge_unique(lagrange_missing, lagrange_invalid)
    delay_missing_all = _merge_unique(delay_missing, delay_invalid)
    normalized_missing_all = _merge_unique(
        delay_missing, delay_invalid, normalized_missing, normalized_invalid
    )
    missing_all = _merge_unique(all_missing)
    invalid_all = _merge_unique(all_invalid)
    return CPUParameterCheck(
        missing_parameters=missing_all,
        invalid_parameters=invalid_all,
        allocation_missing_parameters=_merge_unique(allocation_missing_all),
        lagrange_missing_parameters=_merge_unique(lagrange_missing_all),
        compute_delay_missing_parameters=_merge_unique(delay_missing_all),
        normalized_delay_missing_parameters=_merge_unique(normalized_missing_all),
        allocation_ready=not allocation_missing_all,
        lagrange_multipliers_ready=not lagrange_missing_all,
        compute_delays_ready=not delay_missing_all,
        normalized_delays_ready=not normalized_missing_all,
    )


def solve_snapshot_kkt(snapshot, assignments, *, task_ids=None, edge_node_id=None):
    """使用求解快照的同一合法域，并把校验后的方案交给 KKT 数学内核。"""
    from optimization.solve_snapshot import SolveSnapshot

    if not isinstance(snapshot, SolveSnapshot):
        raise InvalidOffloadingAssignmentError('KKT requires a SolveSnapshot')
    if (task_ids is None) != (edge_node_id is None):
        raise InvalidOffloadingAssignmentError('Local KKT requires explicit task and receiver scopes')
    ids = snapshot.validate_assignment(assignments, task_ids)
    slot = snapshot.environment
    references = snapshot.reference_times_s
    frequencies = snapshot.edge_cpu_cycle_per_s
    if edge_node_id is not None:
        if edge_node_id not in frequencies or any(node != edge_node_id for node in assignments.values()):
            raise InvalidOffloadingAssignmentError('Local KKT assignment must use its current edge receiver')
        by_id = {task.task_id: task for task in slot.tasks}
        tasks = tuple(by_id[task_id] for task_id in ids)
        slot = replace(slot, tasks=tasks, active_vehicle_ids=tuple(t.vehicle_id for t in tasks),
                       rsus=tuple(n for n in slot.rsus if n.node_id == edge_node_id),
                       uavs=tuple(n for n in slot.uavs if n.node_id == edge_node_id))
        references = {task_id: references[task_id] for task_id in ids if task_id in references}
        frequencies = {edge_node_id: frequencies[edge_node_id]}
    return solve_kkt_cpu_allocation(slot, assignments, references, frequencies,
        reference_policy=snapshot.reference_policy,
        cloud_allocation=snapshot.cloud_allocation if edge_node_id is None else None)


def solve_kkt_cpu_allocation(
    slot: EnvironmentSlot,
    assignments: Mapping[str, str],
    reference_times_s: Mapping[str, object] | None,
    edge_cpu_frequency_hz: Mapping[str, object] | None = None,
    cloud_cpu_frequency_hz: object | None = None,
    *, reference_policy: ReferenceTimePolicy | None = None, cloud_allocation=None,
) -> KKTCPUResult:
    """对当前``EnvironmentSlot``快照求解KKT CPU分配。
    
    分配格式为``{task_id: node_id}``，每个任务恰好对应一个已知边缘或云节点。
    频率参数未单独提供时，读取``EnvironmentSlot``已有可选值；缺项保持缺失，不补默认值。
    """

    edge_ids, edge_frequencies, cloud_id, cloud_frequency = _slot_node_ids_and_frequencies(
        slot, edge_cpu_frequency_hz, cloud_cpu_frequency_hz
    )
    layout = _assignment_layout(slot.tasks, assignments, edge_ids, cloud_id)
    policy, references = reference_context((r.task_id for r in layout.records),
        reference_times_s, reference_policy)
    if cloud_cpu_frequency_hz is not None and cloud_cpu_frequency_hz != slot.cloud.shared_cpu_capacity_cycle_per_s:
        raise CPUParameterValidationError('Cloud capacity must come from the current topology')
    if layout.cloud_task_ids:
        if cloud_allocation is None:
            cloud_allocation = allocate_cloud(slot, (t for t in slot.tasks if assignments[t.task_id] == cloud_id), references)
        check_cloud_allocation(slot, cloud_allocation, layout.cloud_task_ids)
    # 三个阶段共享相同任务布局和经校验的参考时间、容量。
    reference_states = _reference_parameter_states(layout, references)
    frequency_states = _frequency_parameter_states(edge_ids, edge_frequencies, "edge_cpu_frequency_hz")
    cloud_state = _positive_parameter(cloud_frequency, "cloud_cpu_frequency_hz")
    parameter_check = _check_layout_parameters(layout, policy, reference_states, frequency_states, cloud_state)
    allocation = (_allocate_uniform_raw(layout, references, edge_frequencies, policy) if policy.raw else
                  _allocate_normalized(layout, reference_states, frequency_states, policy))
    delays = _compute_checked_delays(layout, allocation, reference_states, frequency_states,
                                    cloud_frequency, cloud_allocation)

    # 就绪结果覆盖所有返回字段使用的参数，
    # 包括归一化计算时延；云任务的原始计算时延就绪状态
    # 另行保留，因为其计算时间不依赖T_v^ref。
    combined_missing = _merge_unique(
        parameter_check.missing_parameters,
        allocation.missing_parameters,
        delays.missing_parameters,
    )
    combined_invalid = _merge_unique(
        parameter_check.invalid_parameters,
        allocation.invalid_parameters,
        delays.invalid_parameters,
    )
    if combined_missing != parameter_check.missing_parameters or combined_invalid != parameter_check.invalid_parameters:
        parameter_check = CPUParameterCheck(
            missing_parameters=combined_missing,
            invalid_parameters=combined_invalid,
            allocation_missing_parameters=parameter_check.allocation_missing_parameters,
            lagrange_missing_parameters=parameter_check.lagrange_missing_parameters,
            compute_delay_missing_parameters=parameter_check.compute_delay_missing_parameters,
            normalized_delay_missing_parameters=parameter_check.normalized_delay_missing_parameters,
            allocation_ready=parameter_check.allocation_ready,
            lagrange_multipliers_ready=parameter_check.lagrange_multipliers_ready,
            compute_delays_ready=parameter_check.compute_delays_ready,
            normalized_delays_ready=parameter_check.normalized_delays_ready,
        )

    return KKTCPUResult(
        slot=getattr(slot, "slot", None),
        assignments=layout.assignments,
        cloud_node_id=cloud_id,
        edge_task_ids_by_node=layout.edge_task_ids_by_node,
        cloud_task_ids=layout.cloud_task_ids,
        task_results=delays.task_results,
        node_results=allocation.node_results,
        parameter_check=parameter_check,
        reference_mode=policy.mode,
    )


__all__ = [
    "ReferenceTimePolicy",
    "reference_context",
    "CPUKKTError",
    "CPUParameterCheck",
    "CPUParameterValidationError",
    "ComputeDelayEvaluation",
    "EdgeCPUAllocation",
    "InvalidOffloadingAssignmentError",
    "KKTCPUResult",
    "NodeCPUResult",
    "TaskCPUResult",
    "allocate_edge_cpu",
    "build_edge_task_sets",
    "check_cpu_parameters",
    "evaluate_compute_delays",
    "solve_kkt_cpu_allocation",
    "solve_snapshot_kkt",
]
