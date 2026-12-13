"""维护生效缓存快照，原子提交全节点缓存事件。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from numbers import Integral
from types import MappingProxyType
from typing import Mapping, Sequence, TYPE_CHECKING

from simulation import EnvironmentConfigurationError
from simulation.task_generation import TASK_TYPES

if TYPE_CHECKING:
    from simulation.simulation_environment import EdgeNodeState


def _normalise_service_map(
    values: Mapping[object, object], *, field: str, allow_bool: bool
) -> dict[int, int]:
    normalised: dict[int, int] = {}
    for raw_service, raw_value in values.items():
        if isinstance(raw_service, bool) or not isinstance(raw_service, (str, Integral)):
            raise EnvironmentConfigurationError(f"{field} 的服务编号必须为整数或整数字符串")
        try:
            service = int(raw_service)
        except (TypeError, ValueError, OverflowError) as error:
            raise EnvironmentConfigurationError(f"{field} has a non-integer service ID") from error
        if service in normalised:
            raise EnvironmentConfigurationError(f"{field} contains duplicate service IDs")
        if isinstance(raw_value, bool) and not allow_bool:
            raise EnvironmentConfigurationError(f"{field}[{service}] must be numeric")
        try:
            value = int(raw_value)  # type: ignore[arg-type]
            exact = float(raw_value) == value  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError) as error:
            raise EnvironmentConfigurationError(f"{field}[{service}] must be an integer") from error
        if not exact:
            raise EnvironmentConfigurationError(f"{field}[{service}] must be an integer")
        normalised[service] = value
    return normalised


def deployment_bits(service_sizes_bit, flags):
    """Capacity and update accounting use service-instance bits, not task sizes."""
    return sum(service_sizes_bit[f] * flag for f, flag in zip(TASK_TYPES, flags, strict=True))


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
    # 首次配置为版本 0，之后记录本节点最后一次实际变化的时隙。
    version_slot: int = 0


class CacheManager:
    """验证c(0)，保存有效缓存，并原子地应用事件动作。"""

    def __init__(
        self,
        edge_nodes: Sequence[EdgeNodeState],
        *,
        initial_cache_by_node: Mapping[str, Mapping[object, object]] | None = None,
        service_sizes_bit: Mapping[object, object] | None = None,
    ) -> None:
        self._nodes = {node.node_id: node for node in edge_nodes}
        if len(self._nodes) != len(edge_nodes):
            raise EnvironmentConfigurationError("缓存管理器的边缘节点编号重复")
        raw_initial = dict(initial_cache_by_node or {})
        unknown_nodes = set(raw_initial) - self._nodes.keys()
        if unknown_nodes:
            raise EnvironmentConfigurationError(
                f"Initial cache references unknown/non-edge nodes: {sorted(unknown_nodes)}"
            )
        self._service_sizes = None
        if service_sizes_bit is not None:
            sizes = _normalise_service_map(
                service_sizes_bit, field="service_sizes_bit", allow_bool=False
            )
            if set(sizes) != set(TASK_TYPES) or any(value <= 0 for value in sizes.values()):
                raise EnvironmentConfigurationError(
                    "service_sizes_bit must provide a positive size for each service 1..10"
                )
            self._service_sizes = MappingProxyType(sizes)

        self._last_action_slot = 1
        self._state = {
            node_id: self._node_snapshot(node, raw_initial.get(node_id), 1)
            for node_id, node in self._nodes.items()
        }

    @property
    def service_sizes_bit(self):
        """只读的服务实例大小表，供缓存动作与成本核算使用。"""
        return self._service_sizes

    def _node_snapshot(self, node, raw, slot):
        """初始部署和后续事件使用同一套二值检查与容量计算。"""
        capacity = node.cache_capacity_bit
        missing = []
        if raw is None:
            missing.append("initial_cache_by_node")
        if capacity is None:
            missing.append("cache_capacity_bit")
        if self._service_sizes is None:
            missing.append("service_sizes_bit")

        vector = used = None
        if raw is not None:
            if not isinstance(raw, Mapping):
                raise EnvironmentConfigurationError(f"{node.node_id} 的缓存向量格式无效")
            values = _normalise_service_map(raw, field=f"cache[{node.node_id}]", allow_bool=True)
            if set(values) != set(TASK_TYPES) or any(v not in (0, 1) for v in values.values()):
                raise EnvironmentConfigurationError(f"{node.node_id} 必须为所有服务提供二值缓存状态")
            vector = MappingProxyType(values)
            if self._service_sizes is not None:
                used = deployment_bits(self._service_sizes, (values[f] for f in TASK_TYPES))
                if capacity is not None and used > capacity:
                    raise EnvironmentConfigurationError(f"{node.node_id} 缓存占用 {used} bit 超出容量 {capacity} bit")

        status = "unconfigured" if vector is None else "capacity_unverified" if missing else "valid"
        return CacheSnapshot(
            node_id=node.node_id, service_instances=vector, capacity_bit=capacity,
            used_capacity_bit=used, capacity_feasible=None if missing else True,
            initialized_at_slot=0, applies_to_slot=slot, status=status, missing_parameters=tuple(missing),
        )

    def _prepare_event(self, slot, configurations):
        """只产生候选快照，所有节点通过检查后才允许提交。"""
        if type(slot) is not int or slot <= self._last_action_slot:
            raise EnvironmentConfigurationError("缓存事件必须在首时隙之后且严格递增")
        if set(configurations) != self._nodes.keys():
            raise EnvironmentConfigurationError("联合缓存动作必须覆盖全部边缘节点")
        candidate, added = {}, {}
        for node_id, node in self._nodes.items():
            old = self._state[node_id]
            new = self._node_snapshot(node, configurations[node_id], slot)
            if old.service_instances is None or new.capacity_feasible is not True:
                raise EnvironmentConfigurationError(f"{node_id} 的原缓存或候选容量未确定")
            changed = old.service_instances != new.service_instances
            candidate[node_id] = replace(new, version_slot=slot if changed else old.version_slot)
            added[node_id] = deployment_bits(self._service_sizes,
                (new.service_instances[f] and not old.service_instances[f] for f in TASK_TYPES))
        return candidate, MappingProxyType(added)

    def preview_event(self, slot, configurations):
        """预览不改变缓存及其版本。"""
        candidate, added = self._prepare_event(slot, configurations)
        return MappingProxyType(candidate), added

    def apply_event(self, slot: int, configurations: Mapping[str, Mapping[int, int]]) -> Mapping[str, int]:
        """原子提交全部节点的已验证动作，只有新增实例计下载量。"""
        candidate, added = self._prepare_event(slot, configurations)
        self._state = candidate
        self._last_action_slot = slot
        return added

    def snapshot(self, slot: int) -> Mapping[str, CacheSnapshot]:
        if self._last_action_slot > 1 and slot < self._last_action_slot:
            raise EnvironmentConfigurationError("不能将当前缓存标记为历史时隙状态")
        return MappingProxyType({
            node_id: state if state.applies_to_slot == slot else replace(state, applies_to_slot=slot)
            for node_id, state in self._state.items()
        })


def observe_local_unmet_demand(
    slot, potential_rates, previous_ema, ema_delta, *, baseline_ema=None, reset_satisfied=False
):
    """统计节点潜在服务区域的请求及其剩余边缘供给缺口，并更新缺口 EMA。"""
    # A request is unmet only when no radio-qualified edge serves its type.
    # Attribute that indicator to each potential receiver, separately from
    # nearest-RSU request counts. No potential receiver means no local event.
    counts = {}
    for task in slot.tasks:
        service = task.service_type
        reachable = [node for node in slot.cache_state
                     if (task.vehicle_id, node) in potential_rates]
        unmet = not any(
            slot.cache_state[node].service_instances is not None
            and slot.cache_state[node].service_instances[service]
            for node in reachable
        )
        for node in reachable:
            key = node, service
            requests, unmet_requests = counts.get(key, (0, 0))
            counts[key] = requests + 1, unmet_requests + int(unmet)
    baseline = previous_ema if baseline_ema is None else baseline_ema
    for key, (requests, unmet_requests) in counts.items():
        observed = unmet_requests / requests
        if reset_satisfied and unmet_requests == 0:
            previous_ema[key] = 0.0
            continue
        previous_ema[key] = ema_delta * baseline.get(key, observed) + (1 - ema_delta) * observed
    return counts


def service_supply_gap(slot, potential_rates):
    """仅对已命中服务测量由缓存而非传播引起的独占上传代价增量。"""
    seconds = dict.fromkeys(TASK_TYPES,0.)
    no_radio = unavailable = degraded = 0
    for task in slot.tasks:
        rates = {n: potential_rates[task.vehicle_id,n] for n in slot.cache_state
                 if (task.vehicle_id,n) in potential_rates}
        if not rates:
            no_radio += 1
            continue
        present = [r for n,r in rates.items() if slot.cache_state[n].service_instances[task.service_type]]
        if not present:
            unavailable += 1
            continue
        difference = task.data_bits * (1/max(present)-1/max(rates.values()))
        seconds[task.service_type] += difference
        degraded += difference > 0
    return seconds, dict(no_radio=no_radio, unavailable=unavailable, degraded=degraded)
