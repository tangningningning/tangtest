"""维护生效缓存快照，原子提交全节点缓存事件。"""
from __future__ import annotations

from dataclasses import dataclass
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
        self._version_slots = dict.fromkeys(self._nodes, 0)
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

    def _prepare_event(self, slot, configurations):
        if isinstance(slot, bool) or not isinstance(slot, int) or slot <= self._last_action_slot:
            raise EnvironmentConfigurationError('Cache events require a new slot >= 2')
        if set(configurations) != set(self._nodes):
            raise EnvironmentConfigurationError('Joint cache action must cover every edge node')
        if any(vector[0] is None for vector in self._initial.values()):
            raise EnvironmentConfigurationError('Cannot update unknown initial cache state')
        candidate = CacheManager(tuple(self._nodes.values()), initial_cache_by_node=configurations,
                                 service_sizes_bit=self._service_sizes)
        if any(value[2] is not True for value in candidate._initial.values()):
            raise EnvironmentConfigurationError('Event cache capacity must be fully verified')
        added = {node: sum(self._service_sizes[f] * max(candidate._initial[node][0][f] - self._initial[node][0][f], 0)
                           for f in TASK_TYPES) for node in self._nodes}
        candidate._last_action_slot = slot
        candidate._version_slots = {
            node: slot if candidate._initial[node][0] != self._initial[node][0] else self._version_slots[node]
            for node in self._nodes
        }
        return candidate, MappingProxyType(added)

    def preview_event(self, slot, configurations):
        """核验容量后产生只读候选，保持环境当前缓存和版本。"""
        candidate, added = self._prepare_event(slot, configurations)
        return candidate.snapshot(slot), added

    def apply_event(self, slot: int, configurations: Mapping[str, Mapping[int, int]]) -> Mapping[str, int]:
        """原子提交全部节点的已验证动作，只有新增实例计下载量。"""
        candidate, added = self._prepare_event(slot, configurations)
        self._initial = candidate._initial
        self._version_slots = candidate._version_slots
        self._last_action_slot = slot
        return added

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
                version_slot=self._version_slots[node_id],
            )
        return MappingProxyType(snapshots)


def observe_local_unmet_demand(
    slot, potential_rates, previous_ema, ema_delta, *, baseline_ema=None, reset_satisfied=False
):
    """统计节点潜在服务区域的请求及其剩余边缘供给缺口，并更新缺口 EMA。"""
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
