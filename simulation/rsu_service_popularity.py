"""按请求产生时的RSU归属统计服务需求，独立于缓存和卸载决策。"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

from simulation.task_generation import TASK_TYPES

if TYPE_CHECKING:
    from simulation.simulation_environment import EnvironmentSlot


NEAREST_COVERED_RSU = 'nearest_covered_rsu'
VERIFIED_ASSOCIATION_ONLY = 'verified_association_only'


@dataclass(frozen=True, slots=True)
class RequestEvent:
    task_id: str
    vehicle_id: str
    service_type: int
    slot: int
    source_time_s: float
    rsu_id: str | None
    association_status: str
    possible_rsu_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LocalServicePopularity:
    current_counts: Mapping[int, int]
    window_counts: Mapping[int, int] | None
    window_total: int | None
    unresolved_window_requests: int | None
    requests_per_second: Mapping[int, float] | None
    popularity: Mapping[int, float] | None
    status: str


@dataclass(frozen=True, slots=True)
class RSUPopularitySnapshot:
    slot: int
    source_time_s: float
    window_slots: int | None
    observed_slots: int
    window_start_slot: int | None
    by_rsu: Mapping[str, LocalServicePopularity]
    events: tuple[RequestEvent, ...]
    unassociated_counts: Mapping[int, int]
    unresolved_counts: Mapping[int, int]
    metadata: Mapping[str, str | int | float | None]

    @property
    def unassociated_requests(self) -> tuple[RequestEvent, ...]:
        return tuple(event for event in self.events if event.rsu_id is None and not event.possible_rsu_ids)

    @property
    def unresolved_requests(self) -> tuple[RequestEvent, ...]:
        return tuple(event for event in self.events if event.possible_rsu_ids)


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _nearest_covered_rsu(slot, vehicle_id):
    """使用同一当期覆盖快照，对未知几何保留未决状态。"""
    vehicle = slot.vehicles.get(vehicle_id)
    relation = slot.reachability_by_vehicle.get(vehicle_id)
    rsu_ids = tuple(node.node_id for node in slot.rsus)
    if not rsu_ids:
        return None, 'no_rsu_coverage', ()
    if vehicle is None or vehicle.position_xy_m is None or relation is None or relation.vehicle_id != vehicle_id:
        return None, 'coverage_unknown', rsu_ids
    candidates, unknown = [], []
    for node in slot.rsus:
        node_id = node.node_id
        xy = node.position_xy_m
        radius = node.communication_radius_m
        distance = relation.distances_m.get(node_id)
        covered = relation.within_coverage.get(node_id)
        if (not isinstance(xy, (tuple, list)) or len(xy) != 2 or not all(map(_finite_number, xy))
            or not _finite_number(radius) or radius <= 0 or not _finite_number(distance) or distance < 0
            or type(covered) is not bool or covered != (distance <= radius)):
            unknown.append(node_id)
        elif covered:
            candidates.append((distance, node_id))
    if unknown:
        return None, 'coverage_unknown', tuple(sorted([node for _, node in candidates] + unknown))
    if candidates:
        return min(candidates)[1], 'associated', ()
    return None, 'no_rsu_coverage', ()


def request_events(slot: EnvironmentSlot, association_by_vehicle: Mapping[str, str | None] | None = None,
                   *, strategy: str = VERIFIED_ASSOCIATION_ONLY):
    """为当前生成的每项任务冻结一次统计归属。"""
    validate_rsu_request_association_strategy(strategy)
    active = set(slot.active_vehicle_ids)
    tasks = slot.tasks
    if (len(active) != len(slot.active_vehicle_ids) or len(tasks) != len(active)
        or {task.vehicle_id for task in tasks} != active
        or len({task.task_id for task in tasks}) != len(tasks)):
        raise ValueError('RSU statistics require exactly one unique current task per active vehicle')
    labels = {} if association_by_vehicle is None else association_by_vehicle
    if not isinstance(labels, Mapping) or set(labels) - active:
        raise ValueError('RSU association labels must refer to current active vehicles')
    if strategy == NEAREST_COVERED_RSU and labels:
        raise ValueError('Nearest covered RSU statistics cannot be overridden by external labels')
    rsu_ids = tuple(node.node_id for node in slot.rsus)
    if len(set(rsu_ids)) != len(rsu_ids):
        raise ValueError('RSU IDs must be unique')

    events = []
    for task in tasks:
        if task.slot != slot.slot or type(task.service_type) is not int or task.service_type not in TASK_TYPES:
            raise ValueError('RSU statistics require current tasks with service IDs 1..10')
        vehicle = task.vehicle_id
        if strategy == NEAREST_COVERED_RSU:
            # 正式任务ID的首段为产生槽，防止同一ID被移动到下一槽再次记账。
            prefix, separator, sequence = task.task_id.partition(':') if isinstance(task.task_id, str) else ('', '', '')
            if prefix != str(slot.slot) or not separator or not sequence:
                raise ValueError('Task ID must carry its original base slot')
            node, status, possible = _nearest_covered_rsu(slot, vehicle)
            events.append(RequestEvent(task.task_id, vehicle, task.service_type, slot.slot,
                                       slot.source_time_s, node, status, possible))
            continue
        relation = slot.reachability_by_vehicle.get(vehicle)
        coverage = relation.within_coverage if relation is not None else {}
        covered = tuple(node for node in rsu_ids if coverage.get(node) is True)
        unknown = tuple(node for node in rsu_ids if coverage.get(node) is None)
        possible = ()
        if vehicle in labels:
            node = labels[vehicle]
            if node is not None and node not in covered:
                raise ValueError(f'Explicit RSU association for {vehicle} is not a verified covered node')
            status = 'associated' if node is not None else 'explicitly_unassociated'
        elif unknown:
            node, status, possible = None, 'coverage_unknown', (*covered, *unknown)
        elif len(covered) == 1:
            node, status = covered[0], 'associated'
        elif covered:
            node, status, possible = None, 'association_unresolved', covered
        else:
            node, status = None, 'no_rsu_coverage'
        events.append(RequestEvent(task.task_id, vehicle, task.service_type, slot.slot,
                                   slot.source_time_s, node, status, possible))
    return tuple(events)


def validate_popularity_window_slots(value: int | None) -> int | None:
    """空配置只允许输出已观察的当前计数，窗口长度须显式确认。"""
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError('popularity_window_slots must be null or a positive integer')
    return value


def validate_rsu_request_association_strategy(value: str) -> str:
    """验证统计策略名称，拒绝无法识别的配置。"""
    if value not in (NEAREST_COVERED_RSU, VERIFIED_ASSOCIATION_ONLY):
        raise ValueError('rsu_request_association_strategy is unsupported')
    return value


class RSUServicePopularity:
    """每回合一个连续基础时隙窗口，仅为固定RSU维护累计量。"""

    def __init__(self, window_slots: int | None, slot_duration_s: float,
                 *, strategy: str = VERIFIED_ASSOCIATION_ONLY):
        self.window_slots = validate_popularity_window_slots(window_slots)
        self.strategy = validate_rsu_request_association_strategy(strategy)
        if (type(slot_duration_s) not in (int, float) or not math.isfinite(slot_duration_s)
            or slot_duration_s <= 0):
            raise ValueError('RSU popularity requires a finite positive base slot duration')
        self.slot_duration_s = slot_duration_s
        self._history = deque()
        self._counts = Counter()
        self._unresolved = Counter()
        self._rsu_ids = None
        self._last_slot = 0
        self._last_time = None
        self._preloaded = 0
        self._history_source = None

    def seed_history(self, timed_counts, episode_start_s, rsus, *, source=None):
        """仅初始化正式首槽之前的连续只读需求计数。"""
        if self._last_slot or self._last_time is not None or self._history_source is not None or self.window_slots is None:
            raise ValueError('需求历史只能在已配置窗口的回合开始前导入一次')
        history = tuple(timed_counts)
        if len(history) > self.window_slots:
            raise ValueError('需求历史超过统计窗口')
        ids = tuple(n.node_id for n in rsus)
        for i, (time, counts) in enumerate(history):
            expected = episode_start_s - (len(history)-i)*self.slot_duration_s
            if time != expected or any(node not in ids or f not in TASK_TYPES or type(count) is not int or count < 0
                                       for (node, f), count in counts.items()):
                raise ValueError('需求历史时刻、归属或请求计数无效')
        for _, counts in history:
            self._history.append((Counter(counts), Counter()))
            self._counts.update(counts)
        if history:
            self._last_time = history[-1][0]
            self._rsu_ids = ids
            self._preloaded = len(history)
        self._history_source = source

    def configuration_metadata(self, rsu_count: int, observed=None):
        """运行配置和每槽输出共用同一组实际参数。"""
        return {
            'rsu_request_association_strategy': self.strategy,
            'popularity_window_slots': self.window_slots,
            'base_slot_duration_s': self.slot_duration_s,
            'window_duration_s': self.window_slots * self.slot_duration_s if self.window_slots is not None else None,
            'rsu_count': rsu_count,
            **({'preloaded_request_slots': self._preloaded} if self._preloaded else {}),
            **({'history_source': self._history_source, 'history_coverage_s': self._preloaded*self.slot_duration_s,
                'warming_up': (self._preloaded if observed is None else observed) < self.window_slots}
               if self._history_source is not None else {}),
        }

    def advance(self, slot: EnvironmentSlot, association_by_vehicle=None) -> RSUPopularitySnapshot:
        """单槽只入窗一次，历史归属随旧槽一起淘汰。"""
        if type(slot.slot) is not int or slot.slot != self._last_slot + 1:
            raise ValueError('RSU popularity requires one update per consecutive base slot starting at 1')
        if not math.isfinite(slot.source_time_s) or (self._last_time is not None and not math.isclose(
                slot.source_time_s - self._last_time, self.slot_duration_s, rel_tol=0., abs_tol=1e-9)):
            raise ValueError('RSU popularity source timestamps must follow the base slot interval')
        rsu_ids = tuple(node.node_id for node in slot.rsus)
        if self._rsu_ids is not None and self._rsu_ids != rsu_ids:
            raise ValueError('RSU popularity topology changed during the episode')
        events = request_events(slot, association_by_vehicle, strategy=self.strategy)
        counts = Counter((event.rsu_id, event.service_type) for event in events if event.rsu_id is not None)
        unassociated = Counter(event.service_type for event in events if event.rsu_id is None and not event.possible_rsu_ids)
        unresolved_by_service = Counter(event.service_type for event in events if event.possible_rsu_ids)
        unresolved = Counter(node for event in events for node in event.possible_rsu_ids)

        if self.window_slots is not None:
            if len(self._history) == self.window_slots:
                old_counts, old_unresolved = self._history.popleft()
                self._counts.subtract(old_counts)
                self._unresolved.subtract(old_unresolved)
            self._history.append((counts, unresolved))
            self._counts.update(counts)
            self._unresolved.update(unresolved)
        observed = len(self._history)
        by_rsu = {node: self._node_result(node, counts, observed) for node in rsu_ids}
        self._rsu_ids, self._last_slot, self._last_time = rsu_ids, slot.slot, slot.source_time_s
        return RSUPopularitySnapshot(
            slot.slot, slot.source_time_s, self.window_slots, observed,
            slot.slot - observed + 1 if observed else None, MappingProxyType(by_rsu), events,
            MappingProxyType({f: unassociated[f] for f in TASK_TYPES}),
            MappingProxyType({f: unresolved_by_service[f] for f in TASK_TYPES}),
            MappingProxyType(self.configuration_metadata(len(rsu_ids),observed)))

    def _node_result(self, node, current, observed):
        current_counts = MappingProxyType({f: current[node, f] for f in TASK_TYPES})
        if self.window_slots is None:
            return LocalServicePopularity(current_counts, None, None, None, None, None, 'window_not_configured')
        window = {f: self._counts[node, f] for f in TASK_TYPES}
        total = sum(window.values())
        unresolved = self._unresolved[node]
        rates = distribution = None
        if not unresolved and (observed == self.window_slots or (observed and self._history_source is not None)):
            duration = observed * self.slot_duration_s
            rates = MappingProxyType({f: count / duration for f, count in window.items()})
            if total:
                distribution = MappingProxyType({f: count / total for f, count in window.items()})
        status = ('warming_up' if observed < self.window_slots else 'association_unresolved' if unresolved
                  else 'ready' if total else 'no_requests')
        return LocalServicePopularity(current_counts, MappingProxyType(window), total, unresolved,
                                      rates, distribution, status)


@dataclass(frozen=True, slots=True)
class FutureRSUAssociationWeights:
    """由外部已核实的预测服务关联提供，键为 UAV ID 和固定 RSU ID。"""
    control_slot: int
    source: str
    by_uav: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True, slots=True)
class UAVRegionalDemand:
    status: str
    weighted_window_requests: Mapping[int, float] | None = None
    reasons: tuple[str, ...] = ()
    weight_source: str | None = None


def derive_uav_rsu_demand(snapshot: RSUPopularitySnapshot, uav_ids,
                          weights: FutureRSUAssociationWeights | None = None):
    """按有效未来权重加总RSU窗口请求数。函数不保存UAV状态。"""
    ids = tuple(uav_ids)
    if weights is None:
        return MappingProxyType({u: UAVRegionalDemand('missing_weights',
            reasons=('future_rsu_association_weights_by_uav', 'no_future_association_weights_supplied')) for u in ids})
    if (weights.control_slot != snapshot.slot or not isinstance(weights.source, str)
        or not weights.source.strip() or set(weights.by_uav) - set(ids)):
        raise ValueError('Future RSU association weights must identify the current control slot, source and UAV IDs')
    results = {}
    for uav in ids:
        regional = weights.by_uav.get(uav)
        if regional is None:
            results[uav] = UAVRegionalDemand('missing_weights',
                reasons=(f'future_rsu_association_weights_by_uav[{uav}]',))
            continue
        if (not isinstance(regional, Mapping) or set(regional) != set(snapshot.by_rsu)
            or any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in regional.values())):
            raise ValueError(f'Future weights for {uav} require explicit finite [0,1] values for every RSU')
        if snapshot.window_slots is None or snapshot.observed_slots < snapshot.window_slots:
            results[uav] = UAVRegionalDemand('unavailable_rsu_statistics', reasons=('complete_rsu_window',),
                                             weight_source=weights.source)
            continue
        contributing = tuple(node for node in snapshot.by_rsu if regional[node] > 0)
        unavailable = tuple(f'{node}:{snapshot.by_rsu[node].status}' for node in contributing
                            if snapshot.by_rsu[node].status not in ('ready', 'no_requests'))
        if unavailable:
            results[uav] = UAVRegionalDemand('unavailable_rsu_statistics', reasons=unavailable,
                                             weight_source=weights.source)
            continue
        values = MappingProxyType({f: math.fsum(regional[node] * snapshot.by_rsu[node].window_counts[f]
                                                for node in contributing) for f in TASK_TYPES})
        results[uav] = UAVRegionalDemand('derived', values, weight_source=weights.source)
    return MappingProxyType(results)
