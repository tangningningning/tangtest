"""模型2式(22)—(31)通信模型，与任务调度独立。

不猜测传播、无线或云速率参数。信道增益仅在本时隙有效；每个候选分配按接收节点重新等分带宽。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from network.network_topology import RSUConfig, UAVConfig, TopologyConfigurationError
from network.urban_propagation import load_urban_scene
from optimization.cloud_kkt import check_cloud_allocation

if TYPE_CHECKING:
    from simulation.simulation_environment import EnvironmentSlot
    from simulation.trajectory_replay import VehicleState
    from simulation.task_generation import Task


LinkKey: TypeAlias = tuple[str, str]


class CommunicationModelError(RuntimeError):
    """通信计算无效或不可用时的基础异常。"""


class ParameterValidationError(ValueError):
    """已配置的通信参数不符合声明的单位或范围。"""


class MissingCommunicationParametersError(CommunicationModelError):
    def __init__(self, missing_parameters: tuple[str, ...]) -> None:
        self.missing_parameters = tuple(missing_parameters)
        super().__init__("Missing communication parameters: " + ", ".join(self.missing_parameters))


class UnknownCoverageError(CommunicationModelError):
    """当前时隙的几何或配置不足以判断可达性。"""


class UnreachableLinkError(CommunicationModelError):
    """请求的边缘链路超出已配置通信范围。"""


class CoordinateUnavailableError(CommunicationModelError):
    """活动车辆缺少有效当前位置。"""


class ZeroDistanceError(CommunicationModelError):
    """距离为零时，路径增益公式出现奇异。"""


class InvalidAssignmentError(CommunicationModelError):
    """候选分配不完整或引用未知节点。"""


class StaleChannelGainError(CommunicationModelError):
    """调用方尝试复用其他时隙的信道增益。"""


class LinkCalculationError(CommunicationModelError):
    """公式产生非有限值或其他非法结果。"""


class InvalidLoSProbabilityError(LinkCalculationError):
    """空地链路参数导致概率超出[0,1]。"""


def _positive_number(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise ParameterValidationError(f"{field} must be numeric, not boolean")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ParameterValidationError(f"{field} must be numeric") from error
    if not math.isfinite(number) or number <= 0.0:
        raise ParameterValidationError(f"{field} must be finite and greater than zero")
    return number


def _finite_number(value: object, field: str) -> float:
    if isinstance(value, bool):
        raise ParameterValidationError(f"{field} must be numeric, not boolean")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ParameterValidationError(f"{field} must be numeric") from error
    if not math.isfinite(number):
        raise ParameterValidationError(f"{field} must be finite")
    return number


def _positive_distance(value: object) -> float:
    distance = _finite_number(value, "distance_m")
    if distance == 0.0:
        raise ZeroDistanceError(
            "Distance-dependent channel formula is undefined at zero distance; no epsilon is applied."
        )
    if distance < 0.0:
        raise ParameterValidationError("distance_m must be positive")
    return distance


def _link_key(value: object, field: str) -> LinkKey:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or not all(isinstance(item, str) and item for item in value)
    ):
        raise ParameterValidationError(
            f"{field} mapping keys must be (vehicle_id, namespaced_node_id) tuples"
        )
    return value


def _positive_scalar_or_mapping(
    value: object,
    field: str,
    *,
    key_kind: str,
) -> float | Mapping[object, float] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        normalized: dict[object, float] = {}
        for raw_key, raw_value in value.items():
            if key_kind == "link":
                key: object = _link_key(raw_key, field)
            elif key_kind == "vehicle":
                if not isinstance(raw_key, str) or not raw_key:
                    raise ParameterValidationError(f"{field} mapping keys must be vehicle IDs")
                key = raw_key
            else:
                raise RuntimeError(f"Unsupported mapping key kind: {key_kind}")
            normalized[key] = _positive_number(raw_value, f"{field}[{key}]")
        return MappingProxyType(normalized)
    return _positive_number(value, field)


@dataclass(frozen=True, slots=True)
class CommunicationParameters:
    """可选固定模型参数；None明确表示未配置，不代表默认值。
    
    各beta系数对应以米输入的距离，包含d**(-alpha)所需的单位因子。eta_2与角度制theta配合，遵循式(24)。
    带宽指接收节点总带宽。全带宽噪声用于配置一致性检查，实际噪声由功率谱密度与所分带宽计算。
    """

    beta_g: float | None = None
    alpha_g: float | None = None
    beta_L: float | None = None
    alpha_L: float | None = None
    beta_N: float | None = None
    alpha_N: float | None = None
    eta_1: float | None = None
    eta_2: float | None = None
    edge_bandwidth_hz: float | Mapping[LinkKey, float] | None = None
    vehicle_transmit_power_w: float | Mapping[str, float] | None = None
    noise_power_w: float | Mapping[LinkKey, float] | None = None

    # 接收节点参数覆盖该节点所有当前链路，不需要枚举未来车辆。
    edge_bandwidth_hz_by_node: Mapping[str, float | None] | None = None
    noise_power_w_by_node: Mapping[str, float | None] | None = None
    noise_power_spectral_density_w_per_hz: float | None = None
    urban: object | None = None
    max_spectral_efficiency_bps_hz: float | None = None

    def __post_init__(self) -> None:
        for field, legacy in (("edge_bandwidth_hz_by_node", "edge_bandwidth_hz"),
                              ("noise_power_w_by_node", "noise_power_w")):
            mapping = getattr(self, field)
            if mapping is not None:
                if getattr(self, legacy) is not None or not isinstance(mapping, Mapping):
                    raise ParameterValidationError(f"{field}: incompatible parameter sources")
                if any(not isinstance(n, str) or not n for n in mapping):
                    raise ParameterValidationError(f"{field}: node IDs required")
                object.__setattr__(self, field, MappingProxyType({
                    n: None if v is None else _positive_number(v, f"{field}[{n}]")
                    for n, v in mapping.items()}))
        for field in ("beta_g", "beta_L", "beta_N"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _positive_number(value, field))
        for field in ("alpha_g", "alpha_L", "alpha_N"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _positive_number(value, field))
        for field in ("eta_1", "eta_2"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _finite_number(value, field))
        object.__setattr__(
            self,
            "edge_bandwidth_hz",
            _positive_scalar_or_mapping(
                self.edge_bandwidth_hz, "edge_bandwidth_hz", key_kind="link"
            ),
        )
        object.__setattr__(
            self,
            "vehicle_transmit_power_w",
            _positive_scalar_or_mapping(
                self.vehicle_transmit_power_w,
                "vehicle_transmit_power_w",
                key_kind="vehicle",
            ),
        )
        object.__setattr__(
            self,
            "noise_power_w",
            _positive_scalar_or_mapping(self.noise_power_w, "noise_power_w", key_kind="link"),
        )
        density = self.noise_power_spectral_density_w_per_hz
        if self.max_spectral_efficiency_bps_hz is not None:
            object.__setattr__(self, 'max_spectral_efficiency_bps_hz',
                               _positive_number(self.max_spectral_efficiency_bps_hz, 'max_spectral_efficiency_bps_hz'))
        if density is not None:
            object.__setattr__(self, "noise_power_spectral_density_w_per_hz",
                               _positive_number(density, "noise_power_spectral_density_w_per_hz"))
            if self.edge_bandwidth_hz_by_node is not None and self.noise_power_w_by_node is not None:
                for node, bandwidth in self.edge_bandwidth_hz_by_node.items():
                    total_noise = self.noise_power_w_by_node.get(node)
                    if bandwidth is not None and total_noise is not None and not math.isclose(
                            total_noise, density * bandwidth, rel_tol=1e-12):
                        raise ParameterValidationError(f"Full-band noise differs from N0 * B_m for {node}")

    @property
    def globally_unconfigured_parameters(self) -> tuple[str, ...]:
        """返回未配置的全局参数；映射缺项按具体链路检查。"""

        fields = (
            "beta_g",
            "alpha_g",
            "beta_L",
            "alpha_L",
            "beta_N",
            "alpha_N",
            "eta_1",
            "eta_2",
            "edge_bandwidth_hz",
            "vehicle_transmit_power_w",
            "noise_power_spectral_density_w_per_hz",
        )
        missing: list[str] = []
        for field in fields:
            value = getattr(self, field)
            receiver = getattr(self, field + "_by_node", None)
            if receiver is not None:
                missing.extend(f"{field}_by_node[{n}]" for n, v in receiver.items() if v is None)
            elif value is None:
                missing.append(field)
            elif isinstance(value, Mapping) and not value:
                missing.append(f"{field} (empty mapping)")
        return tuple(missing)

    def _lookup(
        self,
        field: str,
        key: LinkKey | str,
    ) -> tuple[float | None, str | None]:
        receiver = getattr(self, field + "_by_node", None)
        if receiver is not None:
            node_id = key[1]
            value = receiver.get(node_id)
            return (None, f"{field}_by_node[{node_id}]") if value is None else (float(value), None)
        value = getattr(self, field)
        if value is None:
            return None, field
        if isinstance(value, Mapping):
            selected = value.get(key)
            if selected is None:
                return None, f"{field}[{key}]"
            return float(selected), None
        return float(value), None

    def missing_gain_parameters(self, node: RSUConfig | UAVConfig) -> tuple[str, ...]:
        if self.urban is not None:
            return ()
        fields = ("beta_g", "alpha_g") if isinstance(node, RSUConfig) else (
            "beta_L", "alpha_L", "beta_N", "alpha_N", "eta_1", "eta_2"
        )
        return tuple(field for field in fields if getattr(self, field) is None)

    def missing_rate_parameters(self, vehicle_id: str, node_id: str) -> tuple[str, ...]:
        link = (vehicle_id, node_id)
        missing: list[str] = []
        for field, key in (
            ("edge_bandwidth_hz", link),
            ("vehicle_transmit_power_w", vehicle_id),
            ("noise_power_spectral_density_w_per_hz", link),
        ):
            _, absent = self._lookup(field, key)
            if absent is not None:
                missing.append(absent)
        return tuple(missing)


@dataclass(frozen=True, slots=True)
class ParameterReadiness:
    vehicle_id: str
    node_id: str
    status: str
    channel_gain_ready: bool
    rate_ready: bool
    missing_parameters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LinkGainResult:
    slot: int
    vehicle_id: str
    node_id: str
    distance_m: float | None
    channel_gain: float | None
    los_probability: float | None
    nlos_probability: float | None
    status: str
    missing_parameters: tuple[str, ...] = ()
    detail: str | None = None
    calculation_signature: tuple[float, ...] = ()
    is_los: bool | None = None
    path_loss_db: float | None = None


@dataclass(frozen=True, slots=True)
class LinkRateResult:
    slot: int
    vehicle_id: str
    node_id: str
    distance_m: float | None
    channel_gain: float | None
    interference_w: float | None
    sinr: float | None
    rate_bps: float
    upload_delay_s: float
    status: str
    los_probability: float | None = None
    nlos_probability: float | None = None
    link_type: str | None = None
    transmit_power_w: float | None = None
    signal_power_w: float | None = None
    noise_power_w: float | None = None
    bandwidth_hz: float | None = None
    data_bits: int | None = None
    node_total_bandwidth_hz: float | None = None
    node_vehicle_count: int | None = None


class CommunicationModel:
    """计算模型2信道增益及依赖当前分配的上行速率。"""

    CLOUD_NODE_ID = "CLOUD:C0"

    def __init__(self, parameters: CommunicationParameters | None = None) -> None:
        self.parameters = parameters or CommunicationParameters()

    def check_parameters(
        self,
        slot: EnvironmentSlot,
        vehicle_id: str,
        node_id: str,
    ) -> ParameterReadiness:
        """分别检查链路几何及增益、速率所需参数。"""

        if vehicle_id not in slot.vehicles:
            raise KeyError(f"Vehicle {vehicle_id!r} is not active in slot {slot.slot}")
        if node_id == slot.cloud.node_id:
            rate = slot.cloud.shared_upload_capacity_bit_per_s
            if rate is None:
                return ParameterReadiness(
                    vehicle_id, node_id, "missing_parameters", False, False, ("cloud.shared_upload_capacity_bit_per_s",)
                )
            _positive_number(rate, "CloudState.shared_upload_capacity_bit_per_s")
            return ParameterReadiness(vehicle_id, node_id, "ready", False, True, ())

        node = self._edge_node(slot, node_id)
        self._validate_uav_geometry(node)
        vehicle = slot.vehicles[vehicle_id]
        relation = slot.reachability_by_vehicle.get(vehicle_id)
        if vehicle.position_xy_m is None:
            return ParameterReadiness(
                vehicle_id,
                node_id,
                "coordinate_missing",
                False,
                False,
                ("x_v(t)", "y_v(t)"),
            )
        if relation is None or node_id not in relation.within_coverage:
            return ParameterReadiness(
                vehicle_id,
                node_id,
                "coverage_unknown",
                False,
                False,
                (f"reachability[{vehicle_id},{node_id}]",),
            )
        reachable = relation.within_coverage[node_id]
        if reachable is False:
            return ParameterReadiness(vehicle_id, node_id, "unreachable", False, False, ())
        if reachable is None:
            missing_geometry: list[str] = []
            if isinstance(node, UAVConfig):
                if node.fixed_altitude_m is None:
                    missing_geometry.append(f"{node.node_id}.fixed_altitude_m")
                if node.max_3d_communication_distance_m is None:
                    missing_geometry.append(f"{node.node_id}.max_3d_communication_distance_m")
                missing_geometry.extend(self.parameters.missing_gain_parameters(node))
                missing_geometry.extend(
                    self.parameters.missing_rate_parameters(vehicle_id, node_id)
                )
            if not missing_geometry:
                missing_geometry.append(f"reachability[{vehicle_id},{node_id}]")
            return ParameterReadiness(
                vehicle_id,
                node_id,
                "coverage_unknown",
                False,
                False,
                tuple(missing_geometry),
            )
        if self.parameters.urban is None and relation.distances_m.get(node_id) == 0.0:
            return ParameterReadiness(
                vehicle_id, node_id, "zero_distance", False, False, ()
            )

        gain_missing = list(self.parameters.missing_gain_parameters(node))
        if isinstance(node, UAVConfig):
            if node.fixed_altitude_m is None:
                gain_missing.append(f"{node.node_id}.fixed_altitude_m")
            elif node.fixed_altitude_m <= 0.0 or not math.isfinite(node.fixed_altitude_m):
                raise ParameterValidationError(f"{node.node_id}.fixed_altitude_m must be positive and finite")
            if node.max_3d_communication_distance_m is not None:
                if (
                    not math.isfinite(node.max_3d_communication_distance_m)
                    or node.max_3d_communication_distance_m <= 0.0
                ):
                    raise ParameterValidationError(
                        f"{node.node_id}.max_3d_communication_distance_m must be positive and finite"
                    )
                if (
                    node.fixed_altitude_m is not None
                    and node.max_3d_communication_distance_m <= node.fixed_altitude_m
                ):
                    raise ParameterValidationError(
                        f"{node.node_id} maximum 3D range must exceed fixed altitude"
                    )
            else:
                gain_missing.append(f"{node.node_id}.max_3d_communication_distance_m")
        rate_missing = list(self.parameters.missing_rate_parameters(vehicle_id, node_id))
        missing = tuple(dict.fromkeys((*gain_missing, *rate_missing)))
        if gain_missing:
            status = "missing_parameters"
        elif rate_missing:
            status = "gain_ready_rate_parameters_missing"
        else:
            status = "ready"
        return ParameterReadiness(
            vehicle_id,
            node_id,
            status,
            not gain_missing,
            not gain_missing and not rate_missing,
            missing,
        )

    @staticmethod
    def _edge_node(slot: EnvironmentSlot, node_id: str) -> RSUConfig | UAVConfig:
        for node in (*slot.rsus, *slot.uavs):
            if node.node_id == node_id:
                return node
        raise KeyError(f"Unknown edge node ID {node_id!r}")

    @staticmethod
    def _validate_uav_geometry(node: RSUConfig | UAVConfig) -> None:
        if not isinstance(node, UAVConfig):
            return
        height = node.fixed_altitude_m
        max_distance = node.max_3d_communication_distance_m
        if height is not None and (not math.isfinite(height) or height <= 0.0):
            raise ParameterValidationError(
                f"{node.node_id}.fixed_altitude_m must be positive and finite"
            )
        if max_distance is not None and (
            not math.isfinite(max_distance) or max_distance <= 0.0
        ):
            raise ParameterValidationError(
                f"{node.node_id}.max_3d_communication_distance_m must be positive and finite"
            )
        if height is not None and max_distance is not None and max_distance <= height:
            raise ParameterValidationError(
                f"{node.node_id} maximum 3D range must exceed fixed altitude"
            )

    def _link_geometry(
        self, slot: EnvironmentSlot, vehicle_id: str, node_id: str
    ) -> tuple[VehicleState, RSUConfig | UAVConfig, float | None, bool | None]:
        try:
            vehicle = slot.vehicles[vehicle_id]
        except KeyError as error:
            raise KeyError(f"Vehicle {vehicle_id!r} is not active in slot {slot.slot}") from error
        node = CommunicationModel._edge_node(slot, node_id)
        relation = slot.reachability_by_vehicle.get(vehicle_id)
        if relation is None:
            return vehicle, node, None, None
        distance = relation.distances_m.get(node_id)
        urban = self.parameters.urban
        if distance is not None and urban is not None and isinstance(node, RSUConfig):
            distance = math.hypot(distance, urban.rsu_antenna_m-urban.vehicle_antenna_m)
        return (
            vehicle,
            node,
            distance,
            relation.within_coverage.get(node_id),
        )

    def calculate_rsu_channel_gain(self, distance_m: float) -> float:
        """式(22)：零距离明确报告，不用epsilon截断。"""

        distance = _positive_distance(distance_m)
        missing = tuple(
            field for field in ("beta_g", "alpha_g") if getattr(self.parameters, field) is None
        )
        if missing:
            raise MissingCommunicationParametersError(missing)
        try:
            gain = float(self.parameters.beta_g) * distance ** (-float(self.parameters.alpha_g))
        except OverflowError as error:
            raise LinkCalculationError("Equation (22) overflowed for the configured distance") from error
        if not math.isfinite(gain) or gain <= 0.0:
            raise LinkCalculationError("Equation (22) produced a non-finite or non-positive gain")
        return gain

    def calculate_uav_channel_gain(
        self, distance_m: float, fixed_altitude_m: float
    ) -> tuple[float, float, float]:
        """式(23)—(27)，返回概率加权增益、P_L和P_N。"""

        fields = ("beta_L", "alpha_L", "beta_N", "alpha_N", "eta_1", "eta_2")
        distance = _positive_distance(distance_m)
        missing = tuple(field for field in fields if getattr(self.parameters, field) is None)
        if missing:
            raise MissingCommunicationParametersError(missing)
        height = _positive_number(fixed_altitude_m, "fixed_altitude_m")
        if distance < height:
            raise LinkCalculationError("UAV distance cannot be smaller than its vertical height")
        ratio = height / distance
        if ratio > 1.0:
            raise LinkCalculationError("UAV elevation-angle ratio H/d is outside [0, 1]")
        theta_deg = math.degrees(math.asin(ratio))
        eta_1 = float(self.parameters.eta_1)
        eta_2 = float(self.parameters.eta_2)
        try:
            denominator = 1.0 + eta_1 * math.exp(-eta_2 * (theta_deg - eta_1))
        except OverflowError as error:
            raise InvalidLoSProbabilityError(
                "LoS probability overflowed for the configured eta parameters"
            ) from error
        if denominator == 0.0:
            raise InvalidLoSProbabilityError("LoS probability denominator is zero")
        p_los = 1.0 / denominator
        p_nlos = 1.0 - p_los
        if (
            not math.isfinite(p_los)
            or not math.isfinite(p_nlos)
            or p_los < 0.0
            or p_los > 1.0
            or p_nlos < 0.0
            or p_nlos > 1.0
        ):
            raise InvalidLoSProbabilityError(
                f"LoS/NLoS probabilities must lie in [0,1]; got {p_los}, {p_nlos}"
            )
        try:
            gain_los = float(self.parameters.beta_L) * distance ** (-float(self.parameters.alpha_L))
            gain_nlos = float(self.parameters.beta_N) * distance ** (-float(self.parameters.alpha_N))
        except OverflowError as error:
            raise LinkCalculationError("UAV state gain overflowed for the configured distance") from error
        gain = p_los * gain_los + p_nlos * gain_nlos
        if not math.isfinite(gain) or gain <= 0.0:
            raise LinkCalculationError("Equations (26)-(27) produced a non-finite or non-positive gain")
        return gain, p_los, p_nlos

    def _edge_gain(self, node, distance, gain_cache=None):
        key = (type(node), self._gain_signature(node), distance) if gain_cache is not None else None
        if key is not None and key in gain_cache:
            return gain_cache[key]
        if isinstance(node, RSUConfig):
            values = (self.calculate_rsu_channel_gain(distance), None, None)
        else:
            values = self.calculate_uav_channel_gain(distance, node.fixed_altitude_m)
        if key is not None:
            gain_cache[key] = values
        return values

    def compute_link_gain(
        self, slot: EnvironmentSlot, vehicle_id: str, node_id: str, *, gain_cache=None
    ) -> LinkGainResult:
        """计算当前时隙增益，或返回明确状态，不填造数值。"""

        vehicle, node, distance, coverage = self._link_geometry(slot, vehicle_id, node_id)
        self._validate_uav_geometry(node)
        if vehicle.position_xy_m is None:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, None, None, None, None,
                "coordinate_missing", ("x_v(t)", "y_v(t)"),
            )
        if coverage is False:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, distance, None, None, None, "unreachable"
            )
        if coverage is None:
            missing: list[str] = []
            if isinstance(node, UAVConfig):
                if node.fixed_altitude_m is None:
                    missing.append(f"{node.node_id}.fixed_altitude_m")
                if node.max_3d_communication_distance_m is None:
                    missing.append(f"{node.node_id}.max_3d_communication_distance_m")
            if not missing:
                missing.append(f"reachability[{vehicle_id},{node_id}]")
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, distance, None, None, None,
                "coverage_unknown", tuple(missing),
            )
        if distance is None:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, None, None, None, None,
                "coordinate_missing", ("distance_m",),
            )
        if distance == 0.0 and self.parameters.urban is None:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, 0.0, None, None, None,
                "zero_distance", (), "Distance-dependent channel formula is undefined at zero distance.",
            )
        missing_gain = self.parameters.missing_gain_parameters(node)
        if isinstance(node, UAVConfig) and node.fixed_altitude_m is None:
            missing_gain = (*missing_gain, f"{node.node_id}.fixed_altitude_m")
        if missing_gain:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, distance, None, None, None,
                "missing_parameters", tuple(dict.fromkeys(missing_gain)),
            )
        is_los = loss_db = None
        try:
            if self.parameters.urban is not None:
                gain, is_los, loss_db = self.urban_measurements(node, [vehicle.position_xy_m], gain_cache)[0]
                p_los = p_nlos = None
            else:
                gain, p_los, p_nlos = self._edge_gain(node, distance, gain_cache)
        except MissingCommunicationParametersError as error:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, distance, None, None, None,
                "missing_parameters", error.missing_parameters,
            )
        except InvalidLoSProbabilityError as error:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, distance, None, None, None,
                "invalid_probability", (), str(error),
            )
        except LinkCalculationError as error:
            return LinkGainResult(
                slot.slot, vehicle_id, node_id, distance, None, None, None,
                "calculation_error", (), str(error),
            )
        return LinkGainResult(
            slot.slot,
            vehicle_id,
            node_id,
            distance,
            gain,
            p_los,
            p_nlos,
            "computed",
            calculation_signature=self._gain_signature(node, vehicle), is_los=is_los, path_loss_db=loss_db,
        )

    def _gain_signature(self, node: RSUConfig | UAVConfig, vehicle=None) -> tuple:
        if self.parameters.urban is not None:
            return (self.parameters.urban.fingerprint, vehicle.position_xy_m, node.position_xy_m,
                    getattr(node, 'fixed_altitude_m', None))
        if isinstance(node, RSUConfig):
            return (float(self.parameters.beta_g), float(self.parameters.alpha_g))
        return (
            float(self.parameters.beta_L),
            float(self.parameters.alpha_L),
            float(self.parameters.beta_N),
            float(self.parameters.alpha_N),
            float(self.parameters.eta_1),
            float(self.parameters.eta_2),
            float(node.fixed_altitude_m),
        )

    def urban_measurements(self, node, positions, cache=None):
        """按节点批量计算，预测复用未变化的精确坐标和场景。"""
        cache = {} if cache is None else cache
        urban = self.parameters.urban
        keys = [('urban', urban.fingerprint, node.kind, node.position_xy_m,
                 getattr(node, 'fixed_altitude_m', None), tuple(point)) for point in positions]
        missing = list(dict.fromkeys(key for key in keys if key not in cache))
        if missing:
            _, los, losses, gains = urban.links([key[-1] for key in missing], node)
            cache.update((key, (float(gain), bool(line), float(loss)))
                         for key, gain, line, loss in zip(missing, gains, los, losses))
        return [cache[key] for key in keys]

    @property
    def quality_gate(self):
        urban = self.parameters.urban
        return urban is not None and urban.minimum_full_band_snr_db is not None

    def full_band_snr(self, vehicle_id, node_id, gain):
        key = vehicle_id, node_id
        return (self._resolve_parameter('vehicle_transmit_power_w', vehicle_id) * gain
                / (self._resolve_parameter('noise_power_spectral_density_w_per_hz', key)
                   * self._resolve_parameter('edge_bandwidth_hz', key)))

    def qualifies(self, vehicle_id, node_id, gain):
        return not self.quality_gate or self.full_band_snr(vehicle_id, node_id, gain) >= (
            10**(self.parameters.urban.minimum_full_band_snr_db/10))

    def precompute_channel_gains(
        self, slot: EnvironmentSlot, *, gain_cache=None
    ) -> Mapping[LinkKey, LinkGainResult]:
        """预计算当前车辆与边缘节点之间的时隙内增益及状态。"""

        if self.parameters.urban is not None:
            gain_cache = {} if gain_cache is None else gain_cache
            for node in (*slot.rsus, *slot.uavs):
                positions = [slot.vehicles[v].position_xy_m for v in slot.active_vehicle_ids
                             if slot.reachability_by_vehicle[v].within_coverage[node.node_id] is True]
                self.urban_measurements(node, positions, gain_cache)
        results = {
            (vehicle_id, node.node_id): self.compute_link_gain(
                slot, vehicle_id, node.node_id, gain_cache=gain_cache
            )
            for vehicle_id in slot.active_vehicle_ids
            for node in (*slot.rsus, *slot.uavs)
        }
        return MappingProxyType(results)

    def potential_solo_rates(self, slot, gains=None):
        """每条几何及无线合格链路的独占速率，独立于缓存和卸载人数。"""
        gains = self.precompute_channel_gains(slot) if gains is None else gains
        nodes = {n.node_id:n for n in (*slot.rsus,*slot.uavs)}
        result = {}
        for (vehicle, node), link in gains.items():
            if slot.reachability_by_vehicle[vehicle].within_coverage[node] is True:
                gain = self._raise_for_gain(link)
                if self.qualifies(vehicle,node,gain):
                    result[vehicle,node] = self.solo_edge_rate_bps(nodes[node],vehicle,link.distance_m,channel_gain=gain)
        return result

    def link_distances_m(
        self, slot: EnvironmentSlot
    ) -> Mapping[LinkKey, float | None]:
        """提供当前几何关系，不将其解释为服务可用性。"""

        distances = {
            (vehicle_id, node.node_id): slot.reachability_by_vehicle.get(
                vehicle_id
            ).distances_m.get(node.node_id)
            if slot.reachability_by_vehicle.get(vehicle_id) is not None
            else None
            for vehicle_id in slot.active_vehicle_ids
            for node in (*slot.rsus, *slot.uavs)
        }
        return MappingProxyType(distances)

    def _resolve_parameter(
        self, field: str, key: LinkKey | str
    ) -> float:
        value, missing = self.parameters._lookup(field, key)
        if missing is not None:
            raise MissingCommunicationParametersError((missing,))
        assert value is not None
        return value

    @staticmethod
    def _normalise_assignment(
        slot: EnvironmentSlot, assignments: Mapping[str, str]
    ) -> dict[str, str]:
        if not isinstance(assignments, Mapping):
            raise InvalidAssignmentError("Assignment must map every active vehicle ID to one node ID")
        expected = set(slot.active_vehicle_ids)
        actual = set(assignments)
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise InvalidAssignmentError(
                f"Assignment must cover exactly the current tasks; missing={missing}, extra={extra}"
            )
        valid_nodes = {
            node.node_id for node in (*slot.rsus, *slot.uavs)
        } | {slot.cloud.node_id}
        normalised: dict[str, str] = {}
        for vehicle_id, node_id in assignments.items():
            if not isinstance(vehicle_id, str) or not isinstance(node_id, str):
                raise InvalidAssignmentError("Vehicle and node IDs must be strings")
            if node_id not in valid_nodes:
                raise InvalidAssignmentError(
                    f"Assignment for {vehicle_id} references unknown node {node_id!r}"
                )
            normalised[vehicle_id] = node_id
        return normalised

    @staticmethod
    def _raise_for_gain(result: LinkGainResult) -> float:
        if result.status == "computed" and result.channel_gain is not None:
            return result.channel_gain
        if result.status == "unreachable":
            raise UnreachableLinkError(
                f"{result.vehicle_id} cannot communicate with {result.node_id} in slot {result.slot}"
            )
        if result.status == "coverage_unknown":
            raise UnknownCoverageError(
                f"Coverage is unknown for {result.vehicle_id}->{result.node_id}: "
                + ", ".join(result.missing_parameters)
            )
        if result.status == "coordinate_missing":
            raise CoordinateUnavailableError(
                f"Current coordinates are unavailable for {result.vehicle_id}"
            )
        if result.status == "zero_distance":
            raise ZeroDistanceError(
                f"Zero-distance path gain is undefined for {result.vehicle_id}->{result.node_id}"
            )
        if result.status == "missing_parameters":
            raise MissingCommunicationParametersError(result.missing_parameters)
        raise LinkCalculationError(
            result.detail or f"Channel gain unavailable: status={result.status}"
        )

    def _gain_table(
        self,
        slot: EnvironmentSlot,
        assignments: Mapping[str, str],
        channel_gains: Mapping[LinkKey, LinkGainResult] | None,
    ) -> Mapping[LinkKey, LinkGainResult]:
        table = channel_gains if channel_gains is not None else self.precompute_channel_gains(slot)
        for vehicle_id, node_id in assignments.items():
            if node_id == slot.cloud.node_id:
                continue
            key = (vehicle_id, node_id)
            if key not in table:
                raise InvalidAssignmentError(
                    f"No precomputed channel-gain record for {vehicle_id}->{node_id}"
                )
            if table[key].slot != slot.slot:
                raise StaleChannelGainError(
                    f"Channel gain for {vehicle_id}->{node_id} was computed for slot "
                    f"{table[key].slot}, current slot is {slot.slot}"
                )
            vehicle, node, distance, coverage = self._link_geometry(
                slot, vehicle_id, node_id
            )
            self._validate_uav_geometry(node)
            if vehicle.position_xy_m is None:
                raise CoordinateUnavailableError(
                    f"Current coordinates are unavailable for {vehicle_id}"
                )
            if coverage is False:
                raise UnreachableLinkError(
                    f"{vehicle_id} cannot communicate with {node_id} in slot {slot.slot}"
                )
            if coverage is None:
                raise UnknownCoverageError(
                    f"Coverage is unknown for {vehicle_id}->{node_id} in slot {slot.slot}"
                )
            if table[key].status == "computed":
                expected_signature = self._gain_signature(node, vehicle)
                same_distance = (
                    distance is not None
                    and table[key].distance_m is not None
                    and math.isclose(
                        distance,
                        table[key].distance_m,
                        rel_tol=1e-12,
                        abs_tol=1e-12,
                    )
                )
                if (
                    not same_distance
                    or table[key].calculation_signature != expected_signature
                ):
                    raise StaleChannelGainError(
                        f"Channel gain for {vehicle_id}->{node_id} does not match the current geometry/parameters"
                    )
            self._raise_for_gain(table[key])
        return table

    def received_power_by_node_w(
        self,
        slot: EnvironmentSlot,
        assignments: Mapping[str, str],
        channel_gains: Mapping[LinkKey, LinkGainResult] | None = None,
    ) -> Mapping[str, float]:
        """汇总各子带接收功率，仅供节点统计。"""
        self._task_map(slot)
        normalised = self._normalise_assignment(slot, assignments)
        table = self._gain_table(slot, normalised, channel_gains)
        powers = {node.node_id: [] for node in (*slot.rsus, *slot.uavs)}
        for vehicle, node in normalised.items():
            if node in powers:
                powers[node].append(self.received_link_power_w(vehicle, node, table))
        return MappingProxyType({node: math.fsum(values) for node, values in powers.items()})

    def received_link_power_w(self, vehicle_id, node_id, channel_gains):
        """从已验证的当前时隙增益表取得P_v h_v,m。"""
        gain = self._raise_for_gain(channel_gains[(vehicle_id, node_id)])
        return self._resolve_parameter('vehicle_transmit_power_w', vehicle_id) * gain

    def interference_by_link_w(
        self,
        slot: EnvironmentSlot,
        assignments: Mapping[str, str],
        channel_gains: Mapping[LinkKey, LinkGainResult] | None = None,
    ) -> Mapping[LinkKey, float]:
        """正交边缘上行没有节点内干扰；保留现有诊断查询接口。"""
        self._task_map(slot)
        normalised = self._normalise_assignment(slot, assignments)
        return MappingProxyType({(vehicle, node): 0.0 for vehicle, node in normalised.items()
                                 if node != slot.cloud.node_id})

    def _task_map(self, slot: EnvironmentSlot) -> dict[str, Task]:
        tasks: dict[str, Task] = {}
        for task in slot.tasks:
            if task.slot != slot.slot:
                raise InvalidAssignmentError(
                    f"Task {task.task_id} has slot {task.slot}, expected {slot.slot}"
                )
            if task.vehicle_id not in slot.active_vehicle_ids:
                raise InvalidAssignmentError(
                    f"Task {task.task_id} belongs to a vehicle outside the current active set"
                )
            if task.vehicle_id in tasks:
                raise InvalidAssignmentError(
                    f"More than one current task exists for vehicle {task.vehicle_id}"
                )
            tasks[str(task.vehicle_id)] = task
        if set(tasks) != set(slot.active_vehicle_ids):
            raise InvalidAssignmentError(
                "Communication evaluation requires exactly one current task for each active vehicle"
            )
        return tasks

    def cloud_link_results(self, slot, allocation):
        """把已求出的全局 V2C 组分配转换为本槽链路记录。"""
        check_cloud_allocation(slot, allocation, allocation.task_ids)
        if not allocation.ready:
            raise MissingCommunicationParametersError(allocation.issues)
        tasks = {task.task_id: task for task in slot.tasks}
        if set(allocation.by_task) != set(allocation.task_ids) or any(
                task_id not in tasks or (row.vehicle_id, row.data_bits, row.cpu_cycles) !=
                    (tasks[task_id].vehicle_id, tasks[task_id].data_bits, tasks[task_id].cpu_cycles)
                for task_id, row in allocation.by_task.items()):
            raise InvalidAssignmentError('Cloud allocation differs from the frozen task inputs')
        return MappingProxyType({row.vehicle_id: self.cloud_upload_delay(slot, row)
                                 for row in allocation.by_task.values()})

    def cloud_upload_delay(self, slot, row):
        """修订式（31），复用共享分配产生的实际速率和上传秒数。"""
        return LinkRateResult(
            slot=slot.slot,
            vehicle_id=row.vehicle_id,
            node_id=slot.cloud.node_id,
            distance_m=None,
            channel_gain=None,
            interference_w=None,
            sinr=None,
            rate_bps=row.upload_rate_bit_per_s,
            upload_delay_s=row.upload_delay_s,
            status="computed_cloud",
            link_type="cloud_shared_v2c_upload",
            data_bits=row.data_bits,
        )

    def _orthogonal_rate(self, signal, density, bandwidth, count):
        bandwidth_per_vehicle = bandwidth / count
        if bandwidth_per_vehicle * count > bandwidth:
            bandwidth_per_vehicle = math.nextafter(bandwidth_per_vehicle, 0.0)
        noise = _positive_number(density * bandwidth_per_vehicle, "allocated_band_noise_w")
        sinr = signal / noise
        cap = self.parameters.max_spectral_efficiency_bps_hz
        if isinstance(sinr, np.ndarray):
            eta = np.log1p(sinr) / math.log(2.0)
            rate = bandwidth_per_vehicle * (np.minimum(eta, cap) if cap is not None else eta)
            if np.any(~np.isfinite(rate) | (rate <= 0)):
                raise LinkCalculationError('Invalid orthogonal uplink SINR or rate')
            return bandwidth_per_vehicle, noise, sinr, rate
        eta = math.log1p(sinr) / math.log(2.0)
        rate = bandwidth_per_vehicle * (min(eta, cap) if cap is not None else eta)
        if not math.isfinite(sinr) or sinr < 0.0 or not math.isfinite(rate) or rate <= 0.0:
            raise LinkCalculationError("Invalid orthogonal uplink SINR or rate")
        return bandwidth_per_vehicle, noise, sinr, rate

    def solo_edge_rate_bps(self, node, vehicle_id, distance_m, *, gain_cache=None, channel_gain=None):
        """对已经判定覆盖的链路，复用正式增益和正交速率内核。"""
        if channel_gain is None:
            if self.parameters.urban is not None:
                raise LinkCalculationError('Urban solo rate requires position-specific channel gain')
            if distance_m == 0.0:
                raise ZeroDistanceError(f"Distance-dependent gain is undefined for {vehicle_id}->{node.node_id}")
            channel_gain, _, _ = self._edge_gain(node, distance_m, gain_cache)
        link = (vehicle_id, node.node_id)
        power = self._resolve_parameter("vehicle_transmit_power_w", vehicle_id)
        bandwidth = self._resolve_parameter("edge_bandwidth_hz", link)
        density = self._resolve_parameter("noise_power_spectral_density_w_per_hz", link)
        return self._orthogonal_rate(power * channel_gain, density, bandwidth, 1)[-1]

    def evaluate_assignment(
        self,
        slot: EnvironmentSlot,
        assignments: Mapping[str, str],
        channel_gains: Mapping[LinkKey, LinkGainResult] | None = None,
        *, cloud_links: Mapping[str, LinkRateResult] | None = None,
        edge_rate_cache=None,
    ) -> Mapping[str, LinkRateResult]:
        """为给定完整候选分配计算上传速率与时延。
        
        本方法不选择执行节点。外部增益表可在同槽复用，每次按当前候选指派独立分带宽。
        """

        normalised = self._normalise_assignment(slot, assignments)
        tasks = self._task_map(slot)
        cloud_links = {} if cloud_links is None else cloud_links
        if set(cloud_links) != {v for v,n in normalised.items() if n == slot.cloud.node_id}:
            raise InvalidAssignmentError('Cloud links must match the complete fixed Cloud task group')
        table = self._gain_table(slot, normalised, channel_gains)
        node_counts = Counter(node for node in normalised.values() if node != slot.cloud.node_id)
        node_totals = {}
        result: dict[str, LinkRateResult] = {}
        for vehicle_id, node_id in normalised.items():
            task = tasks[vehicle_id]
            if node_id == slot.cloud.node_id:
                cloud = cloud_links[vehicle_id]
                if (cloud.slot, cloud.vehicle_id, cloud.node_id, cloud.data_bits) != (
                        slot.slot, vehicle_id, node_id, task.data_bits):
                    raise InvalidAssignmentError('Cloud link differs from current assigned task')
                result[vehicle_id] = cloud
                continue
            link = (vehicle_id, node_id)
            gain_result = table[link]
            total_bandwidth = self._resolve_parameter("edge_bandwidth_hz", link)
            if node_totals.setdefault(node_id, total_bandwidth) != total_bandwidth:
                raise ParameterValidationError(f"Edge links disagree on node bandwidth for {node_id}")
            count = node_counts[node_id]
            # 调用方只在同一不可变求解快照内共享此表。
            rate_key = (link, count)
            if edge_rate_cache is not None and rate_key in edge_rate_cache:
                result[vehicle_id] = edge_rate_cache[rate_key]
                continue
            result[vehicle_id] = self._edge_rate(task, self._edge_node(slot, node_id), gain_result, total_bandwidth, count)
            if edge_rate_cache is not None:
                edge_rate_cache[rate_key] = result[vehicle_id]
        return MappingProxyType(result)

    def _edge_rate(self, task, node, gain_result, total_bandwidth, count):
        vehicle_id, node_id = gain_result.vehicle_id, node.node_id
        gain = self._raise_for_gain(gain_result)
        power = self._resolve_parameter('vehicle_transmit_power_w', vehicle_id)
        density = self._resolve_parameter('noise_power_spectral_density_w_per_hz', (vehicle_id,node_id))
        signal = power * gain
        try:
            bandwidth, noise, sinr, rate = self._orthogonal_rate(signal, density, total_bandwidth, count)
        except LinkCalculationError as error:
            raise LinkCalculationError(f'{error} for {vehicle_id}->{node_id}') from error
        delay = float(task.data_bits) / rate
        if not math.isfinite(delay) or delay < 0:
            raise LinkCalculationError(f'Invalid upload delay for {vehicle_id}->{node_id}: {delay}')
        return LinkRateResult(slot=task.slot, vehicle_id=vehicle_id, node_id=node_id,
            distance_m=gain_result.distance_m, channel_gain=gain, interference_w=0., sinr=sinr, rate_bps=rate,
            upload_delay_s=delay, status='computed_edge', los_probability=gain_result.los_probability,
            nlos_probability=gain_result.nlos_probability,
            link_type='vehicle_to_rsu' if isinstance(node, RSUConfig) else 'vehicle_to_uav',
            transmit_power_w=power, signal_power_w=signal, noise_power_w=noise, bandwidth_hz=bandwidth,
            data_bits=task.data_bits, node_total_bandwidth_hz=total_bandwidth, node_vehicle_count=count)

    def precompute_edge_rates(self, slot, legal, gains):
        """从确定的合法域预建每条边缘链路与可能承载人数的速率表。"""
        table = {}
        for node in (*slot.rsus, *slot.uavs):
            tasks = [task for task in slot.tasks if node.node_id in legal.nodes_by_task[task.task_id]]
            for task in tasks:
                link = task.vehicle_id, node.node_id
                bandwidth = self._resolve_parameter('edge_bandwidth_hz', link)
                for count in range(1, len(tasks)+1):
                    table[link,count] = self._edge_rate(task, node, gains[link], bandwidth, count)
        return table

    def evaluate_edge_node(self, slot, node_id, tasks, channel_gains, *, edge_rate_cache=None):
        """复用已有计算核心，重新评价同一边缘接收端的全部成员。
        
        这是当前时隙的计算视图，不产生新仿真时隙；支持式(106)，不评价无关接收端。
        """
        node = self._edge_node(slot, node_id)
        tasks = tuple(tasks)
        view = replace(
            slot, tasks=tasks,
            active_vehicle_ids=tuple(str(task.vehicle_id) for task in tasks),
            rsus=(node,) if isinstance(node, RSUConfig) else (),
            uavs=(node,) if isinstance(node, UAVConfig) else (),
        )
        return self.evaluate_assignment(
            view, {str(task.vehicle_id): node_id for task in tasks}, channel_gains, edge_rate_cache=edge_rate_cache
        )


def communication_parameters_for_topology(topology, propagation, *, project_root=None):
    """逐接收节点带宽/噪声适用于任意当前车辆，不读取未来车辆ID。"""
    propagation = dict(propagation)
    urban_path = propagation.pop('urban_scenario_path', None)
    buildings_path = propagation.pop('urban_buildings_path', None)
    scenario_digest = propagation.pop('urban_scenario_sha256', None)
    buildings_digest = propagation.pop('urban_buildings_sha256', None)
    reference = propagation.pop('air_to_ground_reference', None)
    if reference is not None:
        try:
            carrier = reference['carrier_frequency_hz']
            free_space = (299792458 / (4 * math.pi * carrier)) ** 2
            for field, loss in (('beta_L', 'los_excess_loss_db'), ('beta_N', 'nlos_excess_loss_db')):
                expected = free_space * 10 ** (-reference[loss] / 10)
                if not math.isclose(propagation[field], expected, rel_tol=1e-12):
                    raise ValueError(f'{field} differs from its 1 m reference gain')
            if not math.isfinite(carrier) or carrier <= 0:
                raise ValueError('carrier_frequency_hz must be finite and positive')
        except (KeyError, TypeError, ValueError, ArithmeticError) as error:
            raise TopologyConfigurationError(f'system.communication.air_to_ground_reference: {error}') from error
    assets = (urban_path, buildings_path, scenario_digest, buildings_digest)
    if any(value is not None for value in assets):
        if project_root is None or reference is None or not all(isinstance(value, str) and value for value in assets):
            raise TopologyConfigurationError('Urban propagation needs two pinned assets and air_to_ground_reference')
        root = Path(project_root)
        propagation['urban'] = load_urban_scene(
            (root / urban_path, scenario_digest), (root / buildings_path, buildings_digest), reference)
    allowed = ('beta_g', 'alpha_g', 'beta_L', 'alpha_L', 'beta_N', 'alpha_N', 'eta_1', 'eta_2',
               'noise_power_spectral_density_w_per_hz', 'max_spectral_efficiency_bps_hz', 'urban')
    if set(propagation)-set(allowed):
        raise TopologyConfigurationError('system.communication: node/vehicle values must be configured only in the project network section')
    return CommunicationParameters(**propagation,
        vehicle_transmit_power_w=topology.vehicle_transmit_power_w,
        edge_bandwidth_hz_by_node=topology.bandwidth_hz_by_node,
        noise_power_w_by_node=topology.noise_power_w_by_node)
