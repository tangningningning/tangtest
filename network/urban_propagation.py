"""A1 确定性建筑物遮挡、候选城市传播和连续飞行净空。"""

from dataclasses import asdict, dataclass
from functools import cached_property, lru_cache
import hashlib
import json
import math

import numpy as np


@dataclass(frozen=True)
class Building:
    id: str
    lower_xy_m: tuple
    upper_xy_m: tuple
    base_m: float
    roof_m: float

    def __post_init__(self):
        low = tuple(self.lower_xy_m)
        high = tuple(self.upper_xy_m)
        if (not self.id or len(low) != 2 or len(high) != 2 or not all(map(math.isfinite, (*low, *high, self.base_m, self.roof_m)))
                or self.base_m < 0 or self.roof_m <= self.base_m or any(a >= b for a, b in zip(low, high))):
            raise ValueError('无效的建筑物三维边界')
        object.__setattr__(self, 'lower_xy_m', low)
        object.__setattr__(self, 'upper_xy_m', high)


@lru_cache(maxsize=16)
def _boxes(buildings):
    return (np.asarray([(*b.lower_xy_m, b.base_m) for b in buildings], dtype=float),
            np.asarray([(*b.upper_xy_m, b.roof_m) for b in buildings], dtype=float))


def _intersects(starts, ends, lower, upper, *, closed):
    """在各轴求同一个线段参数区间。无线以实体内部为准，飞行含边界。"""
    starts, ends = np.broadcast_arrays(np.atleast_2d(starts), np.atleast_2d(ends))
    if not len(lower):
        return np.zeros(len(starts), dtype=bool)
    p = starts[:, None, :]
    delta = ends[:, None, :] - p
    eps = 1e-9
    lower = lower - eps if closed else lower + eps
    upper = upper + eps if closed else upper - eps
    lo = np.minimum(p, p + delta)
    hi = np.maximum(p, p + delta)
    rows, cols = np.nonzero(np.all((hi >= lower) & (lo <= upper), axis=2))
    result = np.zeros(len(starts), dtype=bool)
    if not len(rows):
        return result
    origin, direction = p[rows, 0], delta[rows, 0]
    low, high = lower[cols], upper[cols]
    parallel = np.abs(direction) <= eps
    divide = np.where(parallel, 1., direction)
    a, b = (low-origin)/divide, (high-origin)/divide
    enter = np.maximum(0., np.where(parallel, -np.inf, np.minimum(a,b)).max(axis=1))
    leave = np.minimum(1., np.where(parallel, np.inf, np.maximum(a,b)).min(axis=1))
    inside_axes = np.all(~parallel | ((origin >= low) & (origin <= high)), axis=1)
    result[rows[inside_axes & ((leave >= enter) if closed else (leave > enter))]] = True
    return result


@dataclass(frozen=True)
class UrbanPropagation:
    scenario_version: str
    buildings: tuple[Building, ...]
    carrier_hz: float
    rsu_antenna_m: float
    vehicle_antenna_m: float
    los_excess_db: float
    nlos_excess_db: float
    flight_clearance_m: float
    minimum_full_band_snr_db: float | None = None

    def __post_init__(self):
        values = (self.carrier_hz, self.rsu_antenna_m, self.vehicle_antenna_m, self.los_excess_db,
                  self.nlos_excess_db, self.flight_clearance_m)
        if (not all(map(math.isfinite, values)) or not 0.5e9 <= self.carrier_hz <= 100e9
                or self.rsu_antenna_m != 10 or not 1.5 <= self.vehicle_antenna_m <= 22.5
                or not 0 <= self.los_excess_db < self.nlos_excess_db or self.flight_clearance_m <= 0
                or (self.minimum_full_band_snr_db is not None and not math.isfinite(self.minimum_full_band_snr_db))
                or len({b.id for b in self.buildings}) != len(self.buildings)):
            raise ValueError('候选传播参数超出 UMi 或场景定义域')

    def links(self, vehicle_xy, node):
        xy = np.asarray(vehicle_xy, dtype=float).reshape(-1, 2)
        ground = node.kind == 'rsu'
        target = np.array((*node.position_xy_m, self.rsu_antenna_m if ground else node.fixed_altitude_m))
        start = np.column_stack((xy, np.full(len(xy), self.vehicle_antenna_m)))
        d2 = np.linalg.norm(start[:, :2] - target[:2], axis=1)
        dz = abs(target[2] - self.vehicle_antenna_m)
        distance = np.hypot(d2, dz)
        los = ~_intersects(start, target, *_boxes(self.buildings), closed=False)
        if ground:
            if np.any(d2 > 5000):
                raise ValueError('UMi 二维距离超出 5 km')
            # 10 米以下的连续外推取标准近端边界值，遮挡仍在真实坐标计算。
            loss_distance = np.hypot(np.maximum(d2, 10.), dz)
            fc = math.log10(self.carrier_hz / 1e9)
            bp = 4 * (self.rsu_antenna_m-1) * (self.vehicle_antenna_m-1) * self.carrier_hz / 299792458.
            loss_l = np.where(d2 <= bp, 32.4 + 21*np.log10(loss_distance) + 20*fc,
                32.4 + 40*np.log10(loss_distance) + 20*fc - 9.5*math.log10(bp*bp + dz*dz))
            loss_n = np.maximum(loss_l, 35.3*np.log10(loss_distance) + 22.4 + 21.3*fc - .3*(self.vehicle_antenna_m-1.5))
            loss = np.where(los, loss_l, loss_n)
        else:
            loss = 20*np.log10(4*np.pi*self.carrier_hz*distance/299792458.)
            loss += np.where(los, self.los_excess_db, self.nlos_excess_db)
        return distance, los, loss, np.power(10., -loss/10.)

    @cached_property
    def fingerprint(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    def flight_boxes(self, height):
        return tuple(b for b in self.buildings if b.base_m-self.flight_clearance_m <= height <= b.roof_m+self.flight_clearance_m)


def flight_segment_blocked(start, end, boxes):
    if not boxes:
        return False
    low, high = _boxes(tuple(boxes))
    return bool(_intersects(start, end, low[:, :2], high[:, :2], closed=True)[0])


def load_urban_scene(scenario_asset, buildings_asset, reference):
    """从冻结资产读取场景几何，无线参考值由正式配置提供。"""
    def read_pinned(asset):
        path, digest = asset
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f'Urban scenario input differs from the pinned configuration: {path.name}')
        return json.loads(content)

    metadata = read_pinned(scenario_asset)
    scene = read_pinned(buildings_asset)
    if metadata['status'] != 'candidate_only' or scene['coordinate_frame'] != 'model2_xy_m':
        raise ValueError('场景资产状态或坐标系不符')
    return UrbanPropagation(scene['scenario_version'], tuple(Building(**b) for b in scene['buildings']),
        carrier_hz=reference['carrier_frequency_hz'],
        los_excess_db=float(reference['los_excess_loss_db']),
        nlos_excess_db=float(reference['nlos_excess_loss_db']),
        rsu_antenna_m=metadata['rsu_antenna_m'], vehicle_antenna_m=metadata['vehicle_antenna_m'],
        flight_clearance_m=metadata['flight_clearance_m'])
