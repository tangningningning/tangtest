"""3×3 路网轨迹与初始几何覆盖核验。只读 CSV 和网络配置。"""
import argparse
from dataclasses import dataclass
import math
import os
import sys
from pathlib import Path

# Windows 子进程各自加载数值库，避免在每个进程内再创建整组线程。
if __name__ in ('__main__', '__mp_main__'):
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from core.parameter_initialization import build_baseline_environment_kwargs

CSV = Path("sumo/data/3-3-grid/10h/vehicle_simulation.csv")
SECONDS = 36000


def check_traffic(df):
    # 同车相邻记录应相隔一秒，车辆离网后不补零。
    if df.isna().any().any() or not np.isfinite(df[['time', 'pos_x', 'pos_y']]).all().all():
        raise ValueError("存在缺失或非有限值")
    expected = {f'f_{i}.{j}' for i in range(6) for j in range(2000)}
    if set(df.vehicle_id) != expected:
        raise ValueError("车流编号或车辆数量异常")
    online = df.groupby('time').size()
    if not np.array_equal(online.index, np.arange(1, SECONDS + 1)) or not df.time.is_monotonic_increasing:
        raise ValueError("时隙缺失或乱序")
    delta = df.groupby('vehicle_id', sort=False)[['time', 'pos_x', 'pos_y']].diff().dropna()
    if (delta.time != 1).any():
        raise ValueError("同车重复记录或中途缺秒")
    step = np.hypot(delta.pos_x, delta.pos_y)
    print('records, vehicles, seconds, last:', len(df), len(expected), len(online), online.iloc[-1])
    print('step max, >9.01 m:', step.max(), (step > 9.01).sum())
    if not (ROOT / 'cankao/DHMA-main' / CSV).exists():
        print('online min/mean/max:', online.min(), online.mean(), online.max())
        return
    ref = pd.read_csv(ROOT / 'cankao/DHMA-main' / CSV, usecols=['time'])
    ref_mean = ref.time.value_counts().reindex(range(1, SECONDS + 1), fill_value=0).mean()
    print('online min/mean/max, DHMA mean, change %:', online.min(), online.mean(),
          online.max(), ref_mean, 100 * (online.mean() / ref_mean - 1))


def check_coverage(df):
    topology = build_baseline_environment_kwargs(ROOT)['topology'].require_complete()
    # 只平移原始车辆坐标，节点位置已经使用模型坐标系。
    x, y = (df[['pos_x', 'pos_y']].to_numpy() + topology.sumo_shift_xy_m).T
    print('model x/y bounds:', x.min(), x.max(), y.min(), y.max())
    count = np.zeros(len(df), dtype=int)
    for node in topology.rsus:
        nx, ny = node.position_xy_m
        covered = np.hypot(x - nx, y - ny) <= node.communication_radius_m
        count += covered
        print(node.node_id, covered.sum(), covered.sum() / SECONDS)
    print('RSU multiplicity:', np.bincount(count))

    def show(name, mask):
        print(name, mask.sum(), 100 * mask.mean(), '%')

    for name, mask in [('none', count == 0), ('single', count == 1), ('multiple', count >= 2)]:
        show(name, mask)
    # A1 城市场景报告给出车载天线高 1.5 m，同时检查地面基线。
    for height in (1.5, 0.0):
        union = np.zeros(len(df), dtype=bool)
        for node in topology.uavs:
            nx, ny = node.position_xy_m
            distance = np.hypot(np.hypot(x - nx, y - ny), node.fixed_altitude_m - height)
            union |= distance <= node.max_3d_communication_distance_m
        show(f'UAV union at vehicle height {height}', union)
        show('additional', union & (count == 0))


def urban_window(frame):
    """逐秒用正式通信模型核验全部收发组合，不依赖缓存命中或卸载策略。"""
    from itertools import groupby
    from types import SimpleNamespace

    from core.project_configuration import read_project_config
    from network.communication_model import CommunicationModel, communication_parameters_for_topology
    from simulation.simulation_environment import (
        VehicleState, calculate_vehicle_reachability, initial_runtime_nodes,
    )

    _, project, _ = read_project_config(ROOT)
    topology = build_baseline_environment_kwargs(
        ROOT, baseline=project['model2_baseline'], network=project['network'])['topology'].require_complete()
    params = communication_parameters_for_topology(
        topology, project['runtime']['communication'], project_root=ROOT)
    model = CommunicationModel(params)
    urban = params.urban
    if urban is None or not urban.buildings:
        raise ValueError("缺少城市建筑，不能用无建筑模型替代")
    rsus, uavs, _ = initial_runtime_nodes(topology)
    nodes = rsus + uavs
    by_id = {node.node_id: node for node in nodes}
    dx, dy = topology.sumo_shift_xy_m
    stats = {node.node_id: LinkStats() for node in nodes}

    rsu_los_seconds = extra_uav_seconds = 0
    for time, rows in groupby(frame.itertuples(index=False), key=lambda row: row.time):
        slot = int(time)
        vehicles = {r.vehicle_id: VehicleState(r.vehicle_id, slot, time, r.pos_x + dx, r.pos_y + dy, None, None)
                    for r in rows}
        reach = {v: calculate_vehicle_reachability(state, nodes, vehicle_antenna_height_m=urban.vehicle_antenna_m)
                 for v, state in vehicles.items()}
        # 通信层只读取当秒车辆、节点和可达关系，不构造虚拟任务。
        view = SimpleNamespace(slot=slot, active_vehicle_ids=tuple(vehicles), vehicles=vehicles,
                               rsus=rsus, uavs=uavs, reachability_by_vehicle=reach)
        gains = model.precompute_channel_gains(view)
        if len(gains) != len(vehicles) * len(nodes):
            raise ValueError(f"时隙 {slot} 链路记录不完整")
        rsu_los, uav_los = set(), set()
        for (vehicle, node_id), link in gains.items():
            stat = stats[node_id]
            if reach[vehicle].within_coverage[node_id] is False and link.status == 'unreachable':
                stat.outside += 1
                continue
            if (link.status != 'computed' or link.is_los is None or
                    reach[vehicle].within_coverage[node_id] is not True):
                raise ValueError(f"时隙 {slot} 链路 {vehicle} 到 {node_id} 状态异常：{link.status}")
            gain = link.channel_gain
            if (not math.isfinite(link.path_loss_db) or not math.isfinite(gain) or gain <= 0
                    or not math.isclose(-10 * math.log10(gain), link.path_loss_db, abs_tol=1e-9)):
                raise ValueError(f"时隙 {slot} 链路 {vehicle} 到 {node_id} 损耗与增益不一致")
            snr = model.full_band_snr(vehicle, node_id, gain)
            rate = model.solo_edge_rate_bps(by_id[node_id], vehicle, link.distance_m, channel_gain=gain)
            stat.add(link, snr, rate)
            if link.is_los:
                visible = rsu_los if by_id[node_id].kind == 'rsu' else uav_los
                visible.add(vehicle)
        # 同一车辆同时可见两个节点时只计一次。
        rsu_los_seconds += len(rsu_los)
        extra_uav_seconds += len(uav_los - rsu_los)
    return (urban.fingerprint, len(urban.buildings), model.quality_gate), stats, rsu_los_seconds, extra_uav_seconds


@dataclass
class LinkStats:
    """按节点累计车辆链路秒数和全带宽独占速率范围。"""
    outside: int = 0
    los: int = 0
    nlos: int = 0
    below_zero_db: int = 0
    min_loss: float = math.inf
    max_loss: float = -math.inf
    min_rate: float = math.inf
    max_rate: float = 0.

    def add(self, link, snr, rate):
        self.los += int(link.is_los)
        self.nlos += int(not link.is_los)
        self.below_zero_db += int(snr < 1.)
        self.min_loss = min(self.min_loss, link.path_loss_db)
        self.max_loss = max(self.max_loss, link.path_loss_db)
        self.min_rate = min(self.min_rate, rate)
        self.max_rate = max(self.max_rate, rate)


def check_urban(df):
    """按完整时间窗口分段，避免并行时把同一秒的车辆分开。"""
    from concurrent.futures import ProcessPoolExecutor

    frames = (group for _, group in df.groupby((df.time - 1) // 1800))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(urban_window, frames))
    identities = {identity for identity, _, _, _ in results}
    if len(identities) != 1:
        raise ValueError("不同窗口读取到的城市场景不一致")
    digest, size, gate = identities.pop()
    print(f"建筑数 {size}，接入质量门限启用 {gate}，传播场景指纹 {digest}")
    print("节点 覆盖外 LoS NLoS 低于0dB 最小/最大损耗(dB) 最小/最大独占速率(Mbit/s)")
    for node in results[0][1]:
        parts = [stats[node] for _, stats, _, _ in results]
        counts = [sum(getattr(p, field) for p in parts) for field in ('outside', 'los', 'nlos', 'below_zero_db')]
        if sum(counts[:3]) != len(df):
            raise ValueError(f"{node} 未覆盖全部车辆时隙")
        print(node, *counts, f"{min(p.min_loss for p in parts):.4f} {max(p.max_loss for p in parts):.4f}",
              f"{min(p.min_rate for p in parts)/1e6:.4f} {max(p.max_rate for p in parts)/1e6:.4f}")

    rsu_seconds = sum(item[2] for item in results)
    extra_seconds = sum(item[3] for item in results)
    print(f"有 RSU 视距的车辆秒 {rsu_seconds}，仅 UAV 提供视距的车辆秒 {extra_seconds}，"
          f"占全部车辆秒 {extra_seconds / len(df):.4%}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--urban', action='store_true', help='同时核验正式配置的城市建筑传播')
    args = parser.parse_args()
    traffic = pd.read_csv(ROOT / 'data' / CSV)
    check_traffic(traffic)
    check_coverage(traffic)
    if args.urban:
        check_urban(traffic)
