import json
import os
import math
import numpy as np
import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


# ========== 能耗计算函数（与 main.py 一致） ==========
def calculate_real_flight_power(v_xy, v_z, mass=4.0):
    """
    计算真实的瞬时飞行功率 (W)
    基于 U 型功率曲线模型，适用于持续飞行场景
    """
    P_hover = 320.0
    P_min_ratio = 0.75
    V_optimal = 10.0

    factor_induced = 1.0 / (1.0 + (v_xy / 5.0)**2)
    c_drag = 0.08
    P_parasite = c_drag * (v_xy ** 3)
    P_horizontal = P_hover * factor_induced + P_parasite
    P_horizontal = max(P_horizontal, P_hover * P_min_ratio)

    g = 9.81
    if v_z > 0:
        P_climb = mass * g * v_z + 10.0 * v_z**2
    else:
        P_climb = 0.5 * mass * g * v_z

    P_total = P_horizontal + P_climb
    P_ancillary = 20.0
    return max(P_ancillary, P_total)


def calculate_uav_flight_energy(uav_positions_prev, uav_positions_curr, dt=1.0):
    """
    计算每架无人机单步飞行能耗 (J)
    """
    prev = np.array(uav_positions_prev)
    curr = np.array(uav_positions_curr)
    n_uav = len(prev)
    energies = []
    for i in range(n_uav):
        dx = curr[i, 0] - prev[i, 0]
        dy = curr[i, 1] - prev[i, 1]
        dz = curr[i, 2] - prev[i, 2]
        v_xy = math.sqrt(dx**2 + dy**2) / dt
        v_z = dz / dt
        P_instant = calculate_real_flight_power(v_xy, v_z)
        E = P_instant * dt
        energies.append(E)
    return energies


# ========== 基础参数 ==========
base_dir = "simulated_data"
loads = [30, 35, 40, 45, 50]
methods = ['Proposed', 'MADQN', 'LVM', 'CVX_height_50']
colors = ['#2E86AB', '#F18F01', '#A23B72', '#6B728E']

# 无人机初始位置（与 main.py 中 ChannelManager 一致）
initial_uav_positions = np.array([
    [75, 75, 60],
    [150, 150, 60],
    [75, 225, 60],
    [225, 75, 60],
    [225, 225, 60]
])

# 能耗权重（较小，避免干扰其它项）
energy_weight = 0.005

# 初始化数据存储
data_dict = {method: [] for method in methods}

# 读取数据并计算指标
for method in methods:
    load_data = []  # 存储每个 load 的数据
    for load in loads:
        if method == 'MADQN':
            filename = f'simulation_data_MADQN_{load}.json'
        elif method == 'Proposed':
            filename = f'simulation_data_{load}.json'
        elif method == 'LVM':
            filename = f'simulation_data_lvm_{load}.json'
        elif method == 'CVX_height_50':
            filename = f'simulation_data_height50_{load}.json'

        filepath = os.path.join(base_dir, filename)

        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)

                # 每帧计算指标
                frame_metrics = []
                prev_uav_pos = initial_uav_positions.copy()  # 第一帧用初始位置作为参考

                for frame in data:
                    # 计算 V2U 连接矩阵中 1 的个数
                    v2u_matrix = np.array(frame['v2u_connection_matrix'])
                    covered_vehicles = np.sum(v2u_matrix)

                    # 从 uav_positions 中提取 z 坐标并计算 (z-50)/20 求和
                    uav_positions = np.array(frame['uav_positions'])
                    drone_heights = uav_positions[:, 2]  # 提取 z 坐标
                    height_sum = np.sum((drone_heights - 50) / 20)

                    # 计算无人机飞行能耗
                    flight_energies = calculate_uav_flight_energy(prev_uav_pos, uav_positions, dt=1.0)
                    total_flight_energy = sum(flight_energies)
                    prev_uav_pos = uav_positions.copy()  # 更新为当前位置

                    # 总指标 = 覆盖车辆数 - 高度惩罚 - 能耗惩罚
                    total_metric = covered_vehicles - height_sum - energy_weight * total_flight_energy
                    frame_metrics.append(total_metric)
                load_data.append(frame_metrics)

    # 对齐帧数并计算均值
    if load_data:
        # 找到最大帧数
        max_frames = max(len(frames) for frames in load_data)
        # 对齐数据：短的用最后一个值填充
        aligned_data = []
        for frames in load_data:
            if len(frames) < max_frames:
                # 用最后一个值填充至 max_frames
                frames.extend([frames[-1]] * (max_frames - len(frames)))
            aligned_data.append(frames)

        # 转换为 NumPy 数组并计算均值
        load_data_array = np.array(aligned_data)  # shape: (n_loads, max_frames)
        avg_data = np.mean(load_data_array, axis=0)  # 按 load 轴取均值
        data_dict[method] = avg_data

# 绘制所有方法的平均数据在一张图中
plt.figure(figsize=(8, 6))
for i, method in enumerate(methods):
    if data_dict[method].size > 0:  # 确保有数据
        frames = np.arange(len(data_dict[method]))  # X 轴：帧数
        plt.plot(frames, data_dict[method], label=method,
                 color=colors[i], linewidth=2.5, marker='o', markersize=5)

# Beautify chart
plt.xlabel('Frame', fontsize=14)
plt.ylabel('$R_t$', fontsize=14)
# plt.title('Average Coverage and Height Metric vs Frame', fontsize=14, pad=10)
plt.xticks(np.arange(0, len(frames), 1), fontsize=14)  # Set X axis interval to 1
plt.yticks(fontsize=14)
plt.legend(fontsize=14, loc='center right')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# 保存图像
plt.savefig('avg_coverage_height_comparison2.png', dpi=300, bbox_inches='tight')
plt.close()

print("Chart generated and saved as: avg_coverage_height_comparison2.png")