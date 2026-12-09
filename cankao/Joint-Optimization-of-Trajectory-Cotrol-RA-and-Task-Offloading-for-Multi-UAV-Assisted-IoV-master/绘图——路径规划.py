import json
import os
import numpy as np
import matplotlib.pyplot as plt

# 定义基础参数
base_dir = "simulated_data"
loads = [30, 35, 40, 45, 50]
methods = ['Proposed', 'MADQN', 'LVM', 'CVX_height_50']
colors = ['#2E86AB', '#F18F01', '#A23B72', '#6B728E']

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
                for frame in data:
                    # 计算 V2U 连接矩阵中 1 的个数
                    v2u_matrix = np.array(frame['v2u_connection_matrix'])
                    covered_vehicles = np.sum(v2u_matrix)

                    # 从 uav_positions 中提取 z 坐标并计算 (z-50)/10 求和
                    uav_positions = np.array(frame['uav_positions'])
                    drone_heights = uav_positions[:, 2]  # 提取 z 坐标
                    height_sum = np.sum((drone_heights - 50) / 20)

                    # 总指标
                    total_metric = covered_vehicles - height_sum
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

# 美化图表
plt.xlabel('Frame', fontsize=12)
plt.ylabel('$R_t$', fontsize=12)
# plt.title('Average Coverage and Height Metric vs Frame', fontsize=14, pad=10)
plt.xticks(np.arange(0, len(frames), 1), fontsize=10)  # 设置 X 轴间隔为 1
plt.yticks(fontsize=10)
plt.legend(fontsize=10, loc='center right')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# 保存图像
plt.savefig('avg_coverage_height_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

print("图表已生成并保存为: avg_coverage_height_comparison.png")