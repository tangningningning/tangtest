import json
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.ticker import MaxNLocator
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 创建image文件夹（如果不存在）
if not os.path.exists('image'):
    os.makedirs('image')

# 文件路径列表
file_paths = {
    "w0.001": "simulated_data/optimization_results_with_LAM_30_w0.001.json",
    # "w0.005": "simulated_data/optimization_results_30_w0.005.json",
    "w0.02": "simulated_data/optimization_results_with_LAM_30_w0.02.json"
}

# 设置全局字体为Times New Roman
# plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12  # 默认字体大小

# 设置柱状图参数
bar_width = 0.6
index = np.arange(6)  # 横坐标：BS, UAV0, UAV1, UAV2, UAV3, UAV4

# 遍历每个文件，计算负载并绘图
for w_key, file_path in file_paths.items():
    # 读取当前文件
    with open(file_path, 'r') as f:
        data = json.load(f)

    # 获取所有车辆（假设50辆）
    vehicles = data["vehicles"]
    if len(vehicles) != 50:
        print(f"Warning: File {file_path} has {len(vehicles)} vehicles, expected 50")

    # 初始化总负载和无人机覆盖车辆数
    bs_total_load = 0
    uav_total_loads = [0] * 5  # UAV0-4
    uav_vehicle_counts = [0] * 5  # 统计每个无人机覆盖的车辆数

    # 计算每个部分的负载并统计覆盖车辆数
    for vehicle in vehicles:
        task_load_mb = vehicle["task_load_mb"]
        allocation_ratios = vehicle["allocation_ratios"]

        # 基站负载
        bs_total_load += task_load_mb * allocation_ratios["base_station_gamma_i"]

        # 每个无人机的负载和覆盖车辆数
        for i in range(5):
            uav_load = task_load_mb * allocation_ratios["uav_gamma_u"][i]
            uav_total_loads[i] += uav_load
            if allocation_ratios["uav_gamma_u"][i] > 0:  # 如果比例非零，计入覆盖车辆
                uav_vehicle_counts[i] += 1

    # 准备绘图数据
    total_loads = [bs_total_load] + uav_total_loads  # [BS, UAV0, UAV1, UAV2, UAV3, UAV4]
    labels = ['BS', 'UAV0', 'UAV1', 'UAV2', 'UAV3', 'UAV4']

    # 绘制柱状图
    plt.figure(figsize=(6, 4))  # 窄图
    bars = plt.bar(index, total_loads, bar_width, color='#6B5B95', edgecolor='black', linewidth=0.5)  # 紫罗兰色
    plt.xlabel('Computing Node', fontsize=14)
    plt.ylabel('Total Load (MB)', fontsize=14)
    plt.title(f'Load Distribution ($w_2$={w_key[1:]})', pad=10, fontsize=14)
    plt.xticks(index, labels, fontsize=14)
    plt.yticks(fontsize=14)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)

    # 在无人机柱上方标注覆盖车辆数
    for i, bar in enumerate(bars):
        if i > 0:  # 跳过BS（i=0）
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, height, f'{uav_vehicle_counts[i - 1]}',
                     ha='center', va='bottom', fontsize=12)

    plt.tight_layout()
    plt.subplots_adjust(
    left=0.12,   # 左边距（给 y 轴标签留空间）
    bottom=0.15, # 底边距（给 x 轴标签留空间）
    right=0.95,  # 右边距
    top=0.90     # 顶部（给标题留空间）
)
    plt.gca().yaxis.set_major_locator(MaxNLocator(integer=True))
    # 保存图片
    plt.savefig(f'image/total_load_distribution_load30_{w_key}.png', dpi=300)
    plt.show()
    plt.close()  # 关闭当前图

    # Print load and coverage data
    print(f"\nFile {file_path} (w={w_key[1:]}) total load (MB) and covered vehicles:")
    print(f"  BS: {bs_total_load:.4f}")
    for i, (load, count) in enumerate(zip(uav_total_loads, uav_vehicle_counts)):
        print(f"  UAV{i}: {load:.4f} (covered vehicles: {count})")

print("\nAll images saved to 'image' folder.")
