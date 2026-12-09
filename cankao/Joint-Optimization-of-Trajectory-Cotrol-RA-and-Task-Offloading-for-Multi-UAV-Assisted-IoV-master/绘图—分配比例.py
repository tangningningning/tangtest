import json
import matplotlib.pyplot as plt
import numpy as np
import os

# 创建image文件夹（如果不存在）
if not os.path.exists('image'):
    os.makedirs('image')

# 文件路径列表
# file_paths = {
#     "w0.001": "simulated_data/optimization_results_30_w0.001.json",
#     "w0.005": "simulated_data/optimization_results_30_w0.005.json",
#     "w0.02": "simulated_data/optimization_results_30_w0.02.json"
# }
file_paths = {
    "w0.001": "simulated_data/optimization_results_with_LAM_50_w0.001.json",
    # "w0.005": "simulated_data/optimization_results_with_LAM_30_w0.005.json",
    "w0.02": "simulated_data/optimization_results_with_LAM_50_w0.02.json"
}
# 从第一个文件获取车辆idx作为基准
base_file = file_paths["w0.001"]
with open(base_file, 'r') as f:
    base_data = json.load(f)

vehicles = base_data["vehicles"]
selected_vehicles = []

# 提取 task_load_mb = 2 的车辆
task_load_2 = [v for v in vehicles if v["task_load_mb"] == 2][:5]
selected_vehicles.extend(task_load_2)

# 提取 task_load_mb = 1 的车辆（前5辆）
task_load_1 = [v for v in vehicles if v["task_load_mb"] == 1][:5]
selected_vehicles.extend(task_load_1)

# 提取 task_load_mb = 0.5 的车辆（补齐到10辆）
remaining_slots = 10 - len(selected_vehicles)
task_load_05 = [v for v in vehicles if v["task_load_mb"] == 0.5][:remaining_slots]
selected_vehicles.extend(task_load_05)

# 如果车辆不足10辆，打印警告
if len(selected_vehicles) < 10:
    print(f"警告：基准文件中符合条件的车辆不足10辆，仅找到 {len(selected_vehicles)} 辆")

# 获取基准车辆的idx
base_vehicle_idxs = [v["vehicle_id"] for v in selected_vehicles]

# 设置全局字体为Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12  # 默认字体大小

# 设置柱状图参数
bar_width = 0.6
index = np.arange(10)  # 横坐标从0到9

# 遍历每个文件，绘制两张图
for w_key, file_path in file_paths.items():
    # 读取当前文件
    with open(file_path, 'r') as f:
        data = json.load(f)

    # 根据idx匹配车辆
    vehicles = data["vehicles"]
    matched_vehicles = [v for v in vehicles if v["vehicle_id"] in base_vehicle_idxs]

    # 确保按基准idx顺序排序
    matched_vehicles = sorted(matched_vehicles, key=lambda x: base_vehicle_idxs.index(x["vehicle_id"]))

    if len(matched_vehicles) != 10:
        print(f"警告：文件 {file_path} 中匹配的车辆数为 {len(matched_vehicles)}，与基准不一致")

    # 准备数据
    # 分配比例数据
    local_ratios = [v["allocation_ratios"]["local_gamma_l"] for v in matched_vehicles]
    bs_ratios = [v["allocation_ratios"]["base_station_gamma_i"] for v in matched_vehicles]
    uav_ratios = [sum(v["allocation_ratios"]["uav_gamma_u"]) for v in matched_vehicles]

    # 时延数据
    local_delays = [v["delay_seconds"]["local"] for v in matched_vehicles]
    v2i_delays = [v["delay_seconds"]["v2i"] for v in matched_vehicles]
    v2u_delays = [v["delay_seconds"]["v2u"] for v in matched_vehicles]

    # 第一幅图：分配比例
    plt.figure(figsize=(6, 4))  # 窄图
    plt.bar(index, local_ratios, bar_width, label='Local', color='#FF6F61', edgecolor='black', linewidth=0.5)
    plt.bar(index, bs_ratios, bar_width, bottom=local_ratios, label='Base Station', color='#6B5B95', edgecolor='black',
            linewidth=0.5)
    plt.bar(index, uav_ratios, bar_width, bottom=np.array(local_ratios) + np.array(bs_ratios),
            label='UAV', color='#88B04B', edgecolor='black', linewidth=0.5)
    plt.xlabel('Vehicle Index')
    plt.ylabel('Allocation Ratio')
    plt.title(f'Task Allocation Ratios (w={w_key[1:]})', pad=10)
    plt.xticks(index, [str(i) for i in range(10)])
    plt.yticks(np.arange(0, 1.1, 0.2))
    plt.ylim(0, 1)
    plt.legend(loc='upper right', frameon=True, edgecolor='black', fontsize=10)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'image/vehicle_allocation_ratios_load50_{w_key}.png', dpi=300, bbox_inches='tight')
    plt.close()  # 关闭当前图，避免内存占用

    # 第二幅图：时延分量
    plt.figure(figsize=(6, 4))  # 窄图
    plt.bar(index, local_delays, bar_width, label='Local', color='#FF6F61', edgecolor='black', linewidth=0.5)
    plt.bar(index, v2i_delays, bar_width, bottom=local_delays, label='V2I', color='#6B5B95', edgecolor='black',
            linewidth=0.5)
    plt.bar(index, v2u_delays, bar_width, bottom=np.array(local_delays) + np.array(v2i_delays),
            label='V2U', color='#88B04B', edgecolor='black', linewidth=0.5)
    plt.xlabel('Vehicle Index')
    plt.ylabel('Delay (seconds)')
    plt.title(f'Delay Components (w={w_key[1:]})', pad=10)
    plt.xticks(index, [str(i) for i in range(10)])
    plt.legend(loc='upper right', frameon=True, edgecolor='black', fontsize=10)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(f'image/vehicle_delay_components_load50_{w_key}.png', dpi=300, bbox_inches='tight')
    plt.close()  # 关闭当前图

    # 打印当前文件的delay数据
    print(f"\n文件 {file_path} (w={w_key[1:]}) 的delay数据（单位：秒）：")
    for i, v in enumerate(matched_vehicles):
        print(f"Vehicle Index {i} (idx={v['vehicle_id']}):")
        print(f"  Local: {v['delay_seconds']['local']:.4f}")
        print(f"  V2I: {v['delay_seconds']['v2i']:.4f}")
        print(f"  V2U: {v['delay_seconds']['v2u']:.4f}")
        print(f"  Total: {v['delay_seconds']['total']:.4f}")
