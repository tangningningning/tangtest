import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 读取数据
with open('uav_coverage_data_height50.json', 'r', encoding='utf-8') as f:
    fixed_data = json.load(f)
with open('uav_coverage_data.json', 'r', encoding='utf-8') as f:
    variable_data = json.load(f)

# 创建子图，调整图片比例和间距
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 12), sharey=True, gridspec_kw={'wspace': 0.05, 'width_ratios': [1, 1]})

# 道路网格参数
sim_width, sim_height, half_lane_width = 300, 300, 3.5 / 2
up_lanes = [30 + 3.5 / 2, 30 + 3.5 / 2 + 3.5, 110 + 3.5 / 2, 110 + 3.5 + 3.5 / 2, 190 + 3.5 / 2, 190 + 3.5 + 3.5 / 2]
down_lanes = [110 - 3.5 - 3.5 / 2, 110 - 3.5 / 2, 190 - 3.5 - 3.5 / 2, 190 - 3.5 / 2, 270 - 3.5 - 3.5 / 2, 270 - 3.5 / 2]
left_lanes = [30 + 3.5 / 2, 30 + 3.5 / 2 + 3.5, 110 + 3.5 / 2, 110 + 3.5 + 3.5 / 2, 190 + 3.5 / 2, 190 + 3.5 + 3.5 / 2]
right_lanes = [110 - 3.5 - 3.5 / 2, 110 - 3.5 / 2, 190 - 3.5 - 3.5 / 2, 190 - 3.5 / 2, 270 - 3.5 - 3.5 / 2, 270 - 3.5 / 2]

# 绘制道路网格（两个子图）
for ax in (ax1, ax2):
    for lane in up_lanes:
        ax.plot([lane, lane], [0, sim_height], color='gray', linestyle='--', alpha=0.7, zorder=1)
        ax.plot([lane - half_lane_width, lane - half_lane_width], [0, sim_height], color='#4682B4', alpha=0.6, zorder=1)
        ax.plot([lane + half_lane_width, lane + half_lane_width], [0, sim_height], color='#4682B4', alpha=0.6, zorder=1)
    for lane in down_lanes:
        ax.plot([lane, lane], [0, sim_height], color='gray', linestyle='--', alpha=0.7, zorder=1)
        ax.plot([lane - half_lane_width, lane - half_lane_width], [0, sim_height], color='#CD5C5C', alpha=0.6, zorder=1)
        ax.plot([lane + half_lane_width, lane + half_lane_width], [0, sim_height], color='#CD5C5C', alpha=0.6, zorder=1)
    for lane in left_lanes:
        ax.plot([0, sim_width], [lane, lane], color='gray', linestyle='--', alpha=0.7, zorder=1)
        ax.plot([0, sim_width], [lane - half_lane_width, lane - half_lane_width], color='#228B22', alpha=0.6, zorder=1)
        ax.plot([0, sim_width], [lane + half_lane_width, lane + half_lane_width], color='#228B22', alpha=0.6, zorder=1)
    for lane in right_lanes:
        ax.plot([0, sim_width], [lane, lane], color='gray', linestyle='--', alpha=0.7, zorder=1)
        ax.plot([0, sim_width], [lane - half_lane_width, lane - half_lane_width], color='#FF8C00', alpha=0.6, zorder=1)
        ax.plot([0, sim_width], [lane + half_lane_width, lane + half_lane_width], color='#FF8C00', alpha=0.6, zorder=1)
    ax.plot([0, 0], [0, sim_height], color='black', alpha=0.8, zorder=2)
    ax.plot([sim_width, sim_width], [0, sim_height], color='black', alpha=0.8, zorder=2)
    ax.plot([0, sim_width], [0, 0], color='black', alpha=0.8, zorder=2)
    ax.plot([0, sim_width], [sim_height, sim_height], color='black', alpha=0.8, zorder=2)
    ax.plot([0, sim_width], [110, 110], color='black', alpha=0.8, zorder=2)
    ax.plot([0, sim_width], [190, 190], color='black', alpha=0.8, zorder=2)
    ax.plot([110, 110], [0, sim_height], color='black', alpha=0.8, zorder=2)
    ax.plot([190, 190], [0, sim_height], color='black', alpha=0.8, zorder=2)

# 子图 1：固定高度 (height=50)
if fixed_data["uncovered_vehicles"]:
    sc1_uncovered = ax1.scatter(fixed_data["uncovered_vehicles"]["x"], fixed_data["uncovered_vehicles"]["y"],
                                c=fixed_data["uncovered_vehicles"]["D"], cmap='Greys_r', label='Uncovered Vehicles', alpha=0.9,
                                vmin=0, vmax=max(fixed_data["max_D"], variable_data["max_D"]), edgecolors='black', linewidth=0.5, zorder=3)
sc1_covered = ax1.scatter(fixed_data["covered_vehicles"]["x"], fixed_data["covered_vehicles"]["y"],
                          c=fixed_data["covered_vehicles"]["D"], cmap='Greens_r', label='Covered Vehicles', alpha=0.9,
                          vmin=0, vmax=max(fixed_data["max_D"], variable_data["max_D"]), edgecolors='black', linewidth=0.5, zorder=3)
for i, uav in enumerate(fixed_data["uavs"]):
    ax1.scatter(uav["initial_x"], uav["initial_y"], c=uav["color"], marker='x', s=150, label=f'UAV {i} (Initial)', zorder=10)
    ax1.scatter(uav["optimized_x"], uav["optimized_y"], c=uav["color"], marker='o', s=150, label=f'UAV {i} (Optimized)', zorder=10)
    ax1.plot([uav["initial_x"], uav["optimized_x"]], [uav["initial_y"], uav["optimized_y"]], c=uav["color"], linestyle='--',
             alpha=0.9, linewidth=1.5, zorder=5)
    circle = Circle((uav["optimized_x"], uav["optimized_y"]), uav["R_actual"], color=uav["color"], fill=False, linestyle='-',
                    alpha=0.7, linewidth=1.5, zorder=5, label=f'Current Coverage (UAV 0)' if i == 0 else None)
    ax1.add_patch(circle)
    sense_circle = Circle((uav["initial_x"], uav["initial_y"]), fixed_data["sense_range"], color=uav["color"], fill=False,
                          linestyle=':', alpha=0.5, linewidth=1.2, zorder=5, label=f'Sensing Range (UAV 0)' if i == 0 else None)
    ax1.add_patch(sense_circle)
    circle1 = Circle((uav["initial_x"], uav["initial_y"]), uav["R_prev"], color=uav["color"], fill=False, linestyle='--',
                     alpha=0.6, linewidth=1.2, zorder=5, label=f'Initial Coverage (UAV 0)' if i == 0 else None)
    ax1.add_patch(circle1)

ax1.set_xlim(0, 300)
ax1.set_ylim(0, 300)
ax1.set_aspect('equal', adjustable='box')
ax1.set_title("Fixed Flight Height (Height=50m)", fontsize=14)
ax1.set_xlabel("X Coordinate (m)", fontsize=14)
ax1.set_ylabel("Y Coordinate (m)", fontsize=14)

# 子图 2：可变高度
if variable_data["uncovered_vehicles"]:
    sc2_uncovered = ax2.scatter(variable_data["uncovered_vehicles"]["x"], variable_data["uncovered_vehicles"]["y"],
                                c=variable_data["uncovered_vehicles"]["D"], cmap='Greys_r', label='Uncovered Vehicles', alpha=0.9,
                                vmin=0, vmax=max(fixed_data["max_D"], variable_data["max_D"]), edgecolors='black', linewidth=0.5, zorder=3)
sc2_covered = ax2.scatter(variable_data["covered_vehicles"]["x"], variable_data["covered_vehicles"]["y"],
                          c=variable_data["covered_vehicles"]["D"], cmap='Greens_r', label='Covered Vehicles', alpha=0.9,
                          vmin=0, vmax=max(fixed_data["max_D"], variable_data["max_D"]), edgecolors='black', linewidth=0.5, zorder=3)
for i, uav in enumerate(variable_data["uavs"]):
    ax2.scatter(uav["initial_x"], uav["initial_y"], c=uav["color"], marker='x', s=150, label=f'UAV {i} (Initial)', zorder=10)
    ax2.scatter(uav["optimized_x"], uav["optimized_y"], c=uav["color"], marker='o', s=150, label=f'UAV {i} (Optimized)', zorder=10)
    ax2.plot([uav["initial_x"], uav["optimized_x"]], [uav["initial_y"], uav["optimized_y"]], c=uav["color"], linestyle='--',
             alpha=0.9, linewidth=1.5, zorder=5)
    circle = Circle((uav["optimized_x"], uav["optimized_y"]), uav["R_actual"], color=uav["color"], fill=False, linestyle='-',
                    alpha=0.7, linewidth=1.5, zorder=5, label=f'Current Coverage (UAV 0)' if i == 0 else None)
    ax2.add_patch(circle)
    sense_circle = Circle((uav["initial_x"], uav["initial_y"]), variable_data["sense_range"], color=uav["color"], fill=False,
                          linestyle=':', alpha=0.5, linewidth=1.2, zorder=5, label=f'Sensing Range (UAV 0)' if i == 0 else None)
    ax2.add_patch(sense_circle)
    circle1 = Circle((uav["initial_x"], uav["initial_y"]), uav["R_prev"], color=uav["color"], fill=False, linestyle='--',
                     alpha=0.6, linewidth=1.2, zorder=5, label=f'Initial Coverage (UAV 0)' if i == 0 else None)
    ax2.add_patch(circle1)

ax2.set_xlim(0, 300)
ax2.set_ylim(0, 300)
ax2.set_aspect('equal', adjustable='box')
ax2.set_title("Variable Height", fontsize=14)
ax2.set_xlabel("X Coordinate (m)", fontsize=14)

# 共享图例，调整位置
handles, labels = [], []
for ax in (ax1, ax2):
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)
# 去重
unique = dict(zip(labels, handles))
fig.legend(unique.values(), unique.keys(), loc='center left', bbox_to_anchor=(0.01, 0.5), fontsize=14)

# 调整布局，整体向右移动并为负载条留出空间
plt.subplots_adjust(left=0.20, right=0.92, top=0.95, bottom=0.05)

# 共享负载强度条，精确控制位置
cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
cbar = fig.colorbar(sc1_covered, cax=cbar_ax)
cbar.set_label('Vehicle Load', fontsize=14)

plt.savefig('uav_coverage_comparison2.png', dpi=300)  # 先保存再显示
plt.show()
