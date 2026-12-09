import json
import os
import numpy as np
import matplotlib.pyplot as plt

# 定义基础参数
base_dir = "simulated_data"
loads = [30, 35, 40, 45, 50]

# 6种方法及其图例名称
methods = ['LLM-Optimized', 'resource-DRL', 'LVM', 'MADQN', 'MADDPG', 'MADRL']

# 图例名称映射 (更具描述性)
legend_labels = {
    'LLM-Optimized': 'Proposed',   # CVX轨迹规划+DRL资源分配+LP任务分配+LLM优化
    'LVM': 'LVM-Traj (No LLM)',                      # LVM轨迹规划，无LLM优化
    'MADDPG': 'MADDPG-Task',                         # DDPG任务分配
    'MADQN': 'MADQN-Traj',                           # DQN轨迹规划
    'MADRL': 'Full-MADRL',                           # MADQN+MADRL+MADDPG
    'resource-DRL': 'DRL-Resource (No LLM)'         # CVX+DRL+LP，无LLM优化
}

n_Veh = 50

# Enhanced color scheme with high contrast and professional appearance
colors = {
    'LLM-Optimized': '#32CD32',  # Lime green - LLM optimized method (Proposed)
    'LVM': '#2E86C1',            # Blue - LVM trajectory method
    'MADDPG': '#1ABC9C',         # Teal - RL task allocation method
    'MADQN': '#FF1493',          # Deep pink - RL trajectory method
    'MADRL': '#8E44AD',          # Purple - Full RL method
    'resource-DRL': '#E74C3C'    # Red - DRL resource method
}

# Define different hatch patterns for better distinction in grayscale printing
hatches = {
    'LLM-Optimized': 'ooo',      # Circles
    'LVM': '\\\\\\',             # Reverse diagonal lines
    'MADDPG': '...',             # Dots
    'MADQN': 'xxx',              # Crosses
    'MADRL': '---',              # Horizontal lines
    'resource-DRL': '+++'        # Plus signs
}

# 初始化数据存储
delay_data = {method: [] for method in methods}
energy_data = {method: [] for method in methods}
success_data = {method: [] for method in methods}
uav_flight_energy_data = {method: [] for method in methods}  # 无人机飞行能耗
trans_energy_data = {method: [] for method in methods}        # 通信能耗
comp_energy_data = {method: [] for method in methods}         # 计算能耗

# 读取所有数据文件并计算平均值
for method in methods:
    for load in loads:
        if method == 'LLM-Optimized':
            filename = f'simulation_data_optimized_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'MADRL':
            filename = f'simulation_data_MADRL_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'MADDPG':
            filename = f'simulation_data_maddpg_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'MADQN':
            filename = f'simulation_data_MADQN_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'LVM':
            filename = f'simulation_data_lvm_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'resource-DRL':
            filename = f'simulation_data_cvx_drl_resource_{load}.json'
            filepath = os.path.join(base_dir, filename)

        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)

                # 计算每种方法的平均值 (20帧取平均)
                avg_delay = np.mean([frame['total_delay'] for frame in data])
                avg_energy = np.mean([frame['total_energy'] for frame in data])
                
                # 计算无人机飞行能耗平均值
                if 'total_uav_flight_energy' in data[0]:
                    avg_uav_flight_energy = np.mean([frame.get('total_uav_flight_energy', 0) for frame in data])
                else:
                    avg_uav_flight_energy = 0
                
                # 计算通信能耗和计算能耗平均值
                avg_trans_energy = np.mean([np.sum(frame.get('per_vehicle_trans_energy', [0])) for frame in data])
                avg_comp_energy = np.mean([np.sum(frame.get('per_vehicle_comp_energy', [0])) for frame in data])
                
                # 计算成功率
                success_rates = []
                for frame in data:
                    per_vehicle_delay = frame['per_vehicle_delay']
                    success_count = sum(1 for delay in per_vehicle_delay if delay <= 1)
                    success_rate = success_count / n_Veh
                    success_rates.append(success_rate)
                avg_success = np.mean(success_rates)

                delay_data[method].append(avg_delay)
                energy_data[method].append(avg_energy)
                success_data[method].append(avg_success)
                uav_flight_energy_data[method].append(avg_uav_flight_energy)
                trans_energy_data[method].append(avg_trans_energy)
                comp_energy_data[method].append(avg_comp_energy)
        else:
            print(f"Warning: File not found: {filepath}")
            delay_data[method].append(0)
            energy_data[method].append(0)
            success_data[method].append(0)
            uav_flight_energy_data[method].append(0)
            trans_energy_data[method].append(0)
            comp_energy_data[method].append(0)

# 设置柱状图参数
bar_width = 0.12  # Adjusted for 6 methods
index = np.arange(len(loads))

# 图1：时延
plt.figure(figsize=(8, 6))
for i, method in enumerate(methods):
    plt.bar(index + i * bar_width, delay_data[method], bar_width,
            label=legend_labels[method], color=colors[method], alpha=0.8, 
            hatch=hatches[method], edgecolor='black', linewidth=1.0)
plt.xlabel('Task Load', fontsize=14)
plt.ylabel('Average Delay (s)', fontsize=14)
plt.xticks(index + bar_width * 2.5, loads, fontsize=14)
plt.yticks(fontsize=14)
plt.legend(fontsize=14, loc='upper left')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('delay_vs_load2.png', dpi=300, bbox_inches='tight')
plt.close()

# 图2：能耗堆叠柱状图 (通信能耗 + 计算能耗 + 飞行能耗)
# 权重: 通信能耗和计算能耗权重=1.0, 飞行能耗权重=0.1
trans_weight = 100.0
comp_weight = 1.0
flight_weight = 0.3

# 计算加权能耗
weighted_trans = {method: [trans_weight * v for v in trans_energy_data[method]] for method in methods}
weighted_comp = {method: [comp_weight * v for v in comp_energy_data[method]] for method in methods}
weighted_flight = {method: [flight_weight * v for v in uav_flight_energy_data[method]] for method in methods}

# 计算加权总能耗用于归一化
weighted_total = {method: [] for method in methods}
for method in methods:
    for i in range(len(loads)):
        total = weighted_trans[method][i] + weighted_comp[method][i] + weighted_flight[method][i]
        weighted_total[method].append(total)

# 按全局最大值进行归一化 (所有方法和所有load中的最大值)
norm_trans = {method: [] for method in methods}
norm_comp = {method: [] for method in methods}
norm_flight = {method: [] for method in methods}

# 找到全局最大值
global_max = 0
for method in methods:
    for i in range(len(loads)):
        global_max = max(global_max, weighted_total[method][i])
global_max = global_max if global_max > 0 else 1.0

# 使用全局最大值归一化
for method in methods:
    for i in range(len(loads)):
        norm_trans[method].append(weighted_trans[method][i] / global_max)
        norm_comp[method].append(weighted_comp[method][i] / global_max)
        norm_flight[method].append(weighted_flight[method][i] / global_max)

# 定义每种方法的三种颜色深度 (由浅到深: 飞行、计算、通信)
from matplotlib.colors import to_rgba
def get_color_shades(base_color):
    """从基础颜色生成三种深度: 浅(飞行)、中(计算)、深(通信)"""
    rgba = to_rgba(base_color)
    light = (rgba[0] + (1-rgba[0])*0.5, rgba[1] + (1-rgba[1])*0.5, rgba[2] + (1-rgba[2])*0.5, 0.8)  # 浅色
    medium = (rgba[0], rgba[1], rgba[2], 0.9)  # 中等
    dark = (rgba[0]*0.6, rgba[1]*0.6, rgba[2]*0.6, 1.0)  # 深色
    return {'trans': dark, 'comp': medium, 'flight': light}

color_shades = {method: get_color_shades(colors[method]) for method in methods}

plt.figure(figsize=(8, 6))

# 绘制堆叠柱状图: 从下到上依次为 通信能耗、计算能耗、飞行能耗
for i, method in enumerate(methods):
    x_pos = index + i * bar_width
    
    # 底层: 通信能耗 (深色)
    plt.bar(x_pos, norm_trans[method], bar_width,
            color=color_shades[method]['trans'], edgecolor='black', linewidth=0.5,
            label=f'{legend_labels[method]} - Trans' if i == 0 else None)
    
    # 中层: 计算能耗 (中等颜色)
    plt.bar(x_pos, norm_comp[method], bar_width, bottom=norm_trans[method],
            color=color_shades[method]['comp'], edgecolor='black', linewidth=0.5,
            label=f'{legend_labels[method]} - Comp' if i == 0 else None)
    
    # 顶层: 飞行能耗 (浅色)
    bottom_flight = [norm_trans[method][j] + norm_comp[method][j] for j in range(len(loads))]
    plt.bar(x_pos, norm_flight[method], bar_width, bottom=bottom_flight,
            color=color_shades[method]['flight'], edgecolor='black', linewidth=0.5,
            label=f'{legend_labels[method]} - Flight' if i == 0 else None)

# 创建自定义图例 (只显示方法名和能耗类型说明)
from matplotlib.patches import Patch
legend_elements = []
for method in methods:
    legend_elements.append(Patch(facecolor=colors[method], edgecolor='black', label=legend_labels[method]))
# 添加能耗类型说明
#legend_elements.append(Patch(facecolor='gray', alpha=0.4, label='Flight Energy (light)'))
#legend_elements.append(Patch(facecolor='gray', alpha=0.7, label='Comp Energy (medium)'))
#legend_elements.append(Patch(facecolor='gray', alpha=1.0, label='Trans Energy (dark)'))

plt.xlabel('Task Load', fontsize=14)
plt.ylabel('Normalized Weighted Energy', fontsize=14)
plt.xticks(index + bar_width * 2.5, loads, fontsize=14)
plt.yticks(fontsize=14)
plt.legend(handles=legend_elements, fontsize=14, loc='upper left', ncol=2, frameon=False)
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('energy_vs_load2.png', dpi=300, bbox_inches='tight')
plt.close()

# 图3：成功率（图例移到右上方）
plt.figure(figsize=(8, 6))
for i, method in enumerate(methods):
    plt.bar(index + i * bar_width, success_data[method], bar_width,
            label=legend_labels[method], color=colors[method], alpha=0.8,
            hatch=hatches[method], edgecolor='black', linewidth=1.0)
plt.xlabel('Task Load', fontsize=14)
plt.ylabel('Task Success Rate', fontsize=14)
plt.xticks(index + bar_width * 2.5, loads, fontsize=14)
plt.yticks(fontsize=14)
plt.legend(fontsize=14, loc='lower left')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.ylim(bottom=0.5, top=1.0)
plt.savefig('success_rate_vs_load2.png', dpi=300, bbox_inches='tight')
plt.close()

# 计算总指标 (基于TaskAllocation.py中的权重)
# 新增 w4 为无人机飞行能耗权重
w1, w2, w3, w4 = 1.0, 0.001, 0.05, 0.001  # w4=0.1 为无人机飞行能耗权重
total_objective_data = {method: [] for method in methods}

# 重新读取数据计算时延超限度
delay_violation_data = {method: [] for method in methods}

for method in methods:
    for load in loads:
        if method == 'LLM-Optimized':
            filename = f'simulation_data_optimized_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'MADRL':
            filename = f'simulation_data_MADRL_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'MADDPG':
            filename = f'simulation_data_maddpg_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'MADQN':
            filename = f'simulation_data_MADQN_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'LVM':
            filename = f'simulation_data_lvm_{load}.json'
            filepath = os.path.join(base_dir, filename)
        elif method == 'resource-DRL':
            filename = f'simulation_data_cvx_drl_resource_{load}.json'
            filepath = os.path.join(base_dir, filename)

        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)

                # 计算时延超限度：超过1秒的时延总和
                delay_violations = []
                for frame in data:
                    per_vehicle_delay = frame['per_vehicle_delay']
                    violation_sum = sum(max(0, delay - 1) for delay in per_vehicle_delay)
                    delay_violations.append(violation_sum)
                
                avg_delay_violation = np.mean(delay_violations)
                delay_violation_data[method].append(avg_delay_violation)
        else:
            delay_violation_data[method].append(0)

# 计算总目标函数值 (添加无人机飞行能耗项)
for method in methods:
    for i, load in enumerate(loads):
        if (len(delay_data[method]) > i and len(energy_data[method]) > i and 
            len(delay_violation_data[method]) > i and len(uav_flight_energy_data[method]) > i):
            # 计算总目标函数值 (越小越好)
            # 目标函数 = w1*时延 + w2*能耗 + (1/w3)*时延超限度 + w4*无人机飞行能耗
            total_objective = (w1 * delay_data[method][i] + 
                             w2 * energy_data[method][i] + 
                             (1/w3) * delay_violation_data[method][i] +
                             w4 * uav_flight_energy_data[method][i])
            total_objective_data[method].append(total_objective)
        else:
            total_objective_data[method].append(0)

# 图4：总指标对比
plt.figure(figsize=(8, 6))
for i, method in enumerate(methods):
    plt.bar(index + i * bar_width, total_objective_data[method], bar_width,
            label=legend_labels[method], color=colors[method], alpha=0.8,
            hatch=hatches[method], edgecolor='black', linewidth=1.0)
plt.xlabel('Task Load', fontsize=14)
plt.ylabel('Total Objective Value', fontsize=14)
plt.xticks(index + bar_width * 2.5, loads, fontsize=14)
plt.yticks(fontsize=14)
plt.legend(fontsize=14, loc='upper left')
plt.grid(True, axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('total_objective_vs_load.png', dpi=300, bbox_inches='tight')
plt.close()

print("Four charts generated and saved as: delay_vs_load2.png, energy_vs_load2.png, success_rate_vs_load2.png, total_objective_vs_load.png")
print(f"\nTotal objective weights: w1(delay)={w1}, w2(energy)={w2}, w3(violation)={w3}, w4(UAV flight energy)={w4}")
