import json
import os
import numpy as np
import matplotlib.pyplot as plt
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# 定义基础参数
base_dir = "simulated_data"
loads = [30, 35, 40, 45, 50]
task_load_values = [0.5, 1, 2]  # 车辆负载的可能值

# 初始化数据存储
v2i_powers_by_load = {load: [] for load in task_load_values}  # 按负载存储V2I功率
v2u_powers_by_load = {load: [] for load in task_load_values}  # 按负载存储V2U功率

# 读取数据
for total_load in loads:
    logdir5 = os.path.join(base_dir, f'simulation_data_with_LAM_{total_load}.json')
    if os.path.exists(logdir5):
        with open(logdir5, 'r', encoding='utf-8') as f:
            data = json.load(f)

            # 遍历每帧数据
            for frame in data:
                task_loads = np.array(frame['task_loads'])  # 车辆负载
                v2i_power_dBm = np.array(frame['power_matrix']['V2I_power_dBm'])  # V2I功率 (dBm)
                v2u_power_dBm = np.array(frame['power_matrix']['V2U_power_dBm'])  # V2U功率 (dBm)
                v2u_connection_matrix = np.array(frame['v2u_connection_matrix'])  # V2U连接矩阵

                # 遍历每辆车
                for veh_idx in range(len(task_loads)):
                    load = task_loads[veh_idx]
                    if load in task_load_values:  # 只处理指定的负载值
                        # 记录 V2I 功率（所有车辆都有 V2I 链路）
                        v2i_powers_by_load[load].append(v2i_power_dBm[veh_idx])

                        # 记录 V2U 功率（仅当 V2U 连接存在时）
                        if np.sum(v2u_connection_matrix[veh_idx]) > 0:  # 检查该车辆是否有 V2U 连接
                            v2u_powers_by_load[load].append(v2u_power_dBm[veh_idx])

# 计算每种负载的平均功率
avg_v2i_powers = [np.mean(v2i_powers_by_load[load]) if v2i_powers_by_load[load] else 0
                  for load in task_load_values]
avg_v2u_powers = [np.mean(v2u_powers_by_load[load]) if v2u_powers_by_load[load] else 0
                  for load in task_load_values]

# 绘制单Y轴柱状图
fig, ax = plt.subplots(figsize=(8, 6))  # 宽度从10改为8，使图片变窄

# 设置柱状图参数
bar_width = 0.35
x = np.arange(len(task_load_values))

# 新颜色组
v2i_color = '#3FA0C0'  # 浅蓝色
v2u_color = '#B55489'  # 紫红色

# 绘制 V2I 和 V2U 功率柱状图
ax.bar(x - bar_width / 2, avg_v2i_powers, bar_width, label='Average V2I Power (dBm)', color=v2i_color)
ax.bar(x + bar_width / 2, avg_v2u_powers, bar_width, label='Average G2A Power (dBm)', color=v2u_color)

# Set axes
ax.set_xlabel('Vehicle Load', fontsize=12)
ax.set_ylabel('Average Power (dBm)', fontsize=12, color='black')  # Y axis label, black
ax.tick_params(axis='y', labelcolor='black', labelsize=12)  # Y axis ticks black
ax.set_xticks(x)
ax.set_xticklabels(task_load_values, fontsize=12)
ax.set_ylim(10, None)  # Set y axis starting from 10

# 美化图表
# plt.title('Average V2I and G2A Power vs Vehicle Load', fontsize=14, pad=10)
ax.legend(loc='upper left', bbox_to_anchor=(0.01, 0.99), fontsize=12)  # Legend at top left
ax.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()

# 保存图像
plt.savefig('v2i_v2u_power_by_load_single_y.png', dpi=600, bbox_inches='tight')
plt.close()

print("Single Y-axis bar chart generated and saved as: v2i_v2u_power_by_load_single_y.png")
