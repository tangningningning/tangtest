# -*- coding: utf-8 -*-
"""
从已保存的 simulation_data_lvm_{load}.json 文件中提取无人机位置，
计算飞行能耗，并将结果添加到原文件中。
"""

import json
import os
import glob
import math
import numpy as np


def calculate_real_flight_power(v_xy, v_z, mass=4.0):
    """
    计算真实的瞬时飞行功率 (W)
    基于 U 型功率曲线模型，适用于持续飞行场景
    
    :param v_xy: 水平速度 (m/s)
    :param v_z: 垂直速度 (m/s, 向上为正)
    :param mass: 无人机质量 (kg)
    :return: 瞬时功率 (W)
    """
    # --- 1. 基础参数 (以大疆 M100/M600 级别为例) ---
    P_hover = 320.0       # 悬停基准功率 (W)
    P_min_ratio = 0.75    # 经济巡航时的功率约为悬停的 75%
    V_optimal = 10.0      # 最省电的经济速度 (m/s)
    
    # --- 2. 水平飞行功率 (U型曲线模拟) ---
    # 诱导功率因子 (随速度增加而减小)
    factor_induced = 1.0 / (1.0 + (v_xy / 5.0)**2)
    
    # 寄生阻力功率 (随速度三次方增加)
    c_drag = 0.08  
    P_parasite = c_drag * (v_xy ** 3)
    
    # 水平部分总功率 (P_hover * 诱导因子 + 阻力)
    P_horizontal = P_hover * factor_induced + P_parasite
    
    # 为了防止拟合误差导致功率过低，设置下限
    P_horizontal = max(P_horizontal, P_hover * P_min_ratio)

    # --- 3. 垂直飞行功率 ---
    g = 9.81
    if v_z > 0:
        # 爬升：克服重力势能 + 气动损耗
        P_climb = mass * g * v_z + 10.0 * v_z**2 
    else:
        # 下降：重力辅助，功率减少，但不会减到0 (电机仍需维持姿态)
        P_climb = 0.5 * mass * g * v_z  # v_z 是负的，所以是减去功率
    
    # --- 4. 总功率 ---
    P_total = P_horizontal + P_climb
    
    # 怠速/电子设备基础功耗 (无论怎么飞都要消耗)
    P_ancillary = 20.0 
    
    return max(P_ancillary, P_total)


def calculate_uav_flight_energy(uav_positions_prev, uav_positions_curr, dt=1.0):
    """
    计算每架无人机单步飞行能耗 (J)
    
    :param uav_positions_prev: 上一步无人机位置 [(x,y,z), ...] 或 np.array (n_UAV, 3)
    :param uav_positions_curr: 当前无人机位置 [(x,y,z), ...] 或 np.array (n_UAV, 3)
    :param dt: 时间步长 (秒)
    :return: 每架无人机的能耗列表 [E_0, E_1, ..., E_{n-1}] (单位: J)
    """
    prev = np.array(uav_positions_prev)
    curr = np.array(uav_positions_curr)
    
    n_uav = len(prev)
    energies = []
    
    for i in range(n_uav):
        dx = curr[i, 0] - prev[i, 0]
        dy = curr[i, 1] - prev[i, 1]
        dz = curr[i, 2] - prev[i, 2]
        
        # 计算速度 (m/s)
        v_xy = math.sqrt(dx**2 + dy**2) / dt
        v_z = dz / dt
        
        # 计算瞬时功率 (W)
        P_instant = calculate_real_flight_power(v_xy, v_z)
        
        # 计算能耗 (J) = 功率 * 时间
        E = P_instant * dt
        energies.append(E)
    
    return energies


def process_file(filepath, dt=1.0):
    """
    处理单个仿真数据文件，计算并添加无人机飞行能耗。
    
    :param filepath: JSON 文件路径
    :param dt: 时间步长 (秒)
    """
    print(f"处理文件: {filepath}")
    
    # 加载数据
    with open(filepath, 'r', encoding='utf-8') as f:
        simulation_data = json.load(f)
    
    if not simulation_data:
        print(f"  文件为空，跳过。")
        return
    
    # 初始无人机位置 (与 main.py 中的 ChannelManager 一致)
    initial_uav_positions = [
        (75, 75, 60), 
        (150, 150, 60), 
        (75, 225, 60), 
        (225, 75, 60), 
        (225, 225, 60)
    ]
    
    # 按帧排序
    simulation_data.sort(key=lambda x: x.get("frame", 0))
    
    # 初始化上一帧位置
    prev_positions = np.array(initial_uav_positions)
    
    for frame_data in simulation_data:
        # 获取当前帧的无人机位置
        current_positions = np.array(frame_data.get("uav_positions", initial_uav_positions))
        
        # 计算能耗
        energies = calculate_uav_flight_energy(prev_positions, current_positions, dt=dt)
        
        # 添加到帧数据
        frame_data["uav_flight_energies"] = energies
        frame_data["total_uav_flight_energy"] = float(sum(energies))
        
        # 更新上一帧位置
        prev_positions = current_positions.copy()
    
    # 保存更新后的数据
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(simulation_data, f, ensure_ascii=False, indent=2)
    
    print(f"  已更新 {len(simulation_data)} 帧数据。")


def main():
    """主函数：查找并处理所有 simulation_data_lvm_*.json 文件"""
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 查找目标文件 (simulated_data 目录)
    data_dir = os.path.join(script_dir, "simulated_data")
    pattern = os.path.join(data_dir, "simulation_data_lvm_*.json")
    
    files = glob.glob(pattern)
    
    if not files:
        print(f"未找到匹配文件: {pattern}")
        return
    
    print(f"找到 {len(files)} 个文件待处理。")
    print("-" * 40)
    
    for filepath in files:
        process_file(filepath, dt=1.0)
    
    print("-" * 40)
    print("所有文件处理完成！")


if __name__ == "__main__":
    main()
