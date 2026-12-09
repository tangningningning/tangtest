import json
import os
import numpy as np
import math as mt
import random
import torch
from matplotlib import pyplot as plt
from test_channal2 import V2Ichannels, V2UChannel, UAV_Fleet_Manager, TrafficSimulator
from test_convex import DroneCoverageOptimizer
from task_allocation_MADRL import MADDPGTaskAllocator

class ChannelManager:
    def __init__(self, n_Veh, n_UAV, n_RB, total_bandwidth=10e6):
        self.n_Veh = n_Veh
        self.n_UAV = n_UAV
        self.n_RB = n_RB
        self.total_bandwidth = total_bandwidth
        self.RB_bandwidth = total_bandwidth / n_RB
        self.timestep = 0
        self.n_timeslots = 2
        self.v2i_channel = V2Ichannels(n_Veh, n_RB)
        self.v2u_channel = V2UChannel(np.random.rand(n_UAV, 3) * 300, np.random.rand(n_Veh, 2) * 300, n_RB)
        self.allocation_matrix = None
        self.delta_t = 1.0
        initial_uav_positions = [(75, 75, 55), (150, 150, 55), (75, 225, 55), (225, 75, 55), (225, 225, 55)]
        self.uav_fleet = UAV_Fleet_Manager(self.delta_t, n_UAV, initial_uav_positions)
        self.traffic_sim = TrafficSimulator()
        self.traffic_sim.add_vehicles_by_number(n_Veh)
        self.maddpg = MADDPGTaskAllocator(self.n_Veh, self.n_UAV, log_dir="maddpg_logs")
        # 缓存上一次的状态和动作
        self.last_states = None
        self.last_actions = None
        self.last_local_load = None
        self.last_total_delay = None
        self.last_total_energy = None
        self.last_per_vehicle_delay = None
        self.last_per_vehicle_energy = None
        self.last_v2i_load = None
        self.last_v2u_load_per_uav = None

    def update_positions(self, task_loads):
        old_veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        self.traffic_sim.renew_positions()
        new_veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        delta_distance = np.sqrt(np.sum((new_veh_positions - old_veh_positions) ** 2, axis=1))
        current_uav_positions = np.array(list(self.uav_fleet.get_all_positions().values()))
        x_prev = current_uav_positions[:, 0]
        y_prev = current_uav_positions[:, 1]
        z_prev = current_uav_positions[:, 2]
        theta_n = mt.radians(42.44)
        R_prev = (z_prev * mt.tan(theta_n)) ** 2
        optimizer = DroneCoverageOptimizer(
            x_prev=x_prev, y_prev=y_prev, v_jx=new_veh_positions[:, 0], v_jy=new_veh_positions[:, 1],
            D=task_loads, R_prev=R_prev
        )
        new_positions = optimizer.optimize()

        uav_positions = np.zeros((self.n_UAV, 3))
        uav_positions[:, 0] = new_positions['x']
        uav_positions[:, 1] = new_positions['y']
        uav_positions[:, 2] = new_positions['z']

        control_inputs = {}
        for i in range(self.n_UAV):
            uav_id = f"UAV_{i}"
            dx = uav_positions[i, 0] - x_prev[i]
            dy = uav_positions[i, 1] - y_prev[i]
            dz = uav_positions[i, 2] - z_prev[i]
            angle = mt.atan2(dy, dx)
            speed = mt.sqrt(dx ** 2 + dy ** 2) / self.delta_t
            altitude_change = dz
            control_inputs[uav_id] = (angle, speed, altitude_change)
        self.uav_fleet.update_fleet(control_inputs)

        return new_veh_positions, uav_positions, delta_distance

    def update_channels(self, new_veh_positions, uav_positions, delta_distance):
        self.v2i_channel.update_positions(new_veh_positions)
        self.v2i_channel.update_pathloss()
        self.v2i_channel.update_shadow(delta_distance)
        self.v2i_channel.update_fast_fading()
        self.v2u_channel.uavs = uav_positions
        self.v2u_channel.vehicles = new_veh_positions
        self.v2u_channel.update_pathloss()
        self.v2u_channel.update_fast_fading()

    def get_v2u_connection_matrix(self, veh_positions, uav_positions):
        v2u_connection_matrix = np.zeros((self.n_Veh, self.n_UAV), dtype=int)
        uav_radii = self.uav_fleet.get_all_coverage_radii()
        for i in range(self.n_Veh):
            veh_x, veh_y = veh_positions[i]
            distances = []
            for j in range(self.n_UAV):
                uav_x, uav_y, _ = uav_positions[j]
                distance = mt.sqrt((veh_x - uav_x) ** 2 + (veh_y - uav_y) ** 2)
                if distance <= uav_radii[f"UAV_{j}"]:
                    distances.append((distance, j))
            if distances:
                min_dist, nearest_uav = min(distances, key=lambda x: x[0])
                v2u_connection_matrix[i, nearest_uav] = 1
        return v2u_connection_matrix

    def assign_task_loads(self, n_Veh, total_load=25, min_loaded_vehs=30):
        load_options = [0, 0.5, 1, 2]
        probabilities = [0.2, 0.35, 0.40, 0.05]
        if n_Veh < min_loaded_vehs:
            raise ValueError("车辆总数必须大于等于最少负载车辆数")
        while True:
            loads = np.random.choice(load_options, size=n_Veh, p=probabilities)
            current_total = np.sum(loads)
            loaded_vehs = np.sum(loads > 0)
            if loaded_vehs >= min_loaded_vehs and abs(current_total - total_load) < 0.5:
                diff = total_load - current_total
                if diff != 0:
                    adjustable_vehs = np.where(loads < 2)[0]
                    if len(adjustable_vehs) > 0:
                        idx = np.random.choice(adjustable_vehs)
                        new_load = loads[idx] + diff
                        if new_load in load_options and new_load >= 0:
                            loads[idx] = new_load
                            break
                else:
                    break
        return loads

    def allocate_RBs(self, veh_positions, uav_positions, task_loads, use_llm=False):
        self.timestep += 1
        v2u_connection_matrix = self.get_v2u_connection_matrix(veh_positions, uav_positions)
        total_rbs = self.n_RB * self.n_timeslots  # 110
        self.allocation_matrix = [[] for _ in range(self.n_timeslots)]

        # 定义可用资源-时间块 (RB-slot)
        available_resource_blocks = [(t, rb) for t in range(self.n_timeslots) for rb in range(self.n_RB)]
        random.shuffle(available_resource_blocks)  # 随机打乱以分散分配

        # 初始化分配矩阵
        V2I_allocation = [[] for _ in range(self.n_Veh)]
        V2U_allocation = [[[] for _ in range(self.n_UAV)] for _ in range(self.n_Veh)]

        # 分类车辆负载
        high_load_vehicles = np.where(task_loads == 2)[0]  # 负载为2的车辆
        mid_load_vehicles = np.where(task_loads == 1)[0]  # 负载为1的车辆
        low_load_vehicles = np.where(task_loads <= 0.5)[0]  # 负载为0.5或0的车辆

        # 第一步：为所有链路分配至少1个RB-slot
        # 1.1 先为V2I链路分配
        for v in range(self.n_Veh):
            if available_resource_blocks:
                V2I_allocation[v].append(available_resource_blocks.pop(0)[1])  # 只记录RB编号

        # 1.2 为V2U链路分配
        for v in range(self.n_Veh):
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1 and available_resource_blocks:
                    V2U_allocation[v][u].append(available_resource_blocks.pop(0)[1])

        # 第二步：为高负载车辆(负载=2)的链路分配额外RB-slot
        # 2.1 给V2I链路再分配1个(总共2个)
        for v in high_load_vehicles:
            if available_resource_blocks:
                V2I_allocation[v].append(available_resource_blocks.pop(0)[1])

        # 2.2 给V2U链路再分配1个(总共2个)
        for v in high_load_vehicles:
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1 and available_resource_blocks:
                    V2U_allocation[v][u].append(available_resource_blocks.pop(0)[1])

        # 第三步：如果有剩余RB-slot，优先给高负载车辆分配第3个RB-slot
        while available_resource_blocks:
            allocated = False

            # 3.1 给高负载车辆的V2I链路分配第3个
            for v in high_load_vehicles:
                if len(V2I_allocation[v]) < 3 and available_resource_blocks:
                    V2I_allocation[v].append(available_resource_blocks.pop(0)[1])
                    allocated = True
                    break

            if not allocated:
                # 3.2 给高负载车辆的V2U链路分配第3个
                for v in high_load_vehicles:
                    for u in range(self.n_UAV):
                        if (v2u_connection_matrix[v, u] == 1 and
                                len(V2U_allocation[v][u]) < 3 and
                                available_resource_blocks):
                            V2U_allocation[v][u].append(available_resource_blocks.pop(0)[1])
                            allocated = True
                            break
                    if allocated:
                        break

            if not allocated:
                # 3.3 给中负载车辆(负载=1)的链路分配额外RB-slot
                for v in mid_load_vehicles:
                    if len(V2I_allocation[v]) < 2 and available_resource_blocks:
                        V2I_allocation[v].append(available_resource_blocks.pop(0)[1])
                        allocated = True
                        break

                if not allocated:
                    for v in mid_load_vehicles:
                        for u in range(self.n_UAV):
                            if (v2u_connection_matrix[v, u] == 1 and
                                    len(V2U_allocation[v][u]) < 2 and
                                    available_resource_blocks):
                                V2U_allocation[v][u].append(available_resource_blocks.pop(0)[1])
                                allocated = True
                                break
                        if allocated:
                            break

            if not allocated:
                # 3.4 如果还有剩余RB-slot，分配给任意链路
                if available_resource_blocks:
                    # 随机选择一个链路分配
                    for v in range(self.n_Veh):
                        if available_resource_blocks:
                            V2I_allocation[v].append(available_resource_blocks.pop(0)[1])
                            allocated = True
                            break
                        for u in range(self.n_UAV):
                            if v2u_connection_matrix[v, u] == 1 and available_resource_blocks:
                                V2U_allocation[v][u].append(available_resource_blocks.pop(0)[1])
                                allocated = True
                                break
                        if allocated:
                            break

        # 验证分配结果
        total_allocated = sum(len(rbs) for rbs in V2I_allocation) + \
                          sum(len(rbs) for v in V2U_allocation for rbs in v)
        print(f"Frame {self.timestep}: Total RBs allocated: {total_allocated}/{total_rbs}")

        # 检查分配是否符合要求
        for v in high_load_vehicles:
            assert len(V2I_allocation[v]) >= 2, f"High load vehicle {v} V2I has insufficient RBs"
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1:
                    assert len(V2U_allocation[v][u]) >= 2, f"High load vehicle {v} V2U to UAV {u} has insufficient RBs"

        for v in range(self.n_Veh):
            assert len(V2I_allocation[v]) >= 1, f"Vehicle {v} V2I has no RBs"
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1:
                    assert len(V2U_allocation[v][u]) >= 1, f"Vehicle {v} V2U to UAV {u} has no RBs"

        self.allocation_matrix[0] = V2I_allocation
        self.allocation_matrix[1] = V2U_allocation

        return v2u_connection_matrix, np.sum(v2u_connection_matrix)

    def calculate_rates(self):
        V2I_rates = self.v2i_channel.calculate_V2I_rate(self.allocation_matrix[0]) / 1e6 / self.n_timeslots
        V2U_rates = self.v2u_channel.calculate_V2U_rate(self.allocation_matrix[1]) / 1e6 / self.n_timeslots
        return V2I_rates, V2U_rates

    def get_power(self, V2U_matrix):
        # 默认功率设置（dBm）
        DEFAULT_V2I_POWER_DBM = 23  # 基站默认功率
        DEFAULT_V2U_POWER_DBM = 15  # 无人机默认功率
        max_V2U = 30
        max_V2I = 30

        # 转换为瓦特
        P_default_v2i = 10 ** (DEFAULT_V2I_POWER_DBM / 10) / 1000
        P_default_v2u = 10 ** (DEFAULT_V2U_POWER_DBM / 10) / 1000
        P_max_v2i = 10 ** (max_V2I / 10) / 1000
        P_max_v2u = 10 ** (max_V2U / 10) / 1000

        # 动态功率计算（基于上一时刻动作）
        if hasattr(self, 'last_actions') and self.last_actions is not None:
            # 使用上一时刻动作计算分配比例
            _, last_v2i_ratio, last_v2u_ratio, _ = self.maddpg.compute_ratios(self.last_actions, V2U_matrix)

            # 初始化功率数组
            P_v2i = P_max_v2i * last_v2i_ratio  # 形状 (n_vehicles,)
            P_v2u = np.zeros(self.n_Veh)  # 初始化为0

            for i in range(self.n_Veh):
                if np.any(V2U_matrix[i]):  # 如果存在V2U链路
                    if last_v2u_ratio[i] > 0:  # 正常情况：比例>0
                        P_v2u[i] = P_max_v2u * last_v2u_ratio[i]
                    else:  # 特殊情况：存在链路但比例为0
                        P_v2u[i] = P_default_v2u  # 使用固定功率
                else:  # 不存在V2U链路
                    P_v2u[i] = 0  # 功率为0
        else:
            # 初始状态使用默认功率（全量）
            P_v2i = np.full(self.n_Veh, P_default_v2i)
            P_v2u = np.full(self.n_Veh, P_default_v2u)
            # 对于未连接无人机的车辆，功率设为0
            for i in range(self.n_Veh):
                if not np.any(V2U_matrix[i]):
                    P_v2u[i] = 0

        return P_v2i, P_v2u

    def calculate_delay_and_energy(self, V2U_matrix, V2I_rates, V2U_rates, task_load,
                                   P_v2i, P_v2u, f_local=0.5e9, f_uav=5e9, f_bs=9e9,
                                   cycles_per_bit=1000, k=1e-27, seed=42, local_load_limit=0.5):
        """计算所有车辆的总时延和总能耗，使用 TaskAllocationOptimizer 优化任务分配比例"""
        n_Veh, n_UAV = V2U_matrix.shape
        # P_v2u = 10 ** (P_v2u_dBm / 10) / 1000  # dBm 转换为 W
        # P_v2i = 10 ** (P_v2i_dBm / 10) / 1000  # dBm 转换为 W

        # 使用 TaskAllocationOptimizer 优化任务分配比例
        states, actions, local_load = self.maddpg.compute_allocation_ratios(
            V2U_matrix, V2I_rates, V2U_rates, task_load, P_v2i, P_v2u)

        # 获取优化后的分配比例
        local_load = task_load * actions[:, 0]
        v2i_load = task_load * actions[:, 1]  # V2I 比例从 actions 中提取
        v2u_load = task_load * actions[:, 2]  # V2U 总比例从 actions 中提取
        v2u_ratios_per_uav = np.zeros((n_Veh, n_UAV))
        for i in range(n_Veh):
            connected_uavs = np.where(V2U_matrix[i] == 1)[0]
            if len(connected_uavs) > 0:
                per_uav_ratio = actions[i, 2] / len(connected_uavs)
                v2u_ratios_per_uav[i, connected_uavs] = per_uav_ratio
        v2u_load_per_uav = task_load[:, np.newaxis] * v2u_ratios_per_uav

        # 计算传输时间（单位：s)
        v2i_trans_time = v2i_load / (V2I_rates + 1e-10)  # 避免除零
        v2u_trans_time = np.zeros((n_Veh, n_UAV))
        for i in range(n_Veh):
            for j in range(n_UAV):
                if V2U_matrix[i, j] == 1 and V2U_rates[i, j] > 0:
                    v2u_trans_time[i, j] = v2u_load_per_uav[i, j] / V2U_rates[i, j]

        # 计算队列时间
        v2u_queue_time = np.zeros((n_Veh, n_UAV))
        v2i_queue_time = np.zeros(n_Veh)

        # V2U 队列时间
        for uav in range(n_UAV):
            veh_indices = np.where(V2U_matrix[:, uav] == 1)[0]
            if len(veh_indices) > 0:
                trans_times = v2u_trans_time[veh_indices, uav]
                comp_times = v2u_load_per_uav[veh_indices, uav] * 1e6 * cycles_per_bit / f_uav
                sorted_indices = np.argsort(trans_times)
                sorted_veh = veh_indices[sorted_indices]
                arrival_times = trans_times[sorted_indices]
                finish_times = np.zeros(len(sorted_veh))
                for i, veh in enumerate(sorted_veh):
                    if i == 0:
                        finish_times[i] = arrival_times[i] + comp_times[sorted_indices[i]]
                    else:
                        start_time = max(arrival_times[i], finish_times[i - 1])
                        finish_times[i] = start_time + comp_times[sorted_indices[i]]
                    if i > 0:
                        queue_start = max(arrival_times[i], finish_times[i - 1])
                        v2u_queue_time[veh, uav] = queue_start - arrival_times[i]

        # V2I 队列时间
        sorted_indices = np.argsort(v2i_trans_time)
        sorted_veh = sorted_indices
        arrival_times = v2i_trans_time[sorted_indices]
        finish_times = np.zeros(len(sorted_veh))
        for i, veh in enumerate(sorted_veh):
            comp_time = v2i_load[veh] * 1e6 * cycles_per_bit / f_bs
            if i == 0:
                finish_times[i] = arrival_times[i] + comp_time
            else:
                start_time = max(arrival_times[i], finish_times[i - 1])
                finish_times[i] = start_time + comp_time
            if i > 0:
                queue_start = max(arrival_times[i], finish_times[i - 1])
                v2i_queue_time[veh] = queue_start - arrival_times[i]

        local_comp_time = local_load * 1e6 * cycles_per_bit / f_local
        v2u_comp_time = np.zeros((n_Veh, n_UAV))
        for i in range(n_Veh):
            for j in range(n_UAV):
                if V2U_matrix[i, j] == 1:
                    v2u_comp_time[i, j] = v2u_load_per_uav[i, j] * 1e6 * cycles_per_bit / f_uav
        v2i_comp_time = v2i_load * 1e6 * cycles_per_bit / f_bs

        v2u_total_time = v2u_trans_time + v2u_queue_time + v2u_comp_time
        v2u_total_time_max = np.max(v2u_total_time, axis=1)
        v2i_total_time = v2i_trans_time + v2i_queue_time + v2i_comp_time
        per_vehicle_delay = np.maximum.reduce([local_comp_time, v2u_total_time_max, v2i_total_time])

        v2i_trans_energy = P_v2i * v2i_trans_time
        v2u_trans_energy = P_v2u * np.sum(v2u_trans_time, axis=1)
        local_comp_energy = k * (f_local ** 3) * local_comp_time
        v2u_comp_energy = k * (f_uav ** 3) * np.sum(v2u_comp_time, axis=1)
        v2i_comp_energy = k * (f_bs ** 3) * v2i_comp_time
        per_vehicle_energy = local_comp_energy + v2u_comp_energy + v2i_comp_energy + v2i_trans_energy + v2u_trans_energy

        total_delay = np.sum(per_vehicle_delay)
        total_energy = np.sum(per_vehicle_energy)

        return states, actions, local_load, total_delay, total_energy, per_vehicle_delay, per_vehicle_energy, v2i_load, v2u_load_per_uav

    def reset_environment(self):
        """重置环境，重新分布车辆和无人机位置及相关状态"""
        # 重置时间步
        self.timestep = 0

        # 重置车辆位置：重新实例化 TrafficSimulator 并添加车辆
        self.traffic_sim = TrafficSimulator()
        self.traffic_sim.add_vehicles_by_number(self.n_Veh)  # 生成新的车辆分布

        # 重置无人机位置：使用固定初始位置
        initial_uav_positions = [(75, 75, 55), (150, 150, 55), (75, 225, 55), (225, 75, 55), (225, 225, 55)]
        self.uav_fleet = UAV_Fleet_Manager(self.delta_t, self.n_UAV, initial_uav_positions)

        # 获取当前车辆和无人机位置以更新信道
        vehicle_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        uav_positions = np.array(initial_uav_positions)

        # 重置信道状态
        self.v2i_channel = V2Ichannels(self.n_Veh, self.n_RB)
        self.v2u_channel = V2UChannel(uav_positions, vehicle_positions, self.n_RB)

        # 重置分配矩阵
        self.allocation_matrix = []

        # 重置 MADDPG 相关缓存（避免旧数据干扰）
        self.last_states = None
        self.last_actions = None
        self.last_local_load = None
        self.last_total_delay = None
        self.last_total_energy = None
        self.last_per_vehicle_delay = None
        self.last_per_vehicle_energy = None

        print("Environment reset: Vehicles and UAVs redistributed.")

    def run_simulation(self, n_iterations=1000):
        task_loads = self.assign_task_loads(self.n_Veh, total_load=30, min_loaded_vehs=30)
        veh_positions, uav_positions, delta_distance = self.update_positions(task_loads)
        self.update_channels(veh_positions, uav_positions, delta_distance)
        v2u_connection_matrix, _ = self.allocate_RBs(veh_positions, uav_positions, task_loads)

        for frame in range(n_iterations):
            if frame % 100 == 0:
                print(f"Training iteration {frame}/{n_iterations}")

            # 每 50 步重启环境
            if frame % 10000 == 0 and frame > 0:
                os.makedirs("models_checkpoint", exist_ok=True)  # 创建目录（如果不存在）
                checkpoint_path = f"models_checkpoint/maddpg_checkpoint_frame_{frame}.pth"
                self.maddpg.save_models(checkpoint_path)
                print(f"Checkpoint saved to {checkpoint_path}")
                # self.reset_environment()
                # 重置后必须重新分配 RB！
                task_loads = self.assign_task_loads(self.n_Veh, total_load=30, min_loaded_vehs=30)
                veh_positions, uav_positions, delta_distance = self.update_positions(task_loads)
                self.update_channels(veh_positions, uav_positions, delta_distance)
                v2u_connection_matrix, _ = self.allocate_RBs(veh_positions, uav_positions, task_loads)  # 关键！

            # v2u_connection_matrix, _ = self.allocate_RBs(veh_positions, uav_positions, task_loads)
            P_v2i, P_v2u = self.get_power(v2u_connection_matrix)
            self.v2i_channel.set_power(P_v2i)  # ✅ 每车独立V2I功率
            self.v2u_channel.set_power(P_v2u)  # ✅ 每车独立V2U功率
            V2I_rates, V2U_rates = self.calculate_rates()
            states, actions, local_load, total_delay, total_energy, per_vehicle_delay, per_vehicle_energy, v2i_load, v2u_load_per_uav = \
                self.calculate_delay_and_energy(v2u_connection_matrix, V2I_rates, V2U_rates, task_loads, P_v2i, P_v2u)

            if frame > 0 and self.last_states is not None:
                reward, train_metrics = self.maddpg.compute_metrics_and_train(
                    self.last_states, self.last_actions, self.last_local_load, states,
                    self.last_total_delay, self.last_total_energy,
                    self.last_per_vehicle_delay, self.last_per_vehicle_energy,
                    self.last_v2i_load, self.last_v2u_load_per_uav  # 传递新的负载参数
                )
                self.last_train_metrics = train_metrics  # 保存最后一次的训练指标
                self.maddpg.episode_stats['rewards'].append(reward)
                self.maddpg.episode_stats['delays'].append(total_delay)
                self.maddpg.episode_stats['energies'].append(total_energy)
                self.maddpg.episode_stats['actions'].append(actions)

            self.last_states = states
            self.last_actions = actions
            self.last_local_load = local_load
            self.last_total_delay = total_delay
            self.last_total_energy = total_energy
            self.last_per_vehicle_delay = per_vehicle_delay
            self.last_per_vehicle_energy = per_vehicle_energy
            self.last_v2i_load = v2i_load
            self.last_v2u_load_per_uav = v2u_load_per_uav
            # task_loads = self.assign_task_loads(self.n_Veh, total_load=30, min_loaded_vehs=30)
            # veh_positions, uav_positions, delta_distance = self.update_positions(task_loads)
            # self.update_channels(veh_positions, uav_positions, delta_distance)

        os.makedirs("models", exist_ok=True)  # 创建目录（如果不存在）
        save_path = f"models/maddpg_model_{n_iterations}_iterations.pth"
        self.maddpg.save_models(save_path)
        print(f"Model saved to {save_path}")

        self.maddpg.writer.close()
        print(f"Training completed after {n_iterations} iterations.")

    def run_simulation_test(self, n_iterations=20, log_file="simulation_data.json", input_log_file="input_data.json",
                       txt_log_file="simulation_log.txt", model_path="models/maddpg_model_XXX_iterations.pth"):
        """运行仿真循环，使用 MADDPG 模型进行任务分配"""
        # 初始化 MADDPG 模型（假设 MADDPGTaskAllocator 是你的 MADDPG 类）
        self.maddpg.load_models(model_path)  # 加载训练好的模型

        # 初始化数据存储
        simulation_data = []
        input_data = []
        open(txt_log_file, 'w', encoding='utf-8').close()

        # 获取初始位置
        task_loads = self.assign_task_loads(self.n_Veh, total_load=30, min_loaded_vehs=30)
        veh_positions, uav_positions, delta_distance = self.update_positions(task_loads)
        self.update_channels(veh_positions, uav_positions, delta_distance)

        # 运行仿真循环
        for frame in range(n_iterations):
            print(f"Running iteration {frame + 1}/{n_iterations}")
            task_loads = self.assign_task_loads(self.n_Veh, total_load=30, min_loaded_vehs=30)
            veh_positions, uav_positions, delta_distance = self.update_positions(task_loads)
            self.update_channels(veh_positions, uav_positions, delta_distance)

            v2u_connection_matrix, n_V2U = self.allocate_RBs(veh_positions, uav_positions, task_loads)
            P_v2i, P_v2u = self.get_power(v2u_connection_matrix)
            self.v2i_channel.set_power(P_v2i)  # ✅ 每车独立V2I功率
            self.v2u_channel.set_power(P_v2u)  # ✅ 每车独立V2U功率
            V2I_rates, V2U_rates = self.calculate_rates()

            frame_input_data = {
                "frame": frame,
                "v2u_connection_matrix": v2u_connection_matrix.tolist(),
                "V2I_rates": V2I_rates.tolist(),
                "V2U_rates": V2U_rates.tolist(),
                "task_loads": task_loads.tolist()
            }
            input_data.append(frame_input_data)
            with open(input_log_file, 'w', encoding='utf-8') as f:
                json.dump(input_data, f, ensure_ascii=False, indent=2)

            # 使用 MADDPG 计算时延和能耗
            total_delay, total_energy, per_vehicle_delay, per_vehicle_energy = self.calculate_delay_and_energy_test(
                v2u_connection_matrix, V2I_rates, V2U_rates, task_loads, P_v2i, P_v2u)

            # 存储每帧数据
            frame_data = {
                "frame": frame,
                "veh_positions": veh_positions.tolist(),
                "uav_positions": uav_positions.tolist(),
                "task_loads": task_loads.tolist(),
                "v2u_connection_matrix": v2u_connection_matrix.tolist(),
                "V2I_rates": V2I_rates.tolist(),
                "V2U_rates": V2U_rates.tolist(),
                "total_delay": float(total_delay),
                "total_energy": float(total_energy),
                "per_vehicle_delay": per_vehicle_delay.tolist(),
                "per_vehicle_energy": per_vehicle_energy.tolist(),
                "uav_radii": self.uav_fleet.get_all_coverage_radii()
            }
            simulation_data.append(frame_data)
            self.save_frame_details_to_txt(
                frame, veh_positions, uav_positions, v2u_connection_matrix,
                V2I_rates, V2U_rates, task_loads, total_delay, total_energy,
                per_vehicle_delay, per_vehicle_energy, filename=txt_log_file
            )

        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(simulation_data, f, ensure_ascii=False, indent=2)

        print(f"Simulation completed. Data saved to {log_file}")
        print(f"Input data for calculate_delay_and_energy saved to {input_log_file}")
        return simulation_data

    def save_frame_details_to_txt(self, frame, veh_positions, uav_positions, v2u_connection_matrix,
                                  V2I_rates, V2U_rates, task_loads, total_delay, total_energy,
                                  per_vehicle_delay, per_vehicle_energy, filename="simulation_log.txt"):
        """将指定格式的完整数据保存到 TXT 文件"""
        with open(filename, 'a', encoding='utf-8') as f:  # 使用 'a' 模式追加写入
            # 写入帧头
            f.write(f"===== Frame {frame} =====\n")

            # V2I 分配信息
            n_V2I = len(V2I_rates)  # 假设 V2I 链路数等于 V2I_rates 的长度
            f.write(f"V2I Allocation (时隙 0): {n_V2I} 链路\n")

            # V2U 链路数量
            n_V2U = np.sum(v2u_connection_matrix)  # 计算 V2U 连接矩阵中的非零元素总数
            f.write(f"V2U 链路数量: {int(n_V2U)}\n")

            # V2U 通信矩阵
            f.write("V2U 通信矩阵:\n")
            for row in v2u_connection_matrix:
                f.write(f"{row.tolist()}\n")

            # V2U 分配示例
            f.write("V2U 分配示例:\n")
            for i in range(min(50, len(v2u_connection_matrix))):  # 假设展示所有车辆，最多50辆
                connections = [[] for _ in range(5)]  # 假设有5个UAV
                for uav_idx, conn in enumerate(v2u_connection_matrix[i]):
                    if conn == 1:
                        # 查找所有连接到该 UAV 的车辆索引
                        conn_vehicles = [v for v, c in enumerate(v2u_connection_matrix[:, uav_idx]) if c == 1]
                        connections[uav_idx].extend(conn_vehicles)
                f.write(f"车辆 {i}: {connections}\n")

            # V2U 分配的 RB 总数
            total_RBs = int(np.sum(v2u_connection_matrix))  # 假设每个连接占用1个RB
            f.write(f"V2U 分配的 RB 总数: {total_RBs}\n")

            # V2I 和 V2U 速率
            f.write(f"V2I Rates (Mbps, 前5辆车): {V2I_rates[:50].tolist()}\n")
            f.write(f"V2U Rates (Mbps, 前5辆车): {V2U_rates[:50].tolist()}\n")

            # 任务负载
            f.write(f"任务负载 (Mb, 前5辆车): {task_loads[:50].tolist()}\n")
            total_load = float(np.sum(task_loads))
            loaded_vehicles = int(np.sum(task_loads > 0))
            f.write(f"总负载: {total_load} Mb\n")
            f.write(f"有负载车辆数: {loaded_vehicles}\n")

            # 时延和能耗
            f.write(f"总时延: {total_delay:.6f} s\n")
            f.write(f"总能耗: {total_energy:.6f} J\n")
            f.write(f"每车时延 (s, 前5辆车): {per_vehicle_delay[:50].tolist()}\n")
            f.write(f"每车能耗 (J, 前5辆车): {per_vehicle_energy[:50].tolist()}\n")
            f.write("\n")  # 帧之间添加空行

    def calculate_delay_and_energy_test(self, V2U_matrix, V2I_rates, V2U_rates, task_load,
                                   P_v2u, P_v2i, f_local=0.5e9, f_uav=5e9, f_bs=9e9,
                                   cycles_per_bit=1000, k=1e-27, seed=42, local_load_limit=0.5):
        """使用 MADDPG 模型计算任务分配比例，并计算所有车辆的总时延和总能耗"""
        n_Veh, n_UAV = V2U_matrix.shape

        # 构造状态输入给 MADDPG（根据你的模型设计调整）
        # 假设状态包括：任务负载、V2I速率、V2U速率、队列时延等
        states = np.zeros((self.n_Veh, 6))
        for i in range(n_Veh):
            states[i] = [
                task_load[i],
                V2I_rates[i] / 3,
                P_v2i[i],
                (np.max(V2U_rates[i]) if np.any(V2U_matrix[i]) else 0) / 3,
                P_v2u[i],
                float(np.any(V2U_matrix[i]))
            ]

        states = np.array(states)  # (n_Veh, state_dim)
        states_tensor = torch.FloatTensor(states)

        # 使用 MADDPG 的 Actor 生成动作
        with torch.no_grad():
            actions = []
            for i in range(n_Veh):
                action_i = self.maddpg.actors[i](states_tensor[i]).cpu().numpy()  # (action_dim,)
                action_i = (action_i+1) / 2
                actions.append(action_i)
        actions = np.array(actions)  # (n_Veh, action_dim)
        local_ratio, v2i_ratio, v2u_ratio, _ = self.maddpg.compute_ratios(actions, V2U_matrix)
        allocation_ratios = np.column_stack((local_ratio, v2i_ratio, v2u_ratio))
        self.last_actions = allocation_ratios

        # 获取优化后的分配比例
        local_load = task_load * allocation_ratios[:, 0]
        v2i_load = task_load * allocation_ratios[:, 1]  # V2I 比例从 actions 中提取
        v2u_load = task_load * allocation_ratios[:, 2]  # V2U 总比例从 actions 中提取
        v2u_ratios_per_uav = np.zeros((n_Veh, n_UAV))
        for i in range(n_Veh):
            connected_uavs = np.where(V2U_matrix[i] == 1)[0]
            if len(connected_uavs) > 0:
                per_uav_ratio = allocation_ratios[i, 2] / len(connected_uavs)
                v2u_ratios_per_uav[i, connected_uavs] = per_uav_ratio
        v2u_load_per_uav = task_load[:, np.newaxis] * v2u_ratios_per_uav

        # 计算传输时间（单位：s)
        v2i_trans_time = v2i_load / (V2I_rates)  # 避免除零
        v2u_trans_time = np.zeros((n_Veh, n_UAV))
        for i in range(n_Veh):
            for j in range(n_UAV):
                if V2U_matrix[i, j] == 1 and V2U_rates[i, j] > 0:
                    v2u_trans_time[i, j] = v2u_load_per_uav[i, j] / V2U_rates[i, j]

        # 计算队列时间
        v2u_queue_time = np.zeros((n_Veh, n_UAV))
        v2i_queue_time = np.zeros(n_Veh)

        # V2U 队列时间
        for uav in range(n_UAV):
            veh_indices = np.where(V2U_matrix[:, uav] == 1)[0]
            if len(veh_indices) > 0:
                trans_times = v2u_trans_time[veh_indices, uav]
                comp_times = v2u_load_per_uav[veh_indices, uav] * 1e6 * cycles_per_bit / f_uav
                sorted_indices = np.argsort(trans_times)
                sorted_veh = veh_indices[sorted_indices]
                arrival_times = trans_times[sorted_indices]
                finish_times = np.zeros(len(sorted_veh))
                for i, veh in enumerate(sorted_veh):
                    if i == 0:
                        finish_times[i] = arrival_times[i] + comp_times[sorted_indices[i]]
                    else:
                        start_time = max(arrival_times[i], finish_times[i - 1])
                        finish_times[i] = start_time + comp_times[sorted_indices[i]]
                    if i > 0:
                        queue_start = max(arrival_times[i], finish_times[i - 1])
                        v2u_queue_time[veh, uav] = queue_start - arrival_times[i]

        # V2I 队列时间
        sorted_indices = np.argsort(v2i_trans_time)
        sorted_veh = sorted_indices
        arrival_times = v2i_trans_time[sorted_indices]
        finish_times = np.zeros(len(sorted_veh))
        for i, veh in enumerate(sorted_veh):
            comp_time = v2i_load[veh] * 1e6 * cycles_per_bit / f_bs
            if i == 0:
                finish_times[i] = arrival_times[i] + comp_time
            else:
                start_time = max(arrival_times[i], finish_times[i - 1])
                finish_times[i] = start_time + comp_time
            if i > 0:
                queue_start = max(arrival_times[i], finish_times[i - 1])
                v2i_queue_time[veh] = queue_start - arrival_times[i]

        local_comp_time = local_load * 1e6 * cycles_per_bit / f_local
        v2u_comp_time = np.zeros((n_Veh, n_UAV))
        for i in range(n_Veh):
            for j in range(n_UAV):
                if V2U_matrix[i, j] == 1:
                    v2u_comp_time[i, j] = v2u_load_per_uav[i, j] * 1e6 * cycles_per_bit / f_uav
        v2i_comp_time = v2i_load * 1e6 * cycles_per_bit / f_bs

        v2u_total_time = v2u_trans_time + v2u_queue_time + v2u_comp_time
        v2u_total_time_max = np.max(v2u_total_time, axis=1)
        v2i_total_time = v2i_trans_time + v2i_queue_time + v2i_comp_time
        per_vehicle_delay = np.maximum.reduce([local_comp_time, v2u_total_time_max, v2i_total_time])

        v2i_trans_energy = P_v2i * v2i_trans_time
        v2u_trans_energy = P_v2u * np.sum(v2u_trans_time, axis=1)
        local_comp_energy = k * (f_local ** 3) * local_comp_time
        v2u_comp_energy = k * (f_uav ** 3) * np.sum(v2u_comp_time, axis=1)
        v2i_comp_energy = k * (f_bs ** 3) * v2i_comp_time
        per_vehicle_energy = local_comp_energy + v2u_comp_energy + v2i_comp_energy + v2i_trans_energy + v2u_trans_energy

        total_delay = np.sum(per_vehicle_delay)
        total_energy = np.sum(per_vehicle_energy)

        return total_delay, total_energy, per_vehicle_delay, per_vehicle_energy

    def visualize_from_file(self, log_file="simulation_data.json"):
        """从文件中读取数据并进行可视化"""
        if not os.path.exists(log_file):
            print(f"Error: Log file {log_file} not found.")
            return

        with open(log_file, 'r', encoding='utf-8') as f:
            simulation_data = json.load(f)

        sim = self.traffic_sim
        uav_fleet_manager = self.uav_fleet
        plt.figure(figsize=(12, 12))  # 正方形窗口
        ax = plt.gca()

        # 绘制道路网格（保持原样）
        grid_size = 5
        cell_size = sim.width / grid_size
        for lane in sim.up_lanes:
            ax.plot([lane, lane], [0, sim.height], color='gray', linestyle='--')
            ax.plot([lane - sim.half_lane_width, lane - sim.half_lane_width], [0, sim.height], color='blue')
            ax.plot([lane + sim.half_lane_width, lane + sim.half_lane_width], [0, sim.height], color='blue')
        for lane in sim.down_lanes:
            ax.plot([lane, lane], [0, sim.height], color='gray', linestyle='--')
            ax.plot([lane - sim.half_lane_width, lane - sim.half_lane_width], [0, sim.height], color='red')
            ax.plot([lane + sim.half_lane_width, lane + sim.half_lane_width], [0, sim.height], color='red')
        for lane in sim.left_lanes:
            ax.plot([0, sim.width], [lane, lane], color='gray', linestyle='--')
            ax.plot([0, sim.width], [lane - sim.half_lane_width, lane - sim.half_lane_width], color='green')
            ax.plot([0, sim.width], [lane + sim.half_lane_width, lane + sim.half_lane_width], color='green')
        for lane in sim.right_lanes:
            ax.plot([0, sim.width], [lane, lane], color='gray', linestyle='--')
            ax.plot([0, sim.width], [lane - sim.half_lane_width, lane - sim.half_lane_width], color='orange')
            ax.plot([0, sim.width], [lane + sim.half_lane_width, lane + sim.half_lane_width], color='orange')
        ax.plot([0, 0], [0, sim.height], color='black')
        ax.plot([sim.width, sim.width], [0, sim.height], color='black')
        ax.plot([0, sim.width], [0, 0], color='black')
        ax.plot([0, sim.width], [sim.height, sim.height], color='black')
        ax.plot([0, sim.width], [110, 110], color='black')
        ax.plot([0, sim.width], [190, 190], color='black')
        ax.plot([110, 110], [0, sim.height], color='black')
        ax.plot([190, 190], [0, sim.height], color='black')

        # 初始化绘图元素
        scat_vehicles = ax.scatter([], [], s=50, edgecolors='k', label='Vehicles')
        scat_uavs = ax.scatter([], [], c='black', s=100, marker='o', edgecolors='k', label='UAVs')

        # 初始化无人机覆盖范围圆形区域
        uav_circles = {}
        for i in range(self.n_UAV):
            uav_id = f"UAV_{i}"
            circle = plt.Circle((0, 0), 0, color='gray', alpha=0.3,
                                label='UAV_Coverage' if i == 0 else "")
            ax.add_patch(circle)
            uav_circles[uav_id] = circle

        # 设置坐标范围和宽高比
        ax.set_xlim(0, sim.width)
        ax.set_ylim(0, sim.height)
        ax.set_aspect('equal')  # 保持正方形比例
        ax.set_title("Traffic Simulation with UAV Coverage\n"
                     "(Red:↓ South, Blue:↑ North, Green:← West, Orange:→ East)"
                     )
        ax.legend(loc='upper right')

        def is_vehicle_covered(veh_pos, uav_positions, uav_radii):
            """判断车辆是否在任意无人机的覆盖范围内"""
            for i, uav_pos in enumerate(uav_positions):
                uav_id = f"UAV_{i}"
                radius = uav_radii[uav_id]
                distance = np.sqrt((veh_pos[0] - uav_pos[0]) ** 2 + (veh_pos[1] - uav_pos[1]) ** 2)
                if distance <= radius:
                    return True
            return False

        def update(frame):
            """每帧更新车辆位置和颜色"""
            data = simulation_data[frame]
            veh_positions = np.array(data["veh_positions"])  # 当前帧的车辆位置
            uav_positions = np.array(data["uav_positions"])  # 当前帧的无人机位置
            task_loads = np.array(data["task_loads"])  # 当前帧的负载数据
            uav_radii = data["uav_radii"]  # 当前帧的覆盖半径

            # 数据一致性检查
            if len(veh_positions) != len(task_loads):
                print(
                    f"Error: veh_positions length ({len(veh_positions)}) does not match task_loads length ({len(task_loads)})")
                return

            # 更新车辆位置
            scat_vehicles.set_offsets(veh_positions)

            # 每帧重新计算颜色
            colors = []
            max_load = np.max(task_loads) if np.max(task_loads) > 0 else 1  # 当前帧的最大负载，避免除以零
            for i, pos in enumerate(veh_positions):
                load_normalized = min(task_loads[i] / max_load, 1.0)  # 当前帧负载归一化
                if is_vehicle_covered(pos, uav_positions, uav_radii):
                    # 被覆盖的车辆：浅蓝到深蓝
                    r = 0.5 * (1 - load_normalized)
                    g = 0.5 * (1 - load_normalized)
                    b = 1.0
                    color = (r, g, b)
                else:
                    # 未被覆盖的车辆：浅粉到鲜红
                    r = 1.0
                    g = 0.5 * (1 - load_normalized)
                    b = 0.5 * (1 - load_normalized)
                    color = (r, g, b)
                colors.append(color)

            # 调试输出，确认每帧颜色更新
            # print(
            #     f"Frame {frame}: Number of vehicles = {len(veh_positions)}, Max Load = {max_load}, Colors = {colors[:5]}")

            # 应用当前帧的颜色
            scat_vehicles.set_facecolors(colors)

            # 更新无人机位置
            scat_uavs.set_offsets(uav_positions[:, :2])

            # 更新无人机覆盖范围
            for i, uav_id in enumerate(uav_radii.keys()):
                circle = uav_circles[uav_id]
                circle.center = (uav_positions[i, 0], uav_positions[i, 1])
                circle.set_radius(uav_radii[uav_id])

            return [scat_vehicles, scat_uavs] + list(uav_circles.values())

        from matplotlib.animation import FuncAnimation
        ani = FuncAnimation(plt.gcf(), update, frames=range(len(simulation_data)), interval=200, blit=True)
        plt.show()
        return ani


if __name__ == "__main__":
    n_Veh = 50
    n_UAV = 5
    n_RB = 55

    env = ChannelManager(n_Veh, n_UAV, n_RB)
    # # 运行仿真，使用 MADDPG 模型
    simulation_data = env.run_simulation_test(
        n_iterations=20,
        log_file="simulation_data_maddpg.json",
        model_path="models/maddpg_model_100000_iterations.pth"  # 替换为实际模型路径
    )
    # 可视化结果
    env.visualize_from_file(log_file="simulation_data_maddpg.json")
    # env.run_simulation(n_iterations=100000)
