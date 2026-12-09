import numpy as np
import math as mt
import random
import matplotlib.pyplot as plt
from test_channal import V2Ichannels, V2UChannel, UAV_Fleet_Manager, TrafficSimulator
from test_convex import DroneCoverageOptimizer
from TaskAllocation import TaskAllocationOptimizer
from LAM_class import CommunicationOptimizer
import sys
import json
import os
from flask import Flask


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
        initial_uav_positions = [(75, 75, 75), (150, 150, 75), (75, 225, 75), (225, 75, 75), (225, 225, 75)]
        self.uav_fleet = UAV_Fleet_Manager(self.delta_t, n_UAV, initial_uav_positions)
        self.traffic_sim = TrafficSimulator()
        self.traffic_sim.add_vehicles_by_number(n_Veh)
        # 初始化上一次的队列时间（默认值为 0）
        self.last_v2i_queue_time = np.zeros(n_Veh)
        self.last_v2u_queue_time = np.zeros((n_Veh, n_UAV))
        self.density_matrix = None

        uav_positions = np.array(initial_uav_positions)
        for i in range(n_UAV):
            for j in range(i + 1, n_UAV):
                dist = mt.sqrt(sum((uav_positions[i][k] - uav_positions[j][k]) ** 2 for k in range(2)))
                if dist < 50:
                    print(f"警告: 无人机 {i} 和 {j} 间距离 {dist:.2f} 米，小于 50 米")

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
        # 保存 current_uav_positions 到 JSON 文件
        uav_positions_data = [
            {"uav_id": i, "x": float(x_prev[i]), "y": float(y_prev[i]), "z": float(z_prev[i])}
            for i in range(len(x_prev))
        ]

        # 定义保存路径
        output_dir = "prompt_image"  # 可根据需要调整目录
        os.makedirs(output_dir, exist_ok=True)  # 创建目录（如果不存在）
        file_path = os.path.join(output_dir, f"uav_positions{self.timestep}.json")

        # 写入 JSON 文件
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(uav_positions_data, f, ensure_ascii=False, indent=2)
        # self.plot_static_simulation(task_loads, new_veh_positions, current_uav_positions)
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

        for i in range(self.n_UAV):
            for j in range(i + 1, self.n_UAV):
                dist = mt.sqrt(sum((uav_positions[i][k] - uav_positions[j][k]) ** 2 for k in range(2)))
                if dist < 50:
                    print(f"动态警告: 无人机 {i} 和 {j} 间距离 {dist:.2f} 米，小于 50 米")

        return new_veh_positions, uav_positions, delta_distance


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


    def update_vehicle_density(self, veh_positions, grid_size=20, sim_width=300, sim_height=100):
        """
        计算并更新仿真环境中 20×20 网格的车辆密度矩阵，存储在 self 中。

        参数：
        - veh_positions: 车辆位置数组，shape=(n_Veh, 2)，每行是 [x, y]
        - grid_size: 网格大小，默认为20（20×20网格）
        - sim_width: 仿真环境宽度，默认为300m
        - sim_height: 仿真环境高度，默认为100m
        """
        # 初始化 20×20 的车辆密度矩阵
        density_matrix = np.zeros((grid_size, grid_size))

        # 计算每个格子的边界（15m一个格子）
        x_bins = np.linspace(0, sim_width, grid_size + 1)
        y_bins = np.linspace(0, sim_height, grid_size + 1)

        # 计算每个格子的车辆数量
        for veh_pos in veh_positions:
            x, y = veh_pos[0], veh_pos[1]
            # 确定车辆所在的格子（避免越界）
            x_idx = min(np.searchsorted(x_bins, x, side='right') - 1, grid_size - 1)
            y_idx = min(np.searchsorted(y_bins, y, side='right') - 1, grid_size - 1)
            if 0 <= x_idx < grid_size and 0 <= y_idx < grid_size:
                density_matrix[y_idx, x_idx] += 1

        # 量化密度矩阵到合理的数值范围
        total_vehicles = len(veh_positions)
        if total_vehicles > 0:
            density_matrix = density_matrix / 3

        # 存储到 self 中
        self.density_matrix = density_matrix

    def get_uav_state(self, uav_positions, veh_positions=None,
                      sim_width=300, sim_height=300, z_min=50, z_max=100):
        """
        状态生成函数（坐标版）：每个无人机的状态包含：
        - 所有车辆的归一化坐标 (n_Veh * 2: [x1,y1,x2,y2,...])
        - 当前无人机自身的归一化坐标 (3: [x,y,z])
        - 其他无人机的归一化坐标 ((n_UAV-1) * 3)

        最终维度：2*n_Veh + 3 + 3*(n_UAV-1)

        参数：
        - uav_positions: 所有无人机位置数组，shape=(n_UAV, 3)，每行是[x, y, z]
        - veh_positions: 所有车辆位置数组，shape=(n_Veh, 2)，每行是[x, y]；
                        若为 None，则从 self.traffic_sim.vehicles 读取当前车辆位置
        """
        if veh_positions is None:
            veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        else:
            veh_positions = np.asarray(veh_positions)

        uav_positions = np.asarray(uav_positions)
        n_UAV = self.n_UAV
        n_Veh = self.n_Veh

        if veh_positions.shape[0] != n_Veh:
            raise ValueError(f"veh_positions count mismatch: expected {n_Veh}, got {veh_positions.shape[0]}")
        if uav_positions.shape[0] != n_UAV:
            raise ValueError(f"uav_positions count mismatch: expected {n_UAV}, got {uav_positions.shape[0]}")

        # 1) 车辆坐标归一化并展平 (2*n_Veh,)
        veh_norm = np.zeros((n_Veh, 2), dtype=float)
        veh_norm[:, 0] = veh_positions[:, 0] / sim_width
        veh_norm[:, 1] = veh_positions[:, 1] / sim_height
        veh_flat = veh_norm.flatten()

        # 2) 所有无人机坐标归一化 (n_UAV, 3)
        uav_norm = np.zeros((n_UAV, 3), dtype=float)
        uav_norm[:, 0] = uav_positions[:, 0] / sim_width
        uav_norm[:, 1] = uav_positions[:, 1] / sim_height
        uav_norm[:, 2] = (uav_positions[:, 2] - z_min) / (z_max - z_min)

        # 3) 组装每个无人机的状态向量
        state_dim = 2 * n_Veh + 3 + 3 * (n_UAV - 1)
        state = np.zeros((n_UAV, state_dim), dtype=float)
        for i in range(n_UAV):
            other_uav = uav_norm[np.arange(n_UAV) != i].flatten()
            state[i] = np.concatenate([veh_flat, uav_norm[i], other_uav])

        return state

    def use_actions(self, actions):
        """
        根据动作更新无人机位置。

        参数：
        - actions: 可以是
            1) 动作索引：shape=(n_UAV,) 的 int 数组 / list
            2) 动作概率分布：shape=(n_UAV, action_dim) 的数组（每行是 action_dim 维概率）

        动作空间（离散）：
        - 水平 5 个方向：左/上/右/下/悬停
        - 水平距离 3 档：1->5m, 2->10m, 3->15m
        - 垂直 3 档：悬停/上升/下降（保持原来的 3 维高度动作）

        总动作数：5 * 3 * 3 = 45

        返回：
        - new_uav_positions: 更新后的无人机位置，shape=(5, 3)。
        """
        # 获取当前无人机位置
        current_uav_positions = np.array(list(self.uav_fleet.get_all_positions().values()))
        new_uav_positions = current_uav_positions.copy()

        # 方向单位向量（水平）
        horizontal_dirs = [
            (-1, 0),  # 左
            (0, 1),   # 上
            (1, 0),   # 右
            (0, -1),  # 下
            (0, 0)    # 悬停
        ]
        # 水平距离档位：1->5m, 2->10m, 3->15m
        horizontal_steps = [5.0, 10.0, 15.0]
        # 垂直动作（保持原逻辑）
        vertical_moves = [0.0, 10.0, -10.0]  # 悬停、上升、下降

        for i in range(self.n_UAV):
            # 兼容：既支持动作索引，也支持动作概率分布
            action_i = actions[i]
            if isinstance(action_i, (list, tuple, np.ndarray)) and np.asarray(action_i).ndim > 0:
                # 若是概率/向量，取最大概率对应的动作索引（也可以改为按概率采样）
                action_idx = int(np.argmax(action_i))
            else:
                action_idx = int(action_i)

            # 解析动作：5(方向) x 3(距离) x 3(高度) -> 45
            h_idx = action_idx % 5                      # 方向索引 (0-4)
            step_idx = (action_idx // 5) % 3            # 距离索引 (0-2)
            v_idx = action_idx // 15                    # 垂直索引 (0-2)

            # 计算新位置
            dir_x, dir_y = horizontal_dirs[h_idx]
            step = horizontal_steps[step_idx]
            dx, dy = dir_x * step, dir_y * step
            dz = vertical_moves[v_idx]

            new_x = new_uav_positions[i, 0] + dx
            new_y = new_uav_positions[i, 1] + dy
            new_z = new_uav_positions[i, 2] + dz

            # 限制水平位置在 [0, 300]
            new_x = max(0, min(300, new_x))
            new_y = max(0, min(300, new_y))
            # 限制垂直位置在 [50, 100]
            new_z = max(50, min(100, new_z))

            # 更新位置
            new_uav_positions[i] = [new_x, new_y, new_z]

        # # 更新无人机舰队位置
        # control_inputs = {}
        # for i in range(self.n_UAV):
        #     uav_id = f"UAV_{i}"
        #     dx = new_uav_positions[i, 0] - current_uav_positions[i, 0]
        #     dy = new_uav_positions[i, 1] - current_uav_positions[i, 1]
        #     dz = new_uav_positions[i, 2] - current_uav_positions[i, 2]
        #     angle = mt.atan2(dy, dx)
        #     speed = mt.sqrt(dx ** 2 + dy ** 2) / self.delta_t
        #     altitude_change = dz
        #     control_inputs[uav_id] = (angle, speed, altitude_change)
        # self.uav_fleet.update_fleet(control_inputs)

        return new_uav_positions

    def reset_environment(self):
        """
        Reset the environment for a new epoch:
        - Reset UAVs to initial positions.
        - Regenerate vehicles at random positions.
        """
        # Reset UAVs
        self.current_uav_positions = np.array(self.uav_fleet.get_all_positions().values()) # Actually need initial positions
        initial_uav_positions = [(75, 75, 75), (150, 150, 75), (75, 225, 75), (225, 75, 75), (225, 225, 75)]
        self.uav_fleet = UAV_Fleet_Manager(self.delta_t, self.n_UAV, initial_uav_positions)
        
        # Reset Vehicles
        self.traffic_sim.vehicles = [] # Clear existing vehicles
        self.traffic_sim.add_vehicles_by_number(self.n_Veh) # Add new ones
        
        # Get new initial state
        new_veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        current_uav_positions = np.array(list(self.uav_fleet.get_all_positions().values()))
        # Make sure to update internal density/state if needed, though we are using coordinates.
        # self.update_vehicle_density(new_veh_positions) 
        
        return self.get_uav_state(current_uav_positions, new_veh_positions)

    def get_reward(self, v2u_connection_matrix, uav_positions):
        """
        Calculate reward for each UAV.
        """
        import math as mt

        rewards = np.zeros(self.n_UAV)

        # 1. Base Reward: Total Team Coverage (Cooperative Reward)
        # Encourages the team to cover as many unique vehicles as possible
        covered_vehicles = np.sum(np.sum(v2u_connection_matrix, axis=1) > 0) # Count vehicles covered by at least one UAV
        team_reward = (covered_vehicles / self.n_Veh) * 5.0 # Scale [0, 5]
        rewards += team_reward 

        # 2. Individual Reward: Vehicles connected to this specific UAV
        for i in range(self.n_UAV):
            connected_vehicles = np.sum(v2u_connection_matrix[:, i])
            rewards[i] += (connected_vehicles / self.n_Veh) * 2.0 # Scale [0, 2]

        # 3. Penalties
        for i in range(self.n_UAV):
            # Boundary Penalty (Soft constraint to keep UAVs in [0, 300]x[0, 300])
            x, y, z = uav_positions[i]
            boundary_penalty = 0
            if x < 0 or x > 300:
                boundary_penalty += min(abs(x), abs(x - 300)) / 10.0
            if y < 0 or y > 300:
                boundary_penalty += min(abs(y), abs(y - 300)) / 10.0
            if boundary_penalty > 0:
                 rewards[i] -= boundary_penalty

            # Separation Penalty (avoid collisions < 50m)
            for j in range(i + 1, self.n_UAV):
                dist = mt.sqrt(sum((uav_positions[i][k] - uav_positions[j][k]) ** 2 for k in range(2)))
                min_dist = 50.0
                if dist < min_dist:
                    # Penalty increases as distance decreases
                    penalty = (min_dist - dist) / 10.0 # Max penalty 5.0
                    rewards[i] -= penalty
                    rewards[j] -= penalty

        return rewards

    def train(self, n_iterations, initial_uav_positions):
        # 获取初始位置
        veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        # 运行指定次数的循环
        veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        uav_positions = initial_uav_positions
        self.update_vehicle_density(veh_positions)
        for frame in range(n_iterations):
            print(f"Running iteration {frame + 1}/{n_iterations}")
            # 更新车辆密度矩阵
            # 获取 MADRL 状态输入（二维数组，shape=(5, 67)）
            madrl_state = self.get_uav_state(uav_positions)
            actions = self.get_actions(madrl_state)
            new_uav_positions = self.use_actions(actions)
            v2u_connection_matrix = self.get_v2u_connection_matrix(veh_positions, new_uav_positions)
            reward = self.get_reward(v2u_connection_matrix, new_uav_positions)
            self.traffic_sim.renew_positions()
            new_veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
            self.update_vehicle_density(new_veh_positions)
            madrl_state_new = self.get_uav_state(new_uav_positions)


if __name__ == "__main__":
    n_Veh = 50
    n_UAV = 5
    n_RB = 55

    manager = ChannelManager(n_Veh, n_UAV, n_RB)

    manager.train()

