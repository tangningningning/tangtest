import numpy as np
import math as mt
import random
import matplotlib.pyplot as plt
import torch
from MADQN_test import MADQNInference
from MADDPG_test import MADDPGInference
from test_channal import V2Ichannels, V2UChannel, UAV_Fleet_Manager, TrafficSimulator
from test_convex import DroneCoverageOptimizer
# from testcvxpy import DroneCoverageOptimizer    #高度固定50的路径规划方法
from TaskAllocation import TaskAllocationOptimizer
from LAM_class import CommunicationOptimizer
from task_allocation_MADRL import MADDPGTaskAllocator
from Resource_DRL import ResourceDRLAgent, allocate_resources_from_action
import sys
import json
import os
from matplotlib.animation import FuncAnimation, PillowWriter


def set_seed(seed=44):
    """
    设置所有随机数生成器的种子以确保可复现性
    
    :param seed: 随机种子值
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    print(f"[随机种子] 已设置所有随机种子为: {seed}")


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

class ChannelManager:
    def __init__(self, n_Veh, n_UAV, n_RB, maddpg=False, MADQN=False, use_lvm=False, total_bandwidth=10e6):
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
        initial_uav_positions = [(75, 75, 60), (150, 150, 60), (75, 225, 60), (225, 75, 60), (225, 225, 60)]
        self.uav_fleet = UAV_Fleet_Manager(self.delta_t, n_UAV, initial_uav_positions)
        self.uav_positions = initial_uav_positions
        self.traffic_sim = TrafficSimulator()
        self.traffic_sim.add_vehicles_by_number(n_Veh)
        self.LAM = CommunicationOptimizer()
        self.maddpg = MADDPGTaskAllocator(self.n_Veh, self.n_UAV, log_dir="maddpg_logs")
        # 初始化上一次的队列时间（默认值为 0）
        self.last_v2i_queue_time = np.zeros(n_Veh)
        self.last_v2u_queue_time = np.zeros((n_Veh, n_UAV))
        self.last_actions = None
        self.drl_agent = None # Initialize DRL Agent
        if maddpg:
            # --- 环境和模型配置 (需要与训练和保存的模型匹配) ---
            N_VEHICLES = 50  # 车辆数
            N_UAVS = 5  # 无人机数 (V2U_matrix 需要这个维度)
            STATE_DIM = 6  # 每个车辆的状态维度
            ACTION_DIM = 3  # Actor 输出动作维度 (local, v2i, v2u)
            MODEL_PATH = "models/maddpg_model_100000_iterations.pth"
            self.maddpg_inference = MADDPGInference(
                n_vehicles=N_VEHICLES,
                state_dim=STATE_DIM,
                action_dim=ACTION_DIM,
                model_path=MODEL_PATH
            )
        if MADQN:
            # --- 环境和模型配置 (需要与训练时匹配) ---
            N_VEH = 50
            N_UAV = 5
            N_RB = 55
            # [CORRECTED] Match training dimensions
            # State: 2*50 + 3 + 3*4 = 115
            STATE_DIM = 115 
            # Action: 9 (movement) * 5 (power/others?) No, in MADQN_new it says 45.
            ACTION_DIM = 45
            # [MODIFIED] Use epoch_200 as final training didn't complete
            MODEL_DIR = "models/epoch_600"  
            self.density_matrix = None
            self.MADQN = MADQNInference(
                n_agents=N_UAV,
                state_dim=STATE_DIM,
                action_dim=ACTION_DIM,
                model_directory=MODEL_DIR
            )
        if use_lvm:
            self.lvm = CommunicationOptimizer(
                output_base_dir="llm_outputs",  # 新增：定义输出文件根目录
                image_input_dir="prompt_image")  # 新增：定义图片输入目录

        uav_positions = np.array(initial_uav_positions)
        for i in range(n_UAV):
            for j in range(i + 1, n_UAV):
                dist = mt.sqrt(sum((uav_positions[i][k] - uav_positions[j][k]) ** 2 for k in range(2)))
                if dist < 50:
                    print(f"警告: 无人机 {i} 和 {j} 间距离 {dist:.2f} 米，小于 50 米")

    def extract_uav_positions(self, processed_output):
        """
        从_process_model_output的输出中提取无人机位置并转换为NumPy数组格式。

        参数:
            processed_output (dict or str): _process_model_output 的输出，可以是字典或JSON字符串

        返回:
            numpy.ndarray: 形状为 (n_UAV, 3) 的数组，包含所有无人机的 x, y, z 坐标
                          如果提取失败，返回 None
        """
        try:
            # 如果输入是字符串，先解析为字典
            if isinstance(processed_output, str):
                processed_output = json.loads(processed_output)

            # 检查输入是否有效
            if processed_output is None:
                raise ValueError("输入数据为空，可能是_process_model_output处理失败")

            # 检查是否存在 uav_positions 字段
            if 'uav_positions' not in processed_output:
                raise ValueError("输入数据中缺少 'uav_positions' 字段")

            # 获取无人机位置列表
            uav_list = processed_output['uav_positions']

            # 验证无人机数量是否匹配
            if len(uav_list) != self.n_UAV:
                raise ValueError(f"无人机数量不匹配：预期 {self.n_UAV}，实际 {len(uav_list)}")

            # 检查数据格式并转换为 NumPy 数组
            uav_positions = np.zeros((self.n_UAV, 3))
            for i, uav in enumerate(uav_list):
                if isinstance(uav, list) and len(uav) == 3:  # 处理二维列表格式
                    uav_positions[i, 0] = float(uav[0])  # x坐标
                    uav_positions[i, 1] = float(uav[1])  # y坐标
                    uav_positions[i, 2] = float(uav[2])  # z坐标
                elif isinstance(uav, dict) and all(key in uav for key in ['x', 'y', 'z']):  # 处理字典格式
                    uav_positions[i, 0] = float(uav['x'])  # x坐标
                    uav_positions[i, 1] = float(uav['y'])  # y坐标
                    uav_positions[i, 2] = float(uav['z'])  # z坐标
                else:
                    raise ValueError(f"第 {i} 个无人机位置格式错误：{uav}")

            return uav_positions

        except Exception as e:
            print(f"提取无人机位置失败: {e}")
            return None

    def update_positions(self, task_loads, MADQN, use_lvm, iteration_number):
        old_veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        self.traffic_sim.renew_positions()
        new_veh_positions = np.array([veh.position for veh in self.traffic_sim.vehicles])
        if MADQN:
            self.update_vehicle_density(new_veh_positions)
        delta_distance = np.sqrt(np.sum((new_veh_positions - old_veh_positions) ** 2, axis=1))
        current_uav_positions = np.array(list(self.uav_fleet.get_all_positions().values()))

        if use_lvm:
            # 使用 LVM 方法更新无人机位置

            self.plot_static_simulation(task_loads, new_veh_positions, current_uav_positions)
            image_filename = f'snapshot_iter{iteration_number}.png'
            image_input_path = os.path.join(self.lvm.image_input_dir, image_filename)
            uav_raw, lvm_output = self.lvm.update_uav_position(image_input_path, iteration_number,
                                                               current_uav_positions)
            uav_positions = self.extract_uav_positions(lvm_output)
            print('uav_positions', uav_positions)

            # 更新 uav_fleet（LVM 方法需要手动计算控制输入）
            control_inputs = {}
            for i in range(self.n_UAV):
                uav_id = f"UAV_{i}"
                dx = uav_positions[i, 0] - current_uav_positions[i, 0]
                dy = uav_positions[i, 1] - current_uav_positions[i, 1]
                dz = uav_positions[i, 2] - current_uav_positions[i, 2]
                angle = mt.atan2(dy, dx)
                speed = mt.sqrt(dx ** 2 + dy ** 2) / self.delta_t
                speed = min(speed, 15)  # 限制速度不超过 15
                altitude_change = dz
                control_inputs[uav_id] = (angle, speed, altitude_change)
            self.uav_positions = self.uav_fleet.update_fleet(control_inputs)
            print('uav_positions', self.uav_positions)

        elif MADQN:
            # 使用 MADQN 方法更新无人机位置
            madrl_state = self.get_uav_state(current_uav_positions)  # 使用当前状态而不是 LVM 输出
            actions = self.MADQN.get_actions(madrl_state)
            uav_positions, control_inputs = self.use_actions(actions)
            # print('actions', actions)
            self.uav_positions = self.uav_fleet.update_fleet(control_inputs)

        else:
            # 使用基本优化方法更新无人机位置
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
            output_dir = "prompt_image"
            os.makedirs(output_dir, exist_ok=True)
            file_path = os.path.join(output_dir, f"uav_positions{self.timestep}.json")
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(uav_positions_data, f, ensure_ascii=False, indent=2)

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
            uav_positions_output = self.uav_fleet.update_fleet(control_inputs)
            self.uav_positions = uav_positions_output

        # 检查无人机间距离（无论使用哪种方法）
        for i in range(self.n_UAV):
            for j in range(i + 1, self.n_UAV):
                dist = mt.sqrt(sum((self.uav_positions[i][k] - self.uav_positions[j][k]) ** 2 for k in range(2)))
                if dist < 50:
                    print(f"动态警告: 无人机 {i} 和 {j} 间距离 {dist:.2f} 米，小于 50 米")

        return new_veh_positions, self.uav_positions, delta_distance

    def update_channels(self, new_veh_positions, uav_positions, delta_distance):
        self.v2i_channel.update_positions(new_veh_positions)
        self.v2i_channel.update_pathloss()
        self.v2i_channel.update_shadow(delta_distance)
        self.v2i_channel.update_fast_fading()
        self.v2u_channel.uavs = uav_positions
        self.v2u_channel.vehicles = new_veh_positions
        self.v2u_channel.update_pathloss()
        self.v2u_channel.update_fast_fading()

    def get_v2u_connection_matrix1(self, veh_positions, uav_positions):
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

    def get_v2u_connection_matrix(self, veh_positions, uav_positions, taskloads):
        v2u_connection_matrix = np.zeros((self.n_Veh, self.n_UAV), dtype=int)
        uav_radii = self.uav_fleet.get_all_coverage_radii()

        # 记录每个无人机的当前负载
        uav_loads = np.zeros(self.n_UAV)

        # 第一步：处理只在一个无人机覆盖范围内或不在任何覆盖范围内的车辆
        for i in range(self.n_Veh):
            veh_x, veh_y = veh_positions[i]
            valid_uavs = []  # 存储覆盖当前车辆的无人机索引
            for j in range(self.n_UAV):
                uav_x, uav_y, _ = uav_positions[j]
                distance = mt.sqrt((veh_x - uav_x) ** 2 + (veh_y - uav_y) ** 2)
                if distance <= uav_radii[f"UAV_{j}"]:
                    valid_uavs.append((distance, j))

            # 如果只有一个无人机覆盖，连接到该无人机
            if len(valid_uavs) == 1:
                _, uav_idx = valid_uavs[0]
                v2u_connection_matrix[i, uav_idx] = 1
                uav_loads[uav_idx] += taskloads[i]

        lambda1 = 0.5
        lambda2 = 0.5

        # 第二步：处理在多个无人机覆盖范围内的车辆
        for i in range(self.n_Veh):
            # 跳过已分配的车辆
            if np.sum(v2u_connection_matrix[i]) > 0:
                continue

            veh_x, veh_y = veh_positions[i]
            valid_uavs = []
            for j in range(self.n_UAV):
                uav_x, uav_y, _ = uav_positions[j]
                distance = mt.sqrt((veh_x - uav_x) ** 2 + (veh_y - uav_y) ** 2)
                if distance <= uav_radii[f"UAV_{j}"]:
                    valid_uavs.append((distance, j))

            # 如果有多个无人机覆盖，采用联合感知信道和负载的代价指标
            if len(valid_uavs) > 1:
                uav_indices = [v[1] for v in valid_uavs]
                loads = [uav_loads[idx] for idx in uav_indices]
                
                has_pathloss = getattr(self.v2u_channel, 'PathLoss', None) is not None
                if has_pathloss:
                    path_losses = [self.v2u_channel.PathLoss[i, idx] for idx in uav_indices]
                else:
                    path_losses = [0.0 for _ in uav_indices]
                
                max_load, min_load = max(loads), min(loads)
                max_pl, min_pl = max(path_losses), min(path_losses)
                
                best_uav_idx = -1
                min_cost = float('inf')
                
                for idx in uav_indices:
                    norm_load = (uav_loads[idx] - min_load) / (max_load - min_load) if max_load > min_load else 0
                    if has_pathloss:
                        pl = self.v2u_channel.PathLoss[i, idx]
                        norm_pl = (pl - min_pl) / (max_pl - min_pl) if max_pl > min_pl else 0
                    else:
                        norm_pl = 0
                        
                    cost = lambda1 * norm_load + lambda2 * norm_pl
                    
                    if cost < min_cost:
                        min_cost = cost
                        best_uav_idx = idx
                        
                if best_uav_idx != -1:
                    v2u_connection_matrix[i, best_uav_idx] = 1
                    uav_loads[best_uav_idx] += taskloads[i]

        return v2u_connection_matrix

    def assign_task_loads(self, n_Veh, total_load=50, min_loaded_vehs=30):
        load_options = [0, 0.5, 1, 2]
        probabilities = [0.2, 0.35, 0.40, 0.05]
        if total_load == 50:
            probabilities = [0.05, 0.1, 0.75, 0.10]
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
        assert np.isclose(np.sum(loads), total_load, atol=0.01), "总负载未达到 30 Mb"
        assert np.sum(loads > 0) >= min_loaded_vehs, "非零负载车辆数不足"
        return loads

    import random
    import numpy as np  # Assuming numpy is used for v2u_connection_matrix

    # --- 主要分配逻辑 ---
    def allocate_RBs(self, veh_positions, uav_positions, task_loads, use_llm=True):
        self.timestep += 1
        v2u_connection_matrix = self.get_v2u_connection_matrix(veh_positions, uav_positions, task_loads)
        total_rbs_slots = self.n_RB * self.n_timeslots  # 总可用 RB-Slot 资源数，例如 110

        # === 初始化用户期望的存储结构 (存储 rb_id) ===
        V2I_allocation = [[] for _ in range(self.n_Veh)]
        V2U_allocation = [[[] for _ in range(self.n_UAV)] for _ in range(self.n_Veh)]

        # === 内部跟踪机制 (存储 (timeslot, rb_id) 以确保唯一性) ===
        used_rb_slots = set()

        # 分类车辆负载
        high_load_vehicles = [v for v in range(self.n_Veh) if task_loads[v] == 2]
        mid_load_vehicles = [v for v in range(self.n_Veh) if task_loads[v] == 1]
        low_load_vehicles = [v for v in range(self.n_Veh) if task_loads[v] == 0.5]  # 低负载可能需要至少1个RB? 检查后续逻辑
        active_vehicles = [v for v in range(self.n_Veh) if task_loads[v] > 0]  # 所有需要资源的车辆

        # =================== LLM 分配 (如果启用且有高负载) ===================
        if use_llm and high_load_vehicles:
            print(f"[模式] 使用大模型分配高负载车辆资源")
            llm_success = False
            try:
                prompt_data = self.prepare_prompt1_data(v2u_connection_matrix, task_loads)
                print(f"num_high_load_vehicles {len(high_load_vehicles)}")

                for attempt in range(3):  # 重试机制
                    try:
                        _, llm_output = self.LAM.allocate_resources(prompt_data)
                        if llm_output and self._validate_llm_output(llm_output, high_load_vehicles,
                                                                    v2u_connection_matrix):
                            print("LLM 输出验证通过。")
                            # print('llm_output', llm_output)
                            llm_success = True
                            break  # 成功则跳出重试
                        else:
                            print(f"大模型分配验证失败，尝试 {attempt + 1}/3")
                    except Exception as e:
                        print(f"LLM API 调用或处理异常 (尝试 {attempt + 1}/3): {str(e)}")
                        # 如果是最后一次尝试，则抛出异常或标记失败
                        if attempt == 2:
                            print("LLM 调用最终失败。")
                            # raise # 可以选择重新抛出异常，或者让 llm_success 保持 False

                # === 解析 LLM 输出并更新分配 ===
                if llm_success:
                    print("处理 LLM 分配结果...")
                    # 处理 V2I 分配
                    for alloc in llm_output.get('V2I_allocation', []):
                        v = alloc.get('veh_id')
                        if v is None or not (0 <= v < self.n_Veh): continue  # 基本验证
                        rbs = alloc.get('RBs', [])
                        if not isinstance(rbs, list): continue

                        for rb_info in rbs:
                            if not isinstance(rb_info, dict): continue
                            rb_id = rb_info.get('rb_id')
                            timeslot = rb_info.get('timeslot')

                            # 严格验证 LLM 输出的合法性
                            if isinstance(rb_id, int) and isinstance(timeslot, int) and \
                                    0 <= rb_id < self.n_RB and 0 <= timeslot < self.n_timeslots:
                                rb_slot = (timeslot, rb_id)  # 唯一资源标识符
                                if rb_slot not in used_rb_slots:
                                    used_rb_slots.add(rb_slot)
                                    V2I_allocation[v].append(rb_id)  # *** 存储 rb_id ***
                                else:
                                    print(f"警告 (LLM): RB-Slot {rb_slot} 已被分配，跳过 V2I for veh {v}")
                            else:
                                print(f"警告 (LLM): 无效的 RB 信息 {rb_info} for veh {v}")

                    # 处理 V2U 分配
                    for alloc in llm_output.get('V2U_allocation', []):
                        v = alloc.get('veh_id')
                        u = alloc.get('uav_id')
                        if v is None or u is None or not (0 <= v < self.n_Veh and 0 <= u < self.n_UAV): continue
                        rbs = alloc.get('RBs', [])
                        if not isinstance(rbs, list): continue

                        for rb_info in rbs:
                            if not isinstance(rb_info, dict): continue
                            rb_id = rb_info.get('rb_id')
                            timeslot = rb_info.get('timeslot')

                            if isinstance(rb_id, int) and isinstance(timeslot, int) and \
                                    0 <= rb_id < self.n_RB and 0 <= timeslot < self.n_timeslots:
                                rb_slot = (timeslot, rb_id)
                                if rb_slot not in used_rb_slots:
                                    # 检查 LLM 分配是否符合连接性 (可选但推荐)
                                    if v2u_connection_matrix[v, u] == 1:
                                        used_rb_slots.add(rb_slot)
                                        V2U_allocation[v][u].append(rb_id)  # *** 存储 rb_id ***
                                    else:
                                        print(f"警告 (LLM): 尝试为未连接的 V2U 链路 {v}-{u} 分配 {rb_slot}，已忽略。")
                                else:
                                    print(f"警告 (LLM): RB-Slot {rb_slot} 已被分配，跳过 V2U for link {v}-{u}")
                            else:
                                print(f"警告 (LLM): 无效的 RB 信息 {rb_info} for link {v}-{u}")

                    # LLM 分配后，检查并补充高负载车辆资源 (可选，取决于 LLM 是否保证满足要求)
                    # 注意：这里不再需要 _supplement_high_load_allocation，因为后续阶段会处理
                    print(f"LLM 分配完成，已使用 {len(used_rb_slots)} 个 RB-slots。")

            except Exception as e:
                print(f"处理 LLM 分配时发生意外错误: {e}")
                llm_success = False  # 确保后续使用手动模式

            # 如果 LLM 失败或未启用，确保 use_llm 标志为 False，以便后续阶段正确运行
            if not llm_success:
                print("LLM 分配未成功或未启用，将完全使用基于规则的分配。")
                use_llm = False  # 强制后续逻辑使用完整的手动分配
                # 如果 LLM 部分失败，可能需要清空已分配的资源？
                # V2I_allocation = [[] for _ in range(self.n_Veh)] # 取决于策略
                # V2U_allocation = [[[] for _ in range(self.n_UAV)] for _ in range(self.n_Veh)]
                # used_rb_slots = set()

        # =================== 基于规则的分配 (补充或完全分配) ==================
        # 生成所有可用的 RB-Slot 元组
        all_rb_slots_tuples = [(t, rb) for t in range(self.n_timeslots) for rb in range(self.n_RB)]
        # 过滤掉 LLM (如果成功) 已经使用的
        available_rb_slots = [slot for slot in all_rb_slots_tuples if slot not in used_rb_slots]
        random.shuffle(available_rb_slots)

        print(f"可用 RB-slots 进行规则分配: {len(available_rb_slots)}")

        # --- 阶段 1: 基础分配 (保证活跃链路至少有 1 个 RB) ---
        print(f"阶段 1: 基础分配 (剩余可用: {len(available_rb_slots)})")
        for v in active_vehicles:
            # V2I 基础分配 (如果尚未分配)
            if len(V2I_allocation[v]) < 1 and available_rb_slots:
                allocated_slot = available_rb_slots.pop(0)  # 获取 (t, r) 元组
                used_rb_slots.add(allocated_slot)  # 跟踪唯一资源
                V2I_allocation[v].append(allocated_slot[1])  # *** 存储 rb_id ***
                # print(f"  基础 V2I: Veh {v} 分配了 RB {allocated_slot[1]} in slot {allocated_slot[0]}")

            # V2U 基础分配 (如果尚未分配)
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1 and len(V2U_allocation[v][u]) < 1 and available_rb_slots:
                    allocated_slot = available_rb_slots.pop(0)  # 获取 (t, r) 元组
                    used_rb_slots.add(allocated_slot)  # 跟踪唯一资源
                    V2U_allocation[v][u].append(allocated_slot[1])  # *** 存储 rb_id ***
                    # print(f"  基础 V2U: Link {v}-{u} 分配了 RB {allocated_slot[1]} in slot {allocated_slot[0]}")

        # --- 阶段 2: 高负载补充 (目标 >= 2 RBs, 如果资源允许) ---
        # 注意：这个阶段现在也适用于 LLM 模式，以防 LLM 分配不足或失败
        print(f"阶段 2: 高负载补充 (目标 >= 2) (剩余可用: {len(available_rb_slots)})")
        for v in high_load_vehicles:
            # V2I 补充
            while len(V2I_allocation[v]) < 2 and available_rb_slots:
                allocated_slot = available_rb_slots.pop(0)
                used_rb_slots.add(allocated_slot)
                V2I_allocation[v].append(allocated_slot[1])  # *** 存储 rb_id ***

            # V2U 补充
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1:
                    while len(V2U_allocation[v][u]) < 2 and available_rb_slots:
                        allocated_slot = available_rb_slots.pop(0)
                        used_rb_slots.add(allocated_slot)
                        V2U_allocation[v][u].append(allocated_slot[1])  # *** 存储 rb_id ***

        # --- 阶段 3: 中负载补充 (目标 >= 1 RBs, 如果资源允许则分配2个) ---
        print(f"阶段 3: 中负载补充 (目标 >= 1) (剩余可用: {len(available_rb_slots)})")
        for v in mid_load_vehicles:
            # V2I 补充
            while len(V2I_allocation[v]) < 2 and available_rb_slots:
                allocated_slot = available_rb_slots.pop(0)
                used_rb_slots.add(allocated_slot)
                V2I_allocation[v].append(allocated_slot[1])  # *** 存储 rb_id ***

            # V2U 补充
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1:
                    while len(V2U_allocation[v][u]) < 2 and available_rb_slots:
                        allocated_slot = available_rb_slots.pop(0)
                        used_rb_slots.add(allocated_slot)
                        V2U_allocation[v][u].append(allocated_slot[1])  # *** 存储 rb_id ***

        # --- 阶段 4: 剩余资源分配 (例如，每个链路最多 3 个 RB) ---
        print(f"阶段 4: 剩余分配 (目标 < 3) (剩余可用: {len(available_rb_slots)})")
        MAX_RBS_PER_LINK = 3  # 定义每个链路的最大 RB 数 (按 rb_id 计数)

        # 创建可以接收更多资源的活跃链路列表
        potential_links = []
        for v in active_vehicles:
            if len(V2I_allocation[v]) < MAX_RBS_PER_LINK:
                potential_links.append(('v2i', v))
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1 and len(V2U_allocation[v][u]) < MAX_RBS_PER_LINK:
                    potential_links.append(('v2u', v, u))

        random.shuffle(potential_links)
        link_idx = 0
        num_potential = len(potential_links)
        while available_rb_slots and potential_links:
            # 使用索引和模运算进行轮询，避免列表修改问题
            current_link_info = potential_links[link_idx % num_potential]
            link_type = current_link_info[0]

            # 检查此链路是否真的还可以分配 (可能在上一轮已满)
            can_allocate = False
            if link_type == 'v2i':
                v = current_link_info[1]
                if len(V2I_allocation[v]) < MAX_RBS_PER_LINK:
                    can_allocate = True
            else:  # 'v2u'
                v, u = current_link_info[1], current_link_info[2]
                if len(V2U_allocation[v][u]) < MAX_RBS_PER_LINK:
                    can_allocate = True

            if can_allocate and available_rb_slots:  # 再次检查 available_rb_slots
                allocated_slot = available_rb_slots.pop(0)
                used_rb_slots.add(allocated_slot)

                if link_type == 'v2i':
                    V2I_allocation[v].append(allocated_slot[1])  # *** 存储 rb_id ***
                else:
                    V2U_allocation[v][u].append(allocated_slot[1])  # *** 存储 rb_id ***

                # 不需要从 potential_links 中移除，下次轮询到时如果满了，can_allocate 会是 False

            link_idx += 1
            # 如果轮询了一整圈都没有可分配的或者资源没了，就退出
            if link_idx >= num_potential * 2 and not available_rb_slots:  # 简单退出条件
                break

        # ========== 结果验证与最终赋值 ==========
        # 传递 used_rb_slots 用于准确计数
        self._validate_allocation(V2I_allocation, V2U_allocation,
                                  v2u_connection_matrix, task_loads,
                                  total_rbs_slots, used_rb_slots)  # <--- 传递集合

        # === 按照用户要求赋值给 self.allocation_matrix ===
        self.allocation_matrix = [V2I_allocation, V2U_allocation]

        # 返回连接矩阵和实际分配的 *唯一* RB-Slot 数量
        return v2u_connection_matrix, len(used_rb_slots)

    def _mock_llm_output(self, high_load_vehicles, v2u_connection_matrix, task_loads):
        """Generates a plausible mock LLM output for testing."""
        output = {'V2I_allocation': [], 'V2U_allocation': []}
        mock_used_slots = set()
        available_slots = [(t, rb) for t in range(self.n_timeslots) for rb in range(self.n_RB)]
        random.shuffle(available_slots)

        for v in high_load_vehicles:
            # Mock V2I: try to allocate 2 slots
            v2i_rbs = []
            for _ in range(2):
                if available_slots:
                    slot = available_slots.pop(0)
                    if slot not in mock_used_slots:
                        v2i_rbs.append({'rb_id': slot[1], 'timeslot': slot[0]})
                        mock_used_slots.add(slot)
            if v2i_rbs:
                output['V2I_allocation'].append({'veh_id': v, 'RBs': v2i_rbs})

            # Mock V2U: try to allocate 2 slots per connected UAV
            for u in range(self.n_UAV):
                if v2u_connection_matrix[v, u] == 1:
                    v2u_rbs = []
                    for _ in range(2):
                        if available_slots:
                            slot = available_slots.pop(0)
                            if slot not in mock_used_slots:
                                v2u_rbs.append({'rb_id': slot[1], 'timeslot': slot[0]})
                                mock_used_slots.add(slot)
                    if v2u_rbs:
                        output['V2U_allocation'].append({'veh_id': v, 'uav_id': u, 'RBs': v2u_rbs})

        print(f"Mock LLM Output generated using {len(mock_used_slots)} slots.")
        return output

    def _validate_llm_output(self, llm_output, high_load_vehicles, v2u_connection_matrix):
        """验证大模型输出是否包含必要字段 and basic structure"""
        if not isinstance(llm_output, dict):
            print("错误：大模型返回非字典格式")
            return False

        required_keys = {'V2I_allocation', 'V2U_allocation'}
        if not required_keys.issubset(llm_output.keys()):
            print(f"错误：大模型返回缺少必要字段 (需要 {required_keys}, 得到 {llm_output.keys()})")
            return False

        # Check structure within allocations
        for alloc_list_key in ['V2I_allocation', 'V2U_allocation']:
            if not isinstance(llm_output[alloc_list_key], list):
                print(f"错误: llm_output['{alloc_list_key}'] 不是列表")
                return False
            for alloc in llm_output[alloc_list_key]:
                if not isinstance(alloc, dict) or 'veh_id' not in alloc or 'RBs' not in alloc:
                    print(f"错误: llm_output['{alloc_list_key}'] 中元素格式错误 (缺少 'veh_id'或'RBs')")
                    return False
                if not isinstance(alloc['RBs'], list):
                    print(f"错误: alloc['RBs'] 不是列表 (in {alloc_list_key})")
                    return False
                for rb in alloc['RBs']:
                    if not isinstance(rb, dict) or 'rb_id' not in rb or 'timeslot' not in rb:
                        print(f"错误: RBs 元素格式错误 (缺少 'rb_id'或'timeslot')")
                        return False
                    # Optional: Check value ranges
                    if not (0 <= rb['rb_id'] < self.n_RB and 0 <= rb['timeslot'] < self.n_timeslots):
                        print(f"警告: RB {rb} 超出有效范围")

        # Check if V2U allocations have uav_id
        for alloc in llm_output.get('V2U_allocation', []):
            if 'uav_id' not in alloc:
                print(f"错误: llm_output['V2U_allocation'] 中元素格式错误 (缺少 'uav_id')")
                return False

        # Optional: Check if at least some high-load vehicles are mentioned
        returned_vehicles = {a['veh_id'] for a in llm_output['V2I_allocation']} | \
                            {a['veh_id'] for a in llm_output['V2U_allocation']}
        if not any(v in returned_vehicles for v in high_load_vehicles) and high_load_vehicles:
            print("警告：大模型未返回任何指定高负载车辆的分配信息")
        elif high_load_vehicles and not all(v in returned_vehicles for v in high_load_vehicles):
            print(f"警告：大模型未返回所有高负载车辆分配 (需要 {high_load_vehicles}, 得到 {returned_vehicles})")

        return True

    def _validate_allocation(self, V2I_allocation, V2U_allocation,
                             v2u_connection_matrix, task_loads, total_rbs_slots, used_rbs_slots):
        """验证分配结果，计数基于(timeslot, rb_id) tuples."""
        # Calculate total allocated based on the length of the lists (which now store tuples)
        total_allocated_calc = sum(len(slots) for slots in V2I_allocation) + \
                               sum(len(slots) for v_alloc in V2U_allocation for slots in v_alloc)

        # Cross-check with the size of the tracking set (should be identical if logic is correct)
        total_allocated_set = len(used_rbs_slots)

        print(f"验证计数: 列表总长={total_allocated_calc}, used_set大小={total_allocated_set}")
        # Use the set size for the final report as it guarantees uniqueness
        final_total_allocated = total_allocated_set

        if total_allocated_calc != total_allocated_set:
            print(
                f"严重警告: 分配列表计数 ({total_allocated_calc}) 与 used_rbs_slots 集合计数 ({total_allocated_set}) 不匹配! 可能存在重复添加。")

        # Check total allocation against available resources
        if final_total_allocated > total_rbs_slots:
            print(f"严重错误: 分配的 RB-slots ({final_total_allocated}) 超出总数 ({total_rbs_slots})!")

        # Check zero load vehicles
        for v in range(self.n_Veh):
            if task_loads[v] == 0:
                if len(V2I_allocation[v]) != 0:
                    print(f"错误：零负载车辆 {v} 分配到 V2I 资源: {V2I_allocation[v]}")
                if any(len(slots) > 0 for slots in V2U_allocation[v]):
                    print(f"错误：零负载车辆 {v} 分配到 V2U 资源: {V2U_allocation[v]}")

        # Check non-zero load vehicles (Warning if targets not met)
        warning_count = 0
        for v in range(self.n_Veh):
            load = task_loads[v]
            if load > 0:
                # --- Minimum Allocation Check (Target: >= 1 slot if active) ---
                v2i_count = len(V2I_allocation[v])
                if v2i_count < 1:
                    warning_count += 1
                    print(f"警告：活跃车辆 {v} (负载 {load}) V2I 未分配基础资源 (分配了 {v2i_count})")

                # Check active V2U links
                for u in range(self.n_UAV):
                    if v2u_connection_matrix[v, u] == 1:
                        v2u_count = len(V2U_allocation[v][u])
                        if v2u_count < 1:
                            warning_count += 1
                            print(f"警告：活跃链路 {v}-{u} (负载 {load}) 未分配基础资源 (分配了 {v2u_count})")

                        # --- Load-Specific Target Check (Target: >= 2 slots only for High load) ---
                        if load == 2:  # Only High load now requires >= 2 slots
                            # Check V2I sufficiency for high load
                            if v2i_count < 2:
                                if v2i_count == 1:
                                    warning_count += 1
                                    print(f"警告：高负载车辆 {v} V2I 仅分配 {v2i_count} 个 RB-slots (目标 >= 2)")

                            # Check V2U sufficiency for high load on this specific link
                            if v2u_count < 2:
                                if v2u_count == 1:
                                    warning_count += 1
                                    print(f"警告：高负载链路 {v}-{u} 仅分配 {v2u_count} 个 RB-slots (目标 >= 2)")

        if warning_count > 0:
            print(f"共发现 {warning_count} 条分配可能未达预期目标警告（资源不足时可能发生）")
        else:
            print("所有活跃链路均满足最低分配要求 (>= 1)，且高负载链路分配检查完成。")

        # Final report using the reliable count from the set
        print(f"资源分配验证完成！总计分配：{final_total_allocated}/{total_rbs_slots} RB-slots")

    def prepare_prompt1_data(self, v2u_connection_matrix, task_loads):
        # 直接使用传入的 V2U 连接矩阵
        v2i_fast_fading = self.v2i_channel.FastFading  # 形状: (50, 55)
        v2u_fast_fading = self.v2u_channel.FastFading  # 形状: (50, 5, 55)

        # 提取负载为2的车辆
        high_load_vehicles = np.where(task_loads == 2)[0]
        num_veh_load2 = len(high_load_vehicles)

        # 检查是否存在负载为2的车辆，如果不存在则跳过
        if num_veh_load2 == 0:
            print(f"Frame {self.timestep}: No vehicles with load 2 found, skipping prompt1 data preparation.")
            return {}  # 返回空字典表示跳过

        # 提取 V2I 快衰落（仅负载为2的车辆）
        v2i_fast_fading_load2 = v2i_fast_fading[high_load_vehicles, :]  # 形状: (num_veh_load2, 55)

        # 提取 V2U 链路（仅负载为2的车辆），并转换为 Python 原生类型
        v2u_links_load2 = [[int(v), int(u)] for v in high_load_vehicles for u in range(self.n_UAV)
                           if v2u_connection_matrix[v, u] == 1]
        num_v2u_load2 = len(v2u_links_load2)
        print('num_v2u_load2', num_v2u_load2)

        # 压缩 V2U 快衰落（仅负载为2的车辆）
        v2u_fast_fading_load2 = np.zeros((num_v2u_load2, self.n_RB))
        for idx, (v, u) in enumerate(v2u_links_load2):
            v2u_fast_fading_load2[idx] = v2u_fast_fading[v, u]

        # 格式化输入数据，添加负载为2的车辆编号
        prompt1_input = {
            'high_load_vehicles': high_load_vehicles.tolist(),  # 添加负载为2的车辆编号
            'v2i_fast_fading': np.round(v2i_fast_fading_load2, 4).tolist(),
            'v2u_links': v2u_links_load2,
            'v2u_fast_fading': np.round(v2u_fast_fading_load2, 4).tolist()
        }

        # 创建 prompt_1_input 文件夹（如果不存在）
        output_dir = "prompt_1_input"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 保存到指定路径
        file_path = os.path.join(output_dir, f'prompt1_input_frame_{self.timestep}.json')
        with open(file_path, 'w') as f:
            json.dump(prompt1_input, f, indent=4)  # 保留格式化输出

        return prompt1_input

    def prepare_prompt2_data(self, veh_positions, uav_positions, task_loads, V2I_allocation, V2U_allocation):
        # 获取 V2U 连接矩阵和快衰落数据
        v2u_connection_matrix = self.get_v2u_connection_matrix(veh_positions, uav_positions, task_loads)
        v2i_fast_fading = self.v2i_channel.V2I_channels_with_fastfading  # 形状: (50, 55)
        path_loss_broadcasted = self.v2u_channel.PathLoss[:, :, np.newaxis]  # 形状: (50, 5, 1)
        v2u_fast_fading = self.v2u_channel.FastFading + path_loss_broadcasted  # 形状: (50, 5, 55)
        n_V2I = self.n_Veh

        # 将NumPy数组转换为Python原生类型
        v2u_connection_matrix = v2u_connection_matrix.tolist() if hasattr(v2u_connection_matrix,
                                                                          'tolist') else v2u_connection_matrix
        task_loads = task_loads.tolist() if hasattr(task_loads, 'tolist') else task_loads

        # 生成V2U链路列表
        v2u_links = [(int(v), int(u)) for v in range(self.n_Veh) for u in range(self.n_UAV)
                     if v2u_connection_matrix[v][u] == 1]
        n_V2U = len(v2u_links)

        # 计算每条链路的带宽和平均信道衰落
        link_data = []

        # V2I 链路（前50条）
        for v in range(n_V2I):
            rbs = V2I_allocation[v]  # List[int]，已分配的RB编号
            bandwidth = len(rbs) * 180  # 带宽 (kHz)
            if rbs:
                # 确保所有值都是Python原生类型
                avg_fading = float(np.mean([v2i_fast_fading[v, rb] for rb in rbs]))  # 平均衰落 (dB)
            else:
                avg_fading = 0.0  # 未分配RB时设为0（根据实际情况调整）
            load = float(task_loads[v]) if hasattr(task_loads[v], 'tolist') else float(task_loads[v])  # 车辆负载
            link_data.append([float(bandwidth), float(np.round(avg_fading, 4)), float(load)])

        # V2U 链路（后续条目）
        for v, u in v2u_links:
            rbs = V2U_allocation[v][u]  # List[int]，已分配的RB编号
            bandwidth = len(rbs) * 180  # 带宽 (kHz)
            if rbs:
                avg_fading = float(np.mean([v2u_fast_fading[v, u, rb] for rb in rbs]))  # 平均衰落 (dB)
            else:
                avg_fading = 0.0  # 未分配RB时设为0（根据实际情况调整）
            load = float(task_loads[v]) if hasattr(task_loads[v], 'tolist') else float(task_loads[v])  # 车辆负载
            link_data.append([float(bandwidth), float(np.round(avg_fading, 4)), float(load)])

        # 格式化输入数据
        prompt2_input = {
            'v2u_links': v2u_links,
            'link_data': link_data
        }

        # 创建 prompt_2_input 文件夹（如果不存在）
        output_dir = "prompt_2_input"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 保存到指定路径
        file_path = os.path.join(output_dir, f'prompt2_input_frame_{self.timestep}.json')

        # 自定义JSON编码器处理NumPy数据类型
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                                    np.int16, np.int32, np.int64, np.uint8,
                                    np.uint16, np.uint32, np.uint64)):
                    return int(obj)
                elif isinstance(obj, (np.float_, np.float16, np.float32,
                                      np.float64)):
                    return float(obj)
                elif isinstance(obj, (np.ndarray,)):
                    return obj.tolist()
                return json.JSONEncoder.default(self, obj)

        with open(file_path, 'w') as f:
            json.dump(prompt2_input, f, indent=4, cls=NumpyEncoder)  # 使用自定义编码器

        return prompt2_input

    def plot_static_simulation(self, task_loads, new_veh_positions, current_uav_positions):
        """使用提供的运行时数据绘制静态仿真快照，并保存到 prompt_image 文件夹"""
        # 设置字体以正确渲染（英文无需特殊字体，但保留兼容性）
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用 SimHei 字体支持中文兼容
        plt.rcParams['axes.unicode_minus'] = False  # 修复负号显示问题

        # 提取无人机位置数据
        x_prev = current_uav_positions[:, 0]
        y_prev = current_uav_positions[:, 1]
        z_prev = current_uav_positions[:, 2]
        theta_n = mt.radians(42.44)
        R_prev = (z_prev * mt.tan(theta_n)) ** 2  # 计算无人机覆盖半径的平方

        # 初始化绘图
        plt.figure(figsize=(12, 12))
        ax = plt.gca()
        sim = self.traffic_sim

        # 绘制道路网格（最底层，zorder=1）
        grid_size = 5
        cell_size = sim.width / grid_size
        for lane in sim.up_lanes:
            ax.plot([lane, lane], [0, sim.height], color='gray', linestyle='--', zorder=1)
            ax.plot([lane - sim.half_lane_width, lane - sim.half_lane_width], [0, sim.height], color='blue', zorder=1)
            ax.plot([lane + sim.half_lane_width, lane + sim.half_lane_width], [0, sim.height], color='blue', zorder=1)
        for lane in sim.down_lanes:
            ax.plot([lane, lane], [0, sim.height], color='gray', linestyle='--', zorder=1)
            ax.plot([lane - sim.half_lane_width, lane - sim.half_lane_width], [0, sim.height], color='red', zorder=1)
            ax.plot([lane + sim.half_lane_width, lane + sim.half_lane_width], [0, sim.height], color='red', zorder=1)
        for lane in sim.left_lanes:
            ax.plot([0, sim.width], [lane, lane], color='gray', linestyle='--', zorder=1)
            ax.plot([0, sim.width], [lane - sim.half_lane_width, lane - sim.half_lane_width], color='green', zorder=1)
            ax.plot([0, sim.width], [lane + sim.half_lane_width, lane + sim.half_lane_width], color='green', zorder=1)
        for lane in sim.right_lanes:
            ax.plot([0, sim.width], [lane, lane], color='gray', linestyle='--', zorder=1)
            ax.plot([0, sim.width], [lane - sim.half_lane_width, lane - sim.half_lane_width], color='orange', zorder=1)
            ax.plot([0, sim.width], [lane + sim.half_lane_width, lane + sim.half_lane_width], color='orange', zorder=1)
        ax.plot([0, 0], [0, sim.height], color='black', zorder=1)
        ax.plot([sim.width, sim.width], [0, sim.height], color='black', zorder=1)
        ax.plot([0, sim.width], [0, 0], color='black', zorder=1)
        ax.plot([0, sim.width], [sim.height, sim.height], color='black', zorder=1)
        ax.plot([0, sim.width], [110, 110], color='black', zorder=1)
        ax.plot([0, sim.width], [190, 190], color='black', zorder=1)
        ax.plot([110, 110], [0, sim.height], color='black', zorder=1)
        ax.plot([190, 190], [0, sim.height], color='black', zorder=1)

        # 绘制车辆位置（第二层，zorder=2）
        max_load = np.max(task_loads) if np.max(task_loads) > 0 else 1
        colors = []
        for i, pos in enumerate(new_veh_positions):
            load_normalized = task_loads[i] / max_load  # 规范化任务负载
            covered = self.is_vehicle_covered(pos, current_uav_positions, R_prev)
            if covered:
                # 被覆盖的车辆：浅蓝到深蓝
                r = 0.5 * (1 - load_normalized)
                g = 0.5 * (1 - load_normalized)
                b = 1.0
            else:
                # 未被覆盖的车辆：浅粉到鲜红
                r = 1.0
                g = 0.5 * (1 - load_normalized)
                b = 0.5 * (1 - load_normalized)
            colors.append((r, g, b))
        ax.scatter(new_veh_positions[:, 0], new_veh_positions[:, 1], s=50, c=colors, edgecolors='k',
                   label='Vehicles', zorder=2)

        # 绘制无人机位置并标注编号（第三层，zorder=3）
        ax.scatter(current_uav_positions[:, 0], current_uav_positions[:, 1], c='black', s=100, marker='o',
                   edgecolors='k', label='UAVs', zorder=3)
        for i, (x, y) in enumerate(zip(current_uav_positions[:, 0], current_uav_positions[:, 1])):
            ax.text(x + 5, y + 5, f'{i}', fontsize=10, color='black', zorder=3)

        # 绘制无人机覆盖范围（第四层，zorder=4）
        for i in range(len(current_uav_positions)):
            radius = np.sqrt(R_prev[i])  # 从平方半径转换为半径
            circle = plt.Circle((current_uav_positions[i, 0], current_uav_positions[i, 1]), radius,
                                color='gray', alpha=0.5, label='UAV Coverage' if i == 0 else None, zorder=4)
            ax.add_patch(circle)

        # 绘制无人机可移动范围（最上层，zorder=5）
        for i in range(len(current_uav_positions)):
            movable_circle = plt.Circle((current_uav_positions[i, 0], current_uav_positions[i, 1]), 15,
                                        color='purple', alpha=0.3, linestyle='-', fill=True,
                                        label='UAV Movable Range' if i == 0 else None, zorder=5)
            ax.add_patch(movable_circle)

        # 设置绘图属性
        ax.set_xlim(0, sim.width)
        ax.set_ylim(0, sim.height)
        ax.set_aspect('equal')
        ax.set_title("Static Traffic Simulation Snapshot\n(Red:↓ South, Blue:↑ North, Green:← West, Orange:→ East)")
        ax.legend(loc='upper right')

        # 如果 prompt_image 文件夹不存在，则创建
        output_dir = "prompt_image"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 将图片保存到 prompt_image 文件夹f'prompt2_input_frame_{self.timestep}.json'.json'
        output_path = os.path.join(output_dir, f'snapshot_iter{self.timestep}.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"图片已保存到: {output_path}")

        # # # 显示绘图
        # plt.show()
        plt.close()

    def is_vehicle_covered(self, veh_pos, uav_positions, R_prev):
        """检查车辆是否在任意无人机的覆盖范围内"""
        for i, uav_pos in enumerate(uav_positions):
            radius = np.sqrt(R_prev[i])  # 从平方半径转换为半径
            distance = np.sqrt((veh_pos[0] - uav_pos[0]) ** 2 + (veh_pos[1] - uav_pos[1]) ** 2)
            if distance <= radius:
                return True
        return False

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

    def use_maddpg(self, task_load, V2I_rates, V2U_rates, V2U_matrix, P_v2i, P_v2u):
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

        # 使用 MADDPG 的 Actor 生成动作
        allocation_ratios = self.maddpg_inference.get_actions(states, V2U_matrix)
        self.last_actions = allocation_ratios
        return allocation_ratios

    def update_vehicle_density(self, veh_positions, grid_size=20, sim_width=300, sim_height=300):
        """
        计算并更新仿真环境中 20×20 网格的车辆密度矩阵，存储在 self 中。

        参数：
        - veh_positions: 车辆位置数组，shape=(n_Veh, 2)，每行是 [x, y]
        - grid_size: 网格大小，默认为20（20×20网格）
        - sim_width: 仿真环境宽度，默认为300m
        - sim_height: 仿真环境高度，默认为300m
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

        # 归一化密度矩阵（基于总车辆数）
        total_vehicles = len(veh_positions)
        if total_vehicles > 0:
            density_matrix = density_matrix / 3

        # 存储到 self 中
        self.density_matrix = density_matrix

    def get_uav_state(self, uav_positions, veh_positions=None,
                      sim_width=300, sim_height=300, z_min=50, z_max=100):
        """
        状态生成函数（坐标版）：与MADQN_new.py训练一致
        每个无人机的状态包含：
        - 所有车辆的归一化坐标 (n_Veh * 2: [x1,y1,x2,y2,...])
        - 当前无人机自身的归一化坐标 (3: [x,y,z])
        - 其他无人机的归一化坐标 ((n_UAV-1) * 3)

        最终维度：2*n_Veh + 3 + 3*(n_UAV-1) = 2*50 + 3 + 12 = 115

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
        - control_inputs: 字典，包含每个无人机的 (angle, speed, altitude_change)。
        """
        # 获取当前无人机位置
        current_uav_positions = np.array(list(self.uav_fleet.get_all_positions().values()))
        new_uav_positions = current_uav_positions.copy()
        control_inputs = {}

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

            new_uav_positions[i] = [new_x, new_y, new_z]

            # 计算控制输入
            angle = mt.atan2(dy, dx)
            speed = mt.sqrt(dx ** 2 + dy ** 2) / self.delta_t
            altitude_change = dz
            control_inputs[f"UAV_{i}"] = (angle, speed, altitude_change)

        return new_uav_positions, control_inputs

    def calculate_uav_flight_energy(self, uav_positions_prev, uav_positions_curr, dt=1.0):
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
            v_xy = mt.sqrt(dx**2 + dy**2) / dt
            v_z = dz / dt
            
            # 计算瞬时功率 (W)
            P_instant = calculate_real_flight_power(v_xy, v_z)
            
            # 计算能耗 (J) = 功率 * 时间
            E = P_instant * dt
            energies.append(E)
        
        return energies

    def calculate_delay_and_energy(self, V2U_matrix, V2I_rates, V2U_rates, task_load, power, maddpg,
                                   P_v2u_dBm=15, P_v2i_dBm=23, f_local=0.5e9, f_uav=5e9, f_bs=9e9,
                                   cycles_per_bit=1000, k=1e-27, seed=42, local_load_limit=0.5):
        """计算所有车辆的总时延和总能耗，使用 TaskAllocationOptimizer 优化任务分配比例"""
        n_Veh, n_UAV = V2U_matrix.shape
        P_v2u = power[:, 1]
        P_v2i = power[:, 0]
        if maddpg:
            allocation_ratios = self.use_maddpg(task_load, V2I_rates, V2U_rates, V2U_matrix, P_v2i, P_v2u)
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
        else:
            # 初始化累积平均所需的变量（在类初始化时只需定义一次）
            if not hasattr(self, 'v2i_queue_sums'):
                self.v2i_queue_sums = {0.5: 0, 1: 0, 2: 0}  # 每种负载的V2I队列时间总和
                self.v2u_queue_sums = {0.5: 0, 1: 0, 2: 0}  # 每种负载的V2U队列时间总和
                self.v2i_queue_counts = {0.5: 0, 1: 0, 2: 0}  # 每种负载的V2I车辆计数
                self.v2u_queue_counts = {0.5: 0, 1: 0, 2: 0}  # 每种负载的V2U车辆计数
            # 计算每种负载的累积平均队列时间
            v2i_avg_by_load = {}
            v2u_avg_by_load = {}
            for load in [0.5, 1, 2]:
                v2i_avg_by_load[load] = (self.v2i_queue_sums[load] / self.v2i_queue_counts[load]
                                            if self.v2i_queue_counts[load] > 0 else 0.20)  # 默认值0.20
                v2u_avg_by_load[load] = (self.v2u_queue_sums[load] / self.v2u_queue_counts[load]
                                            if self.v2u_queue_counts[load] > 0 else 0.20)  # 默认值0.20
            # 根据task_load生成队列时延数组
            self.Qi = np.zeros(n_Veh)
            self.Qu = np.zeros(n_Veh)
            for i in range(n_Veh):
                load = task_load[i]
                if load > 0:
                    self.Qi[i] = v2i_avg_by_load[load]
                    self.Qu[i] = v2u_avg_by_load[load]
                else:
                    self.Qi[i] = 0  # 负载为0的车辆使用0
                    self.Qu[i] = 0  # 负载为0的车辆使用0
            # 使用 TaskAllocationOptimizer 优化任务分配比例
            optimizer = TaskAllocationOptimizer(
                D=task_load, V2U=V2U_matrix, Ru=V2U_rates, Ri=V2I_rates,
                Qi=self.Qi, Qu=self.Qu, Pv2u=P_v2u, Pv2i=P_v2i, c=cycles_per_bit,
                fm=f_local, fu=f_uav, fi=f_bs, delta_t=self.delta_t, kappa=k
            )
            result = optimizer.solve()

            # 获取优化后的分配比例
            local_ratio = result['gamma_l']
            v2i_ratio = result['gamma_i']
            v2u_ratio = result['gamma_u'].sum(axis=1)
            v2u_ratios_per_uav = result['gamma_u']

            # 计算负载（单位：Mb）
            local_load = task_load * local_ratio
            v2i_load = task_load * v2i_ratio
            v2u_load = task_load * v2u_ratio
            v2u_load_per_uav = task_load[:, np.newaxis] * v2u_ratios_per_uav

        # 计算传输时间（单位：s)
        v2i_trans_time = v2i_load / V2I_rates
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

        if not maddpg:
            # 修改平均队列时间计算部分
            # 按负载分类更新累积队列时间和计数
            for i in range(n_Veh):
                load = task_load[i]
                if load > 0:  # 只考虑非零负载的车辆
                    # V2I 队列时间
                    if v2i_queue_time[i] > 0:
                        self.v2i_queue_sums[load] += v2i_queue_time[i]
                        self.v2i_queue_counts[load] += 1

                    # V2U 队列时间（取每辆车的最大值）
                    max_v2u_queue = np.max(v2u_queue_time[i])
                    if max_v2u_queue > 0:
                        self.v2u_queue_sums[load] += max_v2u_queue
                        self.v2u_queue_counts[load] += 1



            # 更新上一次的队列时间（保持不变）
            self.last_v2i_queue_time = v2i_queue_time.copy()
            self.last_v2u_queue_time = v2u_queue_time.copy()

        # 后续计算保持不变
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

        # 计算能耗 = 本地计算能耗 + UAV计算能耗 + BS计算能耗
        per_vehicle_comp_energy = local_comp_energy + v2u_comp_energy + v2i_comp_energy

        # 传输能耗 = V2I传输能耗 + V2U传输能耗
        per_vehicle_trans_energy = v2i_trans_energy + v2u_trans_energy

        total_delay = np.sum(per_vehicle_delay)
        total_energy = np.sum(per_vehicle_energy)

        return total_delay, total_energy, per_vehicle_delay, per_vehicle_energy, per_vehicle_comp_energy, per_vehicle_trans_energy

    def run_simulation(self, n_iterations=20, total_load=30, use_llm=False, maddpg=False, MADQN=False, use_lvm=False, use_drl_allocation=False, log_file="simulation_data_with_LAM.json",
                       input_log_file="input_data.json", txt_log_file="simulation_log.txt",
                       max_retries=5):
        """运行仿真循环并保存数据到文件，同时保存calculate_delay_and_energy的输入数据"""
        # 初始化数据存储
        simulation_data = []
        input_data = []  # 用于保存输入数据
        # 清空之前的 TXT 文件（如果需要覆盖而不是追加，可以改为 'w' 模式）
        open(txt_log_file, 'w', encoding='utf-8').close()
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump([], f)  # 初始化空列表

        # 获取初始位置
        task_loads = self.assign_task_loads(self.n_Veh, total_load=total_load, min_loaded_vehs=30)  # 确保任务负载已更新
        veh_positions, uav_positions, delta_distance = self.update_positions(task_loads, MADQN, use_lvm, 0)
        self.update_channels(veh_positions, uav_positions, delta_distance)
        if MADQN:
            self.update_vehicle_density(veh_positions)
        
        # 保存前一帧的 UAV 位置用于飞行能耗计算
        uav_positions_prev = np.array(uav_positions).copy()

        # 运行指定次数的循环
        for frame in range(n_iterations):
            print(f"Running iteration {frame + 1}/{n_iterations}")
            retry_count = 0
            success = False
            task_loads = self.assign_task_loads(self.n_Veh, total_load=total_load, min_loaded_vehs=30)  # 确保任务负载已更新
            # 更新位置和信道
            veh_positions, uav_positions, delta_distance = self.update_positions(task_loads, MADQN, use_lvm, frame)
            self.update_channels(veh_positions, uav_positions, delta_distance)
            
            # 计算无人机飞行能耗
            uav_flight_energies = self.calculate_uav_flight_energy(uav_positions_prev, uav_positions, dt=self.delta_t)
            uav_positions_prev = np.array(uav_positions).copy()  # 更新为当前位置


            while not success and retry_count < max_retries:
                try:
                    if use_drl_allocation:
                        # --- DRL Resource Allocation Logic ---
                        if self.drl_agent is None:
                            self.drl_agent = ResourceDRLAgent(self.n_Veh, device='cuda' if torch.cuda.is_available() else 'cpu')
                            # Try to load pre-trained model if exists
                            model_path = "models_drl_resource/drl_agent_4000.pth" # Default to a checkpoint
                            if os.path.exists(model_path):
                                self.drl_agent.load(model_path)
                            else:
                                print("Warning: No DRL model found. Running with initial weights.")

                        # 1. State Construction
                        v2i_abs = self.v2i_channel.V2I_channels_abs
                        v2u_pathloss = self.v2u_channel.PathLoss
                        v2u_channel_state = np.zeros(self.n_Veh)
                        v2u_conn = self.get_v2u_connection_matrix(veh_positions, uav_positions, task_loads) # Re-calc to be sure
                        
                        for v in range(self.n_Veh):
                            connected = np.where(v2u_conn[v] == 1)[0]
                            if len(connected) > 0:
                                v2u_channel_state[v] = np.min(v2u_pathloss[v, connected])
                            else:
                                v2u_channel_state[v] = 200

                        state = self.drl_agent.get_state_from_data(task_loads, v2i_abs, v2u_channel_state, v2u_conn)

                        # 2. Action
                        action = self.drl_agent.select_action(state, add_noise=False)

                        # 3. Execution
                        v2i_fast = self.v2i_channel.FastFading
                        v2u_fast = self.v2u_channel.FastFading
                        allocation_matrix, Power, detailed_alloc = allocate_resources_from_action(
                            action, task_loads, v2u_conn, v2i_fast, v2u_fast
                        )
                        self.detailed_allocation = detailed_alloc
                        
                        # Set State
                        self.allocation_matrix = allocation_matrix
                        v2u_connection_matrix = v2u_conn # Used for logging

                        # Set Power
                        power_dBm = 10 * np.log10(Power * 1000)
                        self.v2i_channel.set_power(power_dBm[:, 0])
                        self.v2u_channel.set_power(power_dBm[:, 1])

                    else:
                        # --- Original Logic (LLM / MADDPG / Rule-based) ---
                        # 分配资源和计算速率
                        v2u_connection_matrix, n_V2U = self.allocate_RBs(veh_positions, uav_positions, task_loads, use_llm=use_llm)
                        prompt2_input = self.prepare_prompt2_data(veh_positions, uav_positions, task_loads,
                                                                  self.allocation_matrix[0], self.allocation_matrix[1])
                        Pv2u = 10 ** (15 / 10) / 1000
                        Pv2i = 10 ** (23 / 10) / 1000
                        Power = np.zeros((self.n_Veh, 2))
                        Power[:, 0] = Pv2i
                        Power[:, 1] = Pv2u
                        if use_llm:
                            _, Power = self.LAM.allocate_power(prompt2_input)
                            self.v2i_channel.set_power(Power[:, 0])  # ✅ 每车独立V2I功率
                            self.v2u_channel.set_power(Power[:, 1])  # ✅ 每车独立V2U功率
                        else:
                            if maddpg:
                                pass
                                # P_v2i, P_v2u = self.get_power(v2u_connection_matrix)
                                # self.v2i_channel.set_power(P_v2i)  # ✅ 每车独立V2I功率
                                # self.v2u_channel.set_power(P_v2u)  # ✅ 每车独立V2U功率
                                # Power = np.column_stack((P_v2i, P_v2u))  # 构造二维数组，形状为 (n_Veh, 2)

                    V2I_rates, V2U_rates = self.calculate_rates()
                    V2I_rates = np.where(V2I_rates > 0, V2I_rates, 1e-10)  # 避免除零
                    V2U_rates = np.where(V2U_rates > 0, V2U_rates, 1e-10)  # 避免除零

                    # 保存 calculate_delay_and_energy 的输入数据
                    frame_input_data = {
                        "frame": frame,
                        "v2u_connection_matrix": v2u_connection_matrix.tolist(),
                        "V2I_rates": V2I_rates.tolist(),
                        "V2U_rates": V2U_rates.tolist(),
                        "task_loads": task_loads.tolist()
                    }
                    input_data.append(frame_input_data)
                    # 保存输入数据到单独的JSON文件
                    with open(input_log_file, 'w', encoding='utf-8') as f:
                        json.dump(input_data, f, ensure_ascii=False, indent=2)

                    # 计算时延和能耗
                    total_delay, total_energy, per_vehicle_delay, per_vehicle_energy, per_vehicle_comp_energy, per_vehicle_trans_energy = self.calculate_delay_and_energy(
                        v2u_connection_matrix, V2I_rates, V2U_rates, task_loads, Power, maddpg
                    )

                    success = True  # 如果成功执行到这里，标记为成功
                    # 将线性功率转换为 dBm
                    Power_dBm = 10 * np.log10(Power * 1000)  # 转换为 dBm，假设功率单位为瓦特
                    # 存储每帧的关键数据
                    frame_data = {
                        "frame": frame,
                        "veh_positions": veh_positions.tolist(),
                        "uav_positions": uav_positions.tolist(),
                        "task_loads": task_loads.tolist(),
                        "v2u_connection_matrix": v2u_connection_matrix.tolist(),
                        "V2I_rates": V2I_rates.tolist(),
                        "V2U_rates": V2U_rates.tolist(),
                        "power_matrix": {
                            "V2I_power_dBm": Power_dBm[:, 0].tolist(),  # 第0维保存 V2I 功率
                            "V2U_power_dBm": Power_dBm[:, 1].tolist()  # 第1维保存 V2U 功率
                        },
                        "per_vehicle_delay": per_vehicle_delay.tolist(),
                        "per_vehicle_energy": per_vehicle_energy.tolist(),
                        "per_vehicle_comp_energy": per_vehicle_comp_energy.tolist(),
                        "per_vehicle_trans_energy": per_vehicle_trans_energy.tolist(),
                        "total_delay": float(total_delay),
                        "total_energy": float(total_energy),
                        "uav_flight_energies": uav_flight_energies,  # 每架无人机的飞行能耗 (J)
                        "total_uav_flight_energy": float(sum(uav_flight_energies)),  # 所有无人机的总飞行能耗 (J)
                        "uav_radii": self.uav_fleet.get_all_coverage_radii(),
                        # Channel States for Offline Optimization
                        "v2i_abs": self.v2i_channel.V2I_channels_abs.tolist(),
                        "v2i_fast_fading": self.v2i_channel.FastFading.tolist(),
                        "v2u_pathloss": self.v2u_channel.PathLoss.tolist(),
                        "v2u_fast_fading": self.v2u_channel.FastFading.tolist(),
                        "detailed_allocation": getattr(self, "detailed_allocation", None),
                        "Qi": getattr(self, "Qi", np.zeros(self.n_Veh)).tolist(),
                        "Qu": getattr(self, "Qu", np.zeros(self.n_Veh)).tolist()
                    }
                    simulation_data.append(frame_data)

                    # 3. 增量写入文件
                    with open(log_file, 'r+', encoding='utf-8') as f:
                        try:
                            existing_data = json.load(f)  # 读取现有数据
                        except json.JSONDecodeError:
                            existing_data = []

                        existing_data.append(frame_data)  # 追加新数据
                        f.seek(0)  # 回到文件开头
                        json.dump(existing_data, f, indent=2)
                        f.truncate()  # 确保文件不会残留旧内容

                    print(f"Frame {frame} appended to {log_file}")
                    # 保存详细数据到 TXT 文件
                    self.save_frame_details_to_txt(
                        frame, veh_positions, uav_positions, v2u_connection_matrix,
                        V2I_rates, V2U_rates, task_loads, total_delay, total_energy,
                        per_vehicle_delay, per_vehicle_energy, filename=txt_log_file
                    )

                except ValueError as e:
                    retry_count += 1
                    print(f"Optimization failed (attempt {retry_count}/{max_retries}): {str(e)}")
                    if retry_count >= max_retries:
                        print("Max retries reached. Proceeding to next frame.")
                        # 可以选择记录失败帧或跳过
                        break
                    # 继续循环，重新尝试

        # 保存仿真数据到JSON文件
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(simulation_data, f, ensure_ascii=False, indent=2)

        print(f"Simulation completed. Data saved to {log_file}")
        print(f"Input data for calculate_delay_and_energy saved to {input_log_file}")
        return simulation_data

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
        # 保存为 GIF
        writer = PillowWriter(fps=5)
        ani.save('traffic_simulation_high_res.gif', writer=writer, dpi=300)
        plt.show()
        return ani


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
            f.write(f"任务负载 (Mb): {task_loads[:50].tolist()}\n")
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


if __name__ == "__main__":
    # 设置随机种子确保可复现性
    set_seed(42)
    
    n_Veh = 50
    n_UAV = 5
    n_RB = 55
    total_load = 30 #[30, 35, 40, 45, 50]
    use_llm = False   # 确定功率和资源分配，当使用MADDPG时需要选择False
    maddpg = False  # 确定功率和任务分配比例，当使用llm时需要False
    MADQN = False  # 确定移动轨迹, [MODIFIED] Enabled MADQN
    use_lvm = False  # 确定移动轨迹
    use_drl_allocation = True # [NEW] 确定资源分配 (CVX+DRL+LP)
    # 重复功能请勿同时选择True， 全False默认使用CVX确定轨迹，随机分配资源，LP实现任务分配
    manager = ChannelManager(n_Veh, n_UAV, n_RB, maddpg=maddpg, MADQN=MADQN, use_lvm=use_lvm)

    # 定义基础文件夹路径
    base_dir = "simulated_data"
    logdir = None

    # 确保 simulated_data 文件夹存在，如果不存在则创建
    os.makedirs(base_dir, exist_ok=True)

    # 构造完整的文件路径
    logdir1 = os.path.join(base_dir, f'simulation_data_with_LAM_{total_load}.json')
    logdir2 = os.path.join(base_dir, f'simulation_data_{total_load}.json')
    logdir3 = os.path.join(base_dir, f'simulation_data_MADRL_{total_load}.json')
    logdir4 = os.path.join(base_dir, f'simulation_data_maddpg_{total_load}.json')
    logdir5 = os.path.join(base_dir, f'simulation_data_MADQN_{total_load}.json')
    logdir6 = os.path.join(base_dir, f'simulation_data_lvm_{total_load}.json')
    logdir7 = os.path.join(base_dir, f'simulation_data_cvx2_{total_load}.json')
    logdir8 = os.path.join(base_dir, f'simulation_data_cvx_drl_resource_{total_load}.json')

    # 逻辑整理：
    # 资源分配: 均使用 use_drl_allocation = True (use_llm = False)
    # 位置优化: MADQN, LVM, CVX (Default)
    # 任务分配: MADDPG, LP (Default)
    
    if use_drl_allocation:
        if MADQN:
            if maddpg:
                # 1. MADQN + MADDPG
                logdir = logdir3 
            else:
                # 2. MADQN + LP
                logdir = logdir5 
        elif use_lvm:
            if maddpg:
                # 3. LVM + MADDPG (Define new if needed, or use specific name)
                logdir = os.path.join(base_dir, f'simulation_data_lvm_maddpg_{total_load}.json')
            else:
                # 4. LVM + LP
                logdir = logdir6 
        else: # CVX (Default Position)
            if maddpg:
                # 5. CVX + MADDPG
                logdir = logdir4 
            else:
                # 6. CVX + LP
                logdir = logdir8 
    else:
        # Fallback for non-DRL cases (Legacy)
        if not maddpg and not MADQN and not use_lvm:
             logdir = logdir2
        else:
             logdir = logdir2 # Default fallback

    # 运行仿真并保存数据
    simulation_data = manager.run_simulation(n_iterations=20, total_load=total_load, use_llm=use_llm, maddpg=maddpg,
                                             MADQN=MADQN, use_lvm=use_lvm, use_drl_allocation=use_drl_allocation, log_file=logdir)

    # 可视化数据
    manager.visualize_from_file(log_file=logdir)
