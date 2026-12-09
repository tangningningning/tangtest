import numpy as np
import math as mt
import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation



# 根据文档和给定参数定义常数
a = 9.61  # 环境参数ω_a
b = 0.16  # 环境参数ω_b
eta_los = 1  # LoS额外路径损耗 (dB)
eta_nlos = 20  # NLoS额外路径损耗 (dB)
A = eta_los - eta_nlos  # 路径损耗差值
B = 10  # 带宽 (MHz)
Power = 15  # 发射功率 (dBm)
f_v = 2.4e9  # V2U载波频率 (Hz)
V_c = 3e8  # 光速 (m/s)



class UAV_mobile_model(object):
    def __init__(self, initial_pos, delta_t):
        """
        UAV移动模型类

        Parameters:
            initial_pos (tuple): 初始位置 (x0, y0, z0)
            max_h_speed (float): 最大水平飞行速度 (m/s)
            max_v_speed (float): 最大垂直飞行速度 (m/s)
            theta_n (float): 最大仰角 (弧度)
            delta_t (float): 时隙长度 (秒)
            scene_bounds (tuple): 场景边界 (x_min, x_max, y_min, y_max)
            height_bounds (tuple): 高度限制 (z_min, z_max)
        """
        scene_bounds = (0, 300, 0, 300)  # x_min, x_max, y_min, y_max
        height_bounds = (50, 100)
        max_h_speed = 15  # 最大水平速度15m/s
        max_v_speed = 10  # 最大升降速度10m/s
        theta_n = mt.radians(42.44)  # 42.44度仰角
        # 初始化位置和速度参数
        self.x, self.y, self.z = initial_pos
        self.v_h = 0.0  # 当前水平速度大小
        self.phi = 0.0  # 水平面飞行方向角（与x轴夹角）
        self.v_v = 0.0  # 当前垂直速度大小

        # 系统参数
        self.max_h_speed = max_h_speed
        self.max_v_speed = max_v_speed
        self.theta_n = theta_n
        self.delta_t = delta_t

        # 场景约束
        self.x_min, self.x_max, self.y_min, self.y_max = scene_bounds
        self.z_min, self.z_max = height_bounds

        # 覆盖半径计算
        self.R = self.z * mt.tan(theta_n)

    def update_position(self, new_phi, new_v_h, new_v_v):
        """
        更新无人机位置，同时校验物理约束

        Parameters:
            new_phi (float): 新的水平方向角（弧度）
            new_v_h (float): 新的水平速度大小
            new_v_v (float): 新的垂直速度大小
        """
        # 校验速度约束
        new_v_h = np.clip(new_v_h, 0, self.max_h_speed)
        new_v_v = np.clip(new_v_v, -self.max_v_speed, self.max_v_speed)  # 允许下降

        # 计算水平位移分量
        delta_x = new_v_h * mt.cos(new_phi) * self.delta_t
        delta_y = new_v_h * mt.sin(new_phi) * self.delta_t
        delta_z = new_v_v * self.delta_t

        # 计算新位置
        new_x = self.x + delta_x
        new_y = self.y + delta_y
        new_z = self.z + delta_z

        # 边界约束
        new_x = np.clip(new_x, self.x_min, self.x_max)
        new_y = np.clip(new_y, self.y_min, self.y_max)
        new_z = np.clip(new_z, self.z_min, self.z_max)

        # 更新状态
        self.x, self.y, self.z = new_x, new_y, new_z
        self.v_h, self.phi, self.v_v = new_v_h, new_phi, new_v_v
        self.R = self.z * mt.tan(self.theta_n)  # 更新覆盖半径

    def get_position(self):
        """返回当前三维坐标"""
        return (self.x, self.y, self.z)

    def get_coverage_radius(self):
        """返回当前覆盖半径"""
        return self.R


class UAV_Fleet_Manager:
    def __init__(self, delta_t, num_uavs, initial_positions):
        """
        UAV队列管理类

        Parameters:
            delta_t (float): 时隙长度 (秒)
            num_uavs (int): 无人机数量
            initial_positions (list): 初始位置列表 [(x0, y0, z0), ...]
        """
        if len(initial_positions) != num_uavs:
            raise ValueError("初始位置数量必须与无人机数量一致")

        self.delta_t = delta_t
        self.uavs = {}
        for i in range(num_uavs):
            self.uavs[f"UAV_{i}"] = UAV_mobile_model(initial_positions[i], delta_t)

        self.num_uavs = num_uavs

    def check_overlap(self, uav_id, new_x, new_y, new_z):
        """
        检查特定无人机的新位置是否与其他无人机距离小于 50 米

        Parameters:
            uav_id (str): 被检查的无人机ID
            new_x, new_y, new_z (float): 提议的新位置
        Returns:
            bool: True 表示距离均 >= 50 米，False 表示存在距离 < 50 米
        """
        for other_id, other_uav in self.uavs.items():
            if other_id != uav_id:
                other_x, other_y, other_z = other_uav.get_position()
                # 计算二维平面距离（忽略 z）
                distance = mt.sqrt((new_x - other_x) ** 2 + (new_y - other_y) ** 2)
                if distance < 50:  # 距离小于 50 米
                    return False
        return True

    def update_fleet(self, control_inputs):
        """
        更新整个无人机队列的状态，确保无人机间距离不小于 50 米，并返回无人机位置数组

        Parameters:
            control_inputs (dict): 控制输入 {uav_id: (new_phi, new_v_h, new_v_v), ...}

        Returns:
            np.ndarray: 无人机位置数组，形状为 (self.n_UAV, 3)，列为 [x, y, z]
        """
        if len(control_inputs) != self.num_uavs:
            raise ValueError("控制输入数量必须与无人机数量一致")

        # 临时存储提议的新状态
        proposed_states = {}
        for uav_id, (new_phi, new_v_h, new_v_v) in control_inputs.items():
            if uav_id not in self.uavs:
                print(f"警告: {uav_id} 不存在于队列中")
                continue

            uav = self.uavs[uav_id]
            # 计算提议的新位置
            new_v_h = np.clip(new_v_h, 0, uav.max_h_speed)
            new_v_v = np.clip(new_v_v, -uav.max_v_speed, uav.max_v_speed)
            delta_x = new_v_h * mt.cos(new_phi) * self.delta_t
            delta_y = new_v_h * mt.sin(new_phi) * self.delta_t
            delta_z = new_v_v * self.delta_t
            new_x = np.clip(uav.x + delta_x, uav.x_min, uav.x_max)
            new_y = np.clip(uav.y + delta_y, uav.y_min, uav.y_max)
            new_z = np.clip(uav.z + delta_z, uav.z_min, uav.z_max)
            new_R = new_z * mt.tan(uav.theta_n)  # 新覆盖半径（仅用于状态更新）

            proposed_states[uav_id] = (new_x, new_y, new_z, new_v_h, new_phi, new_v_v, new_R)

        # 初始化位置数组
        uav_positions = np.zeros((self.num_uavs, 3))

        # 检查并应用新状态，同时填充位置数组
        for uav_id, (new_x, new_y, new_z, new_v_h, new_phi, new_v_v, new_R) in proposed_states.items():
            i = int(uav_id.split('_')[1])  # 提取 UAV 编号，例如 "UAV_0" -> 0
            if self.check_overlap(uav_id, new_x, new_y, new_z):
                # 如果距离均 >= 50 米，则更新位置
                self.uavs[uav_id].x = new_x
                self.uavs[uav_id].y = new_y
                self.uavs[uav_id].z = new_z
                self.uavs[uav_id].v_h = new_v_h
                self.uavs[uav_id].phi = new_phi
                self.uavs[uav_id].v_v = new_v_v
                self.uavs[uav_id].R = new_R
                # 更新位置数组
                uav_positions[i, 0] = new_x
                uav_positions[i, 1] = new_y
                uav_positions[i, 2] = new_z
            else:
                print(f"警告: {uav_id} 的新位置与其他无人机距离小于 50 米，保持原状态")
                # 如果未更新，使用当前位置填充数组
                uav_positions[i, 0] = self.uavs[uav_id].x
                uav_positions[i, 1] = self.uavs[uav_id].y
                uav_positions[i, 2] = self.uavs[uav_id].z

        return uav_positions


    def get_all_positions(self):
        """返回所有无人机的当前位置"""
        return {uav_id: uav.get_position() for uav_id, uav in self.uavs.items()}

    def get_all_coverage_radii(self):
        """返回所有无人机的覆盖半径"""
        return {uav_id: uav.get_coverage_radius() for uav_id, uav in self.uavs.items()}

    def get_uav_state(self, uav_id):
        """返回特定无人机的状态"""
        if uav_id in self.uavs:
            uav = self.uavs[uav_id]
            return {
                "position": uav.get_position(),
                "v_h": uav.v_h,
                "phi": uav.phi,
                "v_v": uav.v_v,
                "coverage_radius": uav.R
            }
        else:
            raise KeyError(f"{uav_id} 不存在")

    def get_total_coverage_area(self):
        """计算总覆盖面积（无重叠）"""
        total_area = 0
        for uav in self.uavs.values():
            total_area += mt.pi * uav.R ** 2
        return total_area


class Vehicle:
    def __init__(self, start_position, start_direction, velocity):
        # 坐标系统转换为(x,y)
        self.position = list(start_position)
        self.direction = start_direction  # 'u'(上/y+), 'd'(下/y-), 'l'(左/x-), 'r'(右/x+)
        self.velocity = velocity  # 恒定速度（m/s）
        self.angle = self._direction_to_angle()  # 转换为弧度制角度
        self.color = self._direction_to_color()

    def _direction_to_color(self):
        # 用颜色区分方向
        return {
                'u': 'blue',   # 南向
                'd': 'red',    # 北向
                'l': 'green',  # 西向
                'r': 'orange'  # 东向
            }[self.direction]

    def _direction_to_angle(self):
        # 将方向字符转换为运动角度（参考公式1.12-1.13）
        return {
            'u': np.pi / 2,  # 沿y轴正方向
            'd': 3 * np.pi / 2,  # 沿y轴负方向
            'l': np.pi,  # 沿x轴负方向
            'r': 0  # 沿x轴正方向
        }[self.direction]


class TrafficSimulator:
    def __init__(self):
        # 场景参数
        self.width = 300
        self.height = 300
        self.center = (self.width / 2, self.height / 2)
        self.lane_width = 3.5  # 单车道宽度
        self.half_lane_width = 1.75
        self.num_lanes = 3  # 每个方向6条车道（左右各3条）

        # 初始化车道坐标（严格遵循文件1的3.5米间隔规则）
        self._init_lanes()
        self.vehicles = []
        self.timestep = 1  # 时间步长（秒）

    def _init_lanes(self):
        # 车道中心线坐标
        self.up_lanes = [30 + 3.5 / 2, 30 + 3.5 / 2 + 3.5, 110 + 3.5 / 2, 110 + 3.5 + 3.5 / 2, 190 + 3.5 / 2, 190 + 3.5 + 3.5 / 2]
        self.down_lanes = [110 - 3.5 - 3.5 / 2, 110 - 3.5 / 2, 190 - 3.5 - 3.5 / 2, 190 - 3.5 / 2, 270 - 3.5 - 3.5 / 2,
                      270 - 3.5 / 2]
        self.left_lanes = [30 + 3.5 / 2, 30 + 3.5 / 2 + 3.5, 110 + 3.5 / 2, 110 + 3.5 + 3.5 / 2, 190 + 3.5 / 2, 190 + 3.5 + 3.5 / 2]
        self.right_lanes = [110 - 3.5 - 3.5 / 2, 110 - 3.5 / 2, 190 - 3.5 - 3.5 / 2, 190 - 3.5 / 2, 270 - 3.5 - 3.5 / 2,
                       270 - 3.5 / 2]
        x_center, y_center = self.center

    def add_vehicles_by_number(self, n):
        """根据交通规则生成初始车辆"""
        for _ in range(n):
            # 随机选择行驶方向
            direction = random.choice(['u', 'd', 'l', 'r'])

            # 根据方向选择对应车道
            if direction in ['u', 'd']:  # 南北方向
                lane_group = self.up_lanes if direction == 'u' else self.down_lanes
                # 北向车辆在右侧车道（东侧），南向在左侧车道（西侧）
                x = random.choice(lane_group)
                y = random.randint(0, 300)
            else:  # 东西方向
                lane_group = self.right_lanes if direction == 'r' else self.left_lanes
                # 东向车辆在右侧车道（南侧），西向在左侧车道（北侧）
                y = random.choice(lane_group)
                x = random.randint(0, 300)

            self.vehicles.append(Vehicle(
                start_position=(x, y),
                start_direction=direction,  # 取首字母'd'/'u'/'l'/'r'
                velocity=random.uniform(10, 15)
            ))

    def renew_positions(self):
        # ========================================================
        # This function update the position of each vehicle
        # ===========================================================
        i = 0
        # for i in range(len(self.position)):
        while (i < len(self.vehicles)):
            # print ('start iteration ', i)
            # print(self.position, len(self.position), self.direction)
            delta_distance = self.vehicles[i].velocity * self.timestep
            change_direction = False
            if self.vehicles[i].direction == 'u':
                # print ('len of position', len(self.position), i)
                for j in range(len(self.left_lanes)):

                    if (self.vehicles[i].position[1] <= self.left_lanes[j]) and (
                            (self.vehicles[i].position[1] + delta_distance) >= self.left_lanes[j]):  # came to an cross
                        if (random.uniform(0, 1) < 0.4):
                            self.vehicles[i].position = [self.vehicles[i].position[0] - (
                                        delta_distance - (self.left_lanes[j] - self.vehicles[i].position[1])),
                                                         self.left_lanes[j]]
                            self.vehicles[i].direction = 'l'
                            change_direction = True
                            break
                if change_direction == False:
                    for j in range(len(self.right_lanes)):
                        if (self.vehicles[i].position[1] <= self.right_lanes[j]) and (
                                (self.vehicles[i].position[1] + delta_distance) >= self.right_lanes[j]):
                            if (random.uniform(0, 1) < 0.4):
                                self.vehicles[i].position = [self.vehicles[i].position[0] + (
                                            delta_distance + (self.right_lanes[j] - self.vehicles[i].position[1])),
                                                             self.right_lanes[j]]
                                self.vehicles[i].direction = 'r'
                                change_direction = True
                                break
                if change_direction == False:
                    self.vehicles[i].position[1] += delta_distance
            if (self.vehicles[i].direction == 'd') and (change_direction == False):
                # print ('len of position', len(self.position), i)
                for j in range(len(self.left_lanes)):
                    if (self.vehicles[i].position[1] >= self.left_lanes[j]) and (
                            (self.vehicles[i].position[1] - delta_distance) <= self.left_lanes[j]):  # came to an cross
                        if (random.uniform(0, 1) < 0.4):
                            self.vehicles[i].position = [self.vehicles[i].position[0] - (
                                        delta_distance - (self.vehicles[i].position[1] - self.left_lanes[j])),
                                                         self.left_lanes[j]]
                            # print ('down with left', self.vehicles[i].position)
                            self.vehicles[i].direction = 'l'
                            change_direction = True
                            break
                if change_direction == False:
                    for j in range(len(self.right_lanes)):
                        if (self.vehicles[i].position[1] >= self.right_lanes[j]) and (
                                self.vehicles[i].position[1] - delta_distance <= self.right_lanes[j]):
                            if (random.uniform(0, 1) < 0.4):
                                self.vehicles[i].position = [self.vehicles[i].position[0] + (
                                            delta_distance + (self.vehicles[i].position[1] - self.right_lanes[j])),
                                                             self.right_lanes[j]]
                                # print ('down with right', self.vehicles[i].position)
                                self.vehicles[i].direction = 'r'
                                change_direction = True
                                break
                if change_direction == False:
                    self.vehicles[i].position[1] -= delta_distance
            if (self.vehicles[i].direction == 'r') and (change_direction == False):
                # print ('len of position', len(self.position), i)
                for j in range(len(self.up_lanes)):
                    if (self.vehicles[i].position[0] <= self.up_lanes[j]) and (
                            (self.vehicles[i].position[0] + delta_distance) >= self.up_lanes[j]):  # came to an cross
                        if (random.uniform(0, 1) < 0.4):
                            self.vehicles[i].position = [self.up_lanes[j], self.vehicles[i].position[1] + (
                                        delta_distance - (self.up_lanes[j] - self.vehicles[i].position[0]))]
                            change_direction = True
                            self.vehicles[i].direction = 'u'
                            break
                if change_direction == False:
                    for j in range(len(self.down_lanes)):
                        if (self.vehicles[i].position[0] <= self.down_lanes[j]) and (
                                (self.vehicles[i].position[0] + delta_distance) >= self.down_lanes[j]):
                            if (random.uniform(0, 1) < 0.4):
                                self.vehicles[i].position = [self.down_lanes[j], self.vehicles[i].position[1] - (
                                            delta_distance - (self.down_lanes[j] - self.vehicles[i].position[0]))]
                                change_direction = True
                                self.vehicles[i].direction = 'd'
                                break
                if change_direction == False:
                    self.vehicles[i].position[0] += delta_distance
            if (self.vehicles[i].direction == 'l') and (change_direction == False):
                for j in range(len(self.up_lanes)):

                    if (self.vehicles[i].position[0] >= self.up_lanes[j]) and (
                            (self.vehicles[i].position[0] - delta_distance) <= self.up_lanes[j]):  # came to an cross
                        if (random.uniform(0, 1) < 0.4):
                            self.vehicles[i].position = [self.up_lanes[j], self.vehicles[i].position[1] + (
                                        delta_distance - (self.vehicles[i].position[0] - self.up_lanes[j]))]
                            change_direction = True
                            self.vehicles[i].direction = 'u'
                            break
                if change_direction == False:
                    for j in range(len(self.down_lanes)):
                        if (self.vehicles[i].position[0] >= self.down_lanes[j]) and (
                                (self.vehicles[i].position[0] - delta_distance) <= self.down_lanes[j]):
                            if (random.uniform(0, 1) < 0.4):
                                self.vehicles[i].position = [self.down_lanes[j], self.vehicles[i].position[1] - (
                                            delta_distance - (self.vehicles[i].position[0] - self.down_lanes[j]))]
                                change_direction = True
                                self.vehicles[i].direction = 'd'
                                break
                    if change_direction == False:
                        self.vehicles[i].position[0] -= delta_distance
            # if it comes to an exit
            if (self.vehicles[i].position[0] < 0) or (self.vehicles[i].position[1] < 0) or (
                    self.vehicles[i].position[0] > self.width) or (self.vehicles[i].position[1] > self.height):
                # delete
                #    print ('delete ', self.position[i])
                if (self.vehicles[i].direction == 'u'):
                    self.vehicles[i].direction = 'r'
                    self.vehicles[i].position = [self.vehicles[i].position[0], self.right_lanes[-1]]
                else:
                    if (self.vehicles[i].direction == 'd'):
                        self.vehicles[i].direction = 'l'
                        self.vehicles[i].position = [self.vehicles[i].position[0], self.left_lanes[0]]
                    else:
                        if (self.vehicles[i].direction == 'l'):
                            self.vehicles[i].direction = 'u'
                            self.vehicles[i].position = [self.up_lanes[0], self.vehicles[i].position[1]]
                        else:
                            if (self.vehicles[i].direction == 'r'):
                                self.vehicles[i].direction = 'd'
                                self.vehicles[i].position = [self.down_lanes[-1], self.vehicles[i].position[1]]

            i += 1


class V2Ichannels:
    def __init__(self, n_Veh, n_RB):
        self.h_bs = 25
        self.h_ms = 1.5
        self.Decorrelation_distance = 50
        self.BS_position = [150, 150]  # 基站位置
        self.shadow_std = 8
        self.n_Veh = n_Veh
        self.n_RB = n_RB

        # 默认功率设置
        self.V2I_power_dB = 23  # 默认V2I发射功率(dBm)
        self.external_power_dB = None  # 外部功率存储
        self.vehAntGain = 3  # 车辆天线增益 (dBi)
        self.bsAntGain = 8  # 基站天线增益 (dBi)
        self.bsNoiseFigure = 5  # 基站噪声系数 (dB)
        self.sig2_dBm = -174 + self.bsNoiseFigure  # 噪声功率谱密度 (dBm/Hz)

        self.update_shadow([])
        self.signal_mW = None
        self.V2I_channels_abs = None
        self.V2I_channels_with_fastfading = None

    def update_positions(self, positions):
        self.positions = positions

    def set_power(self, power_dB):
        """设置外部功率(dBm)"""
        self.external_power_dB = power_dB

    def get_current_power(self):
        """获取当前使用的功率(优先外部功率)"""
        return self.external_power_dB if self.external_power_dB is not None else self.V2I_power_dB

    def update_pathloss(self):
        self.PathLoss = np.zeros(self.n_Veh)
        for i in range(self.n_Veh):
            d1 = abs(self.positions[i][0] - self.BS_position[0])
            d2 = abs(self.positions[i][1] - self.BS_position[1])
            distance = mt.hypot(d1, d2)
            self.PathLoss[i] = 128.1 + 37.6 * np.log10(mt.sqrt(distance ** 2 + (self.h_bs - self.h_ms) ** 2) / 1000)
        self.V2I_channels_abs = self.PathLoss + self.Shadow

    def update_shadow(self, delta_distance_list):
        if len(delta_distance_list) == 0:  # 初始化
            self.Shadow = np.random.normal(0, self.shadow_std, self.n_Veh)
        else:
            delta_distance = np.asarray(delta_distance_list)
            self.Shadow = np.exp(-delta_distance / self.Decorrelation_distance) * self.Shadow + \
                          np.sqrt(1 - np.exp(-2 * (delta_distance / self.Decorrelation_distance))) * \
                          np.random.normal(0, self.shadow_std, self.n_Veh)
            if hasattr(self, 'PathLoss'):
                self.V2I_channels_abs = self.PathLoss + self.Shadow

    def update_fast_fading(self):
        h = 1 / np.sqrt(2) * (np.random.normal(size=(self.n_Veh, self.n_RB)) + 1j * np.random.normal(
            size=(self.n_Veh, self.n_RB)))
        self.FastFading = 20 * np.log10(np.abs(h))  # 快衰落 (dB)
        self.V2I_channels_with_fastfading = self.V2I_channels_abs[:, np.newaxis] + self.FastFading

    def calculate_V2I_rate(self, RB_allocation):
        # RB_allocation: [n_Veh] 表示每个车辆分配的RB索引列表
        rates = np.zeros(self.n_Veh)
        B_Hz = 180e3  # 每个RB带宽 180 kHz
        current_power = self.get_current_power()  # 获取当前功率

        # 检查 current_power 是否为标量或数组
        is_scalar_power = np.isscalar(current_power)

        for veh_idx in range(self.n_Veh):
            allocated_rbs = RB_allocation[veh_idx]
            if not allocated_rbs:  # 明确检查空分配
                rates[veh_idx] = 0
                continue

            # 确保 allocated_rbs 是列表形式
            if not isinstance(allocated_rbs, list):
                allocated_rbs = [allocated_rbs]

            # 动态计算总带宽和噪声功率
            N_RB = len(allocated_rbs)
            total_B_Hz = N_RB * B_Hz
            N_dBm = self.sig2_dBm + 10 * np.log10(total_B_Hz)  # 修正噪声功率

            # 根据 current_power 类型选择功率值
            if is_scalar_power:
                power_value = current_power  # 标量，直接使用
            else:
                power_value = current_power[veh_idx]  # 数组，按索引访问

            signal_dBm = power_value - self.V2I_channels_with_fastfading[veh_idx, allocated_rbs] + \
                         self.vehAntGain + self.bsAntGain
            total_power_dBm = 10 * np.log10(np.sum(10 ** (signal_dBm / 10)))  # 多RB信号功率求和
            SNR_dB = total_power_dBm - N_dBm
            SNR_linear = 10 ** (SNR_dB / 10)
            # self.signal_mW = 10 ** (total_power_dBm / 10)
            rates[veh_idx] = total_B_Hz * np.log2(1 + SNR_linear)  # 使用总带宽
        return rates


class V2UChannel:
    def __init__(self, uav_positions, vehicle_positions, n_RB):
        self.uavs = uav_positions
        self.vehicles = vehicle_positions
        self.n_UAV = len(uav_positions)
        self.n_Veh = len(vehicle_positions)
        self.n_RB = n_RB
        # 默认功率设置
        self.default_power_dB = 15  # 默认V2U发射功率(dBm)
        self.external_power_dB = None  # 外部功率存储
        self.vehAntGain = 3  # 车辆天线增益 (dBi)
        self.uavAntGain = 3  # 无人机天线增益 (dBi)
        self.uavNoiseFigure = 9  # 噪声系数 (dB)
        self.sig2_dBm = -174 + self.uavNoiseFigure  # 噪声功率谱密度 (dBm/Hz)
        self.signal_mW = None
        self.PathLoss = None
        self.FastFading = None

    def set_power(self, power_dB):
        """设置外部功率(dBm)"""
        self.external_power_dB = power_dB

    def get_current_power(self):
        """获取当前使用的功率(优先外部功率)"""
        return self.external_power_dB if self.external_power_dB is not None else self.default_power_dB

    def calculate_distance(self, uav_idx, vehicle_idx):
        x_u, y_u, z_u = self.uavs[uav_idx]
        x_v, y_v = self.vehicles[vehicle_idx]
        dx = x_u - x_v
        dy = y_u - y_v
        dz = z_u - 1.5
        return mt.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    def los_probability(self, uav_idx, vehicle_idx):
        d = self.calculate_distance(uav_idx, vehicle_idx)
        x_u, y_u, z_u = self.uavs[uav_idx]
        if d == 0:
            return 1.0
        ratio = z_u / (d + 0.0000001)
        ratio = max(min(ratio, 1.0), -1.0)  # 限制 ratio 在 [-1, 1]
        elevation_angle = mt.asin(ratio)
        angle_deg = np.degrees(elevation_angle)
        return 1 / (1 + a * np.exp(-b * (angle_deg - a)))

    def update_pathloss(self):
        self.PathLoss = np.zeros((self.n_Veh, self.n_UAV))
        for v in range(self.n_Veh):
            for u in range(self.n_UAV):
                d = self.calculate_distance(u, v)
                fspl = 20 * np.log10(4 * np.pi * d * f_v / V_c)
                p_los = self.los_probability(u, v)
                self.PathLoss[v, u] = fspl + p_los * (eta_los - eta_nlos) + eta_nlos

    def update_fast_fading(self, K=5.0):
        """
        更新快衰落系数（莱斯衰落模型，适用于LoS信道）
        参数:
            K: 莱斯因子（默认K=5，表示较强LoS路径）
        """
        # 生成确定性LoS分量（假设相位均匀分布）
        h_LoS = np.exp(1j * np.random.uniform(0, 2 * np.pi, size=(self.n_Veh, self.n_UAV, self.n_RB)))

        # 生成随机多径分量（瑞利部分）
        h_Rayleigh = 1 / np.sqrt(2) * (
                np.random.normal(size=(self.n_Veh, self.n_UAV, self.n_RB)) +
                1j * np.random.normal(size=(self.n_Veh, self.n_UAV, self.n_RB))
        )

        # 合并为莱斯衰落信道系数
        h = np.sqrt(K / (K + 1)) * h_LoS + np.sqrt(1 / (K + 1)) * h_Rayleigh

        # 转换为dB单位
        self.FastFading = 20 * np.log10(np.abs(h))  # [n_Veh, n_UAV, n_RB]

    def calculate_V2U_rate(self, RB_allocation):
        rates = np.zeros((self.n_Veh, self.n_UAV))
        B_Hz = 180e3  # 每个 RB 带宽 180 kHz
        current_power = self.get_current_power()  # 获取当前功率

        # 使用当前功率（标量或数组）计算速率
        for v in range(self.n_Veh):
            for u in range(self.n_UAV):
                allocated_rbs = RB_allocation[v][u]
                if not allocated_rbs:  # 如果没有分配 RB，跳过
                    continue
                if not isinstance(allocated_rbs, list):
                    allocated_rbs = [allocated_rbs]

                # 计算总带宽和噪声功率
                N_RB = len(allocated_rbs)  # 分配的 RB 数量
                total_B_Hz = N_RB * B_Hz  # 总带宽
                N_dBm = self.sig2_dBm + 10 * np.log10(total_B_Hz)  # 总噪声功率 (dBm)
                N_mW = 10 ** (N_dBm / 10)  # 总噪声功率 (mW)

                # 处理功率是标量还是数组的情况
                power_v = current_power[v] if not np.isscalar(current_power) else current_power

                # 计算总信号功率
                total_signal_mW = 0
                for rb in allocated_rbs:
                    signal_dBm = power_v + self.vehAntGain + self.uavAntGain - \
                                 (self.PathLoss[v, u] + self.FastFading[v, u, rb])
                    signal_mW = 10 ** (signal_dBm / 10)
                    total_signal_mW += signal_mW
                self.signal_mW = total_signal_mW
                # 计算总 SNR 和速率
                SNR_linear = total_signal_mW / N_mW
                rates[v, u] = total_B_Hz * np.log2(1 + SNR_linear)

        return rates



