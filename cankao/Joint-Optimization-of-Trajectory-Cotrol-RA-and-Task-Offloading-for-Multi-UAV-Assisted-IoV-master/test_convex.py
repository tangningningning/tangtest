import json
import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
import math as mt


class DroneCoverageOptimizer:
    def __init__(self, x_prev, y_prev, v_jx, v_jy, D, R_prev, sense_range=70, l_mk=15, M=1, max_h_change=10,
                 theta_n=mt.radians(42.44)):
        self.n_i = len(x_prev)
        self.n_j = len(v_jx)
        self.x_prev = np.array(x_prev)
        self.y_prev = np.array(y_prev)
        self.v_jx = np.array(v_jx)
        self.v_jy = np.array(v_jy)
        self.D = np.array(D)
        self.R_prev = np.array(R_prev)
        self.sense_range = sense_range
        self.l_mk = l_mk
        self.M = M
        self.max_h_change = max_h_change
        self.theta_n = theta_n

        self.x_opt = np.copy(self.x_prev)
        self.y_opt = np.copy(self.y_prev)
        self.R_opt = np.copy(self.R_prev)
        self.z_opt = np.zeros(self.n_i)
        self.covered_vehicles = set()
        self.results = []

        # 定义菱形边界点
        self.diamond_points = [(150, 80), (220, 150), (150, 220), (80, 150)]

    def compute_tangent_constraint(self, cx, cy, px, py, R):
        R_actual = 50
        dx, dy = px - cx, py - cy
        d = np.hypot(dx, dy)
        if d <= R_actual:
            raise ValueError(f"当前无人机在禁区内！距离 ({cx}, {cy}) 仅 {d:.2f}m，小于最小距离 {R_actual}m")
        tx, ty = cx + R_actual * dx / d, cy + R_actual * dy / d
        a, b = dx, dy
        c = -a * tx - b * ty
        side = a * px + b * py + c
        return (a, b, c, side), (tx, ty)

    def get_region_constraints(self, i, x, y):
        """为每个无人机添加区域约束"""
        constraints = []

        # 区域0: 左下角 (0,0)到(150,150)，受菱形左下边约束
        if i == 0:
            constraints.append(x <= 150)
            constraints.append(y <= 150)
            # 菱形左下边：从(80,150)到(150,80)，斜率-1，截距230
            constraints.append(y <= -x + 230)  # 修正为 ≤，表示在直线下方

        # 区域1: 中间菱形
        elif i == 1:
            # 菱形四条边约束
            constraints.append(y >= x - 70)  # 下边：(150,80)到(220,150)
            constraints.append(y <= -x + 370)  # 右边：(220,150)到(150,220)
            constraints.append(y <= x + 70)  # 上边：(150,220)到(80,150)
            constraints.append(y >= -x + 230)  # 左边：(80,150)到(150,80)

        # 区域2: 左上角 (0,150)到(150,300)，受菱形左上边约束
        elif i == 2:
            constraints.append(x <= 150)
            constraints.append(y >= 150)
            # 菱形左上边：从(150,220)到(80,150)，斜率1，截距70
            constraints.append(y >= x + 70)  # 在直线上方

        # 区域3: 右下角 (150,0)到(300,150)，受菱形右下边约束
        elif i == 3:
            constraints.append(x >= 150)
            constraints.append(y <= 150)
            # 菱形右下边：从(150,80)到(220,150)，斜率1，截距-70
            constraints.append(y <= x - 70)  # 在直线下方

        # 区域4: 右上角 (150,150)到(300,300)，受菱形右上边约束
        elif i == 4:
            constraints.append(x >= 150)
            constraints.append(y >= 150)
            # 菱形右上边：从(220,150)到(150,220)，斜率-1，截距370
            constraints.append(y >= -x + 370)  # 在直线上方

        # 全局边界约束
        constraints.append(x >= 0)
        constraints.append(x <= 300)
        constraints.append(y >= 0)
        constraints.append(y <= 300)

        return constraints

    def optimize(self):
        for i in range(self.n_i):
            tangent_constraints = []
            x = cp.Variable(1)
            y = cp.Variable(1)
            z = cp.Variable(1)  # 高度变量 (替代R)
            
            # 计算前一步的高度
            z_prev_i = np.sqrt(self.R_prev[i]) / mt.tan(self.theta_n)

            for k in range(self.n_i):
                if k != i:
                    R_k = self.results[k]["R"] if k < i and "R" in self.results[k] else self.R_prev[k]
                    (a, b, c, side), _ = self.compute_tangent_constraint(self.x_opt[k], self.y_opt[k], self.x_opt[i],
                                                                         self.y_opt[i], R_k)
                    if side > 0:
                        tangent_constraints.append(a * x + b * y + c >= 0)
                    else:
                        tangent_constraints.append(a * x + b * y + c <= 0)

            vehicles_in_range = []
            for j in range(self.n_j):
                is_covered = False
                for k in range(i):
                    R_k = self.results[k]["R"] if "R" in self.results[k] else self.R_prev[k]
                    dist_to_prev = np.sqrt((self.v_jx[j] - self.x_opt[k]) ** 2 + (self.v_jy[j] - self.y_opt[k]) ** 2)
                    if dist_to_prev <= np.sqrt(R_k):
                        is_covered = True
                        self.covered_vehicles.add(j)
                        break
                if is_covered:
                    continue
                dist = np.sqrt((self.v_jx[j] - self.x_opt[i]) ** 2 + (self.v_jy[j] - self.y_opt[i]) ** 2)
                if dist <= self.sense_range:
                    vehicles_in_range.append(j)

            n_j_local = len(vehicles_in_range)
            if n_j_local == 0:
                # print(f"无人机 {i} 无未覆盖车辆可优化")
                self.results.append({
                    "drone": i,
                    "x": self.x_opt[i],
                    "y": self.y_opt[i],
                    "R": self.R_prev[i],
                    "vehicles": 0,
                    "covered": []
                })
                self.R_opt[i] = self.R_prev[i]
                self.z_opt[i] = np.sqrt(self.R_prev[i]) / mt.tan(self.theta_n)
                continue

            v_jx_local = self.v_jx[vehicles_in_range]
            v_jy_local = self.v_jy[vehicles_in_range]
            D_local = self.D[vehicles_in_range]
            s_j = cp.Variable(n_j_local)
            s_ij = cp.Variable((1, n_j_local))
            M1 = cp.Variable((1, n_j_local))

            # ========== 目标函数各项 ==========
            # 1. 覆盖惩罚项 (最小化 s_j 使覆盖更多车辆)
            term_coverage = 100 * cp.sum(s_j)
            # 2. 松弛惩罚项
            term_slack = 1 * cp.sum(M1)
            # 3. 高度惩罚项 (鼓励较低高度以减少信道损耗)
            term_height = 0.5 * z[0]  # 增大权重
            
            # 4. 能耗项: 水平位移 + 不对称垂直位移
            #    上升消耗更多能量，下降可利用重力（消耗少甚至回收能量）
            w_energy = 0.01  # 能耗权重 (可调)
            c_xy = 1.0       # 水平能耗系数
            c_climb = 10.0    # 上升能耗系数 (惩罚上升)
            c_descent = 2.0  # 下降能耗系数 (下降消耗较少)
            
            dz = z[0] - z_prev_i
            # cp.pos(x) = max(x, 0)
            term_climb = c_climb * cp.pos(dz)         # 上升惩罚
            term_descent = c_descent * cp.pos(-dz)    # 下降惩罚 (比上升小)
            term_horizontal = c_xy * ((x[0] - self.x_prev[i])**2 + (y[0] - self.y_prev[i])**2)
            
            term_energy = w_energy * (term_horizontal + term_climb + term_descent)
            
            objective = cp.Minimize(term_coverage + term_slack + term_height + term_energy)

            constraints = tangent_constraints.copy()
            tan_theta = mt.tan(self.theta_n)  # 预计算 tan(theta)
            for j in range(n_j_local):
                constraints.append(s_ij[0, j] * (2 * D_local[j]) ** 2 >= -s_j[j])
                # 使用欧几里得范数 (SOC约束): ||p_veh - p_uav||_2 <= z*tan(theta) + slack
                dist_vec = cp.vstack([v_jx_local[j] - x[0], v_jy_local[j] - y[0]])
                constraints.append(cp.norm(dist_vec, 2) <= z[0] * tan_theta + self.M * (1 - s_ij[0, j]) + M1[0, j])
                constraints.append(s_j[j] >= -16)
                constraints.append(s_j[j] <= 0)
                constraints.append(s_ij[0, j] >= 0)
                constraints.append(s_ij[0, j] <= 1)
                constraints.append(M1[0, j] >= 0)
                constraints.append(M1[0, j] <= 5000)

            # 添加运动范围约束和区域约束
            constraints.append((x[0] - self.x_prev[i]) ** 2 + (y[0] - self.y_prev[i]) ** 2 <= self.l_mk ** 2)
            constraints.extend(self.get_region_constraints(i, x[0], y[0]))

            # z (高度) 约束
            constraints.append(z[0] >= 50)  # 最小高度 50m
            constraints.append(z[0] <= 100) # 最大高度 100m
            constraints.append(z[0] >= z_prev_i - self.max_h_change)  # 高度变化约束
            constraints.append(z[0] <= z_prev_i + self.max_h_change)

            problem = cp.Problem(objective, constraints)
            problem.solve(solver=cp.CLARABEL, verbose=False, tol_feas=1e-4, tol_gap_abs=1e-4, tol_gap_rel=1e-3,
                          max_iter=1000)

            if problem.status in ["optimal", "optimal_inaccurate"]:
                self.x_opt[i] = x.value[0]
                self.y_opt[i] = y.value[0]
                self.z_opt[i] = z.value[0]
                self.R_opt[i] = (self.z_opt[i] * mt.tan(self.theta_n)) ** 2
                R_actual = np.sqrt(self.R_opt[i])
                
                # ========== 计算各项目标函数值 ==========
                val_coverage = 100 * np.sum(s_j.value)
                val_slack = 1 * np.sum(M1.value)
                val_height = 0.5 * self.z_opt[i]
                dx = self.x_opt[i] - self.x_prev[i]
                dy = self.y_opt[i] - self.y_prev[i]
                dz_val = self.z_opt[i] - z_prev_i
                val_horizontal = c_xy * (dx**2 + dy**2)
                val_climb = c_climb * max(dz_val, 0)
                val_descent = c_descent * max(-dz_val, 0)
                val_energy = w_energy * (val_horizontal + val_climb + val_descent)
                # ========== 调试输出 (已注释) ==========
                # print(f"  [UAV {i}] 目标函数各项值:")
                # print(f"    覆盖项: {val_coverage:.4f}")
                # print(f"    松弛项: {val_slack:.4f}")
                # print(f"    高度项: {val_height:.4f}")
                # print(f"    能耗项: {val_energy:.6f} (水平={val_horizontal:.4f}, 上升={val_climb:.2f}, 下降={val_descent:.2f}, dz={dz_val:.2f})")
                # print(f"    总目标: {val_coverage + val_slack + val_height + val_energy:.4f}")
                
                covered_by_this_drone = []
                for j_idx, s_val in enumerate(s_ij.value[0]):
                    if s_val > 0.5:
                        dist_to_vehicle = np.sqrt(
                            (v_jx_local[j_idx] - self.x_opt[i]) ** 2 + (v_jy_local[j_idx] - self.y_opt[i]) ** 2)
                        if dist_to_vehicle <= R_actual:
                            self.covered_vehicles.add(vehicles_in_range[j_idx])
                            covered_by_this_drone.append(vehicles_in_range[j_idx])
                self.results.append({
                    "drone": i,
                    "x": self.x_opt[i],
                    "y": self.y_opt[i],
                    "z": self.z_opt[i],
                    "R": self.R_opt[i],
                    "s_j": s_j.value,
                    "s_ij": s_ij.value,
                    "M1": M1.value,
                    "vehicles": n_j_local,
                    "covered": covered_by_this_drone,
                    "obj_coverage": val_coverage,
                    "obj_slack": val_slack,
                    "obj_height": val_height,
                    "obj_energy": val_energy
                })
            else:
                print(f"无人机 {i} 优化失败，状态: {problem.status}")
                self.z_opt[i] = np.sqrt(self.R_prev[i]) / mt.tan(self.theta_n)
                self.results.append({
                    "drone": i,
                    "x": self.x_opt[i],
                    "y": self.y_opt[i],
                    "z": self.z_opt[i],
                    "R": self.R_prev[i],
                    "vehicles": 0,
                    "covered": []
                })
                self.R_opt[i] = self.R_prev[i]

        return {
            "x": self.x_opt.tolist(),
            "y": self.y_opt.tolist(),
            "z": self.z_opt.tolist()
        }

    def visualize(self):
        """可视化结果并保存绘图数据"""
        plt.figure(figsize=(10, 10))
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        sim_width, sim_height, half_lane_width = 300, 300, 3.5 / 2
        up_lanes = [30 + 3.5 / 2, 30 + 3.5 / 2 + 3.5, 110 + 3.5 / 2, 110 + 3.5 + 3.5 / 2, 190 + 3.5 / 2,
                    190 + 3.5 + 3.5 / 2]
        down_lanes = [110 - 3.5 - 3.5 / 2, 110 - 3.5 / 2, 190 - 3.5 - 3.5 / 2, 190 - 3.5 / 2, 270 - 3.5 - 3.5 / 2,
                      270 - 3.5 / 2]
        left_lanes = [30 + 3.5 / 2, 30 + 3.5 / 2 + 3.5, 110 + 3.5 / 2, 110 + 3.5 + 3.5 / 2, 190 + 3.5 / 2,
                      190 + 3.5 + 3.5 / 2]
        right_lanes = [110 - 3.5 - 3.5 / 2, 110 - 3.5 / 2, 190 - 3.5 - 3.5 / 2, 190 - 3.5 / 2, 270 - 3.5 - 3.5 / 2,
                       270 - 3.5 / 2]

        # 绘制道路网格
        for lane in up_lanes:
            plt.plot([lane, lane], [0, sim_height], color='gray', linestyle='--', alpha=0.7, zorder=1)
            plt.plot([lane - half_lane_width, lane - half_lane_width], [0, sim_height], color='#4682B4', alpha=0.6,
                     zorder=1)
            plt.plot([lane + half_lane_width, lane + half_lane_width], [0, sim_height], color='#4682B4', alpha=0.6,
                     zorder=1)
        for lane in down_lanes:
            plt.plot([lane, lane], [0, sim_height], color='gray', linestyle='--', alpha=0.7, zorder=1)
            plt.plot([lane - half_lane_width, lane - half_lane_width], [0, sim_height], color='#CD5C5C', alpha=0.6,
                     zorder=1)
            plt.plot([lane + half_lane_width, lane + half_lane_width], [0, sim_height], color='#CD5C5C', alpha=0.6,
                     zorder=1)
        for lane in left_lanes:
            plt.plot([0, sim_width], [lane, lane], color='gray', linestyle='--', alpha=0.7, zorder=1)
            plt.plot([0, sim_width], [lane - half_lane_width, lane - half_lane_width], color='#228B22', alpha=0.6,
                     zorder=1)
            plt.plot([0, sim_width], [lane + half_lane_width, lane + half_lane_width], color='#228B22', alpha=0.6,
                     zorder=1)
        for lane in right_lanes:
            plt.plot([0, sim_width], [lane, lane], color='gray', linestyle='--', alpha=0.7, zorder=1)
            plt.plot([0, sim_width], [lane - half_lane_width, lane - half_lane_width], color='#FF8C00', alpha=0.6,
                     zorder=1)
            plt.plot([0, sim_width], [lane + half_lane_width, lane + half_lane_width], color='#FF8C00', alpha=0.6,
                     zorder=1)

        plt.plot([0, 0], [0, sim_height], color='black', alpha=0.8, zorder=2)
        plt.plot([sim_width, sim_width], [0, sim_height], color='black', alpha=0.8, zorder=2)
        plt.plot([0, sim_width], [0, 0], color='black', alpha=0.8, zorder=2)
        plt.plot([0, sim_width], [sim_height, sim_height], color='black', alpha=0.8, zorder=2)
        plt.plot([0, sim_width], [110, 110], color='black', alpha=0.8, zorder=2)
        plt.plot([0, sim_width], [190, 190], color='black', alpha=0.8, zorder=2)
        plt.plot([110, 110], [0, sim_height], color='black', alpha=0.8, zorder=2)
        plt.plot([190, 190], [0, sim_height], color='black', alpha=0.8, zorder=2)

        # 未覆盖车辆
        uncovered_indices = [j for j in range(self.n_j) if j not in self.covered_vehicles]
        uncovered_data = {}
        if uncovered_indices:
            uncovered_v_x = self.v_jx[uncovered_indices]
            uncovered_v_y = self.v_jy[uncovered_indices]
            uncovered_D = self.D[uncovered_indices]
            plt.scatter(uncovered_v_x, uncovered_v_y, c=uncovered_D, cmap='Greys_r', label='未覆盖车辆', alpha=0.9,
                        vmin=0,
                        vmax=np.max(self.D), edgecolors='black', linewidth=0.5, zorder=3)
            uncovered_data = {
                "x": uncovered_v_x.tolist(),
                "y": uncovered_v_y.tolist(),
                "D": uncovered_D.tolist()
            }

        # 已覆盖车辆
        covered_v_x = self.v_jx[list(self.covered_vehicles)]
        covered_v_y = self.v_jy[list(self.covered_vehicles)]
        covered_D = self.D[list(self.covered_vehicles)]
        plt.scatter(covered_v_x, covered_v_y, c=covered_D, cmap='Greens_r', label='已覆盖车辆', alpha=0.9, vmin=0,
                    vmax=np.max(self.D), edgecolors='black', linewidth=0.5, zorder=3)
        covered_data = {
            "x": covered_v_x.tolist(),
            "y": covered_v_y.tolist(),
            "D": covered_D.tolist()
        }

        # UAV 数据
        colors = ['#4169E1', '#FF4500', '#9932CC', '#FF8C00', '#00CED1']
        uav_data = []
        for i in range(self.n_i):
            plt.scatter(self.x_prev[i], self.y_prev[i], c=colors[i], marker='x', s=150, label=f'UAV {i} (初始)',
                        zorder=10)
            plt.scatter(self.x_opt[i], self.y_opt[i], c=colors[i], marker='o', s=150, label=f'UAV {i} (优化后)',
                        zorder=10)
            plt.plot([self.x_prev[i], self.x_opt[i]], [self.y_prev[i], self.y_opt[i]], c=colors[i], linestyle='--',
                     alpha=0.9, linewidth=1.5, zorder=5)
            R_actual = np.sqrt(self.results[i]["R"])
            circle = plt.Circle((self.x_opt[i], self.y_opt[i]), R_actual, color=colors[i], fill=False, linestyle='-',
                                alpha=0.7, linewidth=1.5, zorder=5, label=f'当前覆盖范围 (UAV {i})' if i == 0 else None)
            plt.gca().add_patch(circle)
            sense_circle = plt.Circle((self.x_prev[i], self.y_prev[i]), self.sense_range, color=colors[i], fill=False,
                                      linestyle=':', alpha=0.5, linewidth=1.2, zorder=5,
                                      label=f'感知范围 (UAV {i})' if i == 0 else None)
            plt.gca().add_patch(sense_circle)
            circle1 = plt.Circle((self.x_prev[i], self.y_prev[i]), np.sqrt(self.R_prev[i]), color=colors[i], fill=False,
                                 linestyle='--', alpha=0.6, linewidth=1.2, zorder=5,
                                 label=f'初始覆盖范围 (UAV {i})' if i == 0 else None)
            plt.gca().add_patch(circle1)
            uav_data.append({
                "initial_x": float(self.x_prev[i]),
                "initial_y": float(self.y_prev[i]),
                "optimized_x": float(self.x_opt[i]),
                "optimized_y": float(self.y_opt[i]),
                "R_actual": float(R_actual),
                "R_prev": float(np.sqrt(self.R_prev[i])),
                "color": colors[i]
            })

        plt.xlim(0, 300)
        plt.ylim(0, 300)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.title(f"UAV位置与车辆覆盖情况 (感知范围={self.sense_range})", fontsize=14)
        plt.xlabel("X 坐标", fontsize=12)
        plt.ylabel("Y 坐标", fontsize=12)
        plt.legend(loc='center right', bbox_to_anchor=(-0.10, 0.5))
        plt.colorbar(label='车辆负载')
        plt.grid(True, linestyle='--', alpha=0.3)
        # plt.savefig('uav_coverage_plot.png', bbox_inches='tight', dpi=300)
        plt.show()

        # 保存绘图数据到 JSON 文件
        plot_data = {
            "uncovered_vehicles": uncovered_data,
            "covered_vehicles": covered_data,
            "uavs": uav_data,
            "sense_range": float(self.sense_range),
            "max_D": float(np.max(self.D))
        }
        with open('uav_coverage_data.json', 'w', encoding='utf-8') as f:
            json.dump(plot_data, f, ensure_ascii=False, indent=4)

    def print_results(self):
        for i, res in enumerate(self.results):
            print(f"无人机 {i}:")
            print(f"  位置: x = {res['x']:.2f}, y = {res['y']:.2f}, z = {res['z']:.2f}")
            print(f"  覆盖半径: {np.sqrt(res['R']):.2f} (R = {res['R']:.2f})")
            print(f"  考虑的未覆盖车辆数: {res['vehicles']}")
            print(f"  覆盖的车辆: {res['covered']}")
            if res["vehicles"] > 0:
                print(f"  s_j: {res['s_j'][:6]} ...")
                print(f"  s_ij: {res['s_ij'][0, :6]} ...")
                print(f"  M1: {res['M1'][0, :5]} ...")
        print(f"总覆盖车辆数: {len(self.covered_vehicles)}")


if __name__ == "__main__":
    # 示例数据
    n_i = 5  # 无人机数量
    n_j = 50  # 车辆数量
    frame_veh = 8
    frame_uav = frame_veh - 1

    # 从JSON文件读取数据
    with open('simulated_data/simulation_data_cvx_drl_resource_50.json', 'r') as f:
        data = json.load(f)  # data 是一个帧列表

    # 提取第1帧的车辆位置
    frame_1 = data[frame_veh]  # 第1帧的字典
    veh_positions = frame_1['veh_positions']  # 第1帧车辆位置
    v_jx = np.array([pos[0] for pos in veh_positions])  # 提取x坐标
    v_jy = np.array([pos[1] for pos in veh_positions])  # 提取y坐标

    # 提取第0帧的无人机位置
    frame_0 = data[frame_uav]  # 第0帧的字典
    uav_positions = frame_0['uav_positions']  # 第0帧无人机位置
    x_prev = [pos[0] for pos in uav_positions]  # 无人机初始x坐标
    y_prev = [pos[1] for pos in uav_positions]  # 无人机初始y坐标

    # 提取第1帧的车辆负载
    task_loads = frame_1['task_loads']  # 第1帧车辆负载
    D = np.array(task_loads)  # 转换为numpy数组

    # 提取第0帧的无人机覆盖半径平方
    uav_radii = frame_0['uav_radii']  # 第0帧无人机覆盖半径字典
    R_prev = [uav_radii[f'UAV_{i}'] ** 2 for i in range(n_i)]  # 将半径转换为平方形式

    # 创建优化器实例
    optimizer = DroneCoverageOptimizer(x_prev, y_prev, v_jx, v_jy, D, R_prev, sense_range=70, l_mk=15, M=1,
                                       max_h_change=10)

    # 执行优化并获取结果
    new_positions = optimizer.optimize()

    # 可视化结果
    optimizer.visualize()

    # 打印详细结果
    optimizer.print_results()

    # 输出新位置
    print("\n优化后的无人机位置 (x, y, z):")
    for i in range(n_i):
        print(
            f"无人机 {i}: x = {new_positions['x'][i]:.2f}, y = {new_positions['y'][i]:.2f}, z = {new_positions['z'][i]:.2f}")
