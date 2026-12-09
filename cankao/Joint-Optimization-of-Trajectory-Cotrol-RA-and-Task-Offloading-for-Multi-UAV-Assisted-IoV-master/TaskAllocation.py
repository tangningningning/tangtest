import json
import os

import numpy as np
from scipy.optimize import linprog


class TaskAllocationOptimizer:
    def __init__(self, D, V2U, Ru, Ri, Qi, Qu, Pv2u, Pv2i, c=1000, fm=0.5e9, fu=5e9, fi=9e9, delta_t=1,
                 kappa=1e-27):
        self.M = len(D)
        self.U = V2U.shape[1]
        self.D = np.array(D) * 1e6  # Mb -> bits
        self.alpha = np.array(V2U)
        self.Ru = np.array(Ru) * 1e6  # Mbps -> bps
        self.Ri = np.array(Ri) * 1e6  # Mbps -> bps
        self.c = c
        self.fm = fm
        self.fu = fu
        self.fi = fi
        self.delta_t = delta_t
        self.kappa = kappa

        # 功率转换 (dB -> W)
        # self.Pv2u = 10 ** (Pv2u_dB / 10) / 1000
        # self.Pv2i = 10 ** (Pv2i_dB / 10) / 1000
        self.P = np.zeros((self.M, 2))
        self.P[:, 0] = Pv2i
        self.P[:, 1] = Pv2u

        self.Qi = Qi
        self.Qu = Qu
        self.w1 = 1.0
        self.w2 = 0.001
        self.w3 = 0.2

        self.D_max_u = self.fu * self.delta_t / self.c
        self.D_max_i = self.fi * self.delta_t / self.c
        self.D_max_m = self.fm * self.delta_t / self.c

    def _build_objective(self):
        num_vars = self.M + self.M * (2 + self.U) + self.M  # +M for x_m variables
        c = np.zeros(num_vars)
        c[:self.M] = self.w1
        c[self.M + self.M * (2 + self.U):] = 1.0  # Coefficient for each x_m in objective

        for m in range(self.M):
            idx_l = self.M + m * (2 + self.U)
            idx_i = self.M + m * (2 + self.U) + 1
            c[idx_l] = self.w2 * self.kappa * self.fm ** 2 * self.D[m] * self.c
            c[idx_i] = self.w2 * (
                    self.P[m, 0] * self.D[m] / self.Ri[m] + self.kappa * self.fi ** 2 * self.D[m] * self.c)
            for u in range(self.U):
                idx_u = self.M + m * (2 + self.U) + 2 + u
                if self.alpha[m, u] == 1 and self.Ru[m, u] > 0:
                    c[idx_u] = self.w2 * (
                            self.P[m, 1] * self.D[m] / self.Ru[m, u] + self.kappa * self.fu ** 2 * self.D[m] * self.c
                    )
                else:
                    c[idx_u] = 0
        return c

    def _build_constraints(self):
        num_vars = self.M + self.M * (2 + self.U) + self.M  # +M for x_m variables
        A_eq, b_eq, A_ub, b_ub = [], [], [], []

        # 分配比例和约束
        for m in range(self.M):
            row = np.zeros(num_vars)
            idx_l = self.M + m * (2 + self.U)
            idx_i = self.M + m * (2 + self.U) + 1
            row[idx_l] = 1
            row[idx_i] = 1
            for u in range(self.U):
                idx_u = self.M + m * (2 + self.U) + 2 + u
                row[idx_u] = self.alpha[m, u]
            A_eq.append(row)
            b_eq.append(1)

        # UAV 和基站的最大任务量约束
        for u in range(self.U):
            row = np.zeros(num_vars)
            for m in range(self.M):
                idx_u = self.M + m * (2 + self.U) + 2 + u
                row[idx_u] = self.alpha[m, u] * self.D[m]
            A_ub.append(row)
            b_ub.append(self.D_max_u)
        row = np.zeros(num_vars)
        for m in range(self.M):
            idx_i = self.M + m * (2 + self.U) + 1
            row[idx_i] = self.D[m]
        A_ub.append(row)
        b_ub.append(self.D_max_i)

        # 时延约束
        for m in range(self.M):
            # 本地时延约束
            row = np.zeros(num_vars)
            row[m] = -1
            idx_l = self.M + m * (2 + self.U)
            row[idx_l] = self.D[m] * self.c / self.fm if self.D[m] > 0 else 0
            A_ub.append(row)
            b_ub.append(0)

            # V2I 时延约束
            row = np.zeros(num_vars)
            row[m] = -1
            idx_i = self.M + m * (2 + self.U) + 1
            row[idx_i] = (self.D[m] / self.Ri[m] + self.D[m] * self.c / self.fi) if self.D[m] > 0 else 0
            A_ub.append(row)
            b_ub.append(-self.Qi[m] if self.D[m] > 0 else 0)

            # V2U 时延约束
            row = np.zeros(num_vars)
            row[m] = -1
            for u in range(self.U):
                idx_u = self.M + m * (2 + self.U) + 2 + u
                if self.D[m] > 0 and self.alpha[m, u] == 1 and self.Ru[m, u] > 0:
                    row[idx_u] = self.D[m] / self.Ru[m, u] + self.D[m] * self.c / self.fu
                else:
                    row[idx_u] = 0
            A_ub.append(row)
            b_ub.append(-self.Qu[m] if self.D[m] > 0 else 0)

        # T_m <= 1 + w3 * x_m 约束
        for m in range(self.M):
            row = np.zeros(num_vars)
            row[m] = 1
            row[self.M + self.M * (2 + self.U) + m] = -self.w3  # Coefficient for x_m
            A_ub.append(row)
            b_ub.append(0.9)  # Constant term

        return np.array(A_eq), np.array(b_eq), np.array(A_ub), np.array(b_ub)

    def _calculate_metrics(self, T, gamma_l, gamma_i, gamma_u):
        E_local = np.zeros(self.M)
        E_v2i = np.zeros(self.M)
        E_v2u = np.zeros(self.M)
        T_local = np.zeros(self.M)
        T_v2i = np.zeros(self.M)
        T_v2u = np.zeros(self.M)

        for m in range(self.M):
            E_local[m] = self.kappa * self.fm ** 2 * self.D[m] * self.c * gamma_l[m]
            T_local[m] = (self.D[m] * self.c / self.fm) * gamma_l[m] if self.D[m] > 0 else 0

            if self.D[m] > 0 and gamma_i[m] > 0:
                trans_comp_i = self.D[m] / self.Ri[m] + self.D[m] * self.c / self.fi
                E_v2i[m] = (self.P[m, 0] * (self.D[m] / self.Ri[m]) + self.kappa * self.fi ** 2 * self.D[m] * self.c) * \
                           gamma_i[m]
                T_v2i[m] = trans_comp_i * gamma_i[m] + self.Qi[m]
            else:
                E_v2i[m] = 0
                T_v2i[m] = 0

            for u in range(self.U):
                if self.D[m] > 0 and self.alpha[m, u] == 1 and self.Ru[m, u] > 0 and gamma_u[m, u] > 0:
                    trans_comp_u = self.D[m] / self.Ru[m, u] + self.D[m] * self.c / self.fu
                    E_v2u[m] += (self.P[m, 1] * (self.D[m] / self.Ru[m, u]) + self.kappa * self.fu ** 2 * self.D[
                        m] * self.c) * gamma_u[m, u]
                    T_v2u[m] += trans_comp_u * gamma_u[m, u]
                else:
                    T_v2u[m] += 0
            if T_v2u[m] > 0:
                T_v2u[m] += self.Qu[m]

        total_energy = E_local + E_v2i + E_v2u
        total_delay = np.maximum.reduce([T_local, T_v2i, T_v2u])

        return {
            'E_local': E_local, 'E_v2i': E_v2i, 'E_v2u': E_v2u, 'E_total': total_energy,
            'T_local': T_local, 'T_v2i': T_v2i, 'T_v2u': T_v2u, 'T_total': total_delay
        }

    def solve(self):
        c = self._build_objective()
        A_eq, b_eq, A_ub, b_ub = self._build_constraints()
        bounds = [(0, None)] * self.M + [(0, 1)] * (self.M * (2 + self.U)) + [(0, None)] * self.M  # Bounds for x_m

        c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
        A_eq = np.nan_to_num(A_eq, nan=0.0, posinf=0.0, neginf=0.0)
        A_ub = np.nan_to_num(A_ub, nan=0.0, posinf=0.0, neginf=0.0)
        b_eq = np.nan_to_num(b_eq, nan=0.0, posinf=0.0, neginf=0.0)
        b_ub = np.nan_to_num(b_ub, nan=0.0, posinf=0.0, neginf=0.0)

        res = linprog(c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

        if res.success:
            T = res.x[:self.M]
            gamma = res.x[self.M:self.M + self.M * (2 + self.U)].reshape(self.M, 2 + self.U)
            x = res.x[self.M + self.M * (2 + self.U):]  # Extract x_m values
            gamma_l = gamma[:, 0]
            gamma_i = gamma[:, 1]
            gamma_u = gamma[:, 2:]
            metrics = self._calculate_metrics(T, gamma_l, gamma_i, gamma_u)
            return {
                'T': T,
                'gamma_l': gamma_l,
                'gamma_i': gamma_i,
                'gamma_u': gamma_u,
                'x': x,  # Array of x_m values
                'objective_value': res.fun,
                **metrics
            }
        else:
            raise ValueError("Optimization failed: " + res.message)

    # def solve(self):
    #     c = self._build_objective()
    #     A_eq, b_eq, A_ub, b_ub = self._build_constraints()
    #     bounds = [(0, None)] * self.M + [(0, 1)] * (self.M * (2 + self.U))
    #
    #     c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
    #     A_eq = np.nan_to_num(A_eq, nan=0.0, posinf=0.0, neginf=0.0)
    #     A_ub = np.nan_to_num(A_ub, nan=0.0, posinf=0.0, neginf=0.0)
    #     b_eq = np.nan_to_num(b_eq, nan=0.0, posinf=0.0, neginf=0.0)
    #     b_ub = np.nan_to_num(b_ub, nan=0.0, posinf=0.0, neginf=0.0)
    #
    #     res = linprog(c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    #
    #     if res.success:
    #         T = res.x[:self.M]
    #         gamma = res.x[self.M:].reshape(self.M, 2 + self.U)
    #         gamma_l = gamma[:, 0]
    #         gamma_i = gamma[:, 1]
    #         gamma_u = gamma[:, 2:]
    #
    #         # 构造 (50, 7) 的分配比例矩阵
    #         allocation_ratios = np.zeros((self.M, 7))
    #         allocation_ratios[:, 0] = gamma_l
    #         allocation_ratios[:, 1] = gamma_i
    #         allocation_ratios[:, 2:] = gamma_u
    #
    #         # 计算其他指标
    #         metrics = self._calculate_metrics(T, gamma_l, gamma_i, gamma_u)
    #
    #         # 返回分配比例和所有结果
    #         return allocation_ratios, {
    #             'T': T,
    #             'objective_value': res.fun,
    #             **metrics
    #         }
    #     else:
    #         raise ValueError("Optimization failed: " + res.message)


def load_simulation_data(file_path, frame):
    """
    从 JSON 文件中读取仿真数据并转换为指定格式的 NumPy 数组
    """
        # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件 {file_path} 不存在")

    # 读取 JSON 文件
    with open(file_path, 'r') as f:
        simulation_data = json.load(f)

    # 假设我们处理第一帧数据（如果有多帧，可以修改为循环处理）
    frame_data = simulation_data[frame] if simulation_data else {}

    # 提取并转换为指定格式
    D = np.array(frame_data.get("task_loads", []))
    Ri = np.array(frame_data.get("V2I_rates", []))
    Ru = np.array(frame_data.get("V2U_rates", []))
    V2U = np.array(frame_data.get("v2u_connection_matrix", []))

    return D, Ri, Ru, V2U


def save_results_to_json(result, D, output_filename):
    # 创建要保存的数据字典
    data_to_save = {
        "overall_objective_value": float(result['objective_value']),
        "vehicles": []
    }

    # 为每辆车组织数据
    for m in range(len(D)):
        def convert_numpy(value):
            if isinstance(value, np.ndarray):
                if value.size == 1:
                    return float(value.item())
                else:
                    return [float(x) for x in value.flatten()]
            return float(value)

        vehicle_data = {
            "vehicle_id": m + 1,
            "task_load_mb": float(D[m]),
            "x_m": convert_numpy(result['x'][m]),  # Include x_m for each vehicle
            "allocation_ratios": {
                "local_gamma_l": convert_numpy(result['gamma_l'][m]),
                "base_station_gamma_i": convert_numpy(result['gamma_i'][m]),
                "uav_gamma_u": convert_numpy(result['gamma_u'][m])
            },
            "energy_consumption_joules": {
                "local": convert_numpy(result['E_local'][m]),
                "v2i": convert_numpy(result['E_v2i'][m]),
                "v2u": convert_numpy(result['E_v2u'][m]),
                "total": convert_numpy(result['E_total'][m])
            },
            "delay_seconds": {
                "local": convert_numpy(result['T_local'][m]),
                "v2i": convert_numpy(result['T_v2i'][m]),
                "v2u": convert_numpy(result['T_v2u'][m]),
                "total": convert_numpy(result['T'][m])
            }
        }
        data_to_save["vehicles"].append(vehicle_data)

    output_dir = os.path.dirname(output_filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_filename, 'w', encoding='utf-8') as f:
        json.dump(data_to_save, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    # Task loads (单位：Mbps)
    # 设置文件路径
    total_load = 30
    base_dir = "simulated_data"
    Pv2u_dB = 15
    Pv2i_dB = 23
    frame = 0

    # 确保 simulated_data 文件夹存在，如果不存在则创建
    os.makedirs(base_dir, exist_ok=True)

    # 构造完整的文件路径
    logdir = os.path.join(base_dir, f'simulation_data_{total_load}.json')

    try:
        # 加载数据
        D, Ri, Ru, V2U = load_simulation_data(logdir, frame)

        # 打印结果验证
        print("D shape:", D.shape)
        # print("D:", D)
        print("\nRi shape:", Ri.shape)
        # print("Ri:", Ri)
        print("\nRu shape:", Ru.shape)
        # print("Ru:", Ru)
        print("\nV2U shape:", V2U.shape)
        # print("V2U:", V2U)
    except Exception as e:
        print(f"错误: {str(e)}")

    # 初始化并求解
    Qi = np.ones(50) * 0.1
    Qu = np.ones(50) * 0.2
    Pv2u = 10 ** (Pv2u_dB / 10) / 1000
    Pv2i = 10 ** (Pv2i_dB / 10) / 1000
    optimizer = TaskAllocationOptimizer(D, V2U, Ru, Ri, Qi, Qu, Pv2u, Pv2i)
    result = optimizer.solve()

    # 输出详细结果
    print("Optimal Task Allocation (First 5 vehicles):")
    for m in range(min(10, len(D))):
        print(f"\nVehicle {m + 1}:")
        print(f"  Task Load (D): {D[m]} Mb")
        print(f"  Allocation Ratios:")
        print(f"    Local (gamma_l): {result['gamma_l'][m]:.4f}")
        print(f"    Base Station (gamma_i): {result['gamma_i'][m]:.4f}")
        print(f"    UAV (gamma_u): {result['gamma_u'][m]}")
        print(f"  Energy Consumption (Joules):")
        print(f"    Local: {result['E_local'][m]:.6f}")
        print(f"    V2I: {result['E_v2i'][m]:.6f}")
        print(f"    V2U: {result['E_v2u'][m]:.6f}")
        print(f"    Total: {result['E_total'][m]:.6f}")
        print(f"  Delay (Seconds):")
        print(f"    Local: {result['T_local'][m]:.6f}")
        print(f"    V2I: {result['T_v2i'][m]:.6f}")
        print(f"    V2U: {result['T_v2u'][m]:.6f}")
        print(f"    Total (T_m): {result['T'][m]:.6f}")
    print(f"\nOverall Objective Value: {result['objective_value']:.6f}")

    # 添加保存到JSON文件的部分
    output_filename = os.path.join(base_dir, f'optimization_results_{total_load}.json')
    save_results_to_json(result, D, output_filename)
    print(f"结果已保存到: {output_filename}")
