# maddpg_inference.py

import torch
import torch.nn as nn
import numpy as np
import os
import copy # 虽然推理不需要，但 Actor 定义可能依赖它（如果用 deepcopy 加载）

# ---------------------------------------------------------------------------
# 1. 必须包含 Actor 网络的定义 (与训练时完全一致)
# ---------------------------------------------------------------------------
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(Actor, self).__init__()
        # Tanh 输出范围是 [-1, 1]
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64), # 保持与训练时一致
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh() # 输出层激活函数
        )

    def forward(self, x):
        return self.net(x)

# ---------------------------------------------------------------------------
# 2. 定义推理类 MADDPGInference
# ---------------------------------------------------------------------------
class MADDPGInference:
    """
    用于加载训练好的 MADDPG Actor 模型并进行推理（获取处理后的任务分配比例）的类。
    """
    def __init__(self, n_vehicles, state_dim, action_dim, model_path):
        """
        初始化推理器并加载 Actor 模型。

        参数:
            n_vehicles (int): 车辆的数量。
            state_dim (int): 每个车辆的状态维度。
            action_dim (int): 每个车辆的原始动作维度 (通常是3: local, v2i, v2u)。
            model_path (str): 保存的 MADDPG 模型检查点文件路径 (.pth)。
        """
        self.n_vehicles = n_vehicles
        self.state_dim = state_dim
        self.action_dim = action_dim # 原始动作维度 (local, v2i, v2u)
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"MADDPG 推理器将使用设备: {self.device}")

        # 仅初始化 Actor 网络列表
        self.actors = self._load_actors()
        if self.actors is None:
            raise RuntimeError(f"未能成功加载 Actor 模型，请检查路径 '{model_path}' 和文件内容。")
        print(f"成功加载 {len(self.actors)} 个车辆的 Actor 模型。")

    def _load_actors(self):
        """
        私有方法：从检查点加载所有车辆的 Actor 模型权重。
        """
        if not os.path.exists(self.model_path):
            print(f"错误：找不到模型文件：{self.model_path}")
            return None

        try:
            # 加载整个检查点，因为 Actor 的 state_dict 存储在 'actors' 键下
            # map_location 确保在不同设备上也能正确加载
            checkpoint = torch.load(self.model_path, map_location=self.device)

            if 'actors' not in checkpoint or len(checkpoint['actors']) != self.n_vehicles:
                print(f"错误：模型文件 '{self.model_path}' 中缺少 'actors' 键或数量 ({len(checkpoint.get('actors', []))}) 与 n_vehicles ({self.n_vehicles}) 不匹配。")
                return None

            loaded_actors = []
            actor_state_dicts = checkpoint['actors']

            for i in range(self.n_vehicles):
                # 实例化 Actor 网络结构
                actor_net = Actor(self.state_dim, self.action_dim).to(self.device)

                # 加载对应的 state_dict
                actor_net.load_state_dict(actor_state_dicts[i])

                # !!! 非常重要：将模型设置为评估模式 !!!
                actor_net.eval()
                loaded_actors.append(actor_net)
                # print(f"  已加载 Actor {i}") # 可选的详细日志

            return loaded_actors
        except Exception as e:
            print(f"加载 Actor 模型时发生错误: {e}")
            return None

    def _get_raw_actions(self, states):
        """
        私有方法：获取所有车辆未经处理的原始动作输出（范围 [0, 1]）。
        """
        if len(states) != self.n_vehicles:
            raise ValueError(f"输入的状态数量 ({len(states)}) 与车辆数量 ({self.n_vehicles}) 不匹配。")

        raw_actions_list = []
        with torch.no_grad(): # 推理时不需要计算梯度
            for i in range(self.n_vehicles):
                # 状态转 Tensor 并移到设备
                state_tensor = torch.FloatTensor(states[i]).to(self.device)

                # 加 batch 维度
                if state_tensor.ndim == 1:
                    state_tensor = state_tensor.unsqueeze(0) # [state_dim] -> [1, state_dim]

                # 通过 Actor 网络获取动作，范围 [-1, 1]
                action_tanh = self.actors[i](state_tensor)

                # 将 [-1, 1] 映射到 [0, 1]
                action_0_1 = (action_tanh + 1) / 2

                # 移除 batch 维度, 移动到 CPU, 转 NumPy
                action_np = action_0_1.squeeze(0).cpu().numpy()
                raw_actions_list.append(action_np)

        return np.array(raw_actions_list) # shape: [n_vehicles, action_dim]

    def _compute_allocation_ratios(self, raw_actions, V2U_matrix):
        """
        私有方法：根据原始动作和 V2U 连接情况，计算归一化的任务分配比例。
        这部分逻辑直接来自于你提供的 compute_ratios 函数。

        参数:
            raw_actions (np.ndarray): shape [n_vehicles, 3]，每个动作值在 [0, 1] 范围。
            V2U_matrix (np.ndarray): shape [n_vehicles, n_uavs]，连接矩阵。

        返回:
            np.ndarray: shape [n_vehicles, 3]，归一化的分配比例 [local, v2i, v2u]。
        """
        local_ratio_raw = raw_actions[:, 0]
        v2i_ratio_raw = raw_actions[:, 1]
        v2u_ratio_raw = raw_actions[:, 2]

        normalized_local = np.zeros(self.n_vehicles)
        normalized_v2i = np.zeros(self.n_vehicles)
        normalized_v2u = np.zeros(self.n_vehicles)
        # v2u_ratios_per_uav = np.zeros((self.n_vehicles, V2U_matrix.shape[1])) # 如果需要，可以取消注释

        for i in range(self.n_vehicles):
            has_v2u = np.any(V2U_matrix[i]) # 检查车辆 i 是否连接到任何 UAV

            # 情况1：车辆 i 没有连接到 UAV
            if not has_v2u:
                # 只在 local 和 v2i 之间分配
                sum_ratios = local_ratio_raw[i] + v2i_ratio_raw[i]
                if sum_ratios > 1e-6: # 避免除以零
                    normalized_local[i] = local_ratio_raw[i] / sum_ratios
                    normalized_v2i[i] = v2i_ratio_raw[i] / sum_ratios
                else: # 如果两者都接近0，则均分（或根据需要设定默认值）
                    normalized_local[i] = 0.5
                    normalized_v2i[i] = 0.5
                normalized_v2u[i] = 0.0 # V2U 比例强制为 0

            # 情况2：车辆 i 连接到至少一个 UAV
            else:
                # 在 local, v2i, v2u 之间分配
                # connected_uav_index = np.argmax(V2U_matrix[i]) # 如果需要知道具体连接的 UAV
                sum_ratios = local_ratio_raw[i] + v2i_ratio_raw[i] + v2u_ratio_raw[i]
                if sum_ratios > 1e-6: # 避免除以零
                    normalized_local[i] = local_ratio_raw[i] / sum_ratios
                    normalized_v2i[i] = v2i_ratio_raw[i] / sum_ratios
                    normalized_v2u[i] = v2u_ratio_raw[i] / sum_ratios
                    # v2u_ratios_per_uav[i, connected_uav_index] = normalized_v2u[i] # 分配给具体UAV
                else: # 如果三者都接近0，则均分
                    normalized_local[i] = 1 / 3
                    normalized_v2i[i] = 1 / 3
                    normalized_v2u[i] = 1 / 3
                    # v2u_ratios_per_uav[i, connected_uav_index] = 1 / 3

        # 将 L, V2I, V2U 比例合并为一个数组返回
        allocation_ratios = np.stack([normalized_local, normalized_v2i, normalized_v2u], axis=1)
        # return allocation_ratios, v2u_ratios_per_uav # 如果需要，可以返回每个UAV的比例
        return allocation_ratios

    def get_actions(self, states, V2U_matrix):
        """
        公开方法：根据当前状态和 V2U 连接矩阵，获取所有车辆最终的任务分配比例。

        参数:
            states (list 或 np.ndarray): 包含每个车辆当前状态的列表或数组。
                                         例如: [state_vehicle_0, state_vehicle_1, ...]
                                         其中每个 state_vehicle_i 是一个 numpy 数组或 list，
                                         维度应为 self.state_dim。
            V2U_matrix (np.ndarray): 当前的 V2U 连接矩阵，shape [n_vehicles, n_uavs]。
                                     用于正确地进行动作归一化。

        返回:
            np.ndarray: 一个形状为 (n_vehicles, 3) 的 NumPy 数组，
                        包含每个车辆归一化的任务分配比例 [local_ratio, v2i_ratio, v2u_ratio]。
                        这个结果可以直接用于你的仿真环境计算负载分配。
        """
        # 1. 获取 Actor 网络输出的原始动作值 [0, 1]
        raw_actions = self._get_raw_actions(states)

        # 2. 根据 V2U 连接情况，将原始动作归一化为分配比例
        allocation_ratios = self._compute_allocation_ratios(raw_actions, V2U_matrix)

        return allocation_ratios


