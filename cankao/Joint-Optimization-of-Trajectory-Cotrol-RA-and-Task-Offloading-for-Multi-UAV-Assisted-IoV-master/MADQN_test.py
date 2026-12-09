# inference_agent.py

import torch
import torch.nn as nn
import numpy as np
import os

# ---------------------------------------------------------------------------
# 1. 必须包含 DuelingQNetwork 的定义 (与训练时完全一致)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 1. 必须包含 DuelingQNetwork 的定义 (与训练时完全一致)
# ---------------------------------------------------------------------------
class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.fc(x)
        out += residual
        return self.relu(out)

class DuelingQNetwork(nn.Module):
    def __init__(self, state_dim=159, action_dim=15):
        super().__init__()
        # 特征提取层（扩大容量 + 残差连接）
        self.feature_input = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
        
        self.res_blocks = nn.Sequential(
            ResidualBlock(256),
            ResidualBlock(256)
        )

        # 优势函数分支 (Advantage)
        self.advantage = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

        # 状态价值函数分支 (Value)
        self.value = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.feature_input(x)
        features = self.res_blocks(x)
        advantage = self.advantage(features)
        value = self.value(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)



# ---------------------------------------------------------------------------
# 2. 定义推理类 MADQNInference
# ---------------------------------------------------------------------------
class MADQNInference:
    """
    用于加载训练好的 MADQN 模型并进行推理（获取动作）的类。
    """
    def __init__(self, n_agents, state_dim, action_dim, model_directory):
        """
        初始化推理器并加载模型。

        参数:
            n_agents (int): 智能体（UAV）的数量。
            state_dim (int): 每个智能体的状态维度。
            action_dim (int): 每个智能体的动作维度。
            model_directory (str): 包含已保存模型文件 (agent_0.pth, agent_1.pth, ...) 的目录路径。
        """
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_directory = model_directory
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"推理器将使用设备: {self.device}")

        self.agent_nets = self._load_models()
        if self.agent_nets is None:
            raise RuntimeError(f"未能成功加载模型，请检查目录 '{model_directory}' 和文件。")
        print(f"成功加载 {len(self.agent_nets)} 个智能体的模型。")

    def _load_models(self):
        """
        私有方法：加载所有智能体的模型权重。
        """
        loaded_nets = []
        try:
            for i in range(self.n_agents):
                # 实例化网络结构
                agent_net = DuelingQNetwork(self.state_dim, self.action_dim).to(self.device)
                model_path = os.path.join(self.model_directory, f"agent_{i}.pth")

                if not os.path.exists(model_path):
                    print(f"错误：找不到智能体 {i} 的模型文件：{model_path}")
                    return None

                # 加载状态字典 (注意映射到正确的设备)
                agent_net.load_state_dict(torch.load(model_path, map_location=self.device))

                # !!! 非常重要：将模型设置为评估模式 !!!
                # 这会禁用 Dropout 层并使用批归一化层的运行统计数据。
                agent_net.eval()
                loaded_nets.append(agent_net)
                print(f"  已加载模型: {model_path}")

            return loaded_nets
        except Exception as e:
            print(f"加载模型时发生错误: {e}")
            return None

    def get_actions(self, states):
        """
        根据当前状态获取所有智能体的动作概率分布。

        参数:
            states (list 或 np.ndarray): 包含每个智能体当前状态的列表或数组。
                                         例如: [state_agent_0, state_agent_1, ...]
                                         其中每个 state_agent_i 是一个 numpy 数组或 list。

        返回:
            np.ndarray: 一个形状为 (n_agents, action_dim) 的 NumPy 数组，
                        包含每个智能体对其所有可能动作的概率分布。
                        这与你的 use_actions 函数期望的输入格式一致。
        """
        if len(states) != self.n_agents:
            raise ValueError(f"输入的状态数量 ({len(states)}) 与智能体数量 ({self.n_agents}) 不匹配。")

        action_probs_list = []
        # 在推理时不计算梯度，以提高速度和减少内存使用
        with torch.no_grad():
            for i in range(self.n_agents):
                # 将状态转换为 Tensor 并移动到指定设备
                state_tensor = torch.FloatTensor(states[i]).to(self.device)

                # 确保状态有 batch 维度 (网络通常期望 [batch_size, state_dim])
                if state_tensor.ndim == 1:
                    state_tensor = state_tensor.unsqueeze(0) # [state_dim] -> [1, state_dim]

                # 通过网络获取 Q 值
                q_values = self.agent_nets[i](state_tensor)

                # 计算动作概率 (使用 Softmax 将 Q 值转换为概率)
                # 这是确定性策略 (相当于训练中 epsilon = 0) 下的选择方式
                action_probs = torch.softmax(q_values/0.1, dim=-1)

                # 移除 batch 维度, 移动到 CPU, 转换为 NumPy 数组
                action_probs_np = action_probs.squeeze(0).cpu().numpy()
                action_probs_list.append(action_probs_np)

        # 将列表堆叠成一个 NumPy 数组
        return np.array(action_probs_list)


