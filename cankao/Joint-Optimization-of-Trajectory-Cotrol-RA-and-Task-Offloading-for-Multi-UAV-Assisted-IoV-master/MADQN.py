import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
from collections import deque
import random
from torch.utils.data.sampler import WeightedRandomSampler
import math


# Dueling DQN 网络结构（保持不变）
class DuelingQNetwork(nn.Module):
    # state_dim 默认值对应 n_Veh=50, n_UAV=5 的“坐标版状态”：
    # 2*50 + 3 + 3*(5-1) = 115
    # 动作空间：5(方向)×3(距离)×3(高度)=45
    def __init__(self, state_dim=115, action_dim=45):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU()
        )

        self.advantage = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, action_dim)
        )

        self.value = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        features = self.feature(x)
        advantage = self.advantage(features)
        value = self.value(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


# MADQN 智能体（调整动作选择逻辑）
class MADQNAgent:
    def __init__(self, state_dim, action_dim, lr=0.0001, gamma=0.95, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.9997):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.q_network = DuelingQNetwork(state_dim, action_dim)
        self.target_network = DuelingQNetwork(state_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.train_steps = 0

    def select_action(self, state):
        state = torch.FloatTensor(state)
        if random.random() < self.epsilon:
            # 随机探索：生成均匀随机概率分布
            random_probs = np.random.random(self.action_dim)
            action_probs = random_probs / random_probs.sum()
        else:
            # 利用策略：基于 Q 值生成概率分布
            with torch.no_grad():
                q_values = self.q_network(state)
                action_probs = torch.softmax(q_values / 0.1, dim=-1).numpy()
        # 按概率分布随机选择动作索引
        action_idx = np.random.choice(self.action_dim, p=action_probs)
        return action_idx  # 返回动作索引，而不是概率分布

    def train(self, batch_size, n_updates, shared_memory, shared_priorities, alpha=0.6, beta=1.0, beta_increment=0.001):
        if len(shared_memory) < batch_size:
            return 0.0

        total_loss = 0.0
        max_priority = max(shared_priorities)

        for _ in range(n_updates):
            # 计算采样概率
            priorities = np.array(shared_priorities)
            sampling_probs = priorities ** alpha
            sampling_probs /= sampling_probs.sum()

            # 使用 WeightedRandomSampler 采样
            indices = WeightedRandomSampler(
                weights=sampling_probs,
                num_samples=batch_size,
                replacement=True
            )
            indices = list(indices)

            # 计算重要性采样权重
            weights = (len(shared_memory) * sampling_probs[indices]) ** (-beta)
            weights /= weights.max()

            # 更新 beta
            beta = min(1.0, beta + beta_increment)

            batch = [shared_memory[idx] for idx in indices]
            states, actions, rewards, next_states, dones = zip(*batch)

            states = torch.FloatTensor(states)
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(next_states)
            dones = torch.FloatTensor(dones)

            # 计算当前 Q 值
            current_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            # 计算目标 Q 值 (Double DQN)
            with torch.no_grad():
                next_actions = self.q_network(next_states).argmax(1)
                next_q = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                target_q = rewards + self.gamma * next_q * (1 - dones)

            # 计算 TD 误差并更新优先级
            td_errors = (target_q - current_q).abs().detach().numpy()
            for idx, error in zip(indices, td_errors):
                shared_priorities[idx] = error + 1e-5  # 避免零优先级
                max_priority = max(max_priority, error)

            # 计算加权损失
            loss = (torch.FloatTensor(weights) * nn.MSELoss(reduction='none')(current_q, target_q)).mean()

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            self.train_steps += 1

            # 软更新目标网络
            self.soft_update(tau=0.01)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return total_loss / n_updates

    def soft_update(self, tau=0.01):
        for target_param, local_param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, path):
        torch.save(self.q_network.state_dict(), path)

    def load(self, path):
        self.q_network.load_state_dict(torch.load(path))
        self.target_network.load_state_dict(self.q_network.state_dict())


# MADQN 训练器（调整动作选择和存储逻辑）
class MADQNTrainer:
    def __init__(self, n_agents, state_dim, action_dim, channel_manager, initial_uav_positions):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agents = [MADQNAgent(state_dim, action_dim) for _ in range(n_agents)]
        self.channel_manager = channel_manager
        self.loss_history = []
        self.steps = 0
        self.min_memory_size = 2000
        self.train_interval = 50
        self.train_updates = 10
        self.reset_interval = 2000
        self.initial_uav_positions = np.array(initial_uav_positions)
        self.current_uav_positions = self.initial_uav_positions.copy()

        # 共享经验池和优先级
        self.shared_memory = deque(maxlen=100000)
        self.shared_priorities = deque(maxlen=100000)
        self.max_priority = 1.0
        self.alpha = 0.6  # 优先级采样参数
        self.beta = 0.4  # 初始重要性采样权重
        self.beta_increment = 0.001

    def reset_uav_positions(self):
        self.current_uav_positions = self.initial_uav_positions.copy()
        print("Resetting UAV positions to initial configuration")
        return self.current_uav_positions

    def get_actions(self, states):
        actions = np.zeros(self.n_agents, dtype=int)  # 存储动作索引
        for i in range(self.n_agents):
            actions[i] = self.agents[i].select_action(states[i])
        return actions

    def train(self, n_iterations, batch_size=64, target_update_freq=50, save_freq=10000):
        veh_positions = np.array([veh.position for veh in self.channel_manager.traffic_sim.vehicles])
        # 坐标版状态不再依赖密度矩阵

        for episode in range(n_iterations):
            print(f"Episode {episode + 1}/{n_iterations}")

            states = self.channel_manager.get_uav_state(self.current_uav_positions, veh_positions=veh_positions)
            total_reward = np.zeros(self.n_agents)
            done = False

            # 获取动作（动作索引）
            actions = self.get_actions(states)
            if self.steps > 0 and self.steps % 1000 == 0:
                print('actions', actions)

            # 执行动作并获取奖励
            new_uav_positions = self.channel_manager.use_actions(actions)  # 假设 use_actions 接受动作索引
            v2u_connection_matrix = self.channel_manager.get_v2u_connection_matrix(veh_positions, new_uav_positions)
            rewards = self.channel_manager.get_reward(v2u_connection_matrix, new_uav_positions)

            # 重置位置和车辆分布
            if self.steps > 0 and self.steps % self.reset_interval == 0:
                self.current_uav_positions = self.reset_uav_positions()
                self.channel_manager.traffic_sim.renew_positions()
                new_veh_positions = np.array([veh.position for veh in self.channel_manager.traffic_sim.vehicles])
                veh_positions = new_veh_positions

            next_states = self.channel_manager.get_uav_state(new_uav_positions, veh_positions=veh_positions)

            # 存储经验到共享池
            for i in range(self.n_agents):
                action_idx = actions[i]  # 直接使用按概率分布选择的动作索引
                self.shared_memory.append((states[i], action_idx, rewards[i], next_states[i], done))
                self.shared_priorities.append(self.max_priority)
                total_reward[i] += rewards[i]

            self.steps += 1

            # 训练
            if self.steps >= self.min_memory_size and self.steps % self.train_interval == 0:
                avg_loss = 0.0
                for i in range(self.n_agents):
                    loss = self.agents[i].train(
                        batch_size, self.train_updates, self.shared_memory, self.shared_priorities,
                        self.alpha, self.beta, self.beta_increment
                    )
                    self.loss_history.append(loss)
                    avg_loss += loss
                    self.max_priority = max(self.shared_priorities)  # 更新全局最大优先级
                avg_loss /= self.n_agents
                self.beta = min(1.0, self.beta + self.beta_increment)  # 更新 beta
                print(f"Training at step {self.steps}, Avg Loss: {avg_loss:.4f}")

            # 更新目标网络
            if episode % target_update_freq == 0:
                for agent in self.agents:
                    agent.soft_update()

            # 保存模型
            if episode % save_freq == 0 and episode > 0:
                self.save_models(f"models/episode_{episode}")

            # 更新位置
            self.current_uav_positions = new_uav_positions

            print(f"Total Rewards: {total_reward}")

        self.save_models("models/final")

    def save_models(self, directory):
        os.makedirs(directory, exist_ok=True)
        for i, agent in enumerate(self.agents):
            agent.save(os.path.join(directory, f"agent_{i}.pth"))

    def load_models(self, directory):
        for i, agent in enumerate(self.agents):
            agent.load(os.path.join(directory, f"agent_{i}.pth"))


if __name__ == "__main__":
    from UAV_motivated_MADRL import ChannelManager

    # 初始化环境
    n_Veh = 50
    n_UAV = 5
    n_RB = 55
    manager = ChannelManager(n_Veh, n_UAV, n_RB)

    # 初始无人机位置
    initial_uav_positions = [
        [75, 75, 60], [150, 150, 60], [75, 225, 60],
        [225, 75, 60], [225, 225, 60]
    ]

    # 初始化 MADQN
    # 坐标版状态维度：2*n_Veh + 3 + 3*(n_UAV-1)
    state_dim = 2 * n_Veh + 3 + 3 * (n_UAV - 1)
    action_dim = 45
    trainer = MADQNTrainer(
        n_agents=n_UAV,
        state_dim=state_dim,
        action_dim=action_dim,
        channel_manager=manager,
        initial_uav_positions=initial_uav_positions
    )

    # 训练
    trainer.train(n_iterations=50000)
