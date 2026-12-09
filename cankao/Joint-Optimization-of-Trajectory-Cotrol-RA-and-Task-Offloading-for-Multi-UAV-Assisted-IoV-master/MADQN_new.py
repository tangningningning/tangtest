import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
from collections import deque
import random
from torch.utils.data.sampler import WeightedRandomSampler
import math


# Dueling DQN 网络结构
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
    # state_dim 默认值对应 n_Veh=50, n_UAV=5 的“坐标版状态”：
    # 2*50 + 3 + 3*(5-1) = 115
    # 动作空间：5(方向)×3(距离)×3(高度)=45
    def __init__(self, state_dim=115, action_dim=45):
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


# MADQN 智能体 (支持优先经验回放和软更新)
class MADQNAgent:
    def __init__(self, state_dim, action_dim, lr=0.0001, gamma=0.95, epsilon=1.0,
                 epsilon_min=0.01, epsilon_decay=0.9995, alpha=0.6, beta=0.6,
                 beta_increment=0.001, agent_id=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.alpha = alpha  # 控制采样优先级程度
        self.beta = beta  # 重要性采样权重调整
        self.beta_increment = beta_increment
        self.agent_id = agent_id  # 存储智能体ID，用于区分不同智能体

        # 为不同智能体设置不同的探索参数，促进多样性
        if agent_id is not None:
            self.epsilon = epsilon * (0.9 + 0.1 * (agent_id / 5))
            self.epsilon_min = epsilon_min * (0.01 + 0.01 * (agent_id / 5))
            self.epsilon_decay = epsilon_decay ** (1.0 - 0.0005 * (agent_id / 5))
        else:
            self.epsilon = epsilon
            self.epsilon_min = epsilon_min
            self.epsilon_decay = epsilon_decay

        # 优先经验回放参数
        self.priorities = deque(maxlen=100000)
        self.max_priority = 1.0  # 初始优先级

        # 主网络和目标网络 (Dueling架构)
        self.q_network = DuelingQNetwork(state_dim, action_dim)
        self.target_network = DuelingQNetwork(state_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        # 使用Adam优化器并添加权重衰减（L2正则化）
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr, weight_decay=1e-4)
        self.memory = deque(maxlen=100000)
        self.train_steps = 0

    def select_action(self, state, step=0):
        state = torch.FloatTensor(state)
        explore = random.random() < self.epsilon

        if explore:
            # if step < 10000:  # 训练初期完全随机探索
            random_probs = np.random.random(self.action_dim)
            action_probs = random_probs / random_probs.sum()
            # else:  # 训练后期使用Boltzmann探索
            #     with torch.no_grad():
            #         q_values = self.q_network(state)
            #         # 根据训练进度调整温度
            #         temperature = max(0.1, 1.0 * self.epsilon / self.epsilon_min)
            #         action_probs = torch.softmax(q_values / temperature, dim=-1).numpy()
        else:
            with torch.no_grad():
                q_values = self.q_network(state)
                # 利用时使用较低的温度使选择更确定
                action_probs = torch.softmax(q_values / 0.1, dim=-1).numpy()

        return action_probs

    def store_transition(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        # 新经验的优先级设为当前最大值
        self.priorities.append(self.max_priority)

    def sample_batch(self, batch_size):
        # 计算采样概率
        priorities = np.array(self.priorities)
        sampling_probs = priorities ** self.alpha
        sampling_probs /= sampling_probs.sum()

        # 使用WeightedRandomSampler采样
        indices = WeightedRandomSampler(
            weights=sampling_probs,
            num_samples=batch_size,
            replacement=True
        )
        indices = list(indices)

        # 计算重要性采样权重
        weights = (len(self.memory) * sampling_probs[indices]) ** (-self.beta)
        weights /= weights.max()

        # 更新beta
        self.beta = min(1.0, self.beta + self.beta_increment)

        batch = [self.memory[idx] for idx in indices]
        states, actions, rewards, next_states, dones = zip(*batch)

        return indices, states, actions, rewards, next_states, dones, torch.FloatTensor(weights)

    def train(self, batch_size, n_updates=5):
        if len(self.memory) < batch_size:
            return 0.0, 0.0

        total_loss = 0.0
        total_q = 0.0
        
        for _ in range(n_updates):
            # 优先采样
            indices, states, actions, rewards, next_states, dones, weights = self.sample_batch(batch_size)

            states = torch.FloatTensor(states)
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(next_states)
            dones = torch.FloatTensor(dones)

            # 计算当前Q值
            q_values = self.q_network(states)
            current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            total_q += current_q.mean().item()

            # 计算目标Q值 (Double DQN)
            with torch.no_grad():
                next_actions = self.q_network(next_states).argmax(1)
                next_q = self.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                target_q = rewards + self.gamma * next_q * (1 - dones)

            # 计算TD误差并更新优先级
            td_errors = (target_q - current_q).abs().detach().numpy()
            for idx, error in zip(indices, td_errors):
                self.priorities[idx] = error + 1e-5  # 避免零优先级
                self.max_priority = max(self.max_priority, error)

            # 计算加权损失
            loss = (weights * nn.MSELoss(reduction='none')(current_q, target_q)).mean()

            self.optimizer.zero_grad()
            loss.backward()
            # 添加梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()
            self.train_steps += 1

            # 软更新目标网络
            self.soft_update(tau=0.01)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return total_loss / n_updates, total_q / n_updates

    def soft_update(self, tau=0.01):
        """软更新目标网络参数"""
        for target_param, local_param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    def save(self, path):
        torch.save(self.q_network.state_dict(), path)

    def load(self, path):
        self.q_network.load_state_dict(torch.load(path))
        self.target_network.load_state_dict(self.q_network.state_dict())


# MADQN 训练器 (集中式训练分散式执行)
class MADQNTrainer:
    def __init__(self, n_agents, state_dim, action_dim, channel_manager, initial_uav_positions):
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.action_dim = action_dim

        # 创建带ID的智能体
        # epsilon=1.0, epsilon_decay=0.997 -> 800 epochs drops to ~0.09
        self.agents = [MADQNAgent(state_dim, action_dim, agent_id=i, epsilon_decay=0.997) for i in range(n_agents)]

        # 共享经验回放缓冲区
        self.shared_memory = deque(maxlen=50000)
        self.shared_priorities = deque(maxlen=50000)
        self.max_shared_priority = 1.0

        self.channel_manager = channel_manager
        self.loss_history = []
        self.steps = 0
        self.min_memory_size = 2000
        self.train_interval = 50
        self.train_updates = 10
        self.reset_interval = 2000
        self.initial_uav_positions = np.array(initial_uav_positions)
        self.current_uav_positions = self.initial_uav_positions.copy()

        # 参数共享设置
        self.param_share_interval = 500  # 参数共享频率
        self.param_share_tau = 0.1  # 参数共享软更新率

    def reset_uav_positions(self):
        """Reset UAV positions to initial positions"""
        self.current_uav_positions = self.initial_uav_positions.copy()
        print("Resetting UAV positions to initial configuration")
        return self.current_uav_positions

    def get_actions(self, states):
        actions = np.zeros((self.n_agents, self.action_dim))
        for i in range(self.n_agents):
            actions[i] = self.agents[i].select_action(states[i], step=self.steps)
        return actions

    def store_shared_experience(self, states, actions, rewards, next_states, dones):
        """将经验存储在共享回放缓冲区中"""
        self.shared_memory.append((states, actions, rewards, next_states, dones))
        # 将初始优先级设置为当前最大值
        self.shared_priorities.append(self.max_shared_priority)

    def sample_shared_batch(self, batch_size):
        """从共享回放缓冲区采样批次"""
        memory_len = len(self.shared_memory)
        if memory_len < batch_size:
            return None

        # 计算采样概率
        priorities = np.array(self.shared_priorities)
        sampling_probs = priorities ** self.agents[0].alpha  # 使用第一个智能体的alpha
        sampling_probs /= sampling_probs.sum()

        # 采样
        indices = WeightedRandomSampler(
            weights=sampling_probs,
            num_samples=batch_size,
            replacement=True
        )
        indices = list(indices)

        # 计算重要性权重
        beta = self.agents[0].beta  # 使用第一个智能体的beta
        weights = (memory_len * sampling_probs[indices]) ** (-beta)
        weights /= weights.max()

        batch = [self.shared_memory[idx] for idx in indices]
        all_states, all_actions, all_rewards, all_next_states, all_dones = zip(*batch)

        return indices, all_states, all_actions, all_rewards, all_next_states, all_dones, torch.FloatTensor(weights)

    def train_from_shared_experience(self, batch_size):
        """使用共享经验训练所有智能体"""
        batch_data = self.sample_shared_batch(batch_size)
        if batch_data is None:
            return 0.0

        indices, all_states, all_actions, all_rewards, all_next_states, all_dones, weights = batch_data

        avg_loss = 0.0
        # 使用所有智能体的经验训练每个智能体
        for i, agent in enumerate(self.agents):
            total_agent_loss = 0.0

            # 从多智能体批次中提取当前智能体的状态
            states = torch.FloatTensor([s[i] for s in all_states])
            actions = torch.LongTensor([a[i] for a in all_actions])
            rewards = torch.FloatTensor([r[i] for r in all_rewards])
            next_states = torch.FloatTensor([ns[i] for ns in all_next_states])
            dones = torch.FloatTensor([d[i] for d in all_dones])

            # 计算当前Q值
            current_q = agent.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            # 计算目标Q值 (Double DQN)
            with torch.no_grad():
                next_actions = agent.q_network(next_states).argmax(1)
                next_q = agent.target_network(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
                target_q = rewards + agent.gamma * next_q * (1 - dones)

            # 更新共享回放缓冲区中的优先级
            td_errors = (target_q - current_q).abs().detach().numpy()
            for idx, error in zip(indices, td_errors):
                self.shared_priorities[idx] = max(error + 1e-5, self.shared_priorities[idx])
                self.max_shared_priority = max(self.max_shared_priority, error)

            # 计算加权损失
            loss = (weights * nn.MSELoss(reduction='none')(current_q, target_q)).mean()

            agent.optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪以防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(agent.q_network.parameters(), 1.0)
            agent.optimizer.step()

            total_agent_loss += loss.item()
            avg_loss += total_agent_loss

        return avg_loss / len(self.agents)

    def share_parameters(self):
        """智能体之间的软参数共享"""
        # 计算所有智能体的参数平均值
        avg_params = {}
        for name, param in self.agents[0].q_network.named_parameters():
            avg_params[name] = param.data.clone() * 0.0

        # 计算平均值
        for agent in self.agents:
            for name, param in agent.q_network.named_parameters():
                avg_params[name] += param.data.clone() / len(self.agents)

        # 对每个智能体应用软更新
        for agent in self.agents:
            for name, param in agent.q_network.named_parameters():
                param.data.copy_(self.param_share_tau * avg_params[name] +
                                 (1 - self.param_share_tau) * param.data)

    def train(self, n_epochs, steps_per_epoch=50, batch_size=64, target_update_freq=50, save_freq=100):
        """
        Train the agents using Epoch-based training.
        """
        import csv
        
        # Initialize log file
        log_file = "training_log.csv"
        with open(log_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "Total_Reward", "Avg_Agent_Reward", "Avg_Loss", "Avg_Q_Value", "Epsilon"])

        for epoch in range(n_epochs):
            # 1. Reset Environment at the start of each epoch
            # Get new initial state after reset
            # Note: channel_manager.reset_environment() returns the initial state
            states = self.channel_manager.reset_environment()
            
            epoch_reward = np.zeros(self.n_agents)
            total_loss = 0.0
            total_q_val = 0.0
            train_steps_count = 0
            
            # 2. Run for fixed number of steps (e.g., 50)
            for step in range(steps_per_epoch):
                # Select actions
                actions = self.get_actions(states)
                
                # Execute actions (move UAVs)
                new_uav_positions = self.channel_manager.use_actions(actions)
                
                # Dynamic Environment: Move vehicles
                self.channel_manager.traffic_sim.renew_positions()
                new_veh_positions = np.array([veh.position for veh in self.channel_manager.traffic_sim.vehicles])
                
                # Calculate Reward
                # Note: We need V2U matrix for reward calculation
                v2u_connection_matrix = self.channel_manager.get_v2u_connection_matrix(new_veh_positions, new_uav_positions)
                rewards = self.channel_manager.get_reward(v2u_connection_matrix, new_uav_positions)
                
                # Get next state
                next_states = self.channel_manager.get_uav_state(new_uav_positions, new_veh_positions)
                
                # Check done (End of epoch)
                done = (step == steps_per_epoch - 1)
                
                # Store experience
                for i in range(self.n_agents):
                    action_idx = np.argmax(actions[i])
                    self.agents[i].store_transition(states[i], action_idx, rewards[i], next_states[i], done)
                    epoch_reward[i] += rewards[i]

                # Store shared experience
                self.store_shared_experience(states, [np.argmax(a) for a in actions], rewards, next_states, [done] * self.n_agents)

                # Move to next state
                states = next_states
                self.current_uav_positions = new_uav_positions
                self.steps += 1

                # Train
                if self.steps >= self.min_memory_size and self.steps % self.train_interval == 0:
                    # Individual Training
                    avg_loss = 0.0
                    avg_q = 0.0
                    for i in range(self.n_agents):
                        loss, q = self.agents[i].train(batch_size, self.train_updates)
                        self.loss_history.append(loss)
                        avg_loss += loss
                        avg_q += q
                    
                    avg_loss /= self.n_agents
                    avg_q /= self.n_agents
                    
                    total_loss += avg_loss
                    total_q_val += avg_q
                    train_steps_count += 1
                    
                    # Shared Experience Training
                    shared_loss = self.train_from_shared_experience(batch_size)

            # Record Metrics
            avg_epoch_loss = total_loss / train_steps_count if train_steps_count > 0 else 0
            avg_epoch_q = total_q_val / train_steps_count if train_steps_count > 0 else 0
            current_epsilon = self.agents[0].epsilon

            # End of Epoch Logging
            print(f"Epoch {epoch + 1}/{n_epochs} | Total Reward: {epoch_reward.sum():.2f} | Avg Loss: {avg_epoch_loss:.4f} | Avg Q: {avg_epoch_q:.4f} | Eps: {current_epsilon:.4f}")
            
            with open(log_file, "a", newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch + 1, epoch_reward.sum(), epoch_reward.mean(), avg_epoch_loss, avg_epoch_q, current_epsilon])
            
            # Target Network Update
            if epoch % target_update_freq == 0:
                for agent in self.agents:
                    agent.soft_update()

            # Parameter Sharing
            if epoch % (self.param_share_interval // 50) == 0: # Scaling interval to epochs roughly
                 self.share_parameters()

            # Save Model
            if epoch % save_freq == 0 and epoch > 0:
                self.save_models(f"models/epoch_{epoch}")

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

    # 初始UAV位置
    initial_uav_positions = [
        [75, 75, 75], [150, 150, 75], [75, 225, 75],
        [225, 75, 75], [225, 225, 75]
    ]

    # 初始化MADQN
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
    trainer.train(n_epochs=1000, steps_per_epoch=50, batch_size=64, target_update_freq=1, save_freq=200)