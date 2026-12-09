import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, defaultdict
import random
import copy
from torch.utils.tensorboard import SummaryWriter
import time
import os


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh())

    def forward(self, x):
        return self.net(x)


class Critic(nn.Module):
    def __init__(self, full_state_dim, full_action_dim, n_vehicles, hidden_dim=128):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(full_state_dim + full_action_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_vehicles)  # 输出每个车辆的 Q 值
        )

    def forward(self, state, action):
        return self.net(torch.cat([state, action], dim=1))


class MADDPGTaskAllocator:
    def __init__(self, n_vehicles, n_uavs, state_dim=6, action_dim=3,
                 capacity=10000, batch_size=128, lr_actor=1e-4, lr_critic=1e-4,  # 修改：batch_size 从 64 增大到 128
                 gamma=0.95, tau=0.005, noise_std=0.2, log_dir="runs"):
        # 环境参数
        self.n_vehicles = n_vehicles
        self.n_uavs = n_uavs
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.possible_loads = [0.5, 1.0, 2.0]  # 固定任务负载选项（Mb）

        # 训练参数
        self.batch_size = batch_size  # 修改：增大到 128
        self.gamma = gamma
        self.tau = tau
        self.noise_std = noise_std
        self.noise_decay = 0.995
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
        self.experience_counter = 0
        self.update_interval = 100

        # 初始化网络（添加双 Critic）
        self.actors = [Actor(state_dim, action_dim) for _ in range(n_vehicles)]
        self.critic_1 = Critic(n_vehicles * state_dim, n_vehicles * action_dim, n_vehicles)  # 新增：Critic 1
        self.critic_2 = Critic(n_vehicles * state_dim, n_vehicles * action_dim, n_vehicles)  # 新增：Critic 2
        self.target_actors = [copy.deepcopy(actor) for actor in self.actors]
        self.target_critic_1 = copy.deepcopy(self.critic_1)  # 新增：目标 Critic 1
        self.target_critic_2 = copy.deepcopy(self.critic_2)  # 新增：目标 Critic 2

        # 优化器（为两个 Critic 分别定义优化器）
        self.actor_optimizers = [optim.Adam(actor.parameters(), lr=lr_actor) for actor in self.actors]
        self.critic_1_optimizer = optim.Adam(self.critic_1.parameters(), lr=lr_critic)  # 新增：Critic 1 优化器
        self.critic_2_optimizer = optim.Adam(self.critic_2.parameters(), lr=lr_critic)  # 新增：Critic 2 优化器

        # 经验回放
        self.memory = deque(maxlen=capacity)

        # 训练监控
        self.writer = SummaryWriter(log_dir=os.path.join(log_dir, f"experiment_{time.time()}"))
        self.episode = 0
        self.step = 0
        self.episode_stats = defaultdict(list)
        self.loss_history = {
            'critic_1': [],  # 修改：分别记录两个 Critic 的损失
            'critic_2': [],
            'actor': [],
            'total': []
        }

        # 性能统计
        self.reset_episode_stats()

    def reset_episode_stats(self):
        self.episode_stats = {
            'rewards': [],
            'delays': [],
            'energies': [],
            'actions': [],
            'q_values': []
        }

    def get_action(self, states, train=True):
        actions = []
        states = torch.FloatTensor(states)
        for i in range(self.n_vehicles):
            if train and np.random.random() < self.epsilon:
                action = np.random.uniform(0, 1, self.action_dim)
            else:
                with torch.no_grad():
                    action = self.actors[i](states[i].unsqueeze(0)).squeeze().cpu().numpy()
                    action = (action + 1) / 2  # 将 [-1, 1] 映射到 [0, 1]
                if train:
                    noise = np.random.normal(0, self.noise_std, size=self.action_dim)
                    action = np.clip(action + noise, 0, 1)
            actions.append(action)
        if train:
            self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)
        return np.array(actions)

    def store_experience(self, states, actions, reward, next_states, done):
        self.memory.append((states, actions, reward, next_states, done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return {
                'critic_1_loss': 0,  # 修改：返回两个 Critic 的损失
                'critic_2_loss': 0,
                'actor_loss': 0,
                'total_loss': 0,
                'avg_q_value': 0
            }

        # 从记忆池采样
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # 转换为张量
        states = torch.FloatTensor(np.array(states))
        actions = torch.FloatTensor(np.array(actions))
        rewards = torch.FloatTensor(np.array(rewards)).unsqueeze(-1)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(np.array(dones)).unsqueeze(-1)

        full_states = states.view(self.batch_size, -1)
        full_actions = actions.view(self.batch_size, -1)
        full_next_states = next_states.view(self.batch_size, -1)

        # Critic 更新（双 Critic）
        with torch.no_grad():
            next_actions = torch.stack([self.target_actors[j](next_states[:, j])
                                        for j in range(self.n_vehicles)], dim=1).view(self.batch_size, -1)
            target_Q1 = self.target_critic_1(full_next_states, next_actions)  # 新增：Critic 1 的目标 Q
            target_Q2 = self.target_critic_2(full_next_states, next_actions)  # 新增：Critic 2 的目标 Q
            target_Q = torch.min(target_Q1, target_Q2)  # 新增：取最小值以缓解过估计
            target_Q = rewards + (1 - dones) * self.gamma * target_Q

        # 更新 Critic 1
        current_Q1 = self.critic_1(full_states, full_actions)
        critic_1_loss = nn.MSELoss()(current_Q1, target_Q)
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_1.parameters(), 0.5)
        self.critic_1_optimizer.step()

        # 更新 Critic 2
        current_Q2 = self.critic_2(full_states, full_actions)
        critic_2_loss = nn.MSELoss()(current_Q2, target_Q)
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_2.parameters(), 0.5)
        self.critic_2_optimizer.step()

        # Actor 更新（使用 Critic 1 的 Q 值）
        actor_losses = []
        for i in range(self.n_vehicles):
            new_actions = torch.stack([self.actors[j](states[:, j]) if j == i
                                       else self.actors[j](states[:, j]).detach()
                                       for j in range(self.n_vehicles)], dim=1).view(self.batch_size, -1)
            actor_loss = -self.critic_1(full_states, new_actions)[:, i].mean()  # 使用 Critic 1

            self.actor_optimizers[i].zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(), 0.5)
            self.actor_optimizers[i].step()
            actor_losses.append(actor_loss.item())

        self.update_target_networks()

        avg_critic_1_loss = critic_1_loss.item()
        avg_critic_2_loss = critic_2_loss.item()
        avg_actor_loss = np.mean(actor_losses)
        avg_q_value = (current_Q1.mean().item() + current_Q2.mean().item()) / 2  # 平均 Q 值
        total_loss = avg_critic_1_loss + avg_critic_2_loss + avg_actor_loss

        self.loss_history['critic_1'].append(avg_critic_1_loss)
        self.loss_history['critic_2'].append(avg_critic_2_loss)
        self.loss_history['actor'].append(avg_actor_loss)
        self.loss_history['total'].append(total_loss)

        self.writer.add_scalar('Loss/critic_1', avg_critic_1_loss, self.step)
        self.writer.add_scalar('Loss/critic_2', avg_critic_2_loss, self.step)
        self.writer.add_scalar('Loss/actor', avg_actor_loss, self.step)
        self.writer.add_scalar('Loss/total', total_loss, self.step)
        self.writer.add_scalar('Q_value/mean', avg_q_value, self.step)
        self.writer.add_scalar('Exploration/noise_std', self.noise_std, self.step)

        self.step += 1

        return {
            'critic_1_loss': avg_critic_1_loss,
            'critic_2_loss': avg_critic_2_loss,
            'actor_loss': avg_actor_loss,
            'total_loss': total_loss,
            'avg_q_value': avg_q_value
        }

    def log_episode(self):
        if len(self.episode_stats['rewards']) == 0:
            return

        avg_reward = np.mean(self.episode_stats['rewards'])
        avg_delay = np.mean(self.episode_stats['delays'])
        avg_energy = np.mean(self.episode_stats['energies'])

        actions = np.array(self.episode_stats['actions'])
        print(f"Debug: actions shape = {actions.shape}")
        if actions.ndim == 3:
            local_ratio = np.mean(actions[:, :, 0])
            v2i_ratio = np.mean(actions[:, :, 1])
            v2u_ratio = np.mean(actions[:, :, 2])
        else:
            print(f"Warning: actions has unexpected shape {actions.shape}, skipping ratio calculation")
            local_ratio = v2i_ratio = v2u_ratio = 0.0

        self.writer.add_scalar('Episode/Reward', avg_reward, self.episode)
        self.writer.add_scalar('Episode/Delay', avg_delay, self.episode)
        self.writer.add_scalar('Episode/Energy', avg_energy, self.episode)
        self.writer.add_scalar('Action/Local', local_ratio, self.episode)
        self.writer.add_scalar('Action/V2I', v2i_ratio, self.episode)
        self.writer.add_scalar('Action/V2U', v2u_ratio, self.episode)

        print(f"Episode {self.episode}: Reward={avg_reward:.2f}, "
              f"Delay={avg_delay:.2f}s, Energy={avg_energy:.2f}J, "
              f"Actions(Local/V2I/V2U)={local_ratio:.2f}/{v2i_ratio:.2f}/{v2u_ratio:.2f}")

        self.episode += 1
        self.reset_episode_stats()

    def update_target_networks(self):
        for i in range(self.n_vehicles):
            for target, source in zip(self.target_actors[i].parameters(), self.actors[i].parameters()):
                target.data.copy_(self.tau * source.data + (1 - self.tau) * target.data)
        for target, source in zip(self.target_critic_1.parameters(), self.critic_1.parameters()):
            target.data.copy_(self.tau * source.data + (1 - self.tau) * target.data)
        for target, source in zip(self.target_critic_2.parameters(), self.critic_2.parameters()):
            target.data.copy_(self.tau * source.data + (1 - self.tau) * target.data)

    def save_models(self, path):
        torch.save({
            'actors': [actor.state_dict() for actor in self.actors],
            'critic_1': self.critic_1.state_dict(),  # 修改：保存两个 Critic
            'critic_2': self.critic_2.state_dict(),
            'actor_optimizers': [opt.state_dict() for opt in self.actor_optimizers],
            'critic_1_optimizer': self.critic_1_optimizer.state_dict(),
            'critic_2_optimizer': self.critic_2_optimizer.state_dict(),
            'episode': self.episode,
            'step': self.step,
            'noise_std': self.noise_std
        }, path)

    def load_models(self, path):
        checkpoint = torch.load(path)
        for i in range(self.n_vehicles):
            self.actors[i].load_state_dict(checkpoint['actors'][i])
            self.actor_optimizers[i].load_state_dict(checkpoint['actor_optimizers'][i])
            self.target_actors[i].load_state_dict(checkpoint['actors'][i])
        self.critic_1.load_state_dict(checkpoint['critic_1'])  # 修改：加载两个 Critic
        self.critic_2.load_state_dict(checkpoint['critic_2'])
        self.critic_1_optimizer.load_state_dict(checkpoint['critic_1_optimizer'])
        self.critic_2_optimizer.load_state_dict(checkpoint['critic_2_optimizer'])
        self.target_critic_1.load_state_dict(checkpoint['critic_1'])
        self.target_critic_2.load_state_dict(checkpoint['critic_2'])

        self.episode = checkpoint.get('episode', 0)
        self.step = checkpoint.get('step', 0)
        self.noise_std = checkpoint.get('noise_std', 0.2)

    def compute_ratios(self, actions, V2U_matrix):
        local_ratio = actions[:, 0]
        v2i_ratio = actions[:, 1]
        v2u_ratio = actions[:, 2]

        normalized_local = np.zeros(self.n_vehicles)
        normalized_v2i = np.zeros(self.n_vehicles)
        normalized_v2u = np.zeros(self.n_vehicles)
        v2u_ratios_per_uav = np.zeros((self.n_vehicles, self.n_uavs))

        for i in range(self.n_vehicles):
            has_v2u = np.any(V2U_matrix[i])
            if not has_v2u:
                sum_ratios = local_ratio[i] + v2i_ratio[i]
                if sum_ratios > 0:
                    normalized_local[i] = local_ratio[i] / sum_ratios
                    normalized_v2i[i] = v2i_ratio[i] / sum_ratios
                else:
                    normalized_local[i] = 0.5
                    normalized_v2i[i] = 0.5
                normalized_v2u[i] = 0.0
            else:
                connected_uav = np.argmax(V2U_matrix[i])
                sum_ratios = local_ratio[i] + v2i_ratio[i] + v2u_ratio[i]
                if sum_ratios > 0:
                    normalized_local[i] = local_ratio[i] / sum_ratios
                    normalized_v2i[i] = v2i_ratio[i] / sum_ratios
                    normalized_v2u[i] = v2u_ratio[i] / sum_ratios
                    v2u_ratios_per_uav[i, connected_uav] = normalized_v2u[i]
                else:
                    normalized_local[i] = 1 / 3
                    normalized_v2i[i] = 1 / 3
                    normalized_v2u[i] = 1 / 3
                    v2u_ratios_per_uav[i, connected_uav] = 1 / 3

        return normalized_local, normalized_v2i, normalized_v2u, v2u_ratios_per_uav

    def compute_allocation_ratios(self, V2U_matrix, V2I_rates, V2U_rates, task_load, P_v2i, P_v2u):
        states = np.zeros((self.n_vehicles, self.state_dim))
        for i in range(self.n_vehicles):
            states[i] = [
                task_load[i],
                V2I_rates[i]/3,
                P_v2i[i],
                (np.max(V2U_rates[i]) if np.any(V2U_matrix[i]) else 0)/3,
                P_v2u[i],
                float(np.any(V2U_matrix[i]))
            ]

        actions = self.get_action(states, train=True)
        local_ratio, v2i_ratio, v2u_ratio, _ = self.compute_ratios(actions, V2U_matrix)
        allocation_ratios = np.column_stack((local_ratio, v2i_ratio, v2u_ratio))
        local_load = task_load * local_ratio

        return states, allocation_ratios, local_load

    def compute_metrics_and_train(self, states, actions, local_load, next_states, total_delay, total_energy,
                                  per_vehicle_delay, per_vehicle_energy, v2i_load, v2u_load_per_uav,
                                  P_v2u_dBm=15, P_v2i_dBm=23, f_local=0.5e9, f_uav=5e9, f_bs=9e9,
                                  cycles_per_bit=1000, k=1e-26):
        P_v2u = 10 ** (P_v2u_dBm / 10) / 1000
        P_v2i = 10 ** (P_v2i_dBm / 10) / 1000

        base_reward = - (1 * total_delay + 0.005 * total_energy) / 20
        local_load_penalty = 0
        local_load_exceed = local_load > 0.5
        if np.any(local_load_exceed):
            local_load_penalty = -0.1 * np.sum(local_load_exceed)

        delay_penalty = 0
        delay_exceed = per_vehicle_delay > 1
        if np.any(delay_exceed):
            delay_penalty = -0.2 * np.sum(delay_exceed)

        v2i_total_load = np.sum(v2i_load)
        v2i_load_penalty = 0
        if v2i_total_load > 9:
            v2i_load_penalty = -1

        v2u_load_per_uav_sum = np.sum(v2u_load_per_uav, axis=0)
        v2u_load_penalty = 0
        exceed_uavs = v2u_load_per_uav_sum > 5
        if np.any(exceed_uavs):
            v2u_load_penalty = -0.5 * np.sum(exceed_uavs)

        reward = base_reward + local_load_penalty + delay_penalty + v2i_load_penalty + v2u_load_penalty + 4

        self.store_experience(states, actions, reward, next_states, False)
        self.experience_counter += 1

        train_metrics = {'critic_1_loss': 0, 'critic_2_loss': 0, 'actor_loss': 0, 'total_loss': 0, 'avg_q_value': 0}
        if self.experience_counter >= self.update_interval:
            train_metrics = self.train_step()
            self.update_target_networks()
            self.log_episode()
            print(f"Step {self.step}: "
                  f"Critic_1 Loss={train_metrics['critic_1_loss']:.4f}, "
                  f"Critic_2 Loss={train_metrics['critic_2_loss']:.4f}, "
                  f"Actor Loss={train_metrics['actor_loss']:.4f}, "
                  f"Total Loss={train_metrics['total_loss']:.4f}, "
                  f"Avg Q={train_metrics['avg_q_value']:.4f}")
            self.experience_counter = 0

        return reward, train_metrics



