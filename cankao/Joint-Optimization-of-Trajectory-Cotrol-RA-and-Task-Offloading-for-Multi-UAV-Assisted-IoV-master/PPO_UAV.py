
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import time
from collections import deque
import csv

# ==========================================
# 1. 网络定义 (Actor-Critic Shared Backbone)
# ==========================================
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorCritic, self).__init__()
        
        # 共享特征提取层
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
        
        # Actor Head (输出动作均值)
        # 动作范围: 水平[-15, 15], 垂直[-10, 10]
        # 我们输出 [-1, 1] 的值，然后在环境中缩放
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh() 
        )
        
        # Actor Logstd (可学习的标准差, 初始值较小以鼓励探索但不过分)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim) - 0.5)
        
        # Critic Head (输出状态价值)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        features = self.backbone(state)
        mean = self.actor_mean(features)
        value = self.critic(features)
        std = self.actor_logstd.exp().expand_as(mean)
        return mean, std, value

    def get_value(self, state):
        features = self.backbone(state)
        return self.critic(features)

    def get_action_and_value(self, state, action=None):
        features = self.backbone(state)
        mean = self.actor_mean(features)
        std = self.actor_logstd.exp().expand_as(mean)
        value = self.critic(features)
        
        dist = torch.distributions.Normal(mean, std)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        
        return action, log_prob, entropy, value


# ==========================================
# 2. PPO Agent
# ==========================================
class RunningMeanStd:
    """Running mean and std for reward normalization."""
    def __init__(self, epsilon=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x):
        batch_mean = np.mean(x)
        batch_var = np.var(x)
        batch_count = len(x)
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        self.var = M2 / tot_count
        self.count = tot_count

    def normalize(self, x):
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


class PPOAgent:
    def __init__(self, state_dim=115, action_dim=15, lr=1e-4, gamma=0.7, gae_lambda=0.95, 
                 clip_coef=0.1, ent_coef=0.02, vf_coef=0.5, max_grad_norm=0.5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

    def select_action(self, state):
        """
        选择动作 (Evaluation时使用均值，Training时采样)
        """
        with torch.no_grad():
            state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            mean, std, value = self.network(state)
            dist = torch.distributions.Normal(mean, std)
            action = dist.sample()
            
            # log_prob for the sampled action
            log_prob = dist.log_prob(action).sum(dim=-1).item()
            
        return action.cpu().numpy().flatten(), value.item(), log_prob

    def update(self, memory, batch_size=32, epochs=10):
        # 准备数据
        states = torch.FloatTensor(np.array(memory['states'])).to(self.device)
        actions = torch.FloatTensor(np.array(memory['actions'])).to(self.device)
        old_log_probs = torch.FloatTensor(np.array(memory['log_probs'])).to(self.device).view(-1, 1)
        advantages = torch.FloatTensor(np.array(memory['advantages'])).to(self.device).view(-1, 1)
        returns = torch.FloatTensor(np.array(memory['returns'])).to(self.device).view(-1, 1)
        values = torch.FloatTensor(np.array(memory['values'])).to(self.device).view(-1, 1)

        # 归一化 Advantage (重要技巧)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        dataset_size = states.size(0)
        indices = np.arange(dataset_size)
        
        total_loss_val = 0
        
        for _ in range(epochs):
            np.random.shuffle(indices)
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                idx = indices[start:end]
                
                mb_states = states[idx]
                mb_actions = actions[idx]
                mb_old_log_probs = old_log_probs[idx]
                mb_advantages = advantages[idx]
                mb_returns = returns[idx]
                
                # Forward pass
                _, new_log_probs, entropy, new_values = self.network.get_action_and_value(mb_states, mb_actions)
                
                # Policy Loss (Clipped Surrogate)
                ratio = (new_log_probs - mb_old_log_probs).exp()
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value Loss
                value_loss = 0.5 * ((new_values - mb_returns) ** 2).mean()
                
                # Entropy Loss (Bonus)
                entropy_loss = entropy.mean()
                
                # Total Loss
                loss = policy_loss - self.ent_coef * entropy_loss + self.vf_coef * value_loss
                
                # Backprop
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_loss_val += loss.item()
                
        return total_loss_val / (epochs * (dataset_size // batch_size))

    def save(self, path):
        torch.save(self.network.state_dict(), path)
        
    def load(self, path):
        self.network.load_state_dict(torch.load(path, map_location=self.device))


# ==========================================
# 3. Trainer Logic
# ==========================================
class PPOTrainer:
    def __init__(self, channel_manager):
        self.env = channel_manager
        
        # 定义状态和动作维度
        # State: 115 dim (as verified)
        # Action: 15 dim (5 UAVs * 3 coords)
        self.state_dim = 115
        self.action_dim = 15
        
        self.agent = PPOAgent(self.state_dim, self.action_dim)
        
        # 动作缩放因子
        # [dx, dy, dz] * 5 UAVs
        # Horizontal max 15m, Vertical max 10m
        self.action_scale = torch.tensor([15.0, 15.0, 10.0] * 5).float()
    
    def calculate_gae(self, rewards, values, next_value, dones):
        """Generalized Advantage Estimation"""
        advantages = np.zeros_like(rewards)
        last_gae_lam = 0
        
        # values 包含当前step的value
        # 需要计算 TD error: delta = r + gamma * V(s') * (1-d) - V(s)
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
                
            delta = rewards[t] + self.agent.gamma * next_val * (1 - dones[t]) - values[t]
            advantages[t] = last_gae_lam = delta + self.agent.gamma * self.agent.gae_lambda * (1 - dones[t]) * last_gae_lam
            
        returns = advantages + values
        return advantages, returns

    def train_loop(self, n_epochs=1000, steps_per_epoch=200, reset_interval=50):
        """
        改进版训练循环:
        - 每 reset_interval 步重置环境（避免陷入局部最优）
        - 输出每步平均奖励（而非累积奖励）
        """
        log_file = "ppo_training_log.csv"
        with open(log_file, "w", newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Epoch", "Avg_Reward_Per_Step", "Avg_Loss"])
            
        reward_normalizer = RunningMeanStd()  # 奖励归一化器
        
        for epoch in range(n_epochs):
            # 1. Reset Env at start of epoch
            state = self.env.reset_environment()
            global_state = state[0]
            
            memory = {
                'states': [], 'actions': [], 'log_probs': [], 
                'rewards': [], 'values': [], 'dones': []
            }
            
            ep_rewards = []  # 收集所有奖励用于计算平均值
            
            # 2. Collect Trajectories
            for step in range(steps_per_epoch):
                # 每 reset_interval 步重置环境
                if step > 0 and step % reset_interval == 0:
                    state = self.env.reset_environment()
                    global_state = state[0]
                
                # Select Action
                action_raw, value, log_prob = self.agent.select_action(global_state)
                action_clipped = np.clip(action_raw, -1.0, 1.0)
                action_env = action_clipped * self.action_scale.numpy()
                uav_actions_reshaped = action_env.reshape(5, 3)
                
                # Apply Actions
                new_uav_positions = self.apply_continuous_actions(uav_actions_reshaped)
                
                # Debug: 每10步输出一次动作和高度信息
                if step % 10 == 0 and epoch < 5:  # 只在前5个epoch输出
                    dz_actions = uav_actions_reshaped[:, 2]  # 提取dz分量
                    heights = new_uav_positions[:, 2]  # 当前高度
                    print(f"  [Debug] Step {step}: dz_actions={dz_actions.round(2)}, heights={heights.round(1)}")
                
                # Dynamic Environment Update
                self.env.traffic_sim.renew_positions()
                new_veh_positions = np.array([veh.position for veh in self.env.traffic_sim.vehicles])
                
                # Calculate Reward
                v2u_matrix = self.env.get_v2u_connection_matrix(new_veh_positions, new_uav_positions)
                covered_count = np.sum(np.sum(v2u_matrix, axis=1) > 0)
                reward = (covered_count / self.env.n_Veh) * 20.0  # Increased from 10.0
                
                # Distance Penalty
                for i in range(5):
                    for j in range(i+1, 5):
                        dist = np.linalg.norm(new_uav_positions[i] - new_uav_positions[j])
                        if dist < 50:
                            reward -= (50 - dist) * 0.1
                
                # Next State
                state_next_full = self.env.get_uav_state(new_uav_positions, new_veh_positions)
                global_state_next = state_next_full[0]
                
                # Done flag (reset at intervals or end of epoch)
                done = (step == steps_per_epoch - 1) or ((step + 1) % reset_interval == 0)
                
                # Store
                memory['states'].append(global_state)
                memory['actions'].append(action_raw)
                memory['log_probs'].append(log_prob)
                memory['rewards'].append(reward)
                memory['values'].append(value)
                memory['dones'].append(done)
                
                ep_rewards.append(reward)
                global_state = global_state_next
                
            # 3. Compute Advantages (GAE)
            _, _, next_val = self.agent.select_action(global_state)
            advantages, returns = self.calculate_gae(
                memory['rewards'], memory['values'], next_val, memory['dones']
            )
            memory['advantages'] = advantages
            memory['returns'] = returns
            
            # 4. Update Policy
            loss = self.agent.update(memory)
            
            # Compute average reward per step
            avg_reward = np.mean(ep_rewards)
            
            # Logging
            print(f"Epoch {epoch+1}/{n_epochs} | Avg Reward/Step: {avg_reward:.4f} | Loss: {loss:.4f}")
            with open(log_file, "a", newline='') as f:
                writer = csv.writer(f)
                writer.writerow([epoch + 1, avg_reward, loss])
                
            # Save Model
            if (epoch + 1) % 50 == 0:
                self.agent.save(f"models/ppo_epoch_{epoch+1}.pth")
                
        self.agent.save("models/ppo_final.pth")
        print("Training Complete.")

    def apply_continuous_actions(self, actions_3d):
        """
        actions_3d: (5, 3) matrix of [dx, dy, dz]
        Applies movement and CLIPS to boundaries.
        """
        current_uav_positions = np.array(list(self.env.uav_fleet.get_all_positions().values()))
        new_positions = current_uav_positions + actions_3d
        
        # Hard Clip for Boundaries
        # X, Y: [0, 300]
        # Z: [50, 100]
        new_positions[:, 0] = np.clip(new_positions[:, 0], 0, 300)
        new_positions[:, 1] = np.clip(new_positions[:, 1], 0, 300)
        new_positions[:, 2] = np.clip(new_positions[:, 2], 50, 100)
        
        # Update internal fleet (important for get_reward/state consistency)
        control_inputs = {}
        for i in range(5):
             # Just mock control inputs since we set position directly
             control_inputs[f"UAV_{i}"] = (0, 0, 0)
        
        # We manually update the position dict in fleet to reflect our change
        # The env expects us to use 'use_actions' usually, but here we bypass
        # to enforce our continuous control logic.
        self.env.uav_fleet.update_positions_direct(new_positions)
        
        return new_positions


if __name__ == "__main__":
    from UAV_motivated_MADRL import ChannelManager
    
    # 1. Init Environment
    n_Veh = 50
    n_UAV = 5
    n_RB = 55
    
    # Need to add 'update_positions_direct' to UAV_Fleet_Manager or monkey patch it
    # For now, let's Monkey Patch it here for safety without modifying other files
    from test_channal import UAV_Fleet_Manager
    def update_positions_direct(self, new_positions_array):
        for i, pos in enumerate(new_positions_array):
            self.uavs[f"UAV_{i}"].position = pos
    UAV_Fleet_Manager.update_positions_direct = update_positions_direct
    
    manager = ChannelManager(n_Veh, n_UAV, n_RB)
    
    # 2. Train
    trainer = PPOTrainer(manager)
    trainer.train_loop(n_epochs=1000, steps_per_epoch=200) # Increased for stable training
