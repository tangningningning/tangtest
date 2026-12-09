# -*- coding: utf-8 -*-
"""
Resource_DRL.py
DRL Agent for Joint RB and Power Allocation (DDPG-based)
Author: Generated for Ablation Study
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random


class Actor(nn.Module):
    """Actor Network: State -> Action (Power + Priority)"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(hidden_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            
            nn.Linear(128, 64),
            nn.ReLU(),
            
            nn.Linear(64, action_dim),
            nn.Sigmoid()  # Output in [0, 1]
        )
    
    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    """Critic Network: (State, Action) -> Q-value"""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(Critic, self).__init__()
        # State pathway
        self.state_net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
        
        # Action pathway
        self.action_net = nn.Sequential(
            nn.Linear(action_dim, 64),
            nn.ReLU()
        )
        
        # Merged pathway
        self.merged_net = nn.Sequential(
            nn.Linear(hidden_dim + 64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, state, action):
        state_feature = self.state_net(state)
        action_feature = self.action_net(action)
        merged = torch.cat([state_feature, action_feature], dim=-1)
        return self.merged_net(merged)


class ResourceDRLAgent:
    """DDPG Agent for Resource Allocation"""
    def __init__(self, n_vehicles=50, state_dim=4, action_dim=2, 
                 lr_actor=1e-4, lr_critic=1e-3, gamma=0.99, tau=0.005,
                 buffer_size=100000, device='cpu'):
        """
        Args:
            n_vehicles: Number of vehicles
            state_dim: State dimension per vehicle (4: Load, V2I_Channel, V2U_Channel, Connection)
            action_dim: Action dimension per vehicle (2: Power, Priority)
            lr_actor: Learning rate for Actor
            lr_critic: Learning rate for Critic
            gamma: Discount factor
            tau: Soft update parameter
            buffer_size: Replay buffer size
            device: 'cpu' or 'cuda'
        """
        self.n_vehicles = n_vehicles
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.device = torch.device(device)
        
        # Total dimensions
        total_state_dim = n_vehicles * state_dim
        total_action_dim = n_vehicles * action_dim
        
        # Networks
        self.actor = Actor(total_state_dim, total_action_dim).to(self.device)
        self.actor_target = Actor(total_state_dim, total_action_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(total_state_dim, total_action_dim).to(self.device)
        self.critic_target = Critic(total_state_dim, total_action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)
        
        # Replay buffer
        self.replay_buffer = deque(maxlen=buffer_size)
        
        # Noise for exploration
        self.noise_scale = 0.1
        self.noise_decay = 0.9995
        self.min_noise = 0.01
        
    def get_state_from_data(self, task_loads, v2i_channels, v2u_channels, v2u_matrix):
        """
        Construct state vector from environment data
        
        Args:
            task_loads: (n_vehicles,) array
            v2i_channels: (n_vehicles,) avg channel gain
            v2u_channels: (n_vehicles,) avg channel gain
            v2u_matrix: (n_vehicles, n_uavs) connection matrix
        
        Returns:
            state: (n_vehicles * 4,) normalized state vector
        """
        state = np.zeros((self.n_vehicles, self.state_dim))
        
        for i in range(self.n_vehicles):
            # Feature 1: Normalized Load
            state[i, 0] = task_loads[i] / 2.0  # Max load is 2
            
            # Feature 2: V2I Channel (normalized)
            state[i, 1] = (v2i_channels[i] + 120) / 50  # Rough normalization
            
            # Feature 3: V2U Channel (normalized)
            state[i, 2] = (v2u_channels[i] + 120) / 50 if np.any(v2u_matrix[i]) else 0.0
            
            # Feature 4: Connection Status
            state[i, 3] = 1.0 if np.any(v2u_matrix[i]) else 0.0
        
        return state.flatten()
    
    def select_action(self, state, add_noise=True):
        """
        Select action using current policy
        
        Args:
            state: (n_vehicles * state_dim,) state vector
            add_noise: Whether to add exploration noise
        
        Returns:
            action: (n_vehicles, 2) array [Power, Priority]
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0]
        
        # Reshape to (n_vehicles, 2)
        action = action.reshape(self.n_vehicles, self.action_dim)
        
        # Add exploration noise
        if add_noise:
            noise = np.random.normal(0, self.noise_scale, action.shape)
            action = np.clip(action + noise, 0, 1)
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer"""
        self.replay_buffer.append((state, action.flatten(), reward, next_state, done))
    
    def train(self, batch_size=64):
        """Train the agent using a batch from replay buffer"""
        if len(self.replay_buffer) < batch_size:
            return 0.0, 0.0
        
        # Sample batch
        batch = random.sample(self.replay_buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.FloatTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(np.array(rewards)).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).unsqueeze(1).to(self.device)
        
        # Update Critic
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + self.gamma * target_q * (1 - dones)
        
        current_q = self.critic(states, actions)
        critic_loss = nn.MSELoss()(current_q, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # Update Actor
        predicted_actions = self.actor(states)
        actor_loss = -self.critic(states, predicted_actions).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # Soft update target networks
        self.soft_update(self.actor, self.actor_target)
        self.soft_update(self.critic, self.critic_target)
        
        # Decay noise
        self.noise_scale = max(self.min_noise, self.noise_scale * self.noise_decay)
        
        return actor_loss.item(), critic_loss.item()
    
    def soft_update(self, source, target):
        """Soft update target network"""
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                self.tau * source_param.data + (1.0 - self.tau) * target_param.data
            )
    
    def save(self, path):
        """Save model"""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path):
        """Load model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        print(f"Model loaded from {path}")

def allocate_resources_from_action(action, task_loads, v2u_matrix, v2i_fading, v2u_fading):
    """
    Execute Link-Based Allocation Logic
    action: (N_Veh, 2) -> [Power, Priority]
    """
    n_Veh = len(task_loads)
    n_UAV = 5 # Fixed
    K_TOTAL = 110 # Total RB slots

    # 1. Parse Action
    power_actions = action[:, 0] # [0, 1]
    priority_scores = np.clip(action[:, 1], 0.1, 1.0) # [0.1, 1] Ensure minimum priority

    # Map Power to dBm [9, 23] -> [0, 1]
    power_dBm = power_actions * 14.0 + 9.0
    power_linear = 10**(power_dBm/10) / 1000.0
    power_matrix = np.column_stack((power_linear, power_linear)) # V2I and V2U share power

    # 2. Link Generation & Priority Inheritance
    links = [] # List of {'type': 'v2i'/'v2u', 'veh': v, 'uav': u, 'prio': s, 'load': l}
    total_priority_sum = 0

    for v in range(n_Veh):
        if task_loads[v] <= 0: continue # Ignore no-load vehicles

        # V2I Link
        prio = priority_scores[v]
        links.append({'type': 'v2i', 'veh': v, 'uav': None, 'prio': prio, 'load': task_loads[v]})
        total_priority_sum += prio

        # V2U Links
        for u in range(n_UAV):
            if v2u_matrix[v, u] == 1:
                # Inherit vehicle priority
                links.append({'type': 'v2u', 'veh': v, 'uav': u, 'prio': prio, 'load': task_loads[v]})
                total_priority_sum += prio

    # 3. Quota Calculation
    if total_priority_sum == 0: total_priority_sum = 1e-6

    allocations = [] # List of {'link_idx': i, 'quota': k}
    num_links = len(links)
    
    # Check if we can guarantee 1 RB per link
    if num_links <= K_TOTAL:
        # Give 1 RB to everyone first
        base_quota = 1
        remaining_rbs = K_TOTAL - num_links
    else:
        # Not enough RBs for everyone (rare), fall back to 0 base
        base_quota = 0
        remaining_rbs = K_TOTAL
        
    total_allocated = 0

    for i, link in enumerate(links):
        # Calculate extra quota from remaining RBs based on priority
        ratio = link['prio'] / total_priority_sum
        extra_quota = int(np.floor(remaining_rbs * ratio))
        
        quota = base_quota + extra_quota
        allocations.append({'link': link, 'quota': quota, 'ratio': ratio, 'idx': i})
        total_allocated += quota

    # Distribute remainder from rounding errors or remaining surplus
    remainder = K_TOTAL - total_allocated
    if remainder > 0:
        # Sort by ratio descending (give to highest contributors)
        allocations.sort(key=lambda x: x['ratio'], reverse=True)
        for i in range(remainder):
            allocations[i % len(allocations)]['quota'] += 1

    # 4. Specific RB Assignment (Channel-Aware)
    # Re-sort for assignment: Load Descending -> Priority Descending
    allocations.sort(key=lambda x: (x['link']['load'], x['link']['prio']), reverse=True)

    # Init RB Pool: 110 slots (flattened 2x55)
    # We need to pick specific (timeslot, rb) based on Fading
    # V2I Fading: (N, 55), V2U Fading: (N, U, 55)
    # We assume Fading is consistent across timeslots for simplicity or duplicate it

    # Prepare Output Structures
    V2I_alloc = [[] for _ in range(n_Veh)]
    V2U_alloc = [[[] for _ in range(n_UAV)] for _ in range(n_Veh)]
    detailed_alloc = {'v2i': {}, 'v2u': {}} # Init detailed allocation map

    used_rbs = set() # (t, r)
    all_rb_slots = [(t, r) for t in range(2) for r in range(55)] # 110 slots

    for item in allocations:
        link = item['link']
        quota = item['quota']
        if quota == 0: continue

        v = link['veh']

        # Get Channel Fading for all available RBs for this link
        candidates = []
        for slot in all_rb_slots:
            if slot in used_rbs: continue

            t, r = slot
            # Get fading value (smaller is better/stable)
            if link['type'] == 'v2i':
                gain = v2i_fading[v][r] # Using RB index r
            else:
                u = link['uav']
                gain = v2u_fading[v][u][r]

            candidates.append({'slot': slot, 'gain': gain})

        # Random Selection for Fairness
        # Instead of sorting by gain, we shuffle the candidates
        random.shuffle(candidates)

        # Pick random k
        picked = candidates[:quota]

        # Prepare Detailed Allocation for LLM
        if link['type'] == 'v2i':
            if v not in detailed_alloc['v2i']:
                detailed_alloc['v2i'][v] = []
        else:
            u = link['uav']
            if v not in detailed_alloc['v2u']:
                detailed_alloc['v2u'][v] = {}
            if u not in detailed_alloc['v2u'][v]:
                detailed_alloc['v2u'][v][u] = []

        for p in picked:
            slot = p['slot'] # (t, r)
            used_rbs.add(slot)
            
            if link['type'] == 'v2i':
                V2I_alloc[v].append(slot[1]) # Store RB ID for Rate Calc
                detailed_alloc['v2i'][v].append(slot) # Store (t, r) for LLM
            else:
                u = link['uav']
                V2U_alloc[v][u].append(slot[1])
                detailed_alloc['v2u'][v][u].append(slot)

    return [V2I_alloc, V2U_alloc], power_matrix, detailed_alloc
