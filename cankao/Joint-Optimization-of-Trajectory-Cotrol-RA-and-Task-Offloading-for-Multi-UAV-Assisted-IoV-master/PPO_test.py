"""
PPO Inference Module for UAV Control
Used by main.py to load and run the trained PPO model.
"""

import torch
import torch.nn as nn
import numpy as np
import os


class ActorCritic(nn.Module):
    """Must match the training architecture exactly."""
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorCritic, self).__init__()
        
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
        
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()
        )
        
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim) - 0.5)
        
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        features = self.backbone(state)
        mean = self.actor_mean(features)
        value = self.critic(features)
        std = self.actor_logstd.exp().expand_as(mean)
        return mean, std, value


class PPOInference:
    """PPO Inference class for use in main.py simulation."""
    
    def __init__(self, state_dim=115, action_dim=15, model_path="models/ppo_final.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Load model
        self.network = ActorCritic(state_dim, action_dim).to(self.device)
        
        if os.path.exists(model_path):
            self.network.load_state_dict(torch.load(model_path, map_location=self.device))
            self.network.eval()
            print(f"[PPO] Loaded model from {model_path}")
        else:
            raise FileNotFoundError(f"PPO model not found at {model_path}")
        
        # Action scaling factors: [dx, dy, dz] * 5 UAVs
        # Horizontal max 15m, Vertical max 10m
        self.action_scale = np.array([15.0, 15.0, 10.0] * 5)
    
    def select_action(self, state):
        """
        Given a state, return the deterministic action (mean of policy).
        
        Args:
            state: numpy array of shape (115,) - global state
            
        Returns:
            action: numpy array of shape (5, 3) - [dx, dy, dz] for each UAV
        """
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            mean, _, _ = self.network(state_tensor)
            
            # Use mean (deterministic) for inference
            action_raw = mean.cpu().numpy().flatten()
            
            # Clip to [-1, 1] and scale
            action_clipped = np.clip(action_raw, -1.0, 1.0)
            action_scaled = action_clipped * self.action_scale
            
            # Reshape to (5, 3)
            action_reshaped = action_scaled.reshape(5, 3)
            
        return action_reshaped
    
    def get_new_positions(self, current_positions, state):
        """
        Compute new UAV positions given current positions and state.
        
        Args:
            current_positions: numpy array of shape (5, 3) - current [x, y, z]
            state: numpy array of shape (115,) - global state
            
        Returns:
            new_positions: numpy array of shape (5, 3) - new [x, y, z]
        """
        actions = self.select_action(state)
        new_positions = current_positions + actions
        
        # Boundary clipping
        new_positions[:, 0] = np.clip(new_positions[:, 0], 0, 300)  # X
        new_positions[:, 1] = np.clip(new_positions[:, 1], 0, 300)  # Y
        new_positions[:, 2] = np.clip(new_positions[:, 2], 50, 100)  # Z
        
        return new_positions
