# -*- coding: utf-8 -*-
"""
Train_Resource_DRL.py
Training script for DRL-based Resource Allocation with Environment Caching
"""

import numpy as np
import os
import json
import torch
import math as mt
from tqdm import tqdm
from Resource_DRL import ResourceDRLAgent, allocate_resources_from_action
from UAV_motivated_MADRL import ChannelManager
from TaskAllocation import TaskAllocationOptimizer

# Configuration
N_VEH = 50
N_UAV = 5
N_RB = 55
TOTAL_BANDWIDTH = 10e6
K_TOTAL = 110  # Total RB slots (55 RBs * 2 Timeslots)
EPISODES = 50  # Number of episodes for cache generation
TRAIN_STEPS = 5000  # Number of training steps
BATCH_SIZE = 64
CACHE_DIR = "env_cache"
MODEL_DIR = "models_drl_resource"

def assign_task_loads(n_Veh, total_load=50, min_loaded_vehs=30):
    load_options = [0, 0.5, 1, 2]
    probabilities = [0.2, 0.35, 0.40, 0.05]
    if total_load == 50:
        probabilities = [0.05, 0.1, 0.75, 0.10]
    if n_Veh < min_loaded_vehs:
        raise ValueError("车辆总数必须大于等于最少负载车辆数")
    while True:
        loads = np.random.choice(load_options, size=n_Veh, p=probabilities)
        current_total = np.sum(loads)
        loaded_vehs = np.sum(loads > 0)
        if loaded_vehs >= min_loaded_vehs and abs(current_total - total_load) < 0.5:
            diff = total_load - current_total
            if diff != 0:
                adjustable_vehs = np.where(loads < 2)[0]
                if len(adjustable_vehs) > 0:
                    idx = np.random.choice(adjustable_vehs)
                    new_load = loads[idx] + diff
                    if new_load in load_options and new_load >= 0:
                        loads[idx] = new_load
                        break
            else:
                break
    return loads

def update_channels(manager, new_veh_positions, uav_positions, delta_distance):
    manager.v2i_channel.update_positions(new_veh_positions)
    manager.v2i_channel.update_pathloss()
    manager.v2i_channel.update_shadow(delta_distance)
    manager.v2i_channel.update_fast_fading()
    manager.v2u_channel.uavs = uav_positions
    manager.v2u_channel.vehicles = new_veh_positions
    manager.v2u_channel.update_pathloss()
    manager.v2u_channel.update_fast_fading()

def get_v2u_connection_matrix(manager, veh_positions, uav_positions, taskloads):
    v2u_connection_matrix = np.zeros((manager.n_Veh, manager.n_UAV), dtype=int)
    uav_radii = manager.uav_fleet.get_all_coverage_radii()

    # 记录每个无人机的当前负载
    uav_loads = np.zeros(manager.n_UAV)

    # 第一步：处理只在一个无人机覆盖范围内或不在任何覆盖范围内的车辆
    for i in range(manager.n_Veh):
        veh_x, veh_y = veh_positions[i]
        valid_uavs = []  # 存储覆盖当前车辆的无人机索引
        for j in range(manager.n_UAV):
            uav_x, uav_y, _ = uav_positions[j]
            distance = mt.sqrt((veh_x - uav_x) ** 2 + (veh_y - uav_y) ** 2)
            if distance <= uav_radii[f"UAV_{j}"]:
                valid_uavs.append((distance, j))

        # 如果只有一个无人机覆盖，连接到该无人机
        if len(valid_uavs) == 1:
            _, uav_idx = valid_uavs[0]
            v2u_connection_matrix[i, uav_idx] = 1
            uav_loads[uav_idx] += taskloads[i]

    # 第二步：处理在多个无人机覆盖范围内的车辆
    for i in range(manager.n_Veh):
        # 跳过已分配的车辆
        if np.sum(v2u_connection_matrix[i]) > 0:
            continue

        veh_x, veh_y = veh_positions[i]
        valid_uavs = []
        for j in range(manager.n_UAV):
            uav_x, uav_y, _ = uav_positions[j]
            distance = mt.sqrt((veh_x - uav_x) ** 2 + (veh_y - uav_y) ** 2)
            if distance <= uav_radii[f"UAV_{j}"]:
                valid_uavs.append((distance, j))

        # 如果有多个无人机覆盖，选择负载最小的无人机
        if len(valid_uavs) > 1:
            min_load_uav = min(valid_uavs, key=lambda x: uav_loads[x[1]])
            _, uav_idx = min_load_uav
            v2u_connection_matrix[i, uav_idx] = 1
            uav_loads[uav_idx] += taskloads[i]

    return v2u_connection_matrix

def generate_environment_cache(manager, episodes=10, frames_per_episode=20):
    """
    Run simulation with fixed trajectory (MADQP/CVX) and save environment states.
    This decouples slow trajectory optimization from fast resource allocation training.
    """
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)
    
    print(f"Generating Environment Cache ({episodes} episodes)...")
    
    for ep in range(episodes):
        # Reset environment
        task_loads = assign_task_loads(manager.n_Veh, total_load=30)
        # manager.traffic_sim.reset() # Assuming logic exists or re-init
        # manager.uav_fleet.reset() 
        
        # Initial positions
        veh_positions, uav_positions, delta_dist = manager.update_positions(task_loads)
        update_channels(manager, veh_positions, uav_positions, delta_dist)
        
        episode_data = []
        
        for frame in tqdm(range(frames_per_episode), desc=f"Ep {ep+1}"):
            # 1. Update Positions (Trajectory Optimization happens here)
            task_loads = assign_task_loads(manager.n_Veh, total_load=30)
            veh_positions, uav_positions, delta_dist = manager.update_positions(task_loads)
            update_channels(manager, veh_positions, uav_positions, delta_dist)
            
            # 2. Get Channel States
            v2u_matrix = get_v2u_connection_matrix(manager, veh_positions, uav_positions, task_loads)
            v2i_abs = manager.v2i_channel.V2I_channels_abs # Avg channel (pathloss + shadow)
            v2u_pathloss = manager.v2u_channel.PathLoss # Avg channel (pathloss)
            
            # 3. Save Snapshop
            snapshot = {
                "task_loads": task_loads.tolist(),
                "v2i_abs": v2i_abs.tolist(),
                "v2u_pathloss": v2u_pathloss.tolist(),
                "v2u_matrix": v2u_matrix.tolist(),
                "veh_positions": veh_positions.tolist(),
                "uav_positions": uav_positions.tolist(),
                # Fast fading needs to be generated during training to maintain randomness
                # or cached if we want deterministic training. Let's cache it for stability.
                "v2i_fast_fading": manager.v2i_channel.FastFading.tolist(),
                "v2u_fast_fading": manager.v2u_channel.FastFading.tolist()
            }
            episode_data.append(snapshot)
            
        # Save episode
        save_path = os.path.join(CACHE_DIR, f"episode_{ep}.json")
        with open(save_path, 'w') as f:
            json.dump(episode_data, f)
        print(f"  > Saved {save_path} with {len(episode_data)} frames.")
            
    print("Cache generation complete.")

def calculate_reward(manager, allocation_matrix, power_matrix, task_loads, v2i_rates, v2u_rates, v2u_matrix):
    """
    Calculate reward using TaskAllocationOptimizer (LP)
    Reward = -(w_t * T + w_e * E)
    """
    # Use existing functions from manager/TaskAllocation
    # Note: We need to adapt the inputs to match manager.calculate_delay_and_energy
    
    # Update manager internal state for calculation
    manager.allocation_matrix = allocation_matrix
    # Power is handled inside calculate_delay_and_energy usually, need to check
    
    # We can use the TaskAllocationOptimizer directly for speed and precision
    n_Veh = len(task_loads)
    
    # Prepare params for LP
    Qi = np.ones(n_Veh) * 0.1 # queue delays
    Qu = np.ones(n_Veh) * 0.2
    
    # Extract Power (linear W)
    Pv2i = power_matrix[:, 0]
    Pv2u = power_matrix[:, 1]
    
    try:
        optimizer = TaskAllocationOptimizer(
            D=task_loads, V2U=v2u_matrix, Ru=v2u_rates, Ri=v2i_rates, 
            Qi=Qi, Qu=Qu, Pv2u=Pv2u, Pv2i=Pv2i,
            delta_t=manager.delta_t
        )
        result = optimizer.solve()
        
        # Objective value is w1*E_total + w2*T_total (usually)
        # result['objective_value'] is minimized, so Reward = -objective
        reward = -result['objective_value'] * 10
        
        return reward, result['T_total'], result['E_total']
        
    except Exception as e:
        print(f"LP Solver Failed: {e}")
        return -100.0, np.zeros(n_Veh), np.zeros(n_Veh) # Penalty

def train():
    # 1. Init
    manager = ChannelManager(N_VEH, N_UAV, N_RB)
    agent = ResourceDRLAgent(N_VEH, device='cpu') # Use CUDA if available
    
    if not os.path.exists(MODEL_DIR): os.makedirs(MODEL_DIR)
    
    # 2. Check/Generate Cache
    if not os.path.exists(CACHE_DIR) or len(os.listdir(CACHE_DIR)) < EPISODES:
        generate_environment_cache(manager, EPISODES)
        
    cache_files = sorted([f for f in os.listdir(CACHE_DIR) if f.endswith('.json')])
    
    # 3. Training Loop
    rewards_history = []
    actor_loss_history = []
    critic_loss_history = []
    log_data = {"steps": [], "rewards": [], "actor_loss": [], "critic_loss": []}
    
    print("Starting Training...")
    for step in tqdm(range(TRAIN_STEPS)):
        # Randomly sample an episode and frame
        ep_file = np.random.choice(cache_files)
        with open(os.path.join(CACHE_DIR, ep_file), 'r') as f:
            episode_data = json.load(f)
        frame_data = np.random.choice(episode_data)
        
        # Unpack State Data
        task_loads = np.array(frame_data['task_loads'])
        v2i_abs = np.array(frame_data['v2i_abs'])
        v2u_pathloss = np.array(frame_data['v2u_pathloss'])
        v2u_matrix = np.array(frame_data['v2u_matrix'])
        v2i_fast = np.array(frame_data['v2i_fast_fading'])
        v2u_fast = np.array(frame_data['v2u_fast_fading'])

        # Construct State
        # Calculate best V2U channel state for each vehicle
        v2u_channel_state = np.zeros(N_VEH)
        for v in range(N_VEH):
            connected = np.where(v2u_matrix[v] == 1)[0]
            if len(connected) > 0:
                # Pathloss is usually positive dB (e.g. 100dB). Lower is better.
                # v2u_pathloss shape is (N_Veh, N_UAV)
                v2u_channel_state[v] = np.min(v2u_pathloss[v, connected])
            else:
                v2u_channel_state[v] = 200 # High pathloss

        state = agent.get_state_from_data(task_loads, v2i_abs, v2u_channel_state, v2u_matrix)
        
        # Select Action
        action = agent.select_action(state)
        
        # Execute Action (Allocation)
        allocation_matrix, power_matrix, _ = allocate_resources_from_action(
            action, task_loads, v2u_matrix, v2i_fast, v2u_fast
        )
        
        # Calculate Rates
        manager.allocation_matrix = allocation_matrix
        # manager.v2i_channel.set_power(power_matrix[:, 0] * 1000 * 1000) # Check unit? No, channel expects dBm usually or sets it.
        # Wait, manager.v2i_channel.calculate_V2I_rate uses:
        # signal_dBm = power_value - ...
        # If power_value is dBm.
        # power_matrix is Linear (W). Convert to dBm.
        power_dBm = 10 * np.log10(power_matrix * 1000)
        manager.v2i_channel.set_power(power_dBm[:, 0])
        manager.v2u_channel.set_power(power_dBm[:, 1])
        
        # Update Fading in channels to match frame (Crucial)
        # Manager usually generates random fading. We must override it.
        # But separate V2I/V2U classes generate it internally.
        # We need to hack/inject the cached fading.
        manager.v2i_channel.V2I_channels_with_fastfading = v2i_abs[:, np.newaxis] + v2i_fast
        # Re-calc V2U?
        # V2UChannel uses PathLoss + FastFading.
        manager.v2u_channel.PathLoss = v2u_pathloss
        manager.v2u_channel.FastFading = v2u_fast
        
        V2I_rates = manager.v2i_channel.calculate_V2I_rate(allocation_matrix[0])
        V2U_rates = manager.v2u_channel.calculate_V2U_rate(allocation_matrix[1])
        
        # Calculate Reward
        reward, _, _ = calculate_reward(
            manager, allocation_matrix, power_matrix, task_loads, V2I_rates, V2U_rates, v2u_matrix
        )
        
        rewards_history.append(reward)
        
        # Store & Train
        # Next state? Since frames are disjoint/random in this cache scheme, 
        # Next state is effectively a new random sample.
        # This is a bandit-like or 1-step MDP approximation for Resource Allocation.
        # Or we can sequence frames. For now, 1-step.
        # done = True
        agent.store_transition(state, action, reward, state, 1.0)
        
        actor_loss, critic_loss = agent.train(BATCH_SIZE)
        actor_loss_history.append(actor_loss)
        critic_loss_history.append(critic_loss)
        
        if step % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:]) if len(rewards_history) > 0 else 0
            avg_actor_loss = np.mean(actor_loss_history[-100:]) if len(actor_loss_history) > 0 else 0
            avg_critic_loss = np.mean(critic_loss_history[-100:]) if len(critic_loss_history) > 0 else 0
            
            print(f"Step {step}, Avg Reward: {avg_reward:.4f}, Actor Loss: {avg_actor_loss:.4f}, Critic Loss: {avg_critic_loss:.4f}")
            
            # Log data
            log_data["steps"].append(step)
            log_data["rewards"].append(avg_reward)
            log_data["actor_loss"].append(avg_actor_loss)
            log_data["critic_loss"].append(avg_critic_loss)
            
            with open(os.path.join(MODEL_DIR, "training_log.json"), 'w') as f:
                json.dump(log_data, f, indent=2)
            
        if step % 1000 == 0:
            agent.save(os.path.join(MODEL_DIR, f"drl_agent_{step}.pth"))
            
    # Plotting
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    plt.subplot(131)
    plt.plot(log_data["steps"], log_data["rewards"])
    plt.title("Reward")
    plt.xlabel("Step")
    plt.subplot(132)
    plt.plot(log_data["steps"], log_data["actor_loss"])
    plt.title("Actor Loss")
    plt.xlabel("Step")
    plt.subplot(133)
    plt.plot(log_data["steps"], log_data["critic_loss"])
    plt.title("Critic Loss")
    plt.xlabel("Step")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "training_curve.png"))
    print(f"Training complete. Log saved to {MODEL_DIR}")

if __name__ == "__main__":
    train()
