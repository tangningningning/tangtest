import json
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
import matplotlib.cm as cm
import os

def plot_static_trace_snapshot(json_file):
    """
    绘制静态轨迹图（Trace + Snapshot）：
    1. 绘制所有 UAV 的完整轨迹（虚线）。
    2. 在特定时刻（如中间时刻和结束时刻）绘制 UAV 的位置（不同形状）和覆盖圆。
    3. 在特定时刻绘制车辆位置。
    """
    
    # 1. 加载数据
    if not os.path.exists(json_file):
        print(f"Error: File {json_file} not found.")
        return

    with open(json_file, 'r') as f:
        data = json.load(f)
    
    n_frames = len(data)
    if n_frames == 0:
        print("Error: No data in JSON file.")
        return

    n_uav = len(data[0]['uav_positions'])
    
    # 提取所有帧的 UAV 位置
    # uav_trails[uav_id] = [[x0, y0], [x1, y1], ...]
    uav_trails = [[] for _ in range(n_uav)]
    for frame_data in data:
        uav_pos = frame_data['uav_positions']
        for i in range(n_uav):
            uav_trails[i].append(uav_pos[i][:2]) # 只取 x, y
            
    # 定义关键帧 (Snapshot Moments)
    # 例如：起始(0)，中间(T/2)，结束(T-1)
    frames_to_show = [0, n_frames // 2, n_frames - 1]
    # 或者只展示结束时刻的 snapshot 以避免混乱，但绘制全过程轨迹
    # 为了展示动态性，我们选择展示 结束时刻 的状态，并保留轨迹
    snapshot_frame_idx = n_frames - 1
    snapshot_data = data[snapshot_frame_idx]
    
    # 设置绘图风格
    plt.style.use('default') 
    plt.rcParams.update({'font.size': 16})
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 颜色映射
    colors = cm.get_cmap('tab10', n_uav)
    
    # --- 1. 绘制车辆 (Snapshot时刻) ---
    veh_positions = np.array(snapshot_data['veh_positions'])
    # 区分覆盖和未覆盖车辆 (可选，这里简单绘制所有车辆)
    ax.scatter(veh_positions[:, 0], veh_positions[:, 1], c='dimgray', s=50, marker='.', alpha=0.8, label='Vehicles')
    
    # --- 2. 绘制 UAV 轨迹 (全过程) ---
    for i in range(n_uav):
        trail = np.array(uav_trails[i])
        # 绘制轨迹曲线
        ax.plot(trail[:, 0], trail[:, 1], color=colors(i), linestyle='--', linewidth=1.5, alpha=0.6)
        
        # 标记起点
        ax.scatter(trail[0, 0], trail[0, 1], color=colors(i), marker='x', s=50, label=f'UAV {i} Start' if i==0 else "")
        
    # --- 3. 绘制 UAV 当前状态 (Snapshot时刻) ---
    uav_pos_snap = snapshot_data['uav_positions']
    uav_radii_snap = snapshot_data['uav_radii']
    
    for i in range(n_uav):
        pos = uav_pos_snap[i]
        radius = uav_radii_snap[f"UAV_{i}"]
        
        # 绘制 UAV 位置
        ax.scatter(pos[0], pos[1], color=colors(i), s=100, marker='^', edgecolors='black', zorder=10, label=f'UAV {i}' if i==0 else f'UAV {i}')
        
        # 绘制覆盖圆
        circle = patches.Circle((pos[0], pos[1]), radius, 
                                linewidth=1, edgecolor=colors(i), facecolor=colors(i), alpha=0.1)
        ax.add_patch(circle)
        # 覆盖圆边界
        circle_border = patches.Circle((pos[0], pos[1]), radius, 
                                       linewidth=1, edgecolor=colors(i), fill=False, linestyle='-')
        ax.add_patch(circle_border)

        # 标注高度
        ax.text(pos[0], pos[1] + 5, f"h={pos[2]:.1f}m", fontsize=16, ha='center', color=colors(i))

    # --- 装饰 ---
    ax.set_xlim(0, 300)
    ax.set_ylim(0, 300)
    ax.set_xlabel('X Position (m)', fontsize=16)
    ax.set_ylabel('Y Position (m)', fontsize=16)
    ax.set_title(f'UAV Trajectories & Coverage (snapshot at frame {snapshot_frame_idx})', fontsize=16)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    # 自定义 Legend
    # 创建自定义图例句柄
    legend_elements = [
        plt.Line2D([0], [0], color='gray', linestyle='--', lw=1.5, label='Trajectory'),
        plt.Line2D([0], [0], marker='x', color='gray', label='Start Point', markersize=8, linestyle='None'),
        plt.Line2D([0], [0], marker='^', color='gray', label='End Point (UAV)', markersize=10, linestyle='None'),
        plt.Line2D([0], [0], marker='o', color='gray', label='Coverage Area', markersize=10, markerfacecolor='gray', alpha=0.3, linestyle='None'),
        plt.Line2D([0], [0], marker='.', color='dimgray', label='Vehicles', markersize=15, linestyle='None')
    ]
    ax.legend(handles=legend_elements, loc='center right', frameon=True, fontsize=16)
    
    # 保存图片
    output_path = json_file.replace('.json', '_static_trace.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to {output_path}")
    plt.show()

if __name__ == "__main__":
    # 默认文件路径
    json_file = "simulated_data/simulation_data_cvx_drl_resource_30.json"
    plot_static_trace_snapshot(json_file)
