import json
import numpy as np
import math as mt
import os
import random

from TaskAllocation import TaskAllocationOptimizer
from test_channal import V2Ichannels, V2UChannel
from llm_optimizer_prompt import build_llm_prompt, parse_llm_response

# Constants (Copied from test_channal.py to ensure consistency)
B_Hz = 180e3 # 180 kHz per RB
BS_NOISE_FIGURE = 5
UAV_NOISE_FIGURE = 9
SIG2_DBM_BS = -174 + BS_NOISE_FIGURE
SIG2_DBM_UAV = -174 + UAV_NOISE_FIGURE
VEH_ANT_GAIN = 3
BS_ANT_GAIN = 8
UAV_ANT_GAIN = 3

# Simulation Constants (Matched with main.py)
F_LOCAL = 0.5e9
F_UAV = 5e9
F_BS = 9e9
CYCLES_PER_BIT = 1000
KAPPA = 1e-27
N_TIMESLOTS = 2


def calculate_real_delay_energy(task_loads, V2U_matrix, V2I_rates, V2U_rates, 
                                  gamma_l, gamma_i, gamma_u, P_v2i, P_v2u,
                                  f_local=F_LOCAL, f_uav=F_UAV, f_bs=F_BS,
                                  cycles_per_bit=CYCLES_PER_BIT, kappa=KAPPA):
    """
    根据LP优化器的分配比例，计算真实的时延和能耗（包含排队时延）。
    与main.py中的calculate_delay_and_energy函数保持一致。
    
    参数:
        task_loads: 任务负载 (Mb)
        V2U_matrix: V2U连接矩阵
        V2I_rates: V2I速率 (Mbps)
        V2U_rates: V2U速率 (Mbps), shape=(N_Veh, N_UAV)
        gamma_l: 本地计算分配比例
        gamma_i: V2I分配比例
        gamma_u: V2U分配比例, shape=(N_Veh, N_UAV)
        P_v2i: V2I功率 (Watts)
        P_v2u: V2U功率 (Watts)
    
    返回:
        per_vehicle_delay, per_vehicle_energy, total_delay, total_energy
    """
    n_Veh = len(task_loads)
    n_UAV = V2U_matrix.shape[1]
    
    # 计算各部分负载 (Mb)
    local_load = task_loads * gamma_l
    v2i_load = task_loads * gamma_i
    v2u_load_per_uav = task_loads[:, np.newaxis] * gamma_u
    
    # 计算传输时间 (s)
    # 避免除零
    V2I_rates_safe = np.where(V2I_rates > 0, V2I_rates, 1e-10)
    V2U_rates_safe = np.where(V2U_rates > 0, V2U_rates, 1e-10)
    
    v2i_trans_time = v2i_load / V2I_rates_safe
    v2u_trans_time = np.zeros((n_Veh, n_UAV))
    for i in range(n_Veh):
        for j in range(n_UAV):
            if V2U_matrix[i, j] == 1 and V2U_rates[i, j] > 0:
                v2u_trans_time[i, j] = v2u_load_per_uav[i, j] / V2U_rates[i, j]
    
    # ============================================================
    # 计算队列时间 (与main.py一致)
    # ============================================================
    v2u_queue_time = np.zeros((n_Veh, n_UAV))
    v2i_queue_time = np.zeros(n_Veh)
    
    # V2U 队列时间
    for uav in range(n_UAV):
        veh_indices = np.where(V2U_matrix[:, uav] == 1)[0]
        if len(veh_indices) > 0:
            trans_times = v2u_trans_time[veh_indices, uav]
            comp_times = v2u_load_per_uav[veh_indices, uav] * 1e6 * cycles_per_bit / f_uav
            sorted_indices = np.argsort(trans_times)
            sorted_veh = veh_indices[sorted_indices]
            arrival_times = trans_times[sorted_indices]
            finish_times = np.zeros(len(sorted_veh))
            for i, veh in enumerate(sorted_veh):
                if i == 0:
                    finish_times[i] = arrival_times[i] + comp_times[sorted_indices[i]]
                else:
                    start_time = max(arrival_times[i], finish_times[i - 1])
                    finish_times[i] = start_time + comp_times[sorted_indices[i]]
                if i > 0:
                    queue_start = max(arrival_times[i], finish_times[i - 1])
                    v2u_queue_time[veh, uav] = queue_start - arrival_times[i]
    
    # V2I 队列时间
    sorted_indices = np.argsort(v2i_trans_time)
    sorted_veh = sorted_indices
    arrival_times = v2i_trans_time[sorted_indices]
    finish_times = np.zeros(len(sorted_veh))
    for i, veh in enumerate(sorted_veh):
        comp_time = v2i_load[veh] * 1e6 * cycles_per_bit / f_bs
        if i == 0:
            finish_times[i] = arrival_times[i] + comp_time
        else:
            start_time = max(arrival_times[i], finish_times[i - 1])
            finish_times[i] = start_time + comp_time
        if i > 0:
            queue_start = max(arrival_times[i], finish_times[i - 1])
            v2i_queue_time[veh] = queue_start - arrival_times[i]
    
    # ============================================================
    # 计算时延
    # ============================================================
    local_comp_time = local_load * 1e6 * cycles_per_bit / f_local
    v2u_comp_time = np.zeros((n_Veh, n_UAV))
    for i in range(n_Veh):
        for j in range(n_UAV):
            if V2U_matrix[i, j] == 1:
                v2u_comp_time[i, j] = v2u_load_per_uav[i, j] * 1e6 * cycles_per_bit / f_uav
    v2i_comp_time = v2i_load * 1e6 * cycles_per_bit / f_bs
    
    v2u_total_time = v2u_trans_time + v2u_queue_time + v2u_comp_time
    v2u_total_time_max = np.max(v2u_total_time, axis=1)
    v2i_total_time = v2i_trans_time + v2i_queue_time + v2i_comp_time
    per_vehicle_delay = np.maximum.reduce([local_comp_time, v2u_total_time_max, v2i_total_time])
    
    # ============================================================
    # 计算能耗
    # ============================================================
    v2i_trans_energy = P_v2i * v2i_trans_time
    v2u_trans_energy = P_v2u * np.sum(v2u_trans_time, axis=1)
    local_comp_energy = kappa * (f_local ** 3) * local_comp_time
    v2u_comp_energy = kappa * (f_uav ** 3) * np.sum(v2u_comp_time, axis=1)
    v2i_comp_energy = kappa * (f_bs ** 3) * v2i_comp_time
    per_vehicle_energy = local_comp_energy + v2u_comp_energy + v2i_comp_energy + v2i_trans_energy + v2u_trans_energy
    
    per_vehicle_comp_energy = local_comp_energy + v2u_comp_energy + v2i_comp_energy
    per_vehicle_trans_energy = v2i_trans_energy + v2u_trans_energy
    
    total_delay = np.sum(per_vehicle_delay)
    total_energy = np.sum(per_vehicle_energy)
    
    return {
        'per_vehicle_delay': per_vehicle_delay,
        'per_vehicle_energy': per_vehicle_energy,
        'per_vehicle_comp_energy': per_vehicle_comp_energy,
        'per_vehicle_trans_energy': per_vehicle_trans_energy,
        'total_delay': total_delay,
        'total_energy': total_energy
    }





def identify_issues(task_loads, per_vehicle_delay, detailed_alloc, 
                    v2i_rates=None, v2u_rates=None, P_V2I=None, P_V2U=None,
                    v2u_connection=None):
    """
    Identify Failed and Rich tasks using logged delay.
    为LLM提供详细的资源分配信息，包括：
    - V2I/V2U 各链路的 RB 数量
    - V2I/V2U 速率 (Mbps)
    - V2I/V2U 功率 (dBm)
    - V2U 连接的 UAV 信息 (单个UAV，无连接时为None)
    
    参数:
        task_loads: 任务负载 (Mb)
        per_vehicle_delay: 每车时延 (s)
        detailed_alloc: 详细的 RB 分配信息
        v2i_rates: V2I 速率 (Mbps), shape=(N_Veh,)
        v2u_rates: V2U 速率 (Mbps), shape=(N_Veh, N_UAV)
        P_V2I: V2I 功率 (dBm), shape=(N_Veh,)
        P_V2U: V2U 功率 (dBm), shape=(N_Veh,)
        v2u_connection: V2U 连接矩阵, shape=(N_Veh, N_UAV)
    
    返回:
        failed_tasks: 失败任务列表（时延超过阈值）
        rich_tasks: 资源富余任务列表（时延低且RB数多）
    """
    failed_tasks = []
    rich_tasks = []
    
    for v, load in enumerate(task_loads):
        if load <= 0: 
            continue
        
        delay = per_vehicle_delay[v]
        v_str = str(v)  # JSON keys are strings
        
        # ============================================================
        # 统计 V2I RB 分配
        # ============================================================
        v2i_rb_list = detailed_alloc['v2i'].get(v_str, [])
        v2i_rb_count = len(v2i_rb_list)
        
        # ============================================================
        # 统计 V2U RB 分配 (简化：只统计一个连接的 UAV)
        # ============================================================
        connected_uav = None  # 连接的 UAV ID，无连接时为 None
        v2u_rbs = None        # V2U RB 数量，无连接时为 None
        v2u_rate = None       # V2U 速率，无连接时为 None
        
        # 查找连接的 UAV
        if v2u_connection is not None:
            for u_id in range(v2u_connection.shape[1]):
                if v2u_connection[v, u_id] == 1:
                    connected_uav = u_id
                    break  # 只取第一个连接的 UAV
        
        # 如果有连接的 UAV，统计其 RB 和速率
        if connected_uav is not None:
            v2u_alloc = detailed_alloc['v2u'].get(v_str, {})
            uav_slots = v2u_alloc.get(str(connected_uav), [])
            v2u_rbs = len(uav_slots)
            
            if v2u_rates is not None:
                v2u_rate = float(v2u_rates[v, connected_uav])
        
        # 计算总 RB 数
        total_rb_count = v2i_rb_count + (v2u_rbs if v2u_rbs is not None else 0)
        
        # ============================================================
        # 获取速率信息 (Mbps)
        # ============================================================
        v2i_rate = v2i_rates[v] if v2i_rates is not None else 0.0
        
        # ============================================================
        # 获取功率信息 (dBm)
        # ============================================================
        p_v2i = float(P_V2I[v]) if P_V2I is not None else 23.0
        # V2U 功率：无连接时为 None
        p_v2u = float(P_V2U[v]) if (P_V2U is not None and connected_uav is not None) else None
        
        # ============================================================
        # 构建任务信息字典
        # ============================================================
        task_info = {
            'veh': v,
            'delay': float(delay),
            'load': float(load),
            # RB 分配统计
            'total_rbs': total_rb_count,
            'v2i_rbs': v2i_rb_count,
            'v2u_rbs': v2u_rbs,  # None if no UAV connection
            # 速率信息 (Mbps)
            'v2i_rate': float(v2i_rate),
            'v2u_rate': v2u_rate,  # None if no UAV connection
            # 功率信息 (dBm)
            'p_v2i_dBm': p_v2i,
            'p_v2u_dBm': p_v2u,  # None if no UAV connection
            # 连接信息
            'connected_uav': connected_uav  # None if no UAV connection
        }
        
        # ============================================================
        # 分类任务
        # ============================================================
        if delay > 1.0:  # 失败阈值
            failed_tasks.append(task_info)
        elif delay < 0.7 and total_rb_count > 2:  # 资源富余条件
            rich_tasks.append(task_info)
            
    return failed_tasks, rich_tasks

def llm_optimizer(failed_tasks, rich_tasks, detailed_alloc, 
                   api_key=None, api_base=None, model=None):
    """
    调用 LLM 进行资源优化决策。
    
    参数:
        failed_tasks: 失败任务列表
        rich_tasks: 富余任务列表
        detailed_alloc: 详细的资源分配信息
        api_key: LLM API 密钥（可选，默认从环境变量 DASHSCOPE_API_KEY 获取）
        api_base: API 基础 URL（可选，默认使用阿里云百炼）
        model: 模型名称（可选，默认使用 qwen3-235b-a22b）
    
    Returns: list of actions
    """
    from openai import OpenAI
    
    actions = []
    if not failed_tasks or not rich_tasks:
        return actions
    
    # 获取 API 配置（默认使用阿里云百炼）
    api_key = api_key or os.environ.get('DASHSCOPE_API_KEY')
    api_base = api_base or os.environ.get('LLM_API_BASE', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    model = model or os.environ.get('LLM_MODEL', 'qwen3-235b-a22b')
    
    if not api_key:
        print("警告: 未配置 DASHSCOPE_API_KEY，使用备用的规则优化器")
        return fallback_optimizer(failed_tasks, rich_tasks, detailed_alloc)
    
    # 构建 LLM 提示词
    prompts = build_llm_prompt(failed_tasks, rich_tasks)
    
    # 使用 OpenAI SDK 调用阿里云百炼 API
    try:
        client = OpenAI(
            api_key=api_key,
            base_url=api_base,
        )
        
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": prompts['system_prompt']},
                {"role": "user", "content": prompts['user_prompt']}
            ],
            temperature=0.7,
            max_tokens=4096
        )
        
        llm_output = completion.choices[0].message.content
        print(f"LLM 响应:\n{llm_output[:500]}...")
        
        # 解析 LLM 输出
        actions = parse_llm_response(llm_output)
        print(f"解析得到 {len(actions)} 个动作")
            
    except Exception as e:
        print(f"LLM API 调用异常: {e}")
        return fallback_optimizer(failed_tasks, rich_tasks, detailed_alloc)
    
    return actions


def fallback_optimizer(failed_tasks, rich_tasks, detailed_alloc):
    """
    备用的规则优化器，当 LLM 不可用时使用。
    
    基于简单的规则进行优化决策。
    
    Returns: list of actions
    """
    actions = []
    if not failed_tasks or not rich_tasks:
        return actions
        
    # 按时延排序：失败任务按时延降序，富余任务按时延升序
    failed_tasks.sort(key=lambda x: x['delay'], reverse=True)
    rich_tasks.sort(key=lambda x: x['delay'])
    
    target = failed_tasks[0]  # 最需要帮助的任务
    source = rich_tasks[0]    # 资源最富余的任务
    
    source_v = str(source['veh'])
    target_v = str(target['veh'])
    
    # ============================================================
    # 策略1: RB 转移 (优先从 V2I，然后考虑 V2U)
    # ============================================================
    transferred = False
    
    # 1a. 尝试 V2I RB 转移 (如果 source 有多余的 V2I RB)
    if source['v2i_rbs'] >= 2:  # 至少保留1个给 source
        source_rbs = detailed_alloc['v2i'].get(source_v, [])
        if source_rbs:
            rb_to_steal = source_rbs[0]
            actions.append({
                'type': 'transfer_v2i',
                'from_v': source['veh'],
                'to_v': target['veh'],
                'rb': rb_to_steal
            })
            transferred = True
    
    # 1b. 如果 V2I 不行，尝试 V2U RB 转移
    source_v2u_rbs = source.get('v2u_rbs')  # None if no connection
    if not transferred and source_v2u_rbs is not None and source_v2u_rbs >= 2:
        source_uav = source.get('connected_uav')
        if source_uav is not None:
            v2u_alloc = detailed_alloc['v2u'].get(source_v, {})
            uav_slots = v2u_alloc.get(str(source_uav), [])
            if len(uav_slots) >= 2:  # 至少保留1个
                rb_to_steal = uav_slots[0]
                actions.append({
                    'type': 'transfer_v2u',
                    'from_v': source['veh'],
                    'to_v': target['veh'],
                    'uav': source_uav,
                    'rb': rb_to_steal
                })
                transferred = True
    
    # ============================================================
    # 策略2: 功率调整 (如果当前功率未达最大)
    # ============================================================
    # 对于失败任务，提升 V2I 功率
    if target['p_v2i_dBm'] < 23.0:
        actions.append({
            'type': 'update_power',
            'veh': target['veh'],
            'link_type': 'v2i',
            'total_power_dBm': 23.0  # 设为最大
        })
    
    # 如果有 V2U 连接且功率未满，也提升 V2U 功率
    target_p_v2u = target.get('p_v2u_dBm')
    if target.get('connected_uav') is not None and target_p_v2u is not None and target_p_v2u < 23.0:
        actions.append({
            'type': 'update_power',
            'veh': target['veh'],
            'link_type': 'v2u',
            'total_power_dBm': min(target_p_v2u + 3.0, 23.0)  # 增加3dBm
        })
    
    return actions


# 保留原函数名作为别名，保持向后兼容
mock_llm_optimizer = llm_optimizer


def generate_llm_prompt_file(failed_tasks, rich_tasks, frame_idx, load, output_dir="llm_prompts", include_examples=True):
    """
    生成真实数据的 LLM 提示词并保存到文件，便于在网页版 LLM 中测试。
    
    参数:
        failed_tasks: 失败任务列表
        rich_tasks: 富余任务列表
        frame_idx: 当前帧索引
        load: 负载值
        output_dir: 输出目录
        include_examples: 是否包含决策示例，默认为 True
    
    返回:
        str: 保存的文件路径
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 使用 llm_optimizer_prompt 模块构建提示词
    prompts = build_llm_prompt(failed_tasks, rich_tasks, include_examples=include_examples)
    
    # 保存完整提示词到文件
    filename = f"prompt_load{load}_frame{frame_idx}.txt"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("SYSTEM PROMPT (复制到系统提示框)\n")
        f.write("=" * 60 + "\n")
        f.write(prompts['system_prompt'])
        f.write("\n\n")
        f.write("=" * 60 + "\n")
        f.write("USER PROMPT (复制到用户输入框)\n")
        f.write("=" * 60 + "\n")
        f.write(prompts['user_prompt'])
    
    print(f"  > LLM 提示词已保存到: {filepath}")
    return filepath

def apply_actions(detailed_alloc, actions, P_V2I, P_V2U):
    """
    Apply transfer actions to detailed_alloc and update Power arrays.
    支持新的 transfer_rb 格式（跨链路 RB 转移，V2I 和 V2U 共享资源池）
    """
    for action in actions:
        # 新格式：transfer_rb（支持跨链路转移）
        if action['type'] == 'transfer_rb':
            from_v = str(action['from_v'])
            to_v = str(action['to_v'])
            from_link = action.get('from_link', 'v2i')
            to_link = action.get('to_link', 'v2i')
            from_uav = str(action['from_uav']) if action.get('from_uav') is not None else None
            to_uav = str(action['to_uav']) if action.get('to_uav') is not None else None
            num_rbs = action.get('num_rbs', 1)
            
            # 获取源 RB 列表
            if from_link == 'v2i':
                source_rbs = detailed_alloc['v2i'].get(from_v, [])
            else:  # v2u
                v2u_alloc = detailed_alloc['v2u'].get(from_v, {})
                source_rbs = v2u_alloc.get(from_uav, []) if from_uav else []
            
            # 选择要转移的 RB（确保源至少保留 1 个）
            max_transfer = max(0, len(source_rbs) - 1)
            num_to_transfer = min(num_rbs, max_transfer)
            rbs_to_transfer = source_rbs[:num_to_transfer]
            
            # 执行转移
            for rb in rbs_to_transfer:
                if rb is None:
                    continue
                    
                # 从源移除
                if from_link == 'v2i':
                    if from_v in detailed_alloc['v2i']:
                        detailed_alloc['v2i'][from_v] = [x for x in detailed_alloc['v2i'][from_v] if x != rb]
                else:  # v2u
                    if from_v in detailed_alloc['v2u'] and from_uav in detailed_alloc['v2u'][from_v]:
                        detailed_alloc['v2u'][from_v][from_uav] = [x for x in detailed_alloc['v2u'][from_v][from_uav] if x != rb]
                
                # 添加到目标
                if to_link == 'v2i':
                    if to_v not in detailed_alloc['v2i']:
                        detailed_alloc['v2i'][to_v] = []
                    detailed_alloc['v2i'][to_v].append(rb)
                else:  # v2u
                    if to_v not in detailed_alloc['v2u']:
                        detailed_alloc['v2u'][to_v] = {}
                    if to_uav not in detailed_alloc['v2u'][to_v]:
                        detailed_alloc['v2u'][to_v][to_uav] = []
                    detailed_alloc['v2u'][to_v][to_uav].append(rb)
        
        # 旧格式兼容：transfer_v2i
        elif action['type'] == 'transfer_v2i':
            from_v = str(action['from_v'])
            to_v = str(action['to_v'])
            
            if 'rb' in action and action['rb'] is not None:
                rbs_to_transfer = [action['rb']]
            else:
                num_rbs = action.get('num_rbs', 1)
                source_rbs = detailed_alloc['v2i'].get(from_v, [])
                max_transfer = max(0, len(source_rbs) - 1)
                num_to_transfer = min(num_rbs, max_transfer)
                rbs_to_transfer = source_rbs[:num_to_transfer]
            
            for rb in rbs_to_transfer:
                if rb is None:
                    continue
                if from_v in detailed_alloc['v2i']:
                    detailed_alloc['v2i'][from_v] = [x for x in detailed_alloc['v2i'][from_v] if x != rb]
                if to_v not in detailed_alloc['v2i']:
                    detailed_alloc['v2i'][to_v] = []
                detailed_alloc['v2i'][to_v].append(rb)
        
        # 旧格式兼容：transfer_v2u
        elif action['type'] == 'transfer_v2u':
            from_v = str(action['from_v'])
            to_v = str(action['to_v'])
            uav = str(action.get('uav', 0))
            
            if 'rb' in action and action['rb'] is not None:
                rbs_to_transfer = [action['rb']]
            else:
                num_rbs = action.get('num_rbs', 1)
                v2u_alloc = detailed_alloc['v2u'].get(from_v, {})
                source_rbs = v2u_alloc.get(uav, [])
                max_transfer = max(0, len(source_rbs) - 1)
                num_to_transfer = min(num_rbs, max_transfer)
                rbs_to_transfer = source_rbs[:num_to_transfer]
            
            for rb in rbs_to_transfer:
                if rb is None:
                    continue
                if from_v in detailed_alloc['v2u'] and uav in detailed_alloc['v2u'][from_v]:
                    detailed_alloc['v2u'][from_v][uav] = [x for x in detailed_alloc['v2u'][from_v][uav] if x != rb]
                if to_v not in detailed_alloc['v2u']:
                    detailed_alloc['v2u'][to_v] = {}
                if uav not in detailed_alloc['v2u'][to_v]:
                    detailed_alloc['v2u'][to_v][uav] = []
                detailed_alloc['v2u'][to_v][uav].append(rb)
        
        elif action['type'] == 'update_power':
             veh = int(action['veh'])
             link = action['link_type']
             new_power = float(action.get('total_power_dBm', 0.0))
             
             # Clamp to [9, 23] dBm
             new_power = min(max(new_power, 9.0), 23.0)
             
             if link.lower() == 'v2i':
                 P_V2I[veh] = new_power
             elif link.lower() == 'v2u':
                 P_V2U[veh] = new_power
            
    return detailed_alloc, P_V2I, P_V2U

def main(total_load=50):
    log_file = f"simulated_data/simulation_data_cvx_drl_resource_{total_load}.json" # Input
    output_file = f"simulated_data/simulation_data_optimized_{total_load}.json" # Output
    
    if not os.path.exists(log_file):
        print(f"File {log_file} not found skipping.")
        return
    
    print(f"--- Processing Load {total_load} ---")
    with open(log_file, 'r') as f:
        data = json.load(f)
        
    optimized_data = []
    
    for frame_idx, frame in enumerate(data):
        # 1. Load Data
        task_loads = np.array(frame['task_loads'])
        detailed_alloc = frame.get('detailed_allocation')
        if not detailed_alloc:
            print(f"Frame {frame_idx}: No detailed allocation found. Skipping.")
            optimized_data.append(frame)
            continue
            
        # Channels
        v2i_abs = np.array(frame['v2i_abs']) # (N_Veh,)
        v2i_fast = np.array(frame['v2i_fast_fading']) # (N_Veh, 55)
        v2u_path = np.array(frame['v2u_pathloss']) # (N_Veh, N_UAV)
        v2u_fast = np.array(frame['v2u_fast_fading']) # (N_Veh, N_UAV, 55)
        
        # Define N_Veh early
        N_Veh = len(task_loads)
        
        # Load V2U Connection Matrix directly from log
        v2u_connection_with_alloc = np.array(frame['v2u_connection_matrix'])

        
        # Load Power Matrix from log (Dynamic Power)
        power_matrix = frame.get('power_matrix', {})
        # Fallback to lists of default if missing (though user confirms it exists)
        if power_matrix:
            P_V2I = np.array(power_matrix.get('V2I_power_dBm', [23]*N_Veh))
            P_V2U = np.array(power_matrix.get('V2U_power_dBm', [15]*N_Veh))
        else:
            P_V2I = np.ones(N_Veh) * 23
            P_V2U = np.ones(N_Veh) * 15
        
        # 2. Baseline Data (Load from JSON, already in Mbps)
        N_Veh = len(task_loads)
        v2i_rates = np.array(frame['V2I_rates'])   # (N_Veh, )
        v2u_rates = np.array(frame['V2U_rates'])   # (N_Veh, N_UAV)

        # 3. Identify Issues
        # Use logged per_vehicle_delay directly as per user request
        per_vehicle_delay = frame.get('per_vehicle_delay', [])
        failed, rich = identify_issues(
            task_loads, per_vehicle_delay, detailed_alloc,
            v2i_rates=v2i_rates, v2u_rates=v2u_rates,
            P_V2I=P_V2I, P_V2U=P_V2U,
            v2u_connection=v2u_connection_with_alloc
        )
        
        print(f"Frame {frame_idx}: Found {len(failed)} failed, {len(rich)} rich tasks.")
        
        # 4. LLM Optimization
        print(f"Frame {frame_idx}: Found {len(failed)} failed, {len(rich)} rich tasks.")
        
        # 4. LLM Optimization
        if failed and rich:
            # 生成 LLM 提示词文件 (仅为前几个帧生成，便于测试)
            if frame_idx < 3:
                generate_llm_prompt_file(failed, rich, frame_idx, total_load)
            
            actions = mock_llm_optimizer(failed, rich, detailed_alloc)
            print(f"  > LLM suggests {len(actions)} actions.")
            
            if actions:
                # Debug: 记录动作应用前的状态
                for action in actions:
                    if action['type'] == 'transfer_v2i':
                        from_v = str(action['from_v'])
                        to_v = str(action['to_v'])
                        print(f"    - Transfer RB from V{from_v} to V{to_v}")
                        print(f"      Before: V{from_v} has {len(detailed_alloc['v2i'].get(from_v, []))} V2I RBs")
                        print(f"      Before: V{to_v} has {len(detailed_alloc['v2i'].get(to_v, []))} V2I RBs")
                    elif action['type'] == 'update_power':
                        veh = action['veh']
                        print(f"    - Update V{veh} power to {action['total_power_dBm']} dBm (was {P_V2I[veh]:.1f})")
                
                detailed_alloc, P_V2I, P_V2U = apply_actions(detailed_alloc, actions, P_V2I, P_V2U)
                
                # Debug: 记录动作应用后的状态
                for action in actions:
                    if action['type'] == 'transfer_v2i':
                        from_v = str(action['from_v'])
                        to_v = str(action['to_v'])
                        print(f"      After: V{from_v} has {len(detailed_alloc['v2i'].get(from_v, []))} V2I RBs")
                        print(f"      After: V{to_v} has {len(detailed_alloc['v2i'].get(to_v, []))} V2I RBs")
        
        # ============================================================
        # 速率重新计算逻辑 (当前启用)
        # ============================================================
        
        # Recalc Rates using Environment Classes matches main.py
        # 1. Setup V2I Channel
        env_v2i = V2Ichannels(N_Veh, 55)
        env_v2i.set_power(P_V2I)  # Pass array of powers
        # Reconstruct channel state from log
        env_v2i.V2I_channels_with_fastfading = v2i_abs[:, np.newaxis] + v2i_fast
        env_v2i.sig2_dBm = -174 + 5
        
        v2i_alloc_list = [[] for _ in range(N_Veh)]
        for v_str, slots in detailed_alloc['v2i'].items():
            v = int(v_str)
            rbs = [s[1] for s in slots]  # Extract r indices
            v2i_alloc_list[v] = rbs
        
        # Calc V2I Rate (bps)
        new_v2i_rates_bps = env_v2i.calculate_V2I_rate(v2i_alloc_list)
        Ri_mbps = new_v2i_rates_bps / 1e6 / N_TIMESLOTS  # Convert to Mbps
        
        # 2. Setup V2U Channel
        env_v2u = V2UChannel([(0,0,0)]*5, [(0,0)]*N_Veh, 55)
        env_v2u.set_power(P_V2U)  # Pass array of powers
        env_v2u.PathLoss = v2u_path  # (N, U)
        env_v2u.FastFading = v2u_fast  # (N, U, 55)
        
        # Prepare V2U Alloc: [ [ [r...] (per uav) ] (per veh) ]
        v2u_alloc_list = [[[] for _ in range(5)] for _ in range(N_Veh)]
        for v_str, u_dict in detailed_alloc['v2u'].items():
            v = int(v_str)
            for u_str, slots in u_dict.items():
                u = int(u_str)
                rbs = [s[1] for s in slots]
                v2u_alloc_list[v][u] = rbs
        
        # Calc V2U Rate (bps)
        new_v2u_rates_bps = env_v2u.calculate_V2U_rate(v2u_alloc_list)
        Ru_mbps = new_v2u_rates_bps / 1e6 / N_TIMESLOTS
        
        # Update Frame Data (recalculated rates and power)
        frame['detailed_allocation'] = detailed_alloc
        frame['V2I_rates'] = Ri_mbps.tolist()
        frame['V2U_rates'] = Ru_mbps.tolist()
        
        # 保存更新后的功率矩阵
        frame['power_matrix'] = {
            'V2I_power_dBm': P_V2I.tolist(),
            'V2U_power_dBm': P_V2U.tolist()
        }
        
        # ============================================================
        # 直接使用JSON中保存的原始速率（当前禁用）
        # 如需使用原始速率，注释掉上面的重新计算逻辑并取消下面的注释
        # ============================================================
        # Ri_mbps = v2i_rates  # 直接使用加载的 V2I 速率 (Mbps)
        # Ru_mbps = v2u_rates  # 直接使用加载的 V2U 速率 (Mbps)
                
        # 5. Final Metric Recalculation using LP
        # Load Qi and Qu from log (ensure restoration)
        # Default Params matching main.py (fallback if missing in old logs)
        if 'Qi' in frame and 'Qu' in frame:
            Qi = np.array(frame['Qi'])
            Qu = np.array(frame['Qu'])
        else:
            Qi = np.ones(N_Veh) * 0.1
            Qu = np.ones(N_Veh) * 0.2
        
        Pv2u_linear = 10 ** (P_V2U / 10) / 1000 # Array
        Pv2i_linear = 10 ** (P_V2I / 10) / 1000 # Array
        
        try:
            optimizer = TaskAllocationOptimizer(
                D=task_loads, V2U=v2u_connection_with_alloc, 
                Ru=Ru_mbps, Ri=Ri_mbps, 
                Qi=Qi, Qu=Qu, Pv2u=Pv2u_linear, Pv2i=Pv2i_linear,
                delta_t=1.0
            ) 
            result = optimizer.solve()
            
            # ============================================================
            # 使用真实队列时延计算 (与main.py一致)
            # ============================================================
            real_metrics = calculate_real_delay_energy(
                task_loads=task_loads,
                V2U_matrix=v2u_connection_with_alloc,
                V2I_rates=Ri_mbps,
                V2U_rates=Ru_mbps,
                gamma_l=result['gamma_l'],
                gamma_i=result['gamma_i'],
                gamma_u=result['gamma_u'],
                P_v2i=Pv2i_linear,
                P_v2u=Pv2u_linear
            )
            
            # Update Metrics with real delay/energy (包含队列时延)
            frame['total_delay_optimized'] = round(result['objective_value'], 1)  # LP目标值
            frame['total_delay'] = round(float(real_metrics['total_delay']), 1)
            frame['total_energy'] = float(real_metrics['total_energy'])
            frame['per_vehicle_delay'] = [round(d, 1) for d in real_metrics['per_vehicle_delay'].tolist()]
            frame['per_vehicle_energy'] = real_metrics['per_vehicle_energy'].tolist()
            frame['per_vehicle_comp_energy'] = real_metrics['per_vehicle_comp_energy'].tolist()
            frame['per_vehicle_trans_energy'] = real_metrics['per_vehicle_trans_energy'].tolist()
            
        except Exception as e:
            print(f"  > LP Solver Failed: {e}")

        optimized_data.append(frame)

    with open(output_file, 'w') as f:
        json.dump(optimized_data, f, indent=2)
    print(f"Saved optimized data to {output_file}")


def main_llm_first(total_load=50):
    """
    LLM-First 优化逻辑：
    1. 加载原始数据
    2. LP 求解分配比例（基于原始速率）
    3. 保存 gamma_l, gamma_i, gamma_u
    4. LLM 优化资源分配（RB 转移、功率调整）
    5. 重新计算速率（基于优化后的 RB/功率）
    6. 使用保存的 LP 比例 + 新速率计算最终指标
    7. 保存到新文件夹
    
    核心区别：LP 比例固定，LLM 只影响速率，最终指标可以体现 LLM 的效果。
    """
    log_file = f"simulated_data/simulation_data_cvx_drl_resource_{total_load}.json"
    
    # 输出到新文件夹
    output_dir = "simulated_data_llm_first"
    os.makedirs(output_dir, exist_ok=True)
    output_file = f"{output_dir}/simulation_data_llm_first_{total_load}.json"
    
    if not os.path.exists(log_file):
        print(f"File {log_file} not found, skipping.")
        return
    
    print(f"=== [LLM-First Mode] Processing Load {total_load} ===")
    with open(log_file, 'r') as f:
        data = json.load(f)
    
    # 加载已优化数据文件（包含 LLM 优化后的 RB 分配和功率）
    optimized_file = f"simulated_data/simulation_data_optimized_{total_load}.json"
    optimized_frames = None
    if os.path.exists(optimized_file):
        with open(optimized_file, 'r') as f:
            optimized_frames = json.load(f)
        print(f"Loaded optimized data from {optimized_file} ({len(optimized_frames)} frames)")
    else:
        print(f"Warning: {optimized_file} not found, will use original data")
        
    optimized_data = []
    
    for frame_idx, frame in enumerate(data):
        # ============================================================
        # Step 1: 加载原始数据
        # ============================================================
        task_loads = np.array(frame['task_loads'])
        detailed_alloc = frame.get('detailed_allocation')
        if not detailed_alloc:
            print(f"Frame {frame_idx}: No detailed allocation found. Skipping.")
            optimized_data.append(frame)
            continue
            
        # Channels
        v2i_abs = np.array(frame['v2i_abs'])
        v2i_fast = np.array(frame['v2i_fast_fading'])
        v2u_path = np.array(frame['v2u_pathloss'])
        v2u_fast = np.array(frame['v2u_fast_fading'])
        
        N_Veh = len(task_loads)
        
        # V2U 连接矩阵
        v2u_connection = np.array(frame['v2u_connection_matrix'])
        
        # 功率矩阵
        power_matrix = frame.get('power_matrix', {})
        if power_matrix:
            P_V2I = np.array(power_matrix.get('V2I_power_dBm', [23]*N_Veh))
            P_V2U = np.array(power_matrix.get('V2U_power_dBm', [15]*N_Veh))
        else:
            P_V2I = np.ones(N_Veh) * 23
            P_V2U = np.ones(N_Veh) * 15
        
        # 原始速率 (Mbps)
        original_v2i_rates = np.array(frame['V2I_rates'])
        original_v2u_rates = np.array(frame['V2U_rates'])
        
        # Qi, Qu 参数
        if 'Qi' in frame and 'Qu' in frame:
            Qi = np.array(frame['Qi'])
            Qu = np.array(frame['Qu'])
        else:
            Qi = np.ones(N_Veh) * 0.1
            Qu = np.ones(N_Veh) * 0.2
        
        original_Pv2u_linear = 10 ** (P_V2U / 10) / 1000
        original_Pv2i_linear = 10 ** (P_V2I / 10) / 1000
        
        # ============================================================
        # Step 2: LP 求解分配比例（基于原始速率）
        # ============================================================
        print(f"Frame {frame_idx}: Step 2 - LP solve with original rates")
        
        try:
            optimizer = TaskAllocationOptimizer(
                D=task_loads, V2U=v2u_connection,
                Ru=original_v2u_rates, Ri=original_v2i_rates,
                Qi=Qi, Qu=Qu, Pv2u=original_Pv2u_linear, Pv2i=original_Pv2i_linear,
                delta_t=1.0
            )
            lp_result = optimizer.solve()
            
            # 保存 LP 分配比例
            saved_gamma_l = lp_result['gamma_l'].copy()
            saved_gamma_i = lp_result['gamma_i'].copy()
            saved_gamma_u = lp_result['gamma_u'].copy()
            
            print(f"  > LP solved: gamma_l mean={np.mean(saved_gamma_l):.3f}, gamma_i mean={np.mean(saved_gamma_i):.3f}")
            
        except Exception as e:
            print(f"  > LP Solver Failed: {e}")
            optimized_data.append(frame)
            continue
        
        # ============================================================
        # Step 3: 从已优化数据读取 RB 分配和功率
        # （不再调用 LLM，直接使用 simulation_data_optimized 中的数据）
        # ============================================================
        print(f"Frame {frame_idx}: Step 3 - Loading optimized data from simulation_data_optimized_{total_load}.json")
        
        # 从 optimized 文件读取对应帧的数据
        if optimized_frames is not None and frame_idx < len(optimized_frames):
            opt_frame = optimized_frames[frame_idx]
            
            # 读取优化后的 detailed_allocation
            if 'detailed_allocation' in opt_frame:
                detailed_alloc = opt_frame['detailed_allocation']
                print(f"  > Loaded optimized detailed_allocation")
            
            # 读取优化后的功率矩阵
            opt_power = opt_frame.get('power_matrix', {})
            if opt_power:
                P_V2I = np.array(opt_power.get('V2I_power_dBm', P_V2I.tolist()))
                P_V2U = np.array(opt_power.get('V2U_power_dBm', P_V2U.tolist()))
                print(f"  > Loaded optimized power matrix")
        else:
            print(f"  > Warning: No optimized data for frame {frame_idx}, using original")

        
        # ============================================================
        # Step 4: 重新计算速率（基于优化后的 RB/功率）
        # ============================================================
        print(f"Frame {frame_idx}: Step 4 - Recalculate rates with optimized RB/Power")
        
        # V2I 速率重新计算
        env_v2i = V2Ichannels(N_Veh, 55)
        env_v2i.set_power(P_V2I)
        env_v2i.V2I_channels_with_fastfading = v2i_abs[:, np.newaxis] + v2i_fast
        env_v2i.sig2_dBm = -174 + 5
        
        v2i_alloc_list = [[] for _ in range(N_Veh)]
        for v_str, slots in detailed_alloc['v2i'].items():
            v = int(v_str)
            rbs = [s[1] for s in slots]
            v2i_alloc_list[v] = rbs
        
        new_v2i_rates_bps = env_v2i.calculate_V2I_rate(v2i_alloc_list)
        new_v2i_rates = new_v2i_rates_bps / 1e6 / N_TIMESLOTS  # Mbps
        
        # V2U 速率重新计算
        env_v2u = V2UChannel([(0,0,0)]*5, [(0,0)]*N_Veh, 55)
        env_v2u.set_power(P_V2U)
        env_v2u.PathLoss = v2u_path
        env_v2u.FastFading = v2u_fast
        
        v2u_alloc_list = [[[] for _ in range(5)] for _ in range(N_Veh)]
        for v_str, u_dict in detailed_alloc['v2u'].items():
            v = int(v_str)
            for u_str, slots in u_dict.items():
                u = int(u_str)
                rbs = [s[1] for s in slots]
                v2u_alloc_list[v][u] = rbs
        
        new_v2u_rates_bps = env_v2u.calculate_V2U_rate(v2u_alloc_list)
        new_v2u_rates = new_v2u_rates_bps / 1e6 / N_TIMESLOTS  # Mbps
        
        # ============================================================
        # Step 5: 使用保存的 LP 比例 + 新速率计算最终指标
        # ============================================================
        print(f"Frame {frame_idx}: Step 5 - Calculate metrics with saved LP ratios + new rates")
        
        new_Pv2u_linear = 10 ** (P_V2U / 10) / 1000
        new_Pv2i_linear = 10 ** (P_V2I / 10) / 1000
        
        real_metrics = calculate_real_delay_energy(
            task_loads=task_loads,
            V2U_matrix=v2u_connection,
            V2I_rates=new_v2i_rates,       # 优化后的速率
            V2U_rates=new_v2u_rates,       # 优化后的速率
            gamma_l=saved_gamma_l,          # 保存的 LP 比例
            gamma_i=saved_gamma_i,          # 保存的 LP 比例
            gamma_u=saved_gamma_u,          # 保存的 LP 比例
            P_v2i=new_Pv2i_linear,
            P_v2u=new_Pv2u_linear
        )
        
        # ============================================================
        # Step 6: 更新帧数据并保存
        # ============================================================
        frame['detailed_allocation'] = detailed_alloc
        frame['V2I_rates'] = new_v2i_rates.tolist()
        frame['V2U_rates'] = new_v2u_rates.tolist()
        
        # 保存 LP 分配比例
        frame['lp_gamma_l'] = saved_gamma_l.tolist()
        frame['lp_gamma_i'] = saved_gamma_i.tolist()
        frame['lp_gamma_u'] = saved_gamma_u.tolist()
        
        # 保存更新后的功率矩阵
        frame['power_matrix'] = {
            'V2I_power_dBm': P_V2I.tolist(),
            'V2U_power_dBm': P_V2U.tolist()
        }
        
        # 保存指标
        frame['total_delay'] = float(real_metrics['total_delay'])
        frame['total_energy'] = float(real_metrics['total_energy'])
        frame['per_vehicle_delay'] = real_metrics['per_vehicle_delay'].tolist()
        frame['per_vehicle_energy'] = real_metrics['per_vehicle_energy'].tolist()
        frame['per_vehicle_comp_energy'] = real_metrics['per_vehicle_comp_energy'].tolist()
        frame['per_vehicle_trans_energy'] = real_metrics['per_vehicle_trans_energy'].tolist()
        
        print(f"  > Total delay: {real_metrics['total_delay']:.4f}s, Energy: {real_metrics['total_energy']:.4f}J")
        
        optimized_data.append(frame)
    
    with open(output_file, 'w') as f:
        json.dump(optimized_data, f, indent=2)
    print(f"Saved LLM-First optimized data to {output_file}")


def generate_prompts_only(loads=None, frames_per_load=2, output_dir="llm_prompts"):
    """
    批量生成 LLM 提示词文件，不调用 LLM。
    用于在网页版 LLM 中测试并生成示例。
    
    参数:
        loads: 负载列表，默认 [30, 35, 40, 45, 50]
        frames_per_load: 每个负载保存的帧数，默认 2
        output_dir: 输出目录
    """
    if loads is None:
        loads = [30, 35, 40, 45, 50]
    
    os.makedirs(output_dir, exist_ok=True)
    saved_files = []
    
    for total_load in loads:
        log_file = f"simulated_data/simulation_data_cvx_drl_resource_{total_load}.json"
        
        if not os.path.exists(log_file):
            print(f"文件 {log_file} 不存在，跳过")
            continue
        
        print(f"\n--- 处理负载 {total_load} ---")
        with open(log_file, 'r') as f:
            data = json.load(f)
        
        frames_saved = 0
        
        for frame_idx, frame in enumerate(data):
            if frames_saved >= frames_per_load:
                break
            
            # 加载数据
            task_loads = np.array(frame['task_loads'])
            detailed_alloc = frame.get('detailed_allocation')
            if not detailed_alloc:
                continue
            
            N_Veh = len(task_loads)
            v2i_rates = np.array(frame['V2I_rates'])
            v2u_rates = np.array(frame['V2U_rates'])
            v2u_connection = np.array(frame['v2u_connection_matrix'])
            
            power_matrix = frame.get('power_matrix', {})
            if power_matrix:
                P_V2I = np.array(power_matrix.get('V2I_power_dBm', [23]*N_Veh))
                P_V2U = np.array(power_matrix.get('V2U_power_dBm', [15]*N_Veh))
            else:
                P_V2I = np.ones(N_Veh) * 23
                P_V2U = np.ones(N_Veh) * 15
            
            per_vehicle_delay = frame.get('per_vehicle_delay', [])
            
            # 识别失败和富余任务
            failed, rich = identify_issues(
                task_loads, per_vehicle_delay, detailed_alloc,
                v2i_rates=v2i_rates, v2u_rates=v2u_rates,
                P_V2I=P_V2I, P_V2U=P_V2U,
                v2u_connection=v2u_connection
            )
            
            # 只保存有失败和富余任务的帧（不包含决策示例）
            if failed and rich:
                filepath = generate_llm_prompt_file(failed, rich, frame_idx, total_load, output_dir, include_examples=False)
                saved_files.append(filepath)
                frames_saved += 1
                print(f"  帧 {frame_idx}: {len(failed)} 失败, {len(rich)} 富余 -> 已保存")
    
    print(f"\n===== 共保存 {len(saved_files)} 个 prompt 文件 =====")
    for f in saved_files:
        print(f"  - {f}")
    
    return saved_files


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="LLM Optimization Loop")
    parser.add_argument(
        '--mode', 
        type=str, 
        default='original',
        choices=['original', 'llm_first', 'prompts_only'],
        help='运行模式: original (原有逻辑), llm_first (LLM优先逻辑), prompts_only (仅生成提示词)'
    )
    parser.add_argument(
        '--loads',
        type=int,
        nargs='+',
        default=[30, 35, 40, 45, 50],
        help='负载列表，例如: --loads 35 40 45'
    )
    
    args = parser.parse_args()
    
    print(f"运行模式: {args.mode}")
    print(f"负载列表: {args.loads}")
    
    if args.mode == 'original':
        # 运行原有逻辑
        for load in args.loads:
            main(load)
    elif args.mode == 'llm_first':
        # 运行 LLM-First 逻辑
        for load in args.loads:
            main_llm_first(load)
    elif args.mode == 'prompts_only':
        # 只生成 prompt 文件，不调用 LLM
        generate_prompts_only(loads=args.loads)

