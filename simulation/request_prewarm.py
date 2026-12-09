"""从同一划分的冻结轨迹构造合成前置需求计数。"""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

from simulation.rsu_service_popularity import NEAREST_COVERED_RSU, request_events
from simulation.task_generation import TaskGenerator


HISTORY_SOURCE = 'synthetic_prewarm'
SEED_DOMAIN = 'model2_a1_request_prewarm_v1'


def prewarm_seed(identity):
    if len(identity) != 4 or any(value is None for value in identity):
        raise ValueError('预热必须声明数据集、划分、正式任务种子和回合身份')
    payload = json.dumps([SEED_DOMAIN, *identity], ensure_ascii=False, separators=(',', ':'))
    return int.from_bytes(hashlib.sha256(payload.encode('utf-8')).digest()[:16], 'big')


def history_start(source_start_s, split_start_s, episode_start_s, window_slots):
    if not source_start_s <= split_start_s <= episode_start_s or window_slots != 120:
        raise ValueError('预热起点必须在同一数据划分的120秒窗口内')
    return max(split_start_s, episode_start_s-window_slots)


def generate_request_history(reader, rsus, *, identity, split_start_s, episode_start_s,
                             window_slots, calculate_reachability):
    """用调用方提供的正式几何规则为历史任务计算 RSU 归属。"""
    first = history_start(reader.start_time_s, split_start_s, episode_start_s, window_slots)
    if reader.step_length_s != 1 or episode_start_s > reader.end_time_s:
        raise ValueError('合成前置需求要求冻结的逐秒轨迹')
    seed = prewarm_seed(identity)
    generator = TaskGenerator(seed=seed, slot_duration_s=1.)
    counts_by_time = []
    if first < episode_start_s:
        reader.seek_slot(first-reader.start_time_s+1)
    for time_s in range(first, episode_start_s):
        slot = time_s-reader.start_time_s+1
        observed_time, observations = reader.read_slot(slot)
        if time_s != observed_time:
            raise ValueError('合成需求时刻与冻结轨迹不一致')
        vehicles = {vehicle.vehicle_id: vehicle for vehicle in observations}
        active = tuple(sorted(vehicles))
        tasks = tuple(replace(task, task_id=f'{slot}:{HISTORY_SOURCE}:{seed:x}:{task.task_id}')
                      for task in generator.generate_slot_tasks(active, slot))
        reachability = {key: calculate_reachability(vehicles[key], rsus) for key in active}
        state = SimpleNamespace(slot=slot, source_time_s=time_s, active_vehicle_ids=active,
                                tasks=tasks, vehicles=vehicles, rsus=rsus, reachability_by_vehicle=reachability)
        events = request_events(state, strategy=NEAREST_COVERED_RSU)
        if any(event.possible_rsu_ids for event in events):
            raise ValueError(f'前置时刻 {time_s} 存在无法核定的车辆归属')
        counts_by_time.append((time_s, Counter((e.rsu_id, e.service_type) for e in events if e.rsu_id is not None)))
    return tuple(counts_by_time)
