"""候选协同诊断，只观察信息与比较净收益，不改变训练动作。"""

from collections import Counter
from copy import copy
from dataclasses import replace
import math

from simulation.simulation_environment import calculate_vehicle_reachability
from simulation.task_generation import TASK_TYPES
from uav.uav_predictive_greedy import GreedyWork


def motion_for_scene(motion, uavs, urban):
    if urban is None:
        return motion
    restricted = {u.node_id: urban.flight_boxes(u.fixed_altitude_m) for u in uavs}
    return replace(motion, no_fly_by_node={node: boxes for node, boxes in restricted.items() if boxes})


def request_history(frames, *, source_identity, episode_identity, start_s, split, rsus, window=120):
    """只从已保存请求提取同一划分的紧邻历史后缀，缺一槽就停止回溯。"""
    if (not source_identity or len(source_identity) != 4 or source_identity != episode_identity):
        return ()
    split_first, split_last = split
    if not split_first <= start_s <= split_last or not 1 <= window <= 120:
        raise ValueError('回合起点或历史窗口不符')
    before = {}
    for _, time, vehicles, tasks in frames:
        if max(split_first, start_s-window) <= time < start_s:
            if time in before:
                raise ValueError('同一源时刻有多个不同的请求记录')
            before[time] = vehicles, tasks
    history = []
    for time in range(start_s-1, max(split_first, start_s-window)-1, -1):
        if time not in before:
            break
        vehicles, tasks = before[time]
        if set(vehicles) != {t.vehicle_id for t in tasks} or len(vehicles) != len(tasks):
            raise ValueError('历史请求没有与历史车辆一一对应')
        counts = Counter()
        for task in tasks:
            v = vehicles[task.vehicle_id]
            if v.position_xy_m is None:
                raise ValueError('已保存历史缺失位置')
            reach = calculate_vehicle_reachability(v, rsus)
            if reach.reachable_edge_node_ids:
                nearest = min(reach.reachable_edge_node_ids, key=lambda n: (reach.distances_m[n], n))
                counts[nearest, task.service_type] += 1
        history.append((time, counts))
    return tuple(reversed(history))


def quality_features(slot, communication, reference_by_service, previous_loads):
    """从当期请求与上一槽负载生成节点、服务级候选特征。"""
    if communication.parameters.urban is None:
        raise ValueError('LoS/NLoS 质量特征要求城市信道')
    gains = communication.precompute_channel_gains(slot)
    features = {}
    for node in (*slot.rsus, *slot.uavs):
        rows = [(t, gains[t.vehicle_id, node.node_id]) for t in slot.tasks]
        covered = [(t,gain) for t,gain in rows if gain.status=='computed'
                   and communication.qualifies(t.vehicle_id,node.node_id,gain.channel_gain)]
        service = {}
        for f in TASK_TYPES:
            relevant = [(t, gain) for t, gain in covered if t.service_type == f]
            upload = []
            gaps = 0
            for task, link in relevant:
                rate = communication.solo_edge_rate_bps(node, task.vehicle_id, link.distance_m,
                                                        channel_gain=link.channel_gain)
                upload.append(task.data_bits/rate/reference_by_service[f])
                gaps += (link.is_los is True and communication.qualifies(task.vehicle_id, node.node_id, link.channel_gain)
                         and not slot.cache_state[node.node_id].service_instances[f])
            service[f] = dict(observed_requests=len(relevant), qualified_los_cache_gap=gaps,
                              mean_solo_normalized_upload=math.fsum(upload)/len(upload) if upload else None)
        features[node.node_id] = dict(los_fraction=sum(g.is_los for _, g in covered)/len(covered) if covered else None,
            previous_normalized_load=previous_loads.get(node.node_id), by_service=service,
            cache=dict(slot.cache_state[node.node_id].service_instances))
    return features


def coordination_signals(current_slot, previous_feedback, node_features, ema_delta):
    """给出当时可观测的触发信号，阈值和动作由调用方确定。"""
    history = tuple(previous_feedback)
    if not 0 <= ema_delta < 1 or any(
            row['slot'] != current_slot-len(history)+i or not 0 <= row['actual_hit'] <= 1
            or not math.isfinite(row['normalized_delay']) or row['normalized_delay'] < 0
            for i,row in enumerate(history)):
        raise ValueError('触发指标需要连续的已结算历史')
    ema = change = None
    for row in history:
        observed = row['actual_hit'], row['normalized_delay']
        updated = observed if ema is None else tuple(ema_delta*a+(1-ema_delta)*b for a,b in zip(ema,observed))
        change = None if ema is None else tuple(b-a for a,b in zip(ema,updated))
        ema = updated
    return dict(previous_ema=dict(zip(('actual_hit','normalized_delay'),ema)) if ema else None,
        previous_ema_change=dict(zip(('actual_hit','normalized_delay'),change)) if change is not None else None,
        by_node={n:dict(covered_nlos_fraction=None if f['los_fraction'] is None else 1-f['los_fraction'],
            qualified_los_cache_gap=sum(s['qualified_los_cache_gap'] for s in f['by_service'].values()),
            previous_normalized_load=f['previous_normalized_load']) for n,f in node_features.items()})


def service_supply_gap(slot, potential_rates):
    """仅对已命中服务测量由缓存而非传播引起的独占上传代价增量。"""
    seconds = dict.fromkeys(TASK_TYPES,0.)
    no_radio = unavailable = degraded = 0
    for task in slot.tasks:
        rates = {n: potential_rates[task.vehicle_id,n] for n in slot.cache_state
                 if (task.vehicle_id,n) in potential_rates}
        if not rates:
            no_radio += 1
            continue
        present = [r for n,r in rates.items() if slot.cache_state[n].service_instances[task.service_type]]
        if not present:
            unavailable += 1
            continue
        difference = task.data_bits * (1/max(present)-1/max(rates.values()))
        seconds[task.service_type] += difference
        degraded += difference > 0
    return seconds, dict(no_radio=no_radio, unavailable=unavailable, degraded=degraded)


def supply_gap_value(slot, potential_rates, references):
    seconds,_ = service_supply_gap(slot,potential_rates)
    return math.fsum(value/references[f] for f,value in seconds.items())/len(slot.tasks)


def ground_quality_gap(vehicles, rsus, potential_rates, bandwidth_by_node, spectral_cap):
    """以每车的最佳地面独占速率衡量潜在无线缺口。"""
    return math.fsum(1.-min(1.,max((potential_rates.get((v,n.node_id),0.)
                                  / (bandwidth_by_node[n.node_id]*spectral_cap) for n in rsus),default=0.))
                     for v in vehicles)/len(vehicles)


def centered_ema(values, delta):
    """首个实测值初始化，之后只按时间顺序吸收已到达的观测。"""
    previous = None
    result = []
    for value in values:
        previous = value if previous is None else delta*previous + (1.-delta)*value
        result.append(previous)
    return result


def coordination_values(evaluator, proposed_cache_state, old_targets, proposed_targets, cache_cost):
    """比较共同短窗中的四种动作，报告完整已知飞行计划的区间外成本。"""
    from uav.uav_mobility_controller import movement_cost

    if not evaluator.tasks or not math.isfinite(cache_cost) or cache_cost < 0:
        raise ValueError('需预先构造共同场景和有效的单次缓存更新成本')
    if dict(old_targets) != dict(evaluator.old_targets or {
            u.node_id: u.position_xy_m for u in evaluator.slot.uavs}):
        raise ValueError('保持动作须与当前跟踪计划一致')
    if set(proposed_cache_state) != set(evaluator.slot.cache_state):
        raise ValueError('候选缓存缺失节点')
    edited = copy(evaluator)
    edited.slot = replace(evaluator.slot, cache_state=proposed_cache_state)
    edited.cache, edited.greedy_work, edited.screening_proxy = {}, GreedyWork(), None
    weights = evaluator.parameters.utility_weights
    scores, future = {}, {}
    for name, engine, targets in [('J00', evaluator, old_targets), ('J10', edited, old_targets),
                                  ('J01', evaluator, proposed_targets), ('J11', edited, proposed_targets)]:
        ok, reason, _, velocities = engine.trajectory(targets)
        if not ok:
            raise ValueError(f'{name} 轨迹不可行 {reason}')
        scores[name] = engine.evaluate(targets) - (weights.beta_cache*cache_cost if name[1] == '1' else 0.)
        future[name] = weights.beta_movement*math.fsum(movement_cost(v, evaluator.motion)
                                                      for v in velocities[evaluator.demand.horizon:])
    return dict(scores=scores, interaction=scores['J11']-scores['J10']-scores['J01']+scores['J00'],
                horizon=evaluator.demand.horizon, remaining_plan_movement_cost=future,
                status='共同短窗诊断，等待缓存持有期收益证据')
