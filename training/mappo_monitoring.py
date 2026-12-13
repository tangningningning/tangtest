"""从已经结算的正式训练结果提取指标，不改变采样或效用。"""

from collections import Counter
import math
from statistics import mean, median
from threading import Lock

from training.cache_lstm_mappo import cache_action_distribution, feasible_cache_actions
from simulation.task_generation import TASK_TYPES


_console_lock = Lock()


def episode_monitoring(rows, collector, record, motion):
    """回合内统计缓存反向变化和选择概率，终点未结束的配置段单列。"""
    before = rows[0]['cache_by_node']
    config_started = dict.fromkeys(before, 1)
    previous_change = {}
    counts = Counter()
    dwell = []
    added_per_change, removed_per_change = [], []
    service_frequency = Counter()
    node_service_frequency = {node: Counter() for node in before}
    configurations = {node: Counter() for node in before}
    service_started = {(node, service): 1 for node, cache in before.items()
                       for service in TASK_TYPES if cache[service]}
    service_dwell = {node: {service: [] for service in TASK_TYPES} for node in before}
    for row in rows:
        for node, cache in row['cache_by_node'].items():
            active = tuple(service for service in TASK_TYPES if cache[service])
            configurations[node][','.join(map(str, active))] += 1
            service_frequency.update(active)
            node_service_frequency[node].update(active)
    for row in rows[1:]:
        slot = row['slot']
        for node in row['cache_changed_nodes']:
            dwell.append(slot-config_started[node])
            config_started[node] = slot
            counts['node_changes'] += 1
            added_here = removed_here = 0
            for service in TASK_TYPES:
                old, new = before[node][service], row['cache_by_node'][node][service]
                if old == new:
                    continue
                counts['added' if new else 'removed'] += 1
                if new:
                    added_here += 1
                    service_started[node, service] = slot
                else:
                    removed_here += 1
                    service_dwell[node][service].append(slot-service_started.pop((node, service)))
                previous = previous_change.get((node, service))
                if previous is not None:
                    counts['reverse_within_8s'] += slot-previous <= 8
                    counts['reverse_within_20s'] += slot-previous <= 20
                previous_change[node, service] = slot
            added_per_change.append(added_here)
            removed_per_change.append(removed_here)
        before = row['cache_by_node']

    probabilities = {False: [], True: []}
    service_count = len(TASK_TYPES)
    for event in record.events:
        index = event.slot-1
        for node, actor in collector.networks.actors.items():
            candidates = feasible_cache_actions(collector.sizes, collector.capacities[node],
                                                event.previous_cache[node], event.triggered_services[node])
            vectors, scores = cache_action_distribution(actor, record.hidden_states[node][index][0], candidates)
            marginal = (scores.softmax(0)[:, None]*vectors).sum(0).tolist()
            demand = record.local_inputs[node][index][service_count:2*service_count]
            for probability, fraction in zip(marginal, demand, strict=True):
                probabilities[fraction > 0.].append(probability)

    displacement = [{node: math.hypot(*v) for node, v in row['interval_displacements'].items()} for row in rows]
    distance_by_slot = [math.fsum(distances.values()) for distances in displacement]
    aircraft_seconds = sum(len(row['interval_velocities'] or {}) for row in rows) * motion.slot_duration_s
    motion_metrics = {
        'mean_speed_m_s': math.fsum(distance_by_slot)/aircraft_seconds if aircraft_seconds else None,
        'movement_energy_j': math.fsum(motion.energy_j_per_meter_by_node[node]*distance
                                       for distances in displacement for node, distance in distances.items() if distance),
    }
    moves = [x for x in distance_by_slot if x > 0.]
    following_reward_delta = [rows[i+1]['delay_reward']-rows[i]['delay_reward']
                               for i, d in enumerate(distance_by_slot[:-1]) if d > 0.]
    forecast_gains = [row['uav_lookahead']['predicted_gain'] for row in rows
                      if row['uav_lookahead'] and row['uav_lookahead'].get('predicted_gain') is not None]
    metrics = [row['training_monitoring'] for row in rows]
    resources = [m['resource_utilization'] for m in metrics]
    outcomes = Counter(row['cache_signal']['outcome'] for row in rows if row.get('cache_signal'))
    proposals = outcomes['committed']+outcomes['rejected_utility']
    monitoring = {
        'mean_resource_utilization': {
            name: {node: math.fsum(r[name][node] for r in resources)/len(resources) for node in resources[0][name]}
            for name in ('cpu_by_node', 'edge_bandwidth_by_node')
        } | {'cloud_upload': math.fsum(r['cloud_upload'] for r in resources)/len(resources)},
        'cache': dict({key: counts[key] for key in ('node_changes','added','removed','reverse_within_8s','reverse_within_20s')},
            global_events=len(record.events), completed_dwell_count=len(dwell),
            completed_dwell_median_s=median(dwell) if dwell else None,
            service_deployment_node_slots={str(service): service_frequency[service] for service in TASK_TYPES},
            node_service_deployment_slots={node: {str(service): histogram[service] for service in TASK_TYPES}
                                           for node, histogram in node_service_frequency.items()},
            node_configuration_slots={node: dict(histogram) for node, histogram in configurations.items()},
            completed_service_dwell_s_by_node={node: {str(service): {
                'count': len(values), 'mean': math.fsum(values)/len(values), 'median': median(values)}
                for service, values in by_service.items() if values}
                for node, by_service in service_dwell.items()},
            terminal_censored_service_dwell_s_by_node={node: {
                str(service): rows[-1]['slot']+1-start for (owner, service), start in service_started.items()
                if owner == node} for node in before},
            added_services_per_node_change=added_per_change,
            removed_services_per_node_change=removed_per_change,
            candidate_outcomes=dict(outcomes),
            candidate_utility_rejection_ratio=outcomes['rejected_utility']/proposals if proposals else None,
            terminal_censored_dwell_s_by_node={node: rows[-1]['slot']+1-start for node,start in config_started.items()},
            service_cache_probability={('local_request' if flag else 'no_local_request'): {
                'observations': len(values), 'mean': math.fsum(values)/len(values) if values else None}
                for flag, values in probabilities.items()}),
        'uav': {
            'movement_intervals': len(moves), 'total_fleet_distance_m': math.fsum(moves),
            'forecast_status_counts': dict(Counter(row['prediction_status'] for row in rows
                                                   if row['uav_lookahead'] is not None)),
            'control_status_counts': dict(Counter(row['uav_control_status'] for row in rows
                                                  if row['uav_lookahead'] is not None)),
            'lookaheads_without_effective_forecast': sum(not row['uav_lookahead']['effective'] for row in rows
                                                         if row['uav_lookahead'] is not None),
            'mean_fleet_distance_per_movement_interval_m': math.fsum(moves)/len(moves) if moves else None,
            'total_movement_cost': math.fsum(row['previous_actual_movement_cost'] for row in rows),
            'actual_next_slot_reward_deltas': following_reward_delta,
            'predicted_delay_improvements': forecast_gains,
            'exact_comparisons': sum(m['uav_exact_comparisons'] for m in metrics),
            'positive_exact_comparisons': sum(m['uav_positive_exact_comparisons'] for m in metrics),
        },
    }
    return monitoring, motion_metrics


def print_progress(message):
    """控制台不可写时，训练及文件日志仍可继续。"""
    try:
        with _console_lock:
            print(message, flush=True)
    except (OSError, ValueError):
        pass


def _number(value, spec='.3f'):
    return format(value, spec) if value is not None else '无'


def print_episode(number, total, summary):
    heading = f'[训练回合] {number:04d}/{total:04d}'
    if summary['status'] != 'completed':
        reason = ' '.join(str(summary.get('reason', '见 diagnostics.jsonl')).splitlines())
        print_progress(f'{heading} | 未完成（{summary["status"]}） | {reason}')
        return
    print_progress(f'{heading} | 平均归一化时延 {summary["mean_task_weighted_normalized_delay"]:.3f}'
                   f' | 平均任务完成时延 {summary["mean_task_weighted_completion_delay_s"]:.3f} s'
                   f' | 累计奖励 {summary["cumulative_reward"]:.3f} | 缓存命中率 {summary["mean_actual_hit_rate"]:.2%}'
                   f' | 缓存事件 {summary.get("cache_events", 0)} / 实际更新 {summary["cache_configuration_changes"]}'
                   f' | UAV负载触发 {summary["uav_events"]} | 任务 {summary["tasks_evaluated"]}'
                   f' | 耗时 {summary["episode_wall_seconds"]:.2f} s')


def system_summary(outcomes):
    """只汇总当前批次的 TRAIN 指标。"""
    def percentage(values):
        values = list(values)
        return _number(mean(values) if values else None, '.1%')

    summaries = [outcome.summary for outcome in outcomes]
    monitoring = [s.get('training_monitoring') for s in summaries]
    complete_monitoring = all(m is not None for m in monitoring)
    resources = [m['mean_resource_utilization'] for m in monitoring] if complete_monitoring else []
    cpu = []
    for family in ('RSU', 'UAV', 'Cloud'):
        ratios = (ratio for r in resources for node, ratio in r['cpu_by_node'].items()
                  if node.partition(':')[0].casefold() == family.casefold())
        cpu.append(percentage(ratios))
    edge = percentage(ratio for r in resources for ratio in r['edge_bandwidth_by_node'].values())
    cloud = percentage(r['cloud_upload'] for r in resources)
    distance = mean(m['uav']['total_fleet_distance_m'] for m in monitoring) if complete_monitoring else None
    energy = [outcome.motion_metrics['movement_energy_j'] for outcome in outcomes if outcome.motion_metrics is not None]
    energy_mean = mean(energy) if len(energy) == len(outcomes) else None
    updates = sum(s['cache_configuration_changes'] for s in summaries)
    controls = sum(s['uav_events'] for s in summaries)
    return (
        f'[批次统计] CPU 分配 RSU/UAV/Cloud {"/".join(cpu)} | 带宽分配 边缘/Cloud {edge}/{cloud}'
        f' | UAV 平均 {_number(distance, ".2f")}m/{_number(energy_mean, ".2f")}J'
        f' | 缓存更新 {updates} | UAV事件 {controls}'
    )


def print_ppo(number, total, metrics):
    heading = f'[PPO更新] 批次 {number:03d}/{total:03d} | 累计更新 {metrics["ppo_update_count"]}'
    if metrics['skipped']:
        reason = metrics.get('reason') or f'{metrics.get("event_count", 0)} 个缓存事件'
        print_progress(f'{heading} | 跳过：{reason}')
        return
    last = metrics['epochs'][-1]
    policy_losses = list(last['actor_losses'].values())
    print_progress(f'{heading} | 缓存事件 {metrics["event_count"]} | 有效Actor样本 {metrics["actor_valid_samples_total"]}'
                   f' | Actor损失 {_number(mean(policy_losses) if policy_losses else None, ".4f")}'
                   f' | Critic损失 {last["critic_loss"]:.4f}'
                   f' | 近似KL 均值/最大 {last["approximate_kl"]:.6f}'
                   f'/{max(last["approximate_kl_by_node"].values(), default=0.):.6f}'
                   f' | 价值解释方差 {_number(last["explained_variance"], ".4f")}'
                   f' | 实际更新轮数 {metrics["actual_ppo_epochs"]}')
