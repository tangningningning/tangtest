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
    following_utility_delta = [rows[i+1]['system_utility']-rows[i]['system_utility']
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
            'actual_next_slot_utility_deltas': following_utility_delta,
            'accepted_forecast_utility_gains': forecast_gains,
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
    return format(value, spec) if value is not None else 'n/a'


def print_episode(number, total, summary):
    heading = f'Episode {number:04d}/{total:04d}'
    if summary['status'] != 'completed':
        reason = ' '.join(str(summary.get('reason', 'see diagnostics.jsonl')).splitlines())
        print_progress(f'{heading} | {summary["status"]} | {reason}')
        return
    print_progress(f'{heading} | Reward: {summary["cumulative_utility"]:.3f}'
                   f' | Delay: {summary["mean_completion_delay_s"]:.3f}s'
                   f' | NormDelay: {summary["mean_normalized_delay"]:.3f}'
                   f' | Hit: {summary["mean_actual_hit_rate"]:.2%}'
                   f' | Cache: {summary["cache_configuration_changes"]}'
                   f' | UAV: {summary["uav_events"]}'
                   f' | Time: {summary["episode_wall_seconds"]:.2f}s')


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
        f'TRAIN | CPU allocated RSU/UAV/Cloud {"/".join(cpu)} | BW allocated Edge/Cloud uplink {edge}/{cloud}'
        f' | UAV mean {_number(distance, ".2f")}m/{_number(energy_mean, ".2f")}J'
        f' | Cache {updates} | Control {controls}'
    )


def print_ppo(number, total, metrics):
    heading = f'PPO Update {number:03d}/{total:03d}'
    if metrics['skipped']:
        reason = metrics.get('reason') or f'{metrics.get("event_count", 0)} cache events'
        print_progress(f'{heading} | Skipped: {reason} | Applied Updates: {metrics["ppo_update_count"]}')
        return
    last = metrics['epochs'][-1]
    policy_losses = list(last['actor_losses'].values())
    actor_norms = [norm for norm in last['actor_gradient_norms'].values() if norm is not None]
    print_progress(f'{heading} | Actor Loss: {_number(mean(policy_losses) if policy_losses else None, ".4f")}'
                   f' | Critic Loss: {last["critic_loss"]:.4f}'
                   f' | Entropy: {last["entropy"]:.4f}'
                   f' | ApproxKL: {last["approximate_kl"]:.6f}'
                   f' | ClipFraction: {last["clip_fraction"]:.2%}'
                   f' | GradNorm Actor/Critic: {_number(mean(actor_norms) if actor_norms else None, ".4f")}'
                   f'/{_number(last["critic_gradient_norm"], ".4f")}'
                   f' | LR Actor/Critic: {mean(last["actor_learning_rates"].values()):.3g}'
                   f'/{last["critic_learning_rate"]:.3g} | Applied Updates: {metrics["ppo_update_count"]}')
