"""从已经结算的正式训练结果提取指标，不改变采样或效用。"""

from collections import Counter
import math
from statistics import median

from cache_lstm_mappo import cache_action_distribution
from task_generation import TASK_TYPES


def slot_monitoring(slot, evaluation, lookahead, bandwidth_by_node):
    cpu = Counter()
    for allocation in evaluation.cpu_by_task.values():
        cpu[allocation.node_id] += allocation.allocated_cpu_frequency_hz
    cloud = slot.cloud
    cloud_upload = 0.
    edge_bandwidth = Counter()
    for link in evaluation.links_by_task.values():
        if link.node_id == cloud.node_id:
            cloud_upload += link.rate_bps
        else:
            edge_bandwidth[link.node_id] += link.bandwidth_hz
    diagnostic = (lookahead or {}).get('diagnostic') or {}
    exact = [trial for row in diagnostic.get('rounds', ())
             for trial in row['exact']]
    return {
        'completed_tasks': len(evaluation.task_delays),
        'resource_utilization': {
            'cpu_by_node': {node.node_id: cpu[node.node_id]/node.compute_capacity_cycle_per_s
                            for node in (*slot.rsus, *slot.uavs)}
                           | {cloud.node_id: cpu[cloud.node_id]/cloud.shared_cpu_capacity_cycle_per_s},
            'edge_bandwidth_by_node': {node: edge_bandwidth[node]/capacity for node, capacity in bandwidth_by_node.items()},
            'cloud_upload': cloud_upload/cloud.shared_upload_capacity_bit_per_s,
        },
        'uav_exact_comparisons': len(exact),
        'uav_positive_exact_comparisons': sum(trial['net_gain'] > 0. for trial in exact),
    }


def episode_monitoring(rows, collector, record):
    """回合内统计缓存反向变化和选择概率，终点未结束的配置段单列。"""
    before = rows[0]['cache_by_node']
    config_started = dict.fromkeys(before, 1)
    previous_change = {}
    counts = Counter()
    dwell = []
    for row in rows[1:]:
        slot = row['slot']
        for node in row['cache_changed_nodes']:
            dwell.append(slot-config_started[node])
            config_started[node] = slot
            counts['node_changes'] += 1
            for service in TASK_TYPES:
                old, new = before[node][service], row['cache_by_node'][node][service]
                if old == new:
                    continue
                counts['added' if new else 'removed'] += 1
                previous = previous_change.get((node, service))
                if previous is not None:
                    counts['reverse_within_8s'] += slot-previous <= 8
                    counts['reverse_within_20s'] += slot-previous <= 20
                previous_change[node, service] = slot
        before = row['cache_by_node']

    probabilities = {False: [], True: []}
    service_count = len(TASK_TYPES)
    for event in record.events:
        index = event.slot-1
        for node, actor in collector.networks.actors.items():
            vectors, scores = cache_action_distribution(actor, record.hidden_states[node][index][0],
                                                         collector.sizes, collector.capacities[node])
            marginal = (scores.softmax(0)[:, None]*vectors).sum(0).tolist()
            demand = record.local_inputs[node][index][service_count:2*service_count]
            for probability, fraction in zip(marginal, demand, strict=True):
                probabilities[fraction > 0.].append(probability)

    distance_by_slot = [math.fsum(math.hypot(*v) for v in row['interval_displacements'].values()) for row in rows]
    moves = [x for x in distance_by_slot if x > 0.]
    following_utility_delta = [rows[i+1]['system_utility']-rows[i]['system_utility']
                               for i, d in enumerate(distance_by_slot[:-1]) if d > 0.]
    forecast_gains = [row['uav_lookahead']['predicted_gain'] for row in rows
                      if row['uav_lookahead'] and row['uav_lookahead'].get('predicted_gain') is not None]
    metrics = [row['training_monitoring'] for row in rows]
    resources = [m['resource_utilization'] for m in metrics]
    return {
        'task_completion_rate': sum(m['completed_tasks'] for m in metrics)/sum(r['task_count'] for r in rows),
        'mean_resource_utilization': {
            name: {node: math.fsum(r[name][node] for r in resources)/len(resources) for node in resources[0][name]}
            for name in ('cpu_by_node', 'edge_bandwidth_by_node')
        } | {'cloud_upload': math.fsum(r['cloud_upload'] for r in resources)/len(resources)},
        'cache': dict({key: counts[key] for key in ('node_changes','added','removed','reverse_within_8s','reverse_within_20s')},
            global_events=len(record.events), completed_dwell_count=len(dwell),
            completed_dwell_median_s=median(dwell) if dwell else None,
            terminal_censored_dwell_s_by_node={node: rows[-1]['slot']+1-start for node,start in config_started.items()},
            service_cache_probability={('local_request' if flag else 'no_local_request'): {
                'observations': len(values), 'mean': math.fsum(values)/len(values) if values else None}
                for flag, values in probabilities.items()}),
        'uav': {
            'movement_intervals': len(moves), 'total_fleet_distance_m': math.fsum(moves),
            'mean_fleet_distance_per_movement_interval_m': math.fsum(moves)/len(moves) if moves else None,
            'total_movement_cost': math.fsum(row['previous_actual_movement_cost'] for row in rows),
            'actual_next_slot_utility_deltas': following_utility_delta,
            'accepted_forecast_utility_gains': forecast_gains,
            'exact_comparisons': sum(m['uav_exact_comparisons'] for m in metrics),
            'positive_exact_comparisons': sum(m['uav_positive_exact_comparisons'] for m in metrics),
        },
    }
