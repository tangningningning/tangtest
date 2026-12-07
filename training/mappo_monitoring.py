"""从已经结算的正式训练结果提取指标，不改变采样或效用。"""

from collections import Counter
import math
import multiprocessing
import os
from statistics import mean, median, pstdev
from threading import Lock
import traceback

from training.cache_lstm_mappo import cache_action_distribution
from simulation.task_generation import TASK_TYPES


_console_lock = Lock()


def failure_details(log, error, phase, **fields):
    return {'status': 'interrupted', 'run_id': getattr(log, 'run_id', log.directory.name),
            'batch_id': getattr(log, 'batch_id', None), 'worker_id': multiprocessing.current_process().name,
            'process_id': os.getpid(), 'episode_id': None, 'phase': phase, 'current_slot': None,
            'error_type': type(error).__name__, 'reason': str(error),
            'traceback': ''.join(traceback.format_exception(error)),
            'worker_exit_status': 'unknown', 'task_completed': False,
            'batch_committed': False, 'policy_fingerprint': getattr(log, 'policy_fingerprint', None),
            **fields}


def write_failure(log, error, details):
    try:
        (getattr(log, 'diagnostic_log', None) or log).write('diagnostics', details)
    except BaseException as log_error:
        error.add_note(f'Could not record training failure: {log_error!r}')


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
    search = (lookahead or {}).get('search_summary') or {}
    return {
        'completed_tasks': len(evaluation.task_delays),
        'resource_utilization': {
            'cpu_by_node': {node.node_id: cpu[node.node_id]/node.compute_capacity_cycle_per_s
                            for node in (*slot.rsus, *slot.uavs)}
                           | {cloud.node_id: cpu[cloud.node_id]/cloud.shared_cpu_capacity_cycle_per_s},
            'edge_bandwidth_by_node': {node: edge_bandwidth[node]/capacity for node, capacity in bandwidth_by_node.items()},
            'cloud_upload': cloud_upload/cloud.shared_upload_capacity_bit_per_s,
        },
        'uav_exact_comparisons': search.get('exact_comparisons', 0),
        'uav_positive_exact_comparisons': search.get('positive_exact_comparisons', 0),
    }


def episode_monitoring(rows, collector, record, motion):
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
    monitoring = {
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


def _completion(summary):
    tasks = summary['tasks_evaluated']
    monitoring = summary.get('training_monitoring')
    if monitoring is not None:
        return round(tasks*monitoring['task_completion_rate']), tasks
    # 回合成功返回前，逐槽核对任务集合与时延结果一一对应。
    return tasks, tasks


def _performance(return_text, completion, delay, normalized_delay, actual_hit, expected_hit):
    return (f'Return {return_text} | Completion {_number(completion, ".2%")}'
            f' | Delay {delay:.3f}s | NormDelay {normalized_delay:.3f} | Hit {actual_hit:.2%}/{expected_hit:.2%}')


def print_episode(number, total, summary):
    heading = f'[TRAIN {number:03d}/{total:03d}]'
    if summary['status'] != 'completed':
        reason = ' '.join(str(summary.get('reason', 'see diagnostics.jsonl')).splitlines())
        print_progress(f'{heading} | {summary["status"]} | {reason}')
        return
    completed, tasks = _completion(summary)
    detail = _performance(f'{summary["cumulative_utility"]:.3f}', completed/tasks if tasks else None,
                          summary['mean_completion_delay_s'], summary['mean_normalized_delay'],
                          summary['mean_actual_hit_rate'], summary['mean_expected_hit_rate'])
    print_progress(f'{heading} {detail}')


def development_summary(outcomes):
    summaries = [outcome.summary for outcome in outcomes]
    returns = [s['cumulative_utility'] for s in summaries]
    counts = [_completion(summary) for summary in summaries]
    rates = [completed/total for completed, total in counts if total]
    average_return = mean(returns)
    detail = _performance(f'{average_return:.3f}±{pstdev(returns):.3f}', mean(rates) if rates else None,
                          mean(s['mean_completion_delay_s'] for s in summaries),
                          mean(s['mean_normalized_delay'] for s in summaries),
                          mean(s['mean_actual_hit_rate'] for s in summaries),
                          mean(s['mean_expected_hit_rate'] for s in summaries))
    return average_return, detail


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
    heading = f'[PPO {number:03d}/{total:03d}]'
    if metrics['skipped']:
        reason = metrics.get('reason') or f'{metrics.get("event_count", 0)} cache events'
        print_progress(f'{heading} Skipped ({reason})')
        return
    last = metrics['epochs'][-1]
    policy_loss = mean(last['actor_losses'].values())
    print_progress(f'{heading} PolicyLoss {policy_loss:.4f} | ValueLoss {last["critic_loss"]:.4f}'
                   f' | Entropy {_number(last.get("entropy"), ".4f")}')
