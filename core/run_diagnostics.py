"""实验回合通用的异常与资源记录。"""

from collections import Counter
import multiprocessing
import os
import traceback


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
