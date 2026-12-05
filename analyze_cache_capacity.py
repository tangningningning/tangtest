"""回放冻结校准数据，比较固定缓存容量与差异化部署。"""

import argparse
import csv
import gzip
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from cache_lstm_mappo import cache_update_cost
from communication_model import CommunicationModel
from offloading_ga import GAParameters, ga_snapshot_identity
from prepare_run_inputs import FrozenCalibrationTaskSource, frozen_calibration_inputs, load_inputs
from project_configuration import DEFAULT_PROJECT_CONFIG
from simulation_environment import (A1TrajectoryReplay, CacheManager, EnvironmentSlot, ObservationWindowReplay,
                                    calculate_vehicle_reachability)
from solve_snapshot import build_solve_snapshot, content_hash
from system_configuration import load_ga_randomness, load_ga_reference_policy, load_task_reference_provider
from task_generation import TASK_TYPES, ZIPF_PROBABILITIES
from uav_predictive_greedy import GreedyWork, solve_greedy_snapshot


CAPACITIES = {'A': (6, 5), 'B': (5, 4), 'C': (4, 3), 'D': (3, 2)}
METRICS = (
    'expected_hit', 'actual_hit', 'edge_nodes_per_task', 'edge_zero', 'edge_one',
    'edge_multiple', 'cloud', 'rsu', 'uav', 'uav_only', 'rsu_only', 'both', 'expected_uav_only',
)


def matching_times(count_path, start, end):
    with count_path.open(encoding='utf-8-sig', newline='') as stream:
        counts = {time: int(row['active_vehicle_count']) for row in csv.DictReader(stream)
                  if start <= (time := int(row['time'])) <= end}
    quantiles = np.quantile(list(counts.values()), [.1, .5, .9])
    return {min(counts, key=lambda time: (abs(counts[time] - q), time)): label
            for label, q in zip(('p10', 'p50', 'p90'), quantiles)}


def frozen_samples(inputs, nodes, with_kkt):
    split = inputs['splits']['calibration_1h']
    start, end = split['start_time_s'], split['end_time_s']
    seed = inputs['docs']['system']['reference_calibration']['task_seed']
    _, records, manifest = frozen_calibration_inputs(inputs, seed, [split])
    metadata = inputs['metadata']
    replay = A1TrajectoryReplay(inputs['trajectory'], inputs['vehicle_count'],
        start_time_s=metadata['observation_time_start_s'], end_time_s=metadata['observation_time_end_s'],
        step_length_s=1, observation_timestamp_count=metadata['observation_timestamp_count'])
    window = ObservationWindowReplay(replay, start, end)
    source = FrozenCalibrationTaskSource(records, split['id'])
    selected = matching_times(inputs['vehicle_count'], start + window.num_slots // 2, end) if with_kkt else {}
    matches = {}
    positions, sizes, services, scalar_reach = [], [], [], []
    try:
        for slot in range(1, window.num_slots + 1):
            time_s, states = window.read_slot(slot)
            vehicles = {state.vehicle_id: state for state in states}
            if len(vehicles) != len(states):
                raise ValueError(f'冻结时隙 {slot} 出现重复车辆')
            tasks = source.read_slot(slot, time_s, vehicles)
            if time_s in selected:
                matches[selected[time_s]] = (slot, time_s, vehicles, tasks)
            for task in tasks:
                state = vehicles[task.vehicle_id]
                if state.position_xy_m is None:
                    raise ValueError(f'冻结任务 {task.task_id} 缺失位置')
                if slot in (1, window.num_slots // 2, window.num_slots // 2 + 1, window.num_slots):
                    reach = calculate_vehicle_reachability(state, nodes).within_coverage
                    scalar_reach.append((len(positions), tuple(reach[node.node_id] for node in nodes)))
                positions.append(state.position_xy_m)
                services.append(task.service_type - 1)
            sizes.append(len(tasks))
        if source.stream.read(1) or source.digest.hexdigest() != manifest['canonical_task_batch_sha256']:
            raise ValueError('冻结任务记录与当前任务清单不一致')
    finally:
        source.close()
        window.close()
    services = np.asarray(services, dtype=np.intp)
    if (len(services) != manifest['actual_task_count']
            or np.bincount(services, minlength=len(TASK_TYPES)).tolist()
            != [manifest['tasks_by_service'][str(service)] for service in TASK_TYPES]
            or not all(sizes)):
        raise ValueError('冻结任务数量、服务数量或非空时隙与本次分析窗口不符')

    xy = np.asarray(positions, dtype=np.float64)
    if not np.isfinite(xy).all():
        raise ValueError('冻结轨迹含非有限坐标')
    coverage = np.empty((len(xy), len(nodes)), dtype=bool)
    boundary_checks = 0
    for col, node in enumerate(nodes):
        dx, dy = (xy - node.position_xy_m).T
        distance = np.hypot(dx, dy)
        if node.kind == 'rsu':
            limit = node.communication_radius_m
        else:
            distance = np.hypot(distance, node.fixed_altitude_m)
            limit = node.max_3d_communication_distance_m
        coverage[:, col] = distance <= limit
        # 覆盖临界点使用与正式标量函数相同的距离和闭边界比较。
        for row in np.flatnonzero(np.isclose(distance, limit, rtol=1e-14, atol=1e-12)):
            if node.kind == 'rsu':
                exact = math.hypot(dx[row], dy[row])
            else:
                exact = math.dist((*xy[row], 0.0), node.position_xyz_m)
            coverage[row, col] = exact <= limit
            boundary_checks += 1
    if any(tuple(coverage[row]) != flags for row, flags in scalar_reach):
        raise ValueError('批量覆盖与正式标量覆盖不一致')
    return (start, end, np.asarray(sizes), services, coverage, manifest, matches,
            dict(sampled_vehicles=len(scalar_reach), near_boundary_links=boundary_checks,
                 vehicles_with_rsu=int(coverage[:, [n.kind == 'rsu' for n in nodes]].any(axis=1).sum())))


def diversified_cache(history_coverage, history_services, capacity, probabilities):
    """按历史覆盖组合统计需求，按边际新增命中质量逐次部署。"""
    regions, region_index = np.unique(history_coverage, axis=0, return_inverse=True)
    counts = np.zeros((len(regions), len(TASK_TYPES)), dtype=np.float64)
    np.add.at(counts, (region_index, history_services), 1)
    weights = counts + probabilities
    cached = np.zeros((len(capacity), len(TASK_TYPES)), dtype=bool)
    uncovered = np.ones_like(weights, dtype=bool)
    remaining = capacity.copy()
    for _ in range(int(capacity.sum())):
        gain = regions.T @ (weights * uncovered)
        gain[cached | (remaining == 0)[:, None]] = -np.inf
        node, service = np.unravel_index(np.argmax(gain), gain.shape)
        cached[node, service] = True
        remaining[node] -= 1
        uncovered[regions[:, node], service] = False
    return cached, len(regions)


def task_metrics(coverage, services, cache, rsu_mask, probabilities):
    eligible = coverage & cache[:, services].T
    edges = eligible.sum(axis=1)
    rsu, uav = eligible[:, rsu_mask].any(axis=1), eligible[:, ~rsu_mask].any(axis=1)
    rsu_services = coverage[:, rsu_mask] @ cache[rsu_mask]
    uav_services = coverage[:, ~rsu_mask] @ cache[~rsu_mask]
    no_edge = edges == 0
    return dict(zip(METRICS, ((rsu_services | uav_services) @ probabilities, edges > 0,
        edges, no_edge, edges == 1, edges >= 2, no_edge, rsu, uav, uav & ~rsu,
        rsu & ~uav, rsu & uav, (uav_services & ~rsu_services) @ probabilities)))


def slot_means(metrics, sizes):
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    return {key: np.add.reduceat(values.astype(np.float64), offsets) / sizes
            for key, values in metrics.items()}


def distribution(values):
    quantiles = np.quantile(values, [0, .05, .25, .5, .75, .95, 1]).tolist()
    return dict(zip(('min', 'p05', 'p25', 'p50', 'p75', 'p95', 'max'), quantiles),
                slot_mean=float(values.mean()))


def summarize(metrics, slots):
    return {key: dict(distribution(values), task_mean=float(metrics[key].mean()))
            for key, values in slots.items()}


def ema_trigger(rates, delta, threshold, start):
    ema = rates.copy()
    for index in range(1, len(rates)):
        ema[index] = delta * ema[index - 1] + (1 - delta) * rates[index]
    trigger = np.r_[False, ema[:-1] < threshold]
    changes = np.flatnonzero(np.diff(np.r_[False, trigger, False]))
    lengths = changes[1::2] - changes[::2]
    values, frequencies = np.unique(lengths, return_counts=True)
    stats = dict(distribution(ema), eligible_slots=len(rates) - 1, trigger_slots=int(trigger.sum()),
        trigger_fraction=float(trigger[1:].mean()), run_count=len(lengths),
        longest_run=int(lengths.max(initial=0)),
        run_length_counts=dict(zip(map(str, values), frequencies.tolist())),
        trigger_intervals_source_s=(changes.reshape(-1, 2) + np.array([start, start - 1])).tolist())
    return stats, ema, trigger


def placement_summary(base, diversified, nodes, topology, service_bits, cache_cfg):
    added = diversified & ~base
    added_by_node = dict(zip((node.node_id for node in nodes), added.sum(axis=1).tolist()))
    cost = cache_update_cost({key: value * service_bits for key, value in added_by_node.items()},
        cache_cfg['cache_cost']['backhaul_rate_bps'], topology.cache_reference_times_s_by_node)
    return dict(services_by_node={node.node_id: [service for service, flag in zip(TASK_TYPES, row) if flag]
                                for node, row in zip(nodes, diversified)},
        added_instances_by_node=added_by_node, added_instances=int(added.sum()),
        removed_instances=int((base & ~diversified).sum()),
        changed_nodes=int(np.any(base != diversified, axis=1).sum()),
        distinct_configurations=len(np.unique(diversified, axis=0)),
        service_types=int(diversified.any(axis=0).sum()),
        uav_service_types=int(diversified[[node.kind == 'uav' for node in nodes]].any(axis=0).sum()),
        instance_replacement_fraction=float(added.sum()/base.sum()), normalized_cache_update_cost=cost,
        weighted_cache_update_cost=cache_cfg['utility']['beta_cache'] * cost)


def compare(inputs, output, with_kkt):
    topology = inputs['kwargs']['topology']
    nodes = sorted(topology.edge_nodes, key=lambda node: node.node_id)
    rsu_mask = np.array([node.kind == 'rsu' for node in nodes])
    probabilities = np.asarray(ZIPF_PROBABILITIES, dtype=np.float64)
    sizes_bit = set(inputs['kwargs']['service_sizes_bit'].values())
    if len(sizes_bit) != 1 or not all(node.compute_capacity_cycle_per_s > 0 for node in nodes):
        raise ValueError('候选容量要求等大服务与可执行的边缘节点')
    service_bits, = sizes_bit
    start, end, sizes, services, coverage, manifest, matches, reach_check = frozen_samples(inputs, nodes, with_kkt)
    half = len(sizes) // 2
    cut = int(sizes[:half].sum())
    cache_cfg = inputs['docs']['cache']
    delta, threshold = (cache_cfg['trigger'][field] for field in ('ema_delta', 'hit_threshold'))
    summary = dict(batch_id=manifest['batch_id'], dataset_id=manifest['dataset_id'],
        frozen_task_seed=manifest['task_seed'], frozen_task_count=len(services), source_window_s=[start, end],
        history_window_s=[start, start + half - 1], history_tasks=cut,
        holdout_window_s=[start + half, end], holdout_tasks=len(services) - cut,
        service_size_bits=service_bits, node_order=[node.node_id for node in nodes],
        reachability_check=reach_check, ema_delta=delta, trigger_threshold=threshold,
        zipf_probabilities=probabilities.tolist(), schemes={})
    output.mkdir(parents=True, exist_ok=True)
    with gzip.open(output/'slot_metrics.csv.gz', 'wt', encoding='utf-8', newline='') as stream:
        fields = ['scheme', 'placement', 'slot', 'source_time_s', 'task_count', *METRICS,
                  'expected_ema', 'sampled_ema', 'expected_trigger', 'sampled_trigger']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for scheme, (rsu_size, uav_size) in CAPACITIES.items():
            capacity = np.where(rsu_mask, rsu_size, uav_size)
            base = np.arange(len(TASK_TYPES)) < capacity[:, None]
            if scheme == 'A' and any(node.cache_capacity_bit != cap * service_bits
                    or list(base[index]) != [bool(topology.initial_cache_by_node[node.node_id][service])
                                             for service in TASK_TYPES]
                    for index, (node, cap) in enumerate(zip(nodes, capacity))):
                raise ValueError('方案 A 与正式容量或热门服务初始配置不一致')
            diversified, region_count = diversified_cache(coverage[:cut], services[:cut], capacity, probabilities)
            initial_tasks = task_metrics(coverage, services, base, rsu_mask, probabilities)
            diverse_tasks = task_metrics(coverage[cut:], services[cut:], diversified, rsu_mask, probabilities)
            initial_slots = slot_means(initial_tasks, sizes)
            diverse_slots = slot_means(diverse_tasks, sizes[half:])
            base_holdout = {key: value[cut:] for key, value in initial_tasks.items()}
            base_holdout_slots = {key: value[half:] for key, value in initial_slots.items()}
            expected, expected_ema, expected_trigger = ema_trigger(initial_slots['expected_hit'], delta, threshold, start)
            sampled, sampled_ema, sampled_trigger = ema_trigger(initial_slots['actual_hit'], delta, threshold, start)
            initial_result, diverse_result = summarize(base_holdout, base_holdout_slots), summarize(diverse_tasks, diverse_slots)
            comparison = {key: {avg: diverse_result[key][avg] - initial_result[key][avg]
                                 for avg in ('slot_mean', 'task_mean')} for key in METRICS}
            new_uav_hits = base_holdout['edge_zero'] & diverse_tasks['uav_only']
            lost_uav_hits = base_holdout['uav_only'] & diverse_tasks['edge_zero']
            summary['schemes'][scheme] = dict(rsu_capacity=rsu_size, uav_capacity=uav_size,
                theoretical_rsu_popular_hit=float(probabilities[:rsu_size].sum()),
                theoretical_uav_popular_hit=float(probabilities[:uav_size].sum()), history_region_count=region_count,
                initial_hour=summarize(initial_tasks, initial_slots), initial_holdout=initial_result,
                diversified_holdout=diverse_result, holdout_change=comparison,
                holdout_transition=dict(new_hits=int((base_holdout['edge_zero'] & diverse_tasks['actual_hit']).sum()),
                    lost_hits=int((base_holdout['actual_hit'] & diverse_tasks['edge_zero']).sum()),
                    new_uav_only_hits_from_previous_cloud=int(new_uav_hits.sum()),
                    lost_uav_only_hits_to_cloud=int(lost_uav_hits.sum()),
                    new_uav_only_by_service=dict(zip(map(str, TASK_TYPES),
                        np.bincount(services[cut:][new_uav_hits], minlength=len(TASK_TYPES)).tolist()))),
                placement=placement_summary(base, diversified, nodes, topology, service_bits, cache_cfg),
                expected_ema=expected, sampled_ema=sampled)
            if matches:
                summary['schemes'][scheme]['matched_greedy_kkt'] = {
                    name: matched_delays(inputs, scheme, name, matches, nodes, capacity, cache, service_bits)
                    for name, cache in [('initial', base), ('diversified', diversified)]}
            for placement, first, metrics in [('initial', 0, initial_slots), ('diversified', half, diverse_slots)]:
                for row in range(len(sizes) - first):
                    index = first + row
                    record = dict(scheme=scheme, placement=placement, slot=index + 1,
                                  source_time_s=start + index, task_count=sizes[index])
                    record.update({key: series[row] for key, series in metrics.items()})
                    if placement == 'initial':
                        record.update(expected_ema=expected_ema[index], sampled_ema=sampled_ema[index],
                            expected_trigger=int(expected_trigger[index]), sampled_trigger=int(sampled_trigger[index]))
                    writer.writerow(record)
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def matched_delays(inputs, scheme, placement, matches, nodes, capacity, cache, service_bits):
    """复用贪心 KKT 的快照接口，只对选定的三组真实任务作静态诊断。"""
    topology = inputs['kwargs']['topology']
    adjusted = [replace(node, cache_capacity_bit=int(cap) * service_bits) for node, cap in zip(nodes, capacity)]
    rsus = tuple(node for node in adjusted if node.kind == 'rsu')
    uavs = tuple(node for node in adjusted if node.kind == 'uav')
    cache_map = {node.node_id: dict(zip(TASK_TYPES, row.astype(int).tolist())) for node, row in zip(adjusted, cache)}
    manager = CacheManager(adjusted, initial_cache_by_node=cache_map, service_sizes_bit=topology.service_sizes_bit)
    topology_id = content_hash((topology.topology_id, capacity.tolist(), cache_map))
    docs = inputs['docs']
    forward = docs['uav']['forward_evaluation']
    policy = load_ga_reference_policy(forward)
    provider = load_task_reference_provider(forward, policy, require_lookahead=True)
    protocol = load_ga_randomness(forward)
    ga_params = GAParameters(**docs['experiment']['ga_selection']['parameters'])
    communication = CommunicationModel(topology.communication_parameters(docs['system']['communication']))
    provenance = dict(configuration_sha256=inputs['fingerprints'][inputs['root']/DEFAULT_PROJECT_CONFIG],
        dataset_sha256=inputs['fingerprints'][inputs['manifest_path']], purpose='frozen_cache_capacity_diagnostic')
    context = dict(dataset_id=inputs['manifest']['dataset_id'], topology_id=topology_id,
        episode_id=f'cache-capacity-{scheme}-{placement}')
    samples = {}
    for label, (index, time_s, vehicles, tasks) in matches.items():
        slot = EnvironmentSlot(slot=index, source_time_s=float(time_s), active_vehicle_ids=tuple(sorted(vehicles)),
            vehicles=vehicles, entered_vehicle_ids=(), departed_vehicle_ids=(), tasks=tasks,
            rsus=rsus, uavs=uavs, cloud=topology.cloud, cache_state=manager.snapshot(index),
            reachability_by_vehicle={key: calculate_vehicle_reachability(value, adjusted) for key, value in vehicles.items()},
            position_history_by_vehicle={}, history_eligible_vehicle_ids=(), coordinate_anomalies=(),
            region_bounds_xy_m=topology.bounds_xy_m, topology_id=topology_id)
        snapshot = build_solve_snapshot(slot, communication, mode='lookahead', reference_policy=policy,
            reference_provider=provider, provenance=provenance, identity=ga_snapshot_identity(slot, context),
            ga_parameters=ga_params, ga_randomness=protocol)
        work = GreedyWork()
        result = solve_greedy_snapshot(snapshot, work)
        resources = [(node.node_id, node.compute_capacity_cycle_per_s, topology.bandwidth_hz_by_node[node.node_id])
                     for node in adjusted]
        cloud = topology.cloud
        resources.append((cloud.node_id, cloud.shared_cpu_capacity_cycle_per_s, None))
        utilization = {}
        for node_id, cpu, bandwidth in resources:
            ids = [task for task, node in result.assignments.items() if node == node_id]
            cpu_use = math.fsum(result.cpu_by_task[task].allocated_cpu_frequency_hz for task in ids) / cpu
            link_use = (math.fsum(result.links_by_task[task].rate_bps for task in ids)/cloud.shared_upload_capacity_bit_per_s
                        if bandwidth is None else math.fsum(result.links_by_task[task].bandwidth_hz for task in ids)/bandwidth)
            if max(cpu_use, link_use) > 1 + 1e-12:
                raise ValueError(f'{node_id} 的匹配诊断超过资源约束')
            utilization[node_id] = dict(tasks=len(ids), cpu_fraction=cpu_use, uplink_fraction=link_use)
        samples[label] = dict(source_time_s=time_s, slot=index, task_count=len(tasks),
            mean_completion_delay_s=result.mean_completion_delay_s, mean_normalized_delay=result.fitness,
            mean_upload_delay_s=math.fsum(v['upload_delay_s'] for v in result.task_delays.values())/len(tasks),
            mean_compute_delay_s=math.fsum(v['compute_delay_s'] for v in result.task_delays.values())/len(tasks),
            full_kkt_evaluations=work.complete_kkt_evaluations, resource_utilization_by_node=utilization)
    return samples


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('results/model2/A1_10h/cache_capacity_analysis'))
    parser.add_argument('--matched-kkt', action='store_true', help='另诊断后半窗三个负载分位时隙')
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    compare(load_inputs(project, DEFAULT_PROJECT_CONFIG), project/args.output_dir, args.matched_kkt)
