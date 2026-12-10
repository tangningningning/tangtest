"""只读准备逐服务时延候选和式(60)训练节点统计。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

from training.cache_lstm_mappo import hit_rates, node_demand_loads, service_report_totals, service_upload_costs, slot_local_reports
from network.communication_model import CommunicationModel, communication_parameters_for_topology
from optimization.offloading_inputs import build_legal_node_sets
from core.parameter_initialization import build_baseline_environment_kwargs
from core.project_configuration import DEFAULT_PROJECT_CONFIG, calibration_basis_sha256, read_project_config
from simulation.cache_manager import service_supply_gap
from simulation.simulation_environment import Model2Environment
from simulation.trajectory_replay import A1TrajectoryReplay, ObservationWindowReplay
from core.system_configuration import (
    CALIBRATION_CACHE_TRIGGER_POLICIES, CALIBRATION_CANDIDATE_SCHEMA, CALIBRATION_PUBLICATION_CONFIG,
    CALIBRATION_PUBLICATION_SCHEMA, ConfigurationError, approved_calibration_trigger, cache_statistics_windows,
    calibration_candidate_paths, calibration_communication_sha256, read_approved_calibration_candidate,
    feature_statistics_provenance, file_hash, load_configuration, quality_statistics_basis,
    read_calibration_threshold_source, resolved_path, validate_calibration_candidate,
)
from simulation.task_generation import TASK_TYPES, ZIPF_EXPONENT, ZIPF_PROBABILITIES, Task, task_parameters
from uav.uav_mobility_controller import load_imbalance


CALIBRATION_TASK_COLUMNS = (
    'split_id', 'source_time_s', 'task_id', 'vehicle_id', 'service_id', 'data_bits', 'cpu_cycles',
)


def load_inputs(project_root, config_path):
    """同时核对真实轨迹、时序清单、拓扑及两种离线准备的源身份。"""
    root, docs, paths = load_configuration(project_root, config_path)
    data = docs['system']['data']
    manifest_path = resolved_path(root, data['split_manifest_path'])
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    kwargs = build_baseline_environment_kwargs(root, baseline=docs['baseline'], network=docs['topology'])
    scene = f"{kwargs['scenario_name']}/{kwargs['traffic_name']}"
    if (manifest['dataset_id'] != data['dataset_id'] or manifest['scene_id'] != scene
        or manifest['sample_interval_s'] != 1):
        raise ConfigurationError('Preparation split manifest differs from the active A1 scene')
    source = root/'data'/'sumo'/kwargs['scenario_name']/'traffic'/kwargs['traffic_name']
    metadata_path = source/'run_metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
    trajectory = source/'trajectories/vehicle_trajectories_10h.csv'
    counts = source/'statistics/vehicle_count_per_second.csv'
    expected = {metadata_path: manifest['source_metadata_sha256'],
                trajectory: manifest['source_files_sha256']['trajectory'],
                counts: manifest['source_files_sha256']['vehicle_count']}
    if any(file_hash(path) != digest for path, digest in expected.items()):
        raise ConfigurationError('Preparation source fingerprint mismatch')
    splits = {s['id']: s for s in manifest['splits']}
    ordered = sorted(splits.values(), key=lambda split: split['start_time_s'])
    if (len(splits) != len(manifest['splits'])
        or any(not metadata['observation_time_start_s'] <= s['start_time_s'] < s['end_time_s']
                   <= metadata['observation_time_end_s'] for s in ordered)
        or any(a['end_time_s'] >= b['start_time_s'] for a, b in zip(ordered, ordered[1:]))):
        raise ConfigurationError('Preparation requires non-overlapping split IDs and windows')
    protocol_files = {*paths.values(), *(root/name for name in (
        '模型2.pdf', 'simulation/task_generation.py', 'preparation/prepare_run_inputs.py', 'network/network_topology.py',
        'simulation/simulation_environment.py', 'simulation/trajectory_replay.py', 'simulation/cache_manager.py',
        'network/communication_model.py', 'optimization/cpu_kkt.py',
        'optimization/offloading_ga.py', 'optimization/offloading_inputs.py',
        'optimization/solve_snapshot.py', 'optimization/cloud_kkt.py', 'training/cache_lstm_mappo.py', 'uav/uav_mobility_controller.py',
        'core/project_configuration.py'))}
    return dict(root=root, docs=docs, kwargs=kwargs, manifest=manifest, splits=splits,
                metadata=metadata, trajectory=trajectory, vehicle_count=counts,
                manifest_path=manifest_path,
                fingerprints={**expected, manifest_path: file_hash(manifest_path),
                              **{path: file_hash(path) for path in protocol_files}})


def selected_splits(inputs, key, role):
    """将训练或校准数据限制在正式清单声明的角色。"""
    ids = inputs['docs']['system']['data'][key]
    splits = inputs['splits']
    if (not isinstance(ids, list) or not ids or len(set(ids)) != len(ids)
        or any(i not in splits or splits[i]['role'] != role for i in ids)):
        raise ConfigurationError(f'{key} must contain unique {role} split IDs')
    return [splits[i] for i in ids]


def verify_sources(inputs):
    """长时间读取完成后再次检查源文件，避免发布混合版本的制品。"""
    if any(file_hash(path) != digest for path, digest in inputs['fingerprints'].items()):
        raise ConfigurationError('Preparation source changed during the read')


def calibration_support(inputs):
    """读取独立校准窗的真实当期组，仅给出时延估计所需的样本支持度。"""
    h = Counter()
    splits = selected_splits(inputs, 'reference_time_calibration_split_ids', 'calibration')
    metadata = inputs['metadata']
    for split in splits:
        source = A1TrajectoryReplay(inputs['trajectory'], inputs['vehicle_count'],
            start_time_s=metadata['observation_time_start_s'], end_time_s=metadata['observation_time_end_s'],
            step_length_s=1, observation_timestamp_count=metadata['observation_timestamp_count'])
        try:
            window = ObservationWindowReplay(source, split['start_time_s'], split['end_time_s'])
            for slot in range(1, window.num_slots + 1):
                _, active = window.read_slot(slot)
                if any(v.position_xy_m is None for v in active):
                    raise ConfigurationError(f'Invalid current coordinate in calibration slot {slot}')
                h[len(active)] += 1
        finally:
            source.close()
    slots = sum(h.values())
    arrivals = sum(count * times for count, times in h.items())
    if h.get(0):
        raise ConfigurationError('Calibration window includes slots with zero active vehicles')
    services = {}
    for f, probability in zip(TASK_TYPES, ZIPF_PROBABILITIES):
        bits, cycles = task_parameters(f)
        services[f] = dict(input_bit=bits, cpu_cycle=cycles, expected_tasks=arrivals * float(probability),
                           expected_vehicle_weight=slots * float(probability),
                           expected_slots_with_service=math.fsum(
                               times * -math.expm1(count * math.log1p(-probability))
                               for count, times in h.items()))
    verify_sources(inputs)
    return dict(status='calibration_sample_support_only', split_ids=[s['id'] for s in splits],
                slots=slots, task_generation_opportunities=arrivals, generated_tasks=0,
                active_vehicles_histogram=dict(sorted(h.items())), services=services)


def summarize_reference_delays(slots):
    """对同一组槽内完成秒数汇总 A、B、C 三种口径。"""
    terms = {f: [] for f in TASK_TYPES}
    for vehicle_count, delays_by_service in slots:
        if (vehicle_count <= 0 or delays_by_service.keys() - terms.keys() or
                sum(map(len, delays_by_service.values())) != vehicle_count):
            raise ConfigurationError('Calibration delays must cover the entire positive slot task population')
        for service, delays in delays_by_service.items():
            if not delays or any(not math.isfinite(delay) or delay <= 0 for delay in delays):
                raise ConfigurationError(f'Calibration requires positive completion seconds for service {service}')
            terms[service].append((math.fsum(delays), len(delays), vehicle_count))

    results = {}
    for service, rows in terms.items():
        if not rows:
            raise ConfigurationError(f'Calibration has no samples for service {service}')
        tasks = sum(n for _, n, _ in rows)
        total = math.fsum(seconds for seconds, _, _ in rows)
        slot_sum = math.fsum(seconds / n for seconds, n, _ in rows)
        weighted_total = math.fsum(seconds / v for seconds, _, v in rows)
        weighted_count = math.fsum(n / v for _, n, v in rows)
        results[service] = dict(
            tasks=tasks, service_slots=len(rows),
            task_pooled_s=total / tasks,
            equal_nonempty_slot_s=slot_sum / len(rows),
            system_vehicle_weighted_s=weighted_total / weighted_count,
            task_total_s=total, slot_mean_sum_s=slot_sum,
            system_weighted_delay_s=weighted_total, system_weight=weighted_count)
    return results


def solve_reference_fixed_point(coefficients, *, tolerance=1e-11):
    """求正参考表的自洽解，使用与正式 KKT 相同的平方根权重。"""
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if (coefficients.ndim != 2 or coefficients.shape[0] != coefficients.shape[1]
            or not np.isfinite(coefficients).all() or (coefficients < 0).any()):
        raise ConfigurationError('Calibration coefficient matrix must be finite, square and nonnegative')
    diagonal = np.diag(coefficients)
    if not (diagonal > 0).all():
        raise ConfigurationError('Every service requires positive observed baseline delay')
    reference = diagonal.copy()
    for step in range(1, 10001):
        root_ref = np.sqrt(reference)
        updated = root_ref * (coefficients @ (1 / root_ref))
        if not np.isfinite(updated).all() or not (updated > 0).all():
            raise ConfigurationError('Nonfinite reference fixed point')
        residual = float(np.max(np.abs(np.log(updated) - np.log(reference))))
        if residual <= tolerance:
            return reference, step, residual
        reference = updated
    raise ConfigurationError('Reference fixed point has not met the residual tolerance')


def _calibration_coefficients(slot, model, gains=None):
    """固定就近合法方案，提取每服务的完成时延系数。"""
    legal = build_legal_node_sets(slot,communication=model,gains=gains)
    if not legal.complete or not slot.tasks:
        raise ConfigurationError(f'Calibration requires a complete legal domain at slot {slot.slot}')
    by_receiver = defaultdict(list)
    assignments = {}
    for task in slot.tasks:
        distances = slot.reachability_by_vehicle[task.vehicle_id].distances_m
        nodes = legal.nodes_by_task[task.task_id]
        node = slot.cloud.node_id if nodes == (slot.cloud.node_id,) else min(nodes,key=lambda n:(distances[n],n))
        assignments[task.task_id] = node
        by_receiver[node].append(task)
    counts = np.zeros(len(TASK_TYPES),dtype=np.int64)
    terms = np.zeros((len(TASK_TYPES),len(TASK_TYPES)),dtype=np.float64)
    edges = {n.node_id:n for n in (*slot.rsus,*slot.uavs)}
    for node,tasks in by_receiver.items():
        for task in tasks:
            counts[task.service_type-1] += 1
        if node == slot.cloud.node_id:
            pools = (('data_bits',slot.cloud.shared_upload_capacity_bit_per_s),
                     ('cpu_cycles',slot.cloud.shared_cpu_capacity_cycle_per_s))
        else:
            rates = model.evaluate_edge_node(slot,node,tasks,gains)
            for task in tasks:
                terms[task.service_type-1,task.service_type-1] += rates[task.vehicle_id].upload_delay_s
            pools = (('cpu_cycles',edges[node].compute_capacity_cycle_per_s),)
        for demand,capacity in pools:
            if capacity is None or not math.isfinite(capacity) or capacity<=0:
                raise ConfigurationError(f'Calibration missing positive pool capacity: {node}/{demand}')
            roots = np.zeros(len(TASK_TYPES),dtype=np.float64)
            for task in tasks:
                roots[task.service_type-1] += math.sqrt(getattr(task,demand))
            terms += np.outer(roots,roots) / capacity
    return counts, terms, assignments


def freeze_calibration_tasks(inputs, config_path):
    """从已有 A1 轨迹生成一次替代任务批次，将完整记录单独冻结。"""
    root, project, _ = read_project_config(inputs['root'], config_path)
    settings = project['runtime']['reference_calibration']
    seed = settings['task_seed']
    if type(seed) is not int or seed < 0:
        raise ConfigurationError('Calibration requires the configured nonnegative task seed')
    split, = selected_splits(inputs, 'reference_time_calibration_split_ids', 'calibration')
    manifest_path = resolved_path(root, settings['frozen_task_manifest_path'])
    records = resolved_path(root, settings['frozen_task_records_path'])
    directory = resolved_path(root, settings['output_directory'])
    if directory != records.parent or directory != manifest_path.parent or not directory.is_relative_to(root/'results'):
        raise ConfigurationError('Replacement calibration task files must use the configured results directory')
    if any(path.exists() or path.is_symlink() for path in (records, manifest_path)):
        return frozen_calibration_inputs(inputs, seed, [split])[2]
    directory.mkdir(parents=True, exist_ok=True)
    pending = records.with_suffix('.jsonl.pending')
    digest = hashlib.sha256()
    counts, service_slots = Counter(), Counter()
    empty_slots = 0
    window = split['start_time_s'], split['end_time_s']
    stream = pending.open('xb')
    try:
        with stream, Model2Environment.from_project(inputs['root'], seed=seed,
                observation_window_time_s=window, **inputs['kwargs']) as env:
            for _ in range(env.num_slots):
                slot = env.step()
                empty_slots += not slot.tasks
                if len(slot.tasks) != len(slot.active_vehicle_ids) or slot.coordinate_anomalies:
                    raise ConfigurationError(f'Invalid calibration vehicle/task observations at slot {slot.slot}')
                service_slots.update({task.service_type for task in slot.tasks})
                for task in sorted(slot.tasks, key=lambda task: task.vehicle_id):
                    row = (split['id'], slot.source_time_s, task.task_id, task.vehicle_id,
                           task.service_type, task.data_bits, task.cpu_cycles)
                    line = (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n').encode('utf-8')
                    stream.write(line)
                    digest.update(line)
                    counts[task.service_type] += 1
        if set(counts) != set(TASK_TYPES):
            raise ConfigurationError('Replacement calibration batch needs observed requests for every service')
        verify_sources(inputs)
        batch_hash = digest.hexdigest()
        manifest = dict(status='frozen', batch_origin='replacement',
            batch_id=f'{split["id"]}:replacement:{seed}:{batch_hash[:12]}',
            dataset_id=inputs['manifest']['dataset_id'], task_seed=seed,
            windows=[dict(split_id=split['id'],start_s=window[0],end_s=window[1],
                active_slots=env.num_slots-empty_slots,empty_slots=empty_slots,generated_tasks=sum(counts.values()))],
            actual_task_count=sum(counts.values()), tasks_by_service=dict(sorted(counts.items())),
            service_slots=dict(sorted(service_slots.items())),
            task_columns=list(CALIBRATION_TASK_COLUMNS),
            task_generation=dict(entry_point='task_generation.py:TaskGenerator.generate_slot_tasks',
                zipf_exponent=ZIPF_EXPONENT, slot_duration_s=env.step_length_s,
                requests_per_active_vehicle_per_slot=1, vehicle_order='vehicle_id lexical'),
            vehicle_trajectory_path=inputs['trajectory'].relative_to(root).as_posix(),
            vehicle_trajectory_sha256=inputs['fingerprints'][inputs['trajectory']],
            task_generator_sha256=inputs['fingerprints'][root/'simulation/task_generation.py'],
            split_manifest_sha256=inputs['fingerprints'][inputs['manifest_path']],
            configuration_basis_sha256=calibration_basis_sha256(project),
            canonical_task_batch_sha256=batch_hash)
        # 保留排他创建语义，即使检查后有其他程序发布了记录也不会覆盖。
        os.link(pending, records)
        try:
            with manifest_path.open('x', encoding='utf-8', newline='\n') as output:
                output.write(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
        except BaseException:
            if records.is_file() and os.path.samestat(records.stat(), pending.stat()):
                records.unlink()
            raise
    finally:
        pending.unlink(missing_ok=True)
    return manifest


def calibration_task_demand(record, split_id, source_time_s, task_id, vehicle):
    if (not isinstance(record, list) or len(record) != len(CALIBRATION_TASK_COLUMNS)
            or type(record[1]) not in (int, float)
            or record[:4] != [split_id, float(source_time_s), task_id, vehicle]):
        raise ConfigurationError(f'Frozen calibration task identity differs for {task_id}/{vehicle}')
    service, bits, cycles = record[4:]
    if (type(service) is not int or service not in TASK_TYPES or type(bits) is not int
            or type(cycles) is not int or (bits, cycles) != task_parameters(service)):
        raise ConfigurationError(f'Frozen calibration task demand differs for {task_id}')
    return service, bits, cycles


class FrozenCalibrationTaskSource:
    """读取既有规范任务流；校准环境不调用任务生成器。"""
    def __init__(self, path, split_id):
        self.stream = path.open('rb')
        self.split_id = split_id
        self.next_slot = 1
        self.sequence = 0
        self.digest = hashlib.sha256()

    def read_slot(self, slot, source_time_s, vehicles):
        if slot != self.next_slot:
            raise ConfigurationError('Frozen calibration slots must start at one and be sequential')
        tasks = []
        for vehicle in sorted(vehicles):
            line = self.stream.readline()
            if not line:
                raise ConfigurationError(f'Frozen calibration task stream ended at slot {slot}')
            self.digest.update(line)
            record = json.loads(line)
            task_id = f'{slot}:{self.sequence}'
            service, bits, cycles = calibration_task_demand(
                record, self.split_id, source_time_s, task_id, vehicle)
            tasks.append(Task(task_id, vehicle, service, bits, cycles, slot))
            self.sequence += 1
        self.next_slot += 1
        return tuple(tasks)

    def close(self):
        self.stream.close()


def frozen_calibration_inputs(inputs, task_seed, splits):
    """在读轨迹之前核验既有任务文件的摘要和冻结窗口。"""
    settings = inputs['docs']['system']['reference_calibration']
    root = inputs['root']
    path = resolved_path(root, settings['frozen_task_manifest_path'])
    records = resolved_path(root, settings['frozen_task_records_path'])
    if not path.is_file() or not records.is_file():
        raise ConfigurationError(f'Both frozen calibration task files must exist: {path}, {records}')
    manifest_bytes = path.read_bytes()
    frozen = json.loads(manifest_bytes)
    windows = [(s['id'],s['start_time_s'],s['end_time_s']) for s in splits]
    if (len(windows) != 1 or frozen['status'] != 'frozen'
            or type(frozen['task_seed']) is not int or frozen['task_seed'] != task_seed
            or frozen['dataset_id'] != inputs['manifest']['dataset_id']
            or frozen['split_manifest_sha256'] != inputs['fingerprints'][inputs['manifest_path']]
            or frozen['vehicle_trajectory_sha256'] != inputs['manifest']['source_files_sha256']['trajectory']
            or frozen['task_columns'] != list(CALIBRATION_TASK_COLUMNS)
            or windows != [(w['split_id'],w['start_s'],w['end_s']) for w in frozen['windows']]):
        raise ConfigurationError('Frozen calibration manifest differs from the active dataset, window or seed')

    split_id, start, end = windows[0]
    counts, service_slots = Counter(), Counter()
    digest = hashlib.sha256()
    previous_time, previous_vehicle = None, ''
    active_slots = task_count = 0
    with records.open('rb') as stream:
        for task_count, line in enumerate(stream, 1):
            digest.update(line)
            record = json.loads(line)
            if not isinstance(record, list) or len(record) != len(CALIBRATION_TASK_COLUMNS):
                raise ConfigurationError(f'Invalid frozen calibration record at line {task_count}')
            time, vehicle = record[1], record[3]
            if (type(time) not in (int, float) or not start <= time <= end or int(time) != time
                    or not isinstance(vehicle, str) or not vehicle
                    or (previous_time is not None and time < previous_time)):
                raise ConfigurationError(f'Invalid frozen calibration time or vehicle at line {task_count}')
            if time != previous_time:
                active_slots += 1
                previous_time, previous_vehicle = time, ''
                services_at_time = set()
            if vehicle <= previous_vehicle:
                raise ConfigurationError(f'Duplicate or unordered frozen calibration vehicle at line {task_count}')
            previous_vehicle = vehicle
            task_id = f'{int(time) - start + 1}:{task_count - 1}'
            service, _, _ = calibration_task_demand(record, split_id, time, task_id, vehicle)
            counts[str(service)] += 1
            if service not in services_at_time:
                service_slots[str(service)] += 1
                services_at_time.add(service)

    records_digest = digest.hexdigest()
    if records_digest != frozen['canonical_task_batch_sha256']:
        raise ConfigurationError(f'Frozen calibration records SHA256 mismatch: {records}')
    actual_window = dict(split_id=split_id, start_s=start, end_s=end, active_slots=active_slots,
                         empty_slots=end-start+1-active_slots, generated_tasks=task_count)
    if (type(frozen['actual_task_count']) is not int or frozen['actual_task_count'] != task_count
            or frozen['windows'] != [actual_window] or frozen['tasks_by_service'] != dict(counts)
            or frozen['service_slots'] != dict(service_slots)
            or task_count != splits[0]['statistics']['vehicle_time_rows']):
        raise ConfigurationError('Frozen calibration task counts differ from the manifest or split')
    if path.read_bytes() != manifest_bytes:
        raise ConfigurationError(f'Frozen calibration manifest changed during verification: {path}')
    inputs['fingerprints'].update({path: hashlib.sha256(manifest_bytes).hexdigest(), records: records_digest})
    return path, records, frozen


def calibration_candidates(inputs, task_seed, *, ema_delta=None):
    """独立任务批次的三种自洽参考时延和同场景触发统计。"""
    if type(task_seed) is not int or task_seed < 0:
        raise ConfigurationError('Calibration requires an explicit nonnegative task seed')
    kwargs = inputs['kwargs']
    topology = kwargs['topology']
    physics = ('.uplink_bandwidth_hz:', '.uplink_noise_power_w:', '.position.z_m:',
               '.max_3d_distance_m:', '.cpu_capacity_cycle_per_s:', '.transmit_power_w:',
               '.shared_upload_capacity_bit_per_s:', '.shared_cpu_capacity_cycle_per_s:')
    missing = [x for x in topology.missing_parameters if any(field in x for field in physics)]
    model = CommunicationModel(communication_parameters_for_topology(topology, inputs['docs']['system']['communication'],project_root=inputs['root']))
    urban = model.parameters.urban
    missing.extend(f'communication.{field}' for n in topology.edge_nodes
                   for field in model.parameters.missing_gain_parameters(n))
    if missing:
        raise ConfigurationError('Calibration physical inputs unavailable: ' + ', '.join(dict.fromkeys(missing)))
    splits = selected_splits(inputs, 'reference_time_calibration_split_ids', 'calibration')
    _, records, frozen = frozen_calibration_inputs(inputs, task_seed, splits)
    methods = ('task_pooled_s','equal_nonempty_slot_s','system_vehicle_weighted_s')
    size = len(TASK_TYPES)
    numerators = np.zeros((len(methods),size,size),dtype=np.float64)
    denominators = np.zeros((len(methods),size),dtype=np.float64)
    observed_windows = []
    hit_observations, imbalance_observations, gap_terms, ground_terms = [], [], [], []
    for split in splits:
        window = (split['start_time_s'],split['end_time_s'])
        seen = empty_slots = 0
        ema = None
        source = FrozenCalibrationTaskSource(records, split['id'])
        try:
            with Model2Environment.from_project(inputs['root'], observation_window_time_s=window,
                    frozen_task_source=source,urban_propagation=urban, **kwargs) as env:
                for _ in range(env.num_slots):
                    slot = env.step()
                    if not slot.tasks:
                        empty_slots += 1
                        continue
                    gains = model.precompute_channel_gains(slot) if urban else None
                    counts, terms, assignments = _calibration_coefficients(slot,model,gains)
                    vehicles = len(slot.active_vehicle_ids)
                    if sum(counts) != vehicles:
                        raise ConfigurationError(f'Calibration task/vehicle mismatch at slot {slot.slot}')
                    if ema_delta is not None:
                        potential = model.potential_solo_rates(slot,gains) if urban else None
                        _, actual_hit = hit_rates(slot,potential_rates=potential)
                        ema = actual_hit if ema is None else ema_delta*ema + (1-ema_delta)*actual_hit
                        hit_observations.append(ema)
                        loads = node_demand_loads(slot, assignments, env.step_length_s)
                        imbalance_observations.append(load_imbalance(loads, loads))
                        if urban:
                            from network.urban_adaptation import ground_quality_gap
                            seconds,_ = service_supply_gap(slot,potential)
                            gap_terms.append(tuple(seconds[f]/vehicles for f in TASK_TYPES))
                            ground_terms.append(ground_quality_gap(slot.active_vehicle_ids,slot.rsus,potential,
                                                model.parameters.edge_bandwidth_hz_by_node,
                                                model.parameters.max_spectral_efficiency_bps_hz))
                    observed = counts>0
                    equal_slot = np.divide(1.,counts,out=np.zeros(size),where=observed)
                    numerators += np.stack((terms,terms*equal_slot[:,None],terms/vehicles))
                    denominators += np.stack((counts,observed,counts/vehicles))
                    seen += len(slot.tasks)
                if source.stream.read(1):
                    raise ConfigurationError('Frozen calibration task stream has trailing records')
                observed_windows.append(dict(split_id=split['id'],start_s=window[0],end_s=window[1],
                                             active_slots=env.num_slots-empty_slots,empty_slots=empty_slots,
                                             generated_tasks=seen))
        finally:
            source.close()
    batch_hash = source.digest.hexdigest()
    if (batch_hash != frozen['canonical_task_batch_sha256']
            or observed_windows != frozen['windows']
            or dict(zip(map(str,TASK_TYPES),denominators[0].astype(int).tolist())) != frozen['tasks_by_service']
            or dict(zip(map(str,TASK_TYPES),denominators[1].astype(int).tolist())) != frozen['service_slots']):
        raise ConfigurationError('Replayed calibration records differ from their active batch manifest')
    if (denominators<=0).any():
        raise ConfigurationError('Every service must have positive calibration sample support')
    candidates = {}
    for method,numerator,denominator in zip(methods,numerators,denominators):
        refs,steps,residual = solve_reference_fixed_point(numerator/denominator[:,None])
        candidates[method] = dict(seconds=dict(zip(TASK_TYPES,refs.tolist())),iterations=steps,
                                  maximum_log_residual=residual,denominator=denominator.tolist())
    thresholds = None
    if ema_delta is not None:
        thresholds = dict(
            ema_delta=ema_delta,
            hit_threshold=calibration_quantile(hit_observations, 0.25),
            load_imbalance_threshold=calibration_quantile(imbalance_observations, 0.75))
        if urban:
            from network.urban_adaptation import centered_ema
            reference = candidates['system_vehicle_weighted_s']['seconds']
            raw_gap = np.asarray(gap_terms) @ (1/np.asarray([reference[f] for f in TASK_TYPES]))
            active_slots = [window['active_slots'] for window in observed_windows]
            boundaries = np.r_[0,np.cumsum(active_slots)]
            gap = np.asarray([v for a,b in zip(boundaries[:-1],boundaries[1:]) for v in centered_ema(raw_gap[a:b],ema_delta)])
            ground = [v for a,b in zip(boundaries[:-1],boundaries[1:]) for v in centered_ema(ground_terms[a:b],ema_delta)]
            thresholds['supply_gap_threshold'] = calibration_quantile(gap,.75)
            thresholds['ground_quality_gap_diagnostic_threshold'] = calibration_quantile(ground,.75)
            eligible = np.ones(len(gap),dtype=bool)
            eligible[boundaries[1:]-1] = False
            hit = (np.asarray(hit_observations) < thresholds['hit_threshold']['value'])[eligible]
            supply = (gap > thresholds['supply_gap_threshold']['value'])[eligible]
            either = hit|supply
            active_starts = np.isin(np.flatnonzero(eligible),boundaries[:-1])
            rising = either & (np.r_[True,~either[:-1]]|active_starts)
            thresholds['diagnostic_exceedance'] = dict(hit=float(hit.mean()),gap=float(supply.mean()),
                both=float((hit&supply).mean()),either=float(either.mean()),
                eligible_slots=int(eligible.sum()),hit_count=int(hit.sum()),gap_count=int(supply.sum()),
                both_count=int((hit&supply).sum()),either_count=int(either.sum()),rising_count=int(rising.sum()),
                repeated_count=int((either&~rising).sum()))
    verify_sources(inputs)
    return dict(status='candidate_only_approval_required',formal_reference_frozen=False,
        topology_id=topology.topology_id,protocol=('nearest_legal_static_urban_orthogonal_kkt_self_consistent_abc_v1'
            if urban else 'nearest_legal_static_c0_orthogonal_kkt_self_consistent_abc_v2'),
        calibration_task_manifest=dict(task_seed_candidate=task_seed,windows=observed_windows,
            canonical_task_batch_sha256=batch_hash,actual_task_count=int(denominators[0].sum()),
            tasks_by_service=dict(zip(TASK_TYPES,denominators[0].astype(int).tolist())),
            service_slots=dict(zip(TASK_TYPES,denominators[1].astype(int).tolist()))),
        input_fingerprints={str(path):digest for path,digest in inputs['fingerprints'].items()},
        candidates=candidates,event_thresholds=thresholds)


def prepare_reference_candidate(inputs, config_path, task_seed):
    """为待审批候选登记本次实际的任务、配置、拓扑和计算源码。"""
    configuration_hashes = {}
    root, project, project_path = read_project_config(inputs['root'], config_path, fingerprints=configuration_hashes)
    if inputs['fingerprints'][project_path] != configuration_hashes[project_path]:
        raise ConfigurationError(f'Calibration input changed before calculation: {project_path}')
    settings = project['runtime']['reference_calibration']
    def git(*args):
        return subprocess.run(('git', '-C', str(root), *args), capture_output=True, check=True,
                              encoding='utf-8', errors='replace', timeout=15).stdout.strip()

    git_state = dict(commit=git('rev-parse', '--verify', 'HEAD'),
                     working_tree_clean=not git('status', '--porcelain=v1'))
    candidate_paths = calibration_candidate_paths(root, project_path, project, CALIBRATION_CANDIDATE_SCHEMA)
    fingerprints = {}
    for name, path in candidate_paths.items():
        digest = file_hash(path)
        if inputs['fingerprints'].get(path, digest) != digest:
            raise ConfigurationError(f'Calibration input changed before calculation: {path}')
        inputs['fingerprints'][path] = digest
        fingerprints[name] = digest
    result = calibration_candidates(inputs, task_seed, ema_delta=project['cache_mappo']['trigger']['ema_delta'])
    task = resolved_path(root, settings['frozen_task_manifest_path'])
    records = resolved_path(root, settings['frozen_task_records_path'])
    identity = dict(
        configuration_sha256=configuration_hashes[project_path],
        calibration_basis_sha256=calibration_basis_sha256(project),
        communication_sha256=calibration_communication_sha256(project),
        frozen_task_manifest_sha256=inputs['fingerprints'][task],
    )
    dataset_id = inputs['manifest']['dataset_id']
    calculation_identity = {'basis': identity['calibration_basis_sha256'],
                            'communication': identity['communication_sha256'], 'files': fingerprints}
    prefix = hashlib.sha256(json.dumps(calculation_identity, sort_keys=True).encode('utf-8')).hexdigest()[:16]
    result.update(schema_version=CALIBRATION_CANDIDATE_SCHEMA, calibration_id=f'{dataset_id}_reference_candidate_{prefix}',
                  dataset_id=dataset_id, aggregation=settings['aggregation'], git=git_state,
                  frozen_task_records_sha256=inputs['fingerprints'][records], current_inputs=identity,
                  input_fingerprints=fingerprints)
    return result


def calibration_quantile(values, probability):
    """保存线性分位数、样本量及观测范围，拒绝空或非有限输入。"""
    samples = np.asarray(values, dtype=np.float64)
    if not len(samples) or not np.isfinite(samples).all():
        raise ConfigurationError('Event threshold calibration requires finite, nonempty observations')
    return dict(value=float(np.quantile(samples, probability, method='linear')),
                quantile=probability, method='linear', samples=len(samples),
                minimum=float(samples.min()), maximum=float(samples.max()))


def publish_reference_calibration(inputs, config_path, *, publish_urban=False, approved_candidate_sha256=None,
                                  cache_trigger_policy=None):
    """发布获批城市候选，保留历史非城市参考值的制备流程。"""
    config_hashes = {}
    root, project, path = read_project_config(inputs['root'], config_path, fingerprints=config_hashes)
    if inputs['fingerprints'].get(path) != config_hashes[path]:
        raise ConfigurationError('Publication configuration changed after loading inputs')
    settings = project['runtime']['reference_calibration']
    method = settings['aggregation']
    if method != 'system_vehicle_weighted_s':
        raise ConfigurationError('Formal calibration requires the Model 2 vehicle-weighted method C')
    trigger = project['cache_mappo']['trigger']
    control = project['uav_control']['control']
    reference = project['uav_control']['forward_evaluation']['task_reference']
    urban = project['runtime']['communication'].get('urban_scenario_path') is not None
    if urban != publish_urban or (urban and path != root/DEFAULT_PROJECT_CONFIG):
        raise ConfigurationError('Urban calibration publication requires --publish-urban and the formal configuration')
    if urban:
        if cache_trigger_policy not in CALIBRATION_CACHE_TRIGGER_POLICIES or approved_candidate_sha256 is None:
            raise ConfigurationError('Urban publication requires an approved candidate SHA256 and cache trigger policy')
    elif approved_candidate_sha256 is not None or cache_trigger_policy is not None:
        raise ConfigurationError('Candidate approval fields require urban publication')
    if reference['mode'] != 'by_service':
        raise ConfigurationError('Formal calibration requires by_service reference mode')

    def encoded(value):
        return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')

    basis_sha256 = calibration_basis_sha256(project)
    task_path = resolved_path(root, settings['frozen_task_manifest_path'])
    task_records = resolved_path(root, settings['frozen_task_records_path'])
    task_bytes = task_path.read_bytes()
    task_manifest = json.loads(task_bytes)
    if urban:
        candidate_path = resolved_path(root, settings['candidate_manifest_path'])
        result, verified = read_approved_calibration_candidate(
            root, path, project, inputs['kwargs']['topology'].topology_id, candidate_path, approved_candidate_sha256)
        for source_path, digest in verified.items():
            if inputs['fingerprints'].get(source_path, digest) != digest:
                raise ConfigurationError(f'Calibration input changed before publication: {source_path}')
            inputs['fingerprints'][source_path] = digest
        split_path = resolved_path(root, project['runtime']['data']['split_manifest_path'])
        if task_manifest['split_manifest_sha256'] != verified[split_path]:
            raise ConfigurationError('Frozen calibration task manifest refers to another split')
        thresholds = result['event_thresholds']
        history_digest = inputs['fingerprints'][task_path]
        trigger.update(approved_calibration_trigger(result, cache_trigger_policy))
        control['load_imbalance_threshold'] = thresholds['load_imbalance_threshold']['value']
        approval = dict(candidate_id=result['calibration_id'], candidate_sha256=approved_candidate_sha256,
                        candidate_path=(candidate_path.relative_to(root) if candidate_path.is_relative_to(root)
                                        else candidate_path).as_posix(),
                        cache_trigger_policy=cache_trigger_policy)
        bound_task = dict(task_manifest,configuration_basis_sha256=basis_sha256,source_task_manifest_sha256=history_digest)
        published_task_name = 'calibration_task_manifest.json'
        artifacts = {published_task_name:encoded(bound_task)}
        task_manifest_digest = hashlib.sha256(artifacts[published_task_name]).hexdigest()
        threshold_provenance = dict(status='approved_candidate', source_task_manifest_sha256=history_digest)
    else:
        published_task_name = task_path.name
        threshold_path, historical_calibration, source = read_calibration_threshold_source(root, settings)
        thresholds = source['event_thresholds']
        if (trigger['ema_delta'] != thresholds['ema_delta']
                or trigger['hit_threshold'] != thresholds['hit_threshold']['value']
                or control['load_imbalance_threshold'] != thresholds['load_imbalance_threshold']['value']):
            raise ConfigurationError('Approved event thresholds must retain their original calibration values')
        history_digest = source['source_manifest_sha256']
        inputs['fingerprints'][threshold_path] = file_hash(threshold_path)
        inputs['fingerprints'][historical_calibration] = history_digest
        if task_manifest['configuration_basis_sha256'] != basis_sha256:
            raise ConfigurationError('The active frozen batch uses a different calibration input configuration')
        result = calibration_candidates(inputs,settings['task_seed'])
        task_manifest_digest = inputs['fingerprints'][task_path]
        threshold_provenance = dict(status='retained',historical_manifest_sha256=history_digest)
        artifacts = {}
    if hashlib.sha256(task_bytes).hexdigest() != inputs['fingerprints'][task_path]:
        raise ConfigurationError('The active task manifest changed during calibration')
    reference['by_service_s'] = result['candidates'][method]['seconds']
    config_bytes = encoded(project)
    if b'\r\n' in path.read_bytes():
        config_bytes = config_bytes.replace(b'\n', b'\r\n')
    configuration_sha256 = hashlib.sha256(config_bytes).hexdigest()
    reference_bytes = encoded(dict(status='frozen', mode='by_service', unit='second',
        aggregation=method, by_service_s=reference['by_service_s'],
        task_manifest_sha256=task_manifest_digest,
        configuration_basis_sha256=basis_sha256))
    artifacts['service_reference_delays.json'] = reference_bytes
    file_hashes = {published_task_name: task_manifest_digest,
                   'service_reference_delays.json': hashlib.sha256(reference_bytes).hexdigest()}
    if urban:
        fingerprints = result['input_fingerprints']
        artifacts[CALIBRATION_PUBLICATION_CONFIG] = config_bytes
        file_hashes[CALIBRATION_PUBLICATION_CONFIG] = configuration_sha256
        publication = dict(publication_schema_version=CALIBRATION_PUBLICATION_SCHEMA, approval=approval)
    else:
        fingerprints = dict(sorted((p.relative_to(root).as_posix(), digest)
                                   for p, digest in inputs['fingerprints'].items()))
        fingerprints[path.relative_to(root).as_posix()] = configuration_sha256
        fingerprints[task_records.relative_to(root).as_posix()] = task_manifest['canonical_task_batch_sha256']
        publication = {}
    artifacts['calibration_manifest.json'] = encoded(dict(
        status='frozen', protocol=result['protocol'], topology_id=result['topology_id'],
        aggregation=method, configuration_basis_sha256=basis_sha256, configuration_sha256=configuration_sha256,
        input_fingerprints=fingerprints, file_sha256=file_hashes,
        aggregation_results=result['candidates'], event_thresholds=thresholds,
        event_threshold_provenance=threshold_provenance, **publication))
    directory = resolved_path(root, settings['output_directory']).resolve()
    if not directory.is_relative_to(root/'results'):
        raise ConfigurationError('Calibration artifacts must be published under project results')
    outputs = {directory/name: body for name, body in artifacts.items()}
    for output, body in outputs.items():
        if output.exists() and output.read_bytes() != body:
            raise ConfigurationError(f'Calibration artifact already exists with different contents: {output}')
    verify_sources(inputs)
    directory.mkdir(parents=True, exist_ok=True)
    for output, body in outputs.items():
        if output.exists() and output.read_bytes() == body:
            continue
        with NamedTemporaryFile(dir=directory, suffix='.pending', delete=False) as stream:
            staged = Path(stream.name)
            try:
                stream.write(body)
                stream.close()
                os.link(staged, output)
            except FileExistsError:
                if output.read_bytes() != body:
                    raise ConfigurationError(f'Calibration artifact already exists with different contents: {output}')
            finally:
                stream.close()
                staged.unlink(missing_ok=True)
    current_config = path.read_bytes()
    if current_config != config_bytes:
        if hashlib.sha256(current_config).hexdigest() != config_hashes[path]:
            raise ConfigurationError('Publication configuration changed before registration')
        pending = path.with_suffix('.json.pending')
        with pending.open('xb') as stream:
            try:
                stream.write(config_bytes)
                stream.close()
                if path.read_bytes() != current_config:
                    raise ConfigurationError('Publication configuration changed before registration')
                pending.replace(path)
            finally:
                stream.close()
                pending.unlink(missing_ok=True)
    return dict(status='frozen', output_directory=str(directory), configuration_sha256=configuration_sha256,
                by_service_s=reference['by_service_s'], event_thresholds=thresholds)


def summarize_training_reports(slots, node_ids, *, communication=None, references=None):
    """为每节点的每槽服务总量流式计算总体均值和标准差。"""
    shape = (len(node_ids), 2, len(TASK_TYPES))
    mean, sum_of_squares = np.zeros(shape), np.zeros(shape)
    observations = np.zeros(shape,dtype=np.int64)
    count = 0
    for slot in slots:
        if not slot.active_vehicle_ids or slot.coordinate_anomalies:
            raise ConfigurationError(f'Invalid node statistics slot: {slot.slot}')
        potential = communication.potential_solo_rates(slot) if communication is not None else None
        reports = slot_local_reports(slot,potential_rates=potential)
        if set(reports) != set(node_ids):
            raise ConfigurationError('Node statistics encountered a different edge topology')
        values = np.asarray([(service_upload_costs(n,reports[n],potential,references),service_report_totals(reports[n])[2])
            if communication is not None else service_report_totals(reports[n])[1:] for n in node_ids],dtype=np.float64)
        count += 1
        valid = np.isfinite(values)
        observations += valid
        delta = np.where(valid,values-mean,0.)
        mean += delta/np.maximum(observations,1)
        sum_of_squares += delta*np.where(valid,values-mean,0.)
    if not count:
        raise ConfigurationError('Node statistics require nonempty training snapshots')
    raw_scale = np.sqrt(sum_of_squares/np.maximum(observations,1))
    scale = np.where(raw_scale == 0, 1., raw_scale)
    prefix = 'upload' if communication is not None else 'data'
    result = {n:{prefix+'_mean':mean[i,0].tolist(),prefix+'_scale':scale[i,0].tolist(),
                 'cycles_mean':mean[i,1].tolist(),'cycles_scale':scale[i,1].tolist()} for i,n in enumerate(node_ids)}
    return count, result


def prepare_cache_statistics(inputs):
    """在批准的静态初始几何上回放训练任务，沿用生产节点覆盖上报。"""
    docs, kwargs = inputs['docs'], inputs['kwargs']
    protocol = docs['cache'].get('training_feature_collection')
    if (not isinstance(protocol, dict) or protocol.get('geometry') != 'fixed_initial_topology'
        or not isinstance(protocol.get('approval_reference'), str) or not protocol['approval_reference'].strip()):
        raise ConfigurationError('MAPPO statistics require an approved fixed_initial_topology collection protocol')
    topology = kwargs['topology']
    if any(u.fixed_altitude_m is None or u.max_3d_communication_distance_m is None for u in topology.uavs):
        raise ConfigurationError('MAPPO statistics require actual UAV altitude and three-dimensional communication range')
    splits = {s['id']: s for s in selected_splits(inputs, 'feature_statistics_training_split_ids', 'train')}
    windows = cache_statistics_windows(docs['system'], splits, protocol)
    quality = docs['cache'].get('state_feature_mode') == 'communication_quality_45'
    model = references = None
    if quality:
        from core.parameter_initialization import TaskReferenceProvider
        model = CommunicationModel(communication_parameters_for_topology(topology, docs['system']['communication'],project_root=inputs['root']))
        references = TaskReferenceProvider(docs['uav']['forward_evaluation']['task_reference'],
                                           require_lookahead=True).service_reference_times_s
        if model.parameters.urban is None or references is None:
            raise ConfigurationError('Quality statistics require approved urban channel and by-service reference values')

    def read_slots():
        for _, start, end, seed in windows:
            with Model2Environment.from_project(inputs['root'], seed=seed,
                    observation_window_time_s=(start, end),urban_propagation=model.parameters.urban if model else None, **kwargs) as env:
                for _ in range(env.num_slots):
                    yield env.step()

    node_ids = tuple(node.node_id for node in topology.edge_nodes)
    samples = read_slots()
    try:
        count, stats = summarize_training_reports(samples,node_ids,communication=model,references=references)
    finally:
        samples.close()
    verify_sources(inputs)
    provenance = feature_statistics_provenance(stats, dataset_id=inputs['manifest']['dataset_id'],
        topology_id=topology.topology_id, split_ids=list(splits),
        source_hashes=inputs['manifest']['source_files_sha256'],
        collection=dict(protocol=protocol, windows=[list(w) for w in windows], base_slots=count,
                        split_manifest_sha256=inputs['fingerprints'][inputs['manifest_path']],
                        **({'quality_basis': quality_statistics_basis(model, references)}
                           if quality else {})))
    return dict(statistics_by_node=stats, provenance=provenance,
                source_code_sha256={p.relative_to(inputs['root']).as_posix(): digest
                                    for p, digest in inputs['fingerprints'].items() if p.suffix == '.py'},
                service_order=list(TASK_TYPES))


def main(argv=None):
    """显式选择样本核对、参考候选或训练统计；均不执行策略训练。"""
    parser = argparse.ArgumentParser(description='Model 2 offline run input preparation')
    parser.add_argument('operation', choices=('calibration-support', 'freeze-calibration-tasks', 'reference-candidate',
                                              'reference-calibration', 'cache-statistics'))
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    parser.add_argument('--task-seed', type=int)
    parser.add_argument('--output', help='New UTF-8 cache statistics or reference candidate artifact path')
    parser.add_argument('--publish-urban', action='store_true', help='Publish an approved urban candidate to the formal configuration')
    parser.add_argument('--approved-candidate-sha256', help='SHA256 of the reviewed reference candidate file')
    parser.add_argument('--cache-trigger-policy', choices=CALIBRATION_CACHE_TRIGGER_POLICIES,
                        help='Explicitly approved cache trigger rule')
    args = parser.parse_args(argv)
    if args.output is not None and args.operation not in ('cache-statistics', 'reference-candidate'):
        parser.error('--output requires cache-statistics or reference-candidate')
    if args.task_seed is not None and args.operation != 'reference-candidate':
        parser.error('--task-seed is only available with reference-candidate')
    if args.publish_urban and args.operation != 'reference-calibration':
        parser.error('--publish-urban requires reference-calibration')
    if args.publish_urban and (args.approved_candidate_sha256 is None or args.cache_trigger_policy is None):
        parser.error('--publish-urban requires --approved-candidate-sha256 and --cache-trigger-policy')
    if not args.publish_urban and (args.approved_candidate_sha256 is not None or args.cache_trigger_policy is not None):
        parser.error('Candidate approval requires --publish-urban')
    try:
        path = None
        if args.output is not None:
            root = Path(args.project_root).resolve()
            path = resolved_path(root, args.output).resolve()
            if path == root or any(path.is_relative_to(root/name) for name in ('config', 'data', 'reports', 'cankao')):
                raise ConfigurationError('Preparation output must be separate from project inputs and reports')
            if args.operation == 'reference-candidate' and path.name.casefold() in {
                'calibration_manifest.json', 'calibration_task_manifest.json', 'service_reference_delays.json',
                CALIBRATION_PUBLICATION_CONFIG,
            }:
                raise ConfigurationError('Use a distinct reference candidate filename')
            if path.exists() or path.is_symlink():
                raise FileExistsError(f'Preparation output already exists: {path}')
        inputs = load_inputs(args.project_root, args.config)
        if args.operation == 'calibration-support':
            result = calibration_support(inputs)
        elif args.operation == 'freeze-calibration-tasks':
            result = freeze_calibration_tasks(inputs, args.config)
        elif args.operation == 'reference-candidate':
            settings = inputs['docs']['system']['reference_calibration']
            task_seed = settings['task_seed'] if args.task_seed is None else args.task_seed
            result = prepare_reference_candidate(inputs, args.config, task_seed)
        elif args.operation == 'reference-calibration':
            result = publish_reference_calibration(
                inputs, args.config, publish_urban=args.publish_urban,
                approved_candidate_sha256=args.approved_candidate_sha256, cache_trigger_policy=args.cache_trigger_policy)
        else:
            result = prepare_cache_statistics(inputs)
        artifact = result
        if path is not None and args.operation == 'cache-statistics':
            artifact = {key: result[key] for key in ('statistics_by_node', 'provenance')}
        payload = json.dumps(artifact, ensure_ascii=False, allow_nan=False, indent=2)
        if args.operation == 'reference-candidate':
            root, project, project_path = read_project_config(inputs['root'], args.config)
            validate_calibration_candidate(root, project_path, project,
                                           inputs['kwargs']['topology'].topology_id, json.loads(payload))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(payload + '\n')
            if args.operation == 'cache-statistics':
                diagnostics = {key: result[key] for key in ('source_code_sha256', 'service_order')}
                print(json.dumps(dict(path=str(path), statistics_id=result['provenance']['sha256'],
                                      diagnostics=diagnostics), ensure_ascii=False))
            else:
                print(json.dumps(dict(path=str(path), calibration_id=result['calibration_id'],
                                      status=result['status']), ensure_ascii=False))
        else:
            print(payload)
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps(dict(status='blocked', reason=str(error)), ensure_ascii=False, indent=2))
        return 2
