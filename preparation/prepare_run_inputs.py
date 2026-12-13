"""只读准备逐服务时延候选和式(60)训练节点统计。"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from training.cache_lstm_mappo import service_report_totals, service_upload_costs, slot_local_reports
from network.communication_model import CommunicationModel, communication_parameters_for_topology
from optimization.offloading_inputs import build_legal_node_sets
from core.parameter_initialization import build_baseline_environment_kwargs
from core.project_configuration import DEFAULT_PROJECT_CONFIG, calibration_basis_sha256, read_project_config
from experiments.system import grid3_episode_environment
from preparation.prepare_task_arrivals import grid3_inputs
from simulation.trajectory_replay import GRID3_SECONDS
from core.system_configuration import (
    CALIBRATION_CANDIDATE_SCHEMA, ConfigurationError, cache_statistics_windows,
    calibration_candidate_paths, calibration_protocol, read_approved_calibration_candidate,
    feature_statistics_provenance, file_hash, load_configuration, load_grid3_split_manifest,
    load_rsu_popularity_settings, quality_statistics_basis, resolved_path,
    validate_calibration_candidate, verify_reference_artifacts,
)
from simulation.task_generation import TASK_TYPES, task_parameters


def load_inputs(project_root, config_path):
    """只读取冻结 Grid3 轨迹、任务及当前物理参数。"""
    root, docs, paths = load_configuration(project_root, config_path)
    if paths['project'] != root / DEFAULT_PROJECT_CONFIG:
        raise ConfigurationError('离线实验制备只接受唯一正式项目配置')
    inputs = grid3_inputs(root)
    data = docs['system']['data']
    if inputs['dataset_id'] != data['dataset_id']:
        raise ConfigurationError('Preparation does not match the configured Grid3 dataset')
    kwargs = build_baseline_environment_kwargs(root, baseline=docs['baseline'], network=docs['topology'])
    kwargs.update(load_rsu_popularity_settings(docs['system']))
    manifest_path = resolved_path(root, data['split_manifest_path'])
    manifest, splits = inputs, {}
    fingerprints = {**inputs['fingerprints'], **{path: file_hash(path) for path in paths.values()}}
    if manifest_path.exists():
        manifest, splits, digest = load_grid3_split_manifest(manifest_path, inputs, docs['uav']['informer']['scene_id'])
        fingerprints[manifest_path] = digest
    return dict(root=root, docs=docs, kwargs=kwargs, manifest=manifest, splits=splits, grid3=inputs,
                manifest_path=manifest_path, fingerprints=fingerprints)


def checked_calibration_windows(inputs, windows):
    if (not windows or any(len(w) != 2 or any(type(x) is not int for x in w)
                          or not 1 <= w[0] <= w[1] <= GRID3_SECONDS for w in windows)):
        raise ConfigurationError('Supply one or more explicit --window START END source-second intervals')
    windows = sorted(tuple(w) for w in windows)
    if any(a[1] >= b[0] for a,b in zip(windows, windows[1:])):
        raise ConfigurationError('Calibration windows overlap')
    if any(max(split['start_time_s'], w[0]) <= min(split['end_time_s'], w[1])
           for split in inputs['splits'].values() if split['role'] == 'evaluate' for w in windows):
        raise ConfigurationError('Calibration overlaps independent MAPPO evaluation')
    return windows


def open_input_window(inputs, window, urban=None):
    return grid3_episode_environment(inputs['root'], inputs['kwargs']['topology'], inputs['kwargs'],
                                     urban, inputs['grid3'], window)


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


def calibration_support(inputs, windows):
    """统计显式指定的源秒窗口内各服务实际冻结任务量。"""
    count = Counter()
    seconds = 0
    for window in checked_calibration_windows(inputs, windows):
        with open_input_window(inputs, window) as env:
            for _ in range(env.num_slots):
                slot = env.step()
                seconds += 1
                count.update(task.service_type for task in slot.tasks)
    verify_sources(inputs)
    return dict(status='frozen_task_support_only', slots=seconds, tasks_by_service=dict(count),
                source_windows=windows, generated_tasks=0, dataset_id=inputs['grid3']['dataset_id'])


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


def calibration_candidates(inputs, windows):
    """独立任务批次的三种自洽参考时延和同场景触发统计。"""
    windows = checked_calibration_windows(inputs, windows)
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
    methods = ('task_pooled_s','equal_nonempty_slot_s','system_vehicle_weighted_s')
    size = len(TASK_TYPES)
    numerators = np.zeros((len(methods),size,size),dtype=np.float64)
    denominators = np.zeros((len(methods),size),dtype=np.float64)
    observed_windows = []
    for window in windows:
        seen = empty_slots = 0
        with open_input_window(inputs, window, urban) as env:
            for _ in range(env.num_slots):
                slot = env.step()
                if not slot.tasks:
                    empty_slots += 1
                    continue
                gains = model.precompute_channel_gains(slot) if urban else None
                counts, terms, _ = _calibration_coefficients(slot,model,gains)
                vehicles = len(slot.active_vehicle_ids)
                if sum(counts) != vehicles:
                    raise ConfigurationError(f'Calibration task/vehicle mismatch at slot {slot.slot}')
                observed = counts>0
                equal_slot = np.divide(1.,counts,out=np.zeros(size),where=observed)
                numerators += np.stack((terms,terms*equal_slot[:,None],terms/vehicles))
                denominators += np.stack((counts,observed,counts/vehicles))
                seen += len(slot.tasks)
            observed_windows.append(dict(start_s=window[0], end_s=window[1],
                active_slots=env.num_slots-empty_slots, empty_slots=empty_slots, frozen_tasks=seen))
    if (denominators<=0).any():
        raise ConfigurationError('Every service must have positive calibration sample support')
    candidates = {}
    for method,numerator,denominator in zip(methods,numerators,denominators):
        refs,steps,residual = solve_reference_fixed_point(numerator/denominator[:,None])
        candidates[method] = dict(seconds=dict(zip(map(str, TASK_TYPES), refs.tolist())),iterations=steps,
                                  maximum_log_residual=residual,denominator=denominator.tolist())
    verify_sources(inputs)
    return dict(status='candidate_only_approval_required',formal_reference_frozen=False,
        topology_id=topology.topology_id,protocol=('nearest_legal_static_urban_orthogonal_kkt_self_consistent_abc_v1'
            if urban else 'nearest_legal_static_c0_orthogonal_kkt_self_consistent_abc_v2'),
        calibration_task_manifest=dict(windows=observed_windows,
            frozen_archive_sha256=inputs['grid3']['source_files_sha256']['task_records'],actual_task_count=int(denominators[0].sum()),
            tasks_by_service=dict(zip(TASK_TYPES,denominators[0].astype(int).tolist())),
            service_slots=dict(zip(TASK_TYPES,denominators[1].astype(int).tolist()))),
        input_fingerprints={str(path):digest for path,digest in inputs['fingerprints'].items()},
        candidates=candidates,event_thresholds=None)


def prepare_reference_candidate(inputs, config_path, windows):
    root, project, project_path = read_project_config(inputs['root'], config_path)
    windows = checked_calibration_windows(inputs, windows)
    paths = calibration_candidate_paths(root, project_path, project, CALIBRATION_CANDIDATE_SCHEMA)
    fingerprints = {name: file_hash(path) for name,path in paths.items()}
    for name,path in paths.items():
        if inputs['fingerprints'].get(path, fingerprints[name]) != fingerprints[name]:
            raise ConfigurationError('Calibration inputs changed before calculation')
        inputs['fingerprints'][path] = fingerprints[name]
    result = calibration_candidates(inputs, windows)
    basis = calibration_basis_sha256(project)
    identity = dict(basis=basis, windows=windows, files=fingerprints)
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    result.update(schema_version=CALIBRATION_CANDIDATE_SCHEMA,
        calibration_id=f"{inputs['grid3']['dataset_id']}_reference_{identifier}",
        source_windows=[list(w) for w in windows], dataset_id=inputs['grid3']['dataset_id'],
        protocol=calibration_protocol(project), grid3_source_sha256=inputs['grid3']['source_files_sha256'],
        aggregation=project['runtime']['reference_calibration']['aggregation'],
        calibration_basis_sha256=basis, input_fingerprints=fingerprints)
    validate_calibration_candidate(root, project_path, project, inputs['kwargs']['topology'].topology_id, result)
    return result


def publish_reference_calibration(inputs, config_path, approved_candidate_sha256):
    """只发布明确审批的参考时延，不调整触发阈值。"""
    root, project, path = read_project_config(inputs['root'], config_path)
    if path != root/DEFAULT_PROJECT_CONFIG:
        raise ConfigurationError('Use the unique formal configuration to publish calibration')
    topology = inputs['kwargs']['topology']
    settings = project['runtime']['reference_calibration']
    candidate_path = resolved_path(root, settings['candidate_manifest_path'])
    candidate, verified = read_approved_calibration_candidate(
        root, path, project, topology.topology_id, candidate_path, approved_candidate_sha256)
    before = path.read_bytes()
    if hashlib.sha256(before).hexdigest() != inputs['fingerprints'][path]:
        raise ConfigurationError('Configuration changed before calibration publication')
    original = json.loads(before)
    original['runtime']['reference_calibration'].update(
        current_calibration_id=candidate['calibration_id'], approved_candidate_sha256=approved_candidate_sha256)
    original['uav_control']['forward_evaluation']['task_reference']['by_service_s'] = (
        candidate['candidates'][settings['aggregation']]['seconds'])
    pending = None
    try:
        with NamedTemporaryFile('w', encoding='utf-8', newline='\n', dir=path.parent, delete=False) as output:
            pending = Path(output.name)
            output.write(json.dumps(original, ensure_ascii=False, indent=2)+'\n')
        if (path.read_bytes() != before or file_hash(candidate_path) != approved_candidate_sha256
                or any(file_hash(p) != digest for p,digest in verified.items())):
            raise ConfigurationError('Source changed before calibration publication')
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return dict(status='approved_grid3_reference_published', calibration_id=candidate['calibration_id'],
                thresholds_changed=False)


def summarize_training_reports(slots, node_ids, *, communication, references):
    """为每节点的每槽服务总量流式计算总体均值和标准差。"""
    shape = (len(node_ids), 2, len(TASK_TYPES))
    mean, sum_of_squares = np.zeros(shape), np.zeros(shape)
    observations = np.zeros(shape,dtype=np.int64)
    count = 0
    for slot in slots:
        if not slot.active_vehicle_ids or slot.coordinate_anomalies:
            raise ConfigurationError(f'Invalid node statistics slot: {slot.slot}')
        potential = communication.potential_solo_rates(slot)
        reports = slot_local_reports(slot,potential_rates=potential)
        if set(reports) != set(node_ids):
            raise ConfigurationError('Node statistics encountered a different edge topology')
        values = np.asarray([(service_upload_costs(n,reports[n],potential,references),service_report_totals(reports[n])[2])
            for n in node_ids],dtype=np.float64)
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
    result = {n:{'upload_mean':mean[i,0].tolist(),'upload_scale':scale[i,0].tolist(),
                 'cycles_mean':mean[i,1].tolist(),'cycles_scale':scale[i,1].tolist()} for i,n in enumerate(node_ids)}
    return count, result


def prepare_cache_statistics(inputs):
    """在批准的静态初始几何上回放训练任务，沿用生产节点覆盖上报。"""
    docs, kwargs = inputs['docs'], inputs['kwargs']
    protocol = docs['cache'].get('training_feature_collection')
    topology = kwargs['topology']
    if any(u.fixed_altitude_m is None or u.max_3d_communication_distance_m is None for u in topology.uavs):
        raise ConfigurationError('MAPPO statistics require actual UAV altitude and three-dimensional communication range')
    splits = {s['id']: s for s in selected_splits(inputs, 'feature_statistics_training_split_ids', 'train')}
    windows = cache_statistics_windows(splits, protocol)
    if docs['cache'].get('state_feature_mode') != 'communication_quality_45':
        raise ConfigurationError('正式 MAPPO 只使用 communication_quality_45')
    from core.parameter_initialization import TaskReferenceProvider
    verify_reference_artifacts(inputs['root'], DEFAULT_PROJECT_CONFIG, topology.topology_id)
    model = CommunicationModel(communication_parameters_for_topology(
        topology, docs['system']['communication'], project_root=inputs['root']))
    references = TaskReferenceProvider(docs['uav']['forward_evaluation']['task_reference'],
                                       require_lookahead=True).service_reference_times_s
    if model.parameters.urban is None or references is None:
        raise ConfigurationError('特征统计需要已批准的城市信道和逐服务参考时延')

    def read_slots():
        for _, start, end, _ in windows:
            with open_input_window(inputs, (start, end), model.parameters.urban) as env:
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
                        quality_basis=quality_statistics_basis(model, references)))
    return dict(statistics_by_node=stats, provenance=provenance,
                source_code_sha256={p.relative_to(inputs['root']).as_posix(): digest
                                    for p, digest in inputs['fingerprints'].items() if p.suffix == '.py'},
                service_order=list(TASK_TYPES))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Grid3 offline calibration and training statistics (no training)')
    parser.add_argument('operation', choices=('calibration-support', 'reference-candidate',
                                              'reference-calibration', 'cache-statistics'))
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    parser.add_argument('--window', nargs=2, type=int, action='append', metavar=('START','END'))
    parser.add_argument('--output')
    parser.add_argument('--approved-candidate-sha256')
    args = parser.parse_args(argv)
    needs_window = args.operation in ('calibration-support', 'reference-candidate')
    if needs_window != bool(args.window):
        parser.error('Explicit --window START END is required only for calibration-support or reference-candidate')
    if (args.operation == 'reference-calibration') != bool(args.approved_candidate_sha256):
        parser.error('Use --approved-candidate-sha256 only for explicit reference-calibration publication')
    if args.output and args.operation not in ('reference-candidate', 'cache-statistics'):
        parser.error('--output is only for candidate or cache statistics creation')
    try:
        inputs = load_inputs(args.project_root, args.config)
        if args.operation == 'calibration-support':
            result = calibration_support(inputs, args.window)
        elif args.operation == 'reference-candidate':
            result = prepare_reference_candidate(inputs, args.config, args.window)
        elif args.operation == 'reference-calibration':
            result = publish_reference_calibration(inputs, args.config, args.approved_candidate_sha256)
        else:
            result = prepare_cache_statistics(inputs)
        if args.output:
            path = resolved_path(inputs['root'], args.output).resolve()
            if not path.is_relative_to(inputs['root']/'results/model2/grid3_10h'):
                raise ConfigurationError('New preparation artifacts must be under results/model2/grid3_10h')
            path.parent.mkdir(parents=True, exist_ok=True)
            artifact = ({key: result[key] for key in ('statistics_by_node', 'provenance')}
                        if args.operation == 'cache-statistics' else result)
            with path.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(json.dumps(artifact, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
            print(json.dumps(dict(path=str(path), status='written'), ensure_ascii=False))
        else:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        print(json.dumps(dict(status='blocked', reason=str(error)), ensure_ascii=False, indent=2))
        return 2
