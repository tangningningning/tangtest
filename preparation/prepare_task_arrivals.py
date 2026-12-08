"""生成并核验 A1 原始任务到达制品，不运行联合环境或卸载求解。"""
from collections import Counter
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from core.parameter_initialization import build_baseline_environment_kwargs
from core.project_configuration import DEFAULT_PROJECT_CONFIG
from simulation.simulation_environment import A1TrajectoryReplay, ObservationWindowReplay
from core.system_configuration import file_hash, load_configuration, resolved_path
from simulation.task_generation import TASK_TYPES, ZIPF_PROBABILITIES, ZIPF_EXPONENT, Task, TaskGenerator, task_parameters


TASK_COLUMNS = ('task_id', 'vehicle_id', 'slot', 'service_type', 'data_bits', 'cpu_cycles')
DATA_ROOT = Path('data/model2_preparation/task_arrivals')
LEGACY_BASELINE_MIGRATIONS = {
    '33a1f78783408ab8f49e333a306134578d484d83843993405a74122222b7f24f':
        'e45bd4dd4643371f3e9efebeddaafef0e491ed8a6de0b71310dcaba2ade38357',
}


def canonical_bytes(value):
    """采用固定 JSON 键序和 UTF-8，使内容摘要不依赖平台换行。"""
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def task_record_rows(slot, tasks):
    """按车辆 ID 编码可跨制品复核的规范任务记录。"""
    return [[t.task_id, t.vehicle_id, slot, t.service_type, t.data_bits, t.cpu_cycles]
            for t in sorted(tasks, key=lambda task: task.vehicle_id)]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def baseline_parameters_fingerprint(baseline):
    """按统一配置的有效基准字段计算指纹，与文档排版无关。"""
    return hashlib.sha256(canonical_bytes(baseline).removesuffix(b'\n')).hexdigest()


def archive_spec(root, settings, source):
    """根据既有划分定位完整窗口，提前固定抽取快照的协议。"""
    if set(settings) != {'dataset_id', 'split_id', 'task_seed', 'ga_snapshot_stride_s'}:
        raise ValueError('Exact task arrival dataset settings required')
    dataset_id = settings['dataset_id']
    if not isinstance(dataset_id, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{1,79}', dataset_id):
        raise ValueError('Invalid task arrival dataset ID')
    splits = [s for s in source['splits'] if s['id'] == settings['split_id']]
    if len(splits) != 1 or splits[0]['role'] != 'development':
        raise ValueError('The first-round GA benchmark requires the declared development window')
    if type(settings['task_seed']) is not int or settings['task_seed'] < 0:
        raise ValueError('Explicit nonnegative integer task seed required')
    if settings['ga_snapshot_stride_s'] != 60 or source['sample_interval_s'] != 1:
        raise ValueError('Expected 60-second GA snapshot spacing on a one-second arrival grid')
    split = splits[0]
    episode = f"{split['id']}:arrivals:{settings['task_seed']}"
    return (root / DATA_ROOT / dataset_id), split, episode


def baseline_context_hash(topology):
    """指纹化初始节点空间与缓存基准，允许后续补齐物理缺项。"""
    payload = {
        'bounds_xy_m': topology.bounds_xy_m,
        'edge_sites': [(n.node_id, n.position_xy_m, n.cache_capacity_bit) for n in topology.edge_nodes],
        'cloud_id': topology.cloud.node_id,
        'service_sizes_bit': {str(k): v for k, v in topology.service_sizes_bit.items()},
        'initial_cache_template': {node: {str(k): v for k, v in cache.items()}
                                   for node, cache in topology.initial_cache_by_node.items()},
    }
    return hashlib.sha256(canonical_bytes(payload)).hexdigest()


def collect_rows(root, source_paths, metadata, source, split, settings, episode, topology_id):
    """按真实的一秒车辆集合逐槽生成任务，快照抽取不影响随机序列。"""
    scenario = source['scene_id'].split('/')[0]
    generator = TaskGenerator.from_project_config(root, scenario=scenario, seed=settings['task_seed'])
    replay = A1TrajectoryReplay(source_paths['trajectory'], source_paths['vehicle_count'],
        start_time_s=metadata['observation_time_start_s'], end_time_s=metadata['observation_time_end_s'],
        step_length_s=generator.slot_duration_s,
        observation_timestamp_count=metadata['observation_timestamp_count'])
    lines = []
    try:
        window = ObservationWindowReplay(replay, split['start_time_s'], split['end_time_s'])
        for slot in range(1, window.num_slots + 1):
            time_s, states = window.read_slot(slot)
            vehicles = {v.vehicle_id: list(v.position_xy_m) if v.position_xy_m is not None else None for v in states}
            ids = sorted(vehicles)
            tasks = generator.generate_slot_tasks(ids, slot)
            lines.append(canonical_bytes({
                'dataset_id': settings['dataset_id'], 'episode_id': episode,
                'topology_id_at_capture': topology_id, 'slot': slot, 'source_time_s': time_s,
                'active_vehicle_ids': ids, 'vehicle_positions_xy_m': vehicles,
                'ga_snapshot_selected': (time_s - split['start_time_s']) % settings['ga_snapshot_stride_s'] == 0,
                'tasks': task_record_rows(slot, tasks),
            }))
    finally:
        replay.close()
    return lines


def verify_rows(lines, split, settings, episode, topology_id):
    """从制品内容独立检查任务公式、时间、车辆对应关系及摘要。"""
    counts, services = [], Counter()
    selected = []
    digest = hashlib.sha256()
    next_sequence = 0
    unavailable_coordinates = 0
    for slot, line in enumerate(lines, 1):
        row = json.loads(line)
        time_s = split['start_time_s'] + slot - 1
        selected_slot = (time_s - split['start_time_s']) % settings['ga_snapshot_stride_s'] == 0
        if (row['slot'], row['source_time_s'], row['dataset_id'], row['episode_id'],
            row['topology_id_at_capture'], row['ga_snapshot_selected']) != (
                slot, time_s, settings['dataset_id'], episode, topology_id, selected_slot):
            raise ValueError(f'Invalid arrival slot identity: {slot}')
        ids, positions, tasks = row['active_vehicle_ids'], row['vehicle_positions_xy_m'], row['tasks']
        if ids != sorted(positions) or ids != [t[1] for t in tasks]:
            raise ValueError(f'Current vehicle IDs and task rows disagree in slot {slot}')
        for coords in positions.values():
            if coords is None:
                unavailable_coordinates += 1
            elif (not isinstance(coords, list) or len(coords) != 2
                  or any(type(x) not in (int, float) or not math.isfinite(x) for x in coords)):
                raise ValueError(f'Invalid archived position in slot {slot}')
        for task_id, vehicle, arrival_slot, service, bits, cycles in tasks:
            if (task_id != f'{slot}:{next_sequence}' or not vehicle or arrival_slot != slot
                or type(service) is not int or service not in TASK_TYPES
                or type(bits) is not int or type(cycles) is not int
                or (bits, cycles) != task_parameters(service)):
                raise ValueError(f'Invalid task record: {task_id}')
            next_sequence += 1
            services[service] += 1
            digest.update(canonical_bytes((task_id, vehicle, arrival_slot, service, bits, cycles)))
        counts.append(len(tasks))
        if selected_slot:
            selected.append({'slot': slot, 'source_time_s': time_s, 'task_count': len(tasks)})
    actual = (len(counts), sum(counts))
    expected = (split['statistics']['slots'], split['statistics']['vehicle_time_rows'])
    if actual != expected:
        raise ValueError(f'Arrival totals differ from the frozen split: {actual} versus {expected}')
    return {'slot_count': actual[0], 'task_count': actual[1], 'task_count_by_slot': counts,
            'service_type_counts': {str(f): services[f] for f in TASK_TYPES},
            'ga_snapshot_slots': selected, 'canonical_task_batch_sha256': digest.hexdigest(),
            'vehicle_rows_without_valid_xy': unavailable_coordinates}


def generate_archive(root, config_path):
    """生成、独立重放核验并冻结新目录，已存在时立即拒绝。"""
    root, docs, paths = load_configuration(root, config_path, include_cache=False)
    experiment = docs['experiment']
    settings = experiment['task_arrivals']
    source_path = resolved_path(root, docs['system']['data']['split_manifest_path'])
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    target, split, episode = archive_spec(root, settings, source)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if source['dataset_id'] != docs['system']['data']['dataset_id']:
        raise ValueError('A1 source dataset identity mismatch')
    traffic = resolved_path(root, source['source_directory'])
    source_paths = {
        'trajectory': traffic / 'trajectories/vehicle_trajectories_10h.csv',
        'vehicle_count': traffic / 'statistics/vehicle_count_per_second.csv',
        'metadata': traffic / 'run_metadata.json',
    }
    expected_source_hashes = dict(source['source_files_sha256'], metadata=source['source_metadata_sha256'])
    metadata_bytes = source_paths['metadata'].read_bytes()
    if (hashlib.sha256(metadata_bytes).hexdigest() != expected_source_hashes['metadata']
        or any(file_hash(source_paths[name]) != expected_source_hashes[name] for name in ('trajectory', 'vehicle_count'))):
        raise ValueError('A1 source fingerprint mismatch')
    kwargs = build_baseline_environment_kwargs(root, baseline=docs['baseline'], network=docs['topology'])
    topology = kwargs['topology']
    if source['scene_id'] != f"{kwargs['scenario_name']}/{kwargs['traffic_name']}":
        raise ValueError('A1 scene does not match the experiment baseline')
    inputs = dict(paths, split_manifest=source_path, model=root/'模型2.pdf',
                  task_generator=root/'simulation/task_generation.py', archive_executor=Path(__file__).resolve(),
                  replay_executor=root/'simulation/simulation_environment.py', canonical_task_serializer=Path(__file__).resolve(),
                  network=root/'data/sumo'/kwargs['scenario_name']/'config/network_config.json')
    fingerprints = {name: {'path': str(path.relative_to(root)),
                           'sha256': hashlib.sha256(source_bytes).hexdigest() if name == 'split_manifest' else file_hash(path)}
                    for name, path in inputs.items()}
    args = (root, source_paths, json.loads(metadata_bytes), source, split, settings, episode, topology.topology_id)
    lines = collect_rows(*args)
    summary = verify_rows(lines, split, settings, episode, topology.topology_id)
    if lines != collect_rows(*args):
        raise ValueError('Arrival data replay did not reproduce original bytes')
    records_digest = hashlib.sha256()
    for line in lines:
        records_digest.update(line)
    manifest = {
        'baseline_parameters_sha256': baseline_parameters_fingerprint(docs['baseline']),
        'schema_version': 1, 'status': 'frozen', 'artifact_type': 'raw_task_arrivals',
        'ga_solver_ready': False, 'dataset_id': settings['dataset_id'], 'episode_id': episode,
        'a1_dataset_id': source['dataset_id'], 'a1_source_status': source['source_status'],
        'a1_source_hashes': expected_source_hashes, 'scene_id': source['scene_id'],
        'coordinate_frame': source['coordinate_frame'], 'source_split': split,
        'first_slot': 1, 'last_slot': len(lines), 'sample_interval_s': 1,
        'task_seed': settings['task_seed'], 'ga_snapshot_stride_s': settings['ga_snapshot_stride_s'],
        'ga_scheme': experiment['ga_selection']['scheme'],
        'ga_randomness': docs['uav']['forward_evaluation']['ga_randomness'],
        'topology_id_at_capture': topology.topology_id,
        'baseline_context_sha256': baseline_context_hash(topology),
        'task_generator_version': fingerprints['task_generator']['sha256'],
        'generation': {'python': platform.python_version(), 'numpy': np.__version__,
                       'rng': 'numpy.default_rng / PCG64', 'zipf_exponent': ZIPF_EXPONENT,
                       'service_probabilities': dict(zip(map(str, TASK_TYPES), map(float, ZIPF_PROBABILITIES))),
                       'vehicle_order': 'vehicle_id lexical', 'ga_initialization': 'independent_no_history'},
        'input_fingerprints': fingerprints, 'task_columns': TASK_COLUMNS,
        'files_sha256': {'task_records.jsonl': records_digest.hexdigest()},
        'integrity_checks': {'consecutive_slot_and_vehicle_identity': True,
                             'unique_task_id_and_one_task_per_vehicle': True, 'model2_service_bit_cycle_formulas': True,
                             'byte_identical_independent_second_replay': True, 'written_file_sha256_verified': True},
        **summary,
    }
    manifest_bytes = canonical_bytes(manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{target.name}-', dir=target.parent) as directory:
        staging = Path(directory)
        records = staging/'task_records.jsonl'
        with records.open('xb') as stream:
            stream.writelines(lines)
        manifest_path = staging/'dataset_manifest.json'
        with manifest_path.open('xb') as stream:
            stream.write(manifest_bytes)
        if file_hash(records) != manifest['files_sha256'][records.name]:
            raise ValueError('Saved task records failed byte verification')
        if file_hash(manifest_path) != hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError('Saved arrival manifest failed byte verification')
        if (any(file_hash(path) != expected_source_hashes[name] for name, path in source_paths.items())
            or any(file_hash(path) != fingerprints[name]['sha256'] for name, path in inputs.items())):
            raise ValueError('Inputs changed during task arrival preparation')
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        staging.rename(target)
    return target, manifest


def validate_arrival_archive(root, settings, source, source_path, baseline, topology):
    """实际 GA 预检只登记冻结制品及其指纹，不生成任务。"""
    directory, split, episode = archive_spec(root, settings, source)
    path = directory/'dataset_manifest.json'
    manifest_hash = file_hash(path)
    manifest = read_json(path)
    expected = {
        'schema_version': 1, 'status': 'frozen', 'artifact_type': 'raw_task_arrivals',
        'ga_solver_ready': False, 'dataset_id': settings['dataset_id'], 'a1_dataset_id': source['dataset_id'],
        'source_split': split, 'episode_id': episode, 'ga_scheme': 'B', 'scene_id': source['scene_id'],
        'task_seed': settings['task_seed'], 'ga_snapshot_stride_s': settings['ga_snapshot_stride_s'],
        'baseline_context_sha256': baseline_context_hash(topology), 'task_columns': list(TASK_COLUMNS),
        'a1_source_hashes': dict(source['source_files_sha256'], metadata=source['source_metadata_sha256']),
    }
    if any(manifest[k] != v for k, v in expected.items()):
        raise ValueError('Frozen arrival manifest and experiment inputs disagree')
    for name, input_path in (('split_manifest', source_path),
                             ('model', root/'模型2.pdf'), ('task_generator', root/'simulation/task_generation.py')):
        if file_hash(input_path) != manifest['input_fingerprints'][name]['sha256']:
            raise ValueError(f'Frozen arrival source fingerprint changed: {name}')
    expected_baseline = manifest.get('baseline_parameters_sha256')
    if expected_baseline is None:
        # 只接受合并时已核对有效参数的旧基准字节指纹。
        legacy_digest = manifest['input_fingerprints']['baseline']['sha256']
        expected_baseline = LEGACY_BASELINE_MIGRATIONS.get(legacy_digest)
    if baseline_parameters_fingerprint(baseline) != expected_baseline:
        raise ValueError('Frozen arrival source fingerprint changed: baseline')
    records = directory/'task_records.jsonl'
    digest = file_hash(records)
    if manifest['files_sha256'] != {records.name: digest} or file_hash(path) != manifest_hash:
        raise ValueError('Frozen arrival archive file fingerprint mismatch')
    return {'manifest': manifest, 'records': records}, {path: manifest_hash, records: digest}


def require_current_arrival_row(row, manifest, slot, source_time_s, vehicles):
    """以当期真实车辆 ID 与坐标核对冻结记录，保留归档内的任务身份。"""
    positions = {v: list(state.position_xy_m) if state.position_xy_m is not None else None
                 for v, state in vehicles.items()}
    if (row['slot'] != slot or row['source_time_s'] != source_time_s
        or row['episode_id'] != manifest['episode_id'] or row['dataset_id'] != manifest['dataset_id']
        or row['active_vehicle_ids'] != sorted(vehicles) or row['vehicle_positions_xy_m'] != positions):
        raise ValueError(f'Current A1 slot differs from frozen task arrivals: {slot}')


class FrozenTaskSource:
    """仅读取已校验制品的当前槽，不预取后续任务，也不抽样。"""
    def __init__(self, archive):
        self.archive = archive
        self.last_slot = 0
        self.next_task_sequence = 0
        self.stream = None

    def read_slot(self, slot, source_time_s, vehicles):
        last_slot = self.archive['manifest']['last_slot']
        if type(slot) is not int or slot != self.last_slot + 1 or slot > last_slot:
            raise ValueError('Frozen task replay requires sequential slots within the declared archive')
        if self.stream is None:
            self.stream = self.archive['records'].open(encoding='utf-8')
        line = self.stream.readline()
        if not line:
            raise ValueError(f'Frozen task record missing for slot {slot}')
        row = json.loads(line)
        require_current_arrival_row(row, self.archive['manifest'], slot, source_time_s, vehicles)
        tasks = tuple(Task(task_id=task_id, vehicle_id=vehicle, task_type=service,
                           input_size=bits, computation_cycles=cycles, arrival_slot=arrival_slot)
                      for task_id, vehicle, arrival_slot, service, bits, cycles in row['tasks'])
        if ([task.vehicle_id for task in tasks] != row['active_vehicle_ids']
            or any(type(task.slot) is not int or task.slot != slot for task in tasks)):
            raise ValueError(f'Frozen tasks do not match current unique arrivals: {slot}')
        for sequence, task in enumerate(tasks, self.next_task_sequence):
            if (task.task_id != f'{slot}:{sequence}' or any(type(value) is not int for value in
                    (task.task_type, task.data_bits, task.cpu_cycles))
                or (task.data_bits, task.cpu_cycles) != task_parameters(task.task_type)):
                raise ValueError(f'Frozen task differs from the declared ID, service or bit/CPU-cycle model: {task.task_id}')
        if slot == last_slot and self.stream.readline():
            raise ValueError('Extra task records after the final declared frozen slot')
        self.next_task_sequence += len(tasks)
        self.last_slot = slot
        return tasks

    def close(self):
        if self.stream is not None:
            self.stream.close()


def require_registered_snapshot(archive, slot, episode_id, previous_by_vehicle):
    """GA-B 单快照必须来自声明的稀疏点，检查任务和坐标后才使用新数据身份。"""
    manifest = archive['manifest']
    if episode_id != manifest['episode_id'] or previous_by_vehicle:
        raise ValueError('GA-B requires the registered episode and independent snapshot initialization')
    if not any(item['slot'] == slot.slot and item['source_time_s'] == slot.source_time_s
               for item in manifest['ga_snapshot_slots']):
        raise ValueError('Slot is outside the registered GA snapshot schedule')
    with archive['records'].open(encoding='utf-8') as stream:
        for index, line in enumerate(stream, 1):
            if index == slot.slot:
                row = json.loads(line)
                break
        else:
            raise ValueError('Registered task arrival record not found')
    require_current_arrival_row(row, manifest, slot.slot, slot.source_time_s, slot.vehicles)
    if (row['active_vehicle_ids'] != sorted(slot.active_vehicle_ids)
        or row['tasks'] != task_record_rows(slot.slot, slot.tasks)):
        raise ValueError('GA snapshot differs from frozen task arrivals')


def main(argv=None):
    parser = argparse.ArgumentParser(description='从冻结的 A1 划分生成已选 GA-B 的原始任务到达制品')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    args = parser.parse_args(argv)
    path, manifest = generate_archive(args.project_root, args.config)
    print(json.dumps({'path': str(path), 'tasks': manifest['task_count'], 'slots': manifest['slot_count'],
                      'ga_snapshots': len(manifest['ga_snapshot_slots']),
                      'task_sha256': manifest['canonical_task_batch_sha256'],
                      'files_sha256': manifest['files_sha256']}, ensure_ascii=False))
