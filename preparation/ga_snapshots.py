"""只读核验已登记的 GA 快照及其来源，不参与车辆任务生成。"""
import hashlib
import json
from pathlib import Path
import re

from core.project_configuration import file_hash
from core.task_records import TASK_COLUMNS, task_record_rows


DATA_ROOT = Path('data/model2_preparation/task_arrivals')
LEGACY_BASELINE_MIGRATIONS = {
    '33a1f78783408ab8f49e333a306134578d484d83843993405a74122222b7f24f':
        'e45bd4dd4643371f3e9efebeddaafef0e491ed8a6de0b71310dcaba2ade38357',
}


def canonical_bytes(value):
    """采用固定 JSON 键序和 UTF-8，使内容摘要不依赖平台换行。"""
    return (json.dumps(value, sort_keys=True, separators=(',', ':'),
                       ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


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
    # The archived split is checked above by its actual role, bounds and source
    # identity. Informer/selection metadata may change without changing GA tasks.
    for name, input_path in (('model', root/'模型2.pdf'), ('task_generator', root/'simulation/task_generation.py')):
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

def grid3_snapshot_window(inputs, source_second, static_initial_cache):
    """绑定 3×3 数据及源秒；旧 A1 快照函数只供历史复核。"""
    if type(source_second) is not int or not 1 <= source_second <= inputs['archive']['manifest']['last_slot']:
        raise ValueError('GA snapshot source second is outside the frozen Grid3 data')
    if source_second != 1 and not static_initial_cache:
        raise ValueError('A later standalone source second requires --static-initial-cache')
    digest = inputs['source_files_sha256']['task_records'][:16]
    return (source_second, source_second), f'grid3-static:{digest}:{source_second}'
