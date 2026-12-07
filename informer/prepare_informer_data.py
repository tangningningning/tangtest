"""从明确划分的A1轨迹准备Informer原始XY样本与训练集标准化统计，不训练模型。"""
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
import argparse
import csv
import hashlib
import json
import math
import os

import numpy as np


def sha256(path):
    """流式计算文件指纹，不把未来活动信息传给任何决策模块。"""
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def source_windows(manifest, metadata):
    """核对冻结来源及其一秒观测网格，返回有序的训练与开发窗口。"""
    dataset_id = metadata.get('dataset_id')
    if dataset_id is None:
        # 旧 A1 运行元数据没有 dataset_id，现有标识由 schema 基名和轨迹摘要构成。
        prefix = metadata['runner_schema_version'].removesuffix('_v1')
        dataset_id = f"{prefix}_{manifest['source_files_sha256']['trajectory'][:12]}"
    if manifest['dataset_id'] != dataset_id or manifest['scene_id'] != metadata['scenario']:
        raise ValueError('Split manifest dataset or scene differs from run_metadata.json')
    if (manifest['coordinate_frame'] != 'model2_xy_m' or
            type(manifest['sample_interval_s']) is not int or manifest['sample_interval_s'] != 1 or
            type(metadata['step_length_s']) not in (int, float) or metadata['step_length_s'] != 1):
        raise ValueError('Informer preparation requires Model 2 metre XY on a one-second source grid')
    start, end = metadata['observation_time_start_s'], metadata['observation_time_end_s']
    if (type(start) is not int or type(end) is not int or end < start or
            metadata['observation_timestamp_count'] != end-start+1):
        raise ValueError('Invalid source observation time range in run_metadata.json')
    splits = manifest['splits']
    for split in splits:
        first, last = split['start_time_s'], split['end_time_s']
        if (type(first) is not int or type(last) is not int or not start <= first <= last <= end or
                split['statistics']['slots'] != last-first+1):
            raise ValueError(f"Split outside the source observation grid: {split['id']}")
    ordered = sorted(splits, key=lambda s: s['start_time_s'])
    if (len({s['id'] for s in ordered}) != len(ordered) or
            any(a['end_time_s'] >= b['start_time_s'] for a, b in zip(ordered, ordered[1:]))):
        raise ValueError('Split IDs and source time windows must be disjoint')
    windows = [s for s in ordered if s['role'] in ('train', 'development')]
    if len(windows) != 2 or [s['role'] for s in windows] != ['train', 'development']:
        raise ValueError('Preparation requires one declared train window followed by one development window')
    if windows[0]['end_time_s']+1 != windows[1]['start_time_s']:
        raise ValueError('Preparation requires adjacent training and development windows')
    return start, windows


def publish_preparation(manifest_path, original_manifest, manifest, staging, destination):
    """先发布完整制品，再原子提交清单；失败时撤回本次制品。"""
    pending = None
    try:
        with NamedTemporaryFile(mode='wb', prefix=f'.{manifest_path.name}-', suffix='.tmp',
                                dir=manifest_path.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write((json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        if manifest_path.read_bytes() != original_manifest:
            raise ValueError('Split manifest changed during Informer preparation')
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged_directory = staging.stat()
        staging.rename(destination)
        try:
            if manifest_path.read_bytes() != original_manifest:
                raise ValueError('Split manifest changed before publication')
            pending.replace(manifest_path)
        except BaseException:
            try:
                current_directory = destination.stat(follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if os.path.samestat(staged_directory, current_directory):
                    destination.rename(staging)
            raise
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def prepare(root, manifest_path):
    """每个监督样本的32个输入点和8个标签点都严格位于同一数据窗口内。"""
    root = Path(root).resolve()
    manifest_path = root / manifest_path
    original_manifest = manifest_path.read_bytes()
    manifest = json.loads(original_manifest)
    destination = manifest_path.parent / 'informer'
    if 'informer_preparation' in manifest or destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Informer preparation is already registered or exists: {destination}')
    source = root / manifest['source_directory']
    trajectory = source / 'trajectories/vehicle_trajectories_10h.csv'
    counts = source / 'statistics/vehicle_count_per_second.csv'
    metadata_path = source / 'run_metadata.json'
    expected = {trajectory: manifest['source_files_sha256']['trajectory'],
                counts: manifest['source_files_sha256']['vehicle_count'],
                metadata_path: manifest['source_metadata_sha256']}
    metadata_bytes = metadata_path.read_bytes()
    if hashlib.sha256(metadata_bytes).hexdigest() != expected[metadata_path]:
        raise ValueError(f'Source fingerprint mismatch: {metadata_path}')
    observation_start, windows = source_windows(manifest, json.loads(metadata_bytes))
    for path in (trajectory, counts):
        if sha256(path) != expected[path]:
            raise ValueError(f'Source fingerprint mismatch: {path}')
    summaries = []
    training_sum = np.zeros(2, dtype=np.float64)
    training_square_sum = np.zeros(2, dtype=np.float64)
    training_count = 0
    current_index = -1
    buffers = None
    histories = {}
    rows_checked = [0, 0]

    def finish(split, buffers):
        """只保存已填充的样本，保留车辆ID和历史末端源时间。"""
        history, future, times, vehicles, size, invalid = buffers
        path = staging / (split['role']+'.npz')
        if size == 0:
            raise ValueError(f'No continuous complete prediction samples in {split["id"]}')
        np.savez_compressed(path, history_xy_m=history[:size], future_xy_m=future[:size],
                            history_end_source_time_s=times[:size], vehicle_ids=np.asarray(vehicles))
        summaries.append({'split_id': split['id'], 'role': split['role'], 'sample_count': size,
            'invalid_coordinate_rows': invalid, 'path': (destination/path.name).relative_to(root).as_posix(),
            'sha256': sha256(path), 'bytes': path.stat().st_size,
            'history_shape': [size, 32, 2], 'future_shape': [size, 8, 2],
            'history_end_min_s': int(times[:size].min()), 'history_end_max_s': int(times[:size].max()),
            'sample_policy': 'Same vehicle; 40 consecutive finite one-second XY samples; no cross-split sample'})

    with TemporaryDirectory(prefix='.informer-', dir=manifest_path.parent) as directory:
        staging = Path(directory)
        next_time = observation_start
        with trajectory.open(encoding='utf-8-sig', newline='') as stream, counts.open(encoding='utf-8-sig', newline='') as counter:
            reader = csv.DictReader(stream)
            for count_row in csv.DictReader(counter):
                time = int(count_row['time'])
                if time < observation_start:
                    continue
                if time > windows[-1]['end_time_s']:
                    break
                if time != next_time:
                    raise ValueError(f'Nonconsecutive vehicle count time: expected {next_time}, got {time}')
                next_time += 1
                index = (None if time < windows[0]['start_time_s'] else int(time > windows[0]['end_time_s']))
                if index is not None and index != current_index:
                    if buffers is not None:
                        finish(windows[current_index], buffers)
                        del buffers
                    current_index = index
                    split = windows[index]
                    maximum = split['statistics']['vehicle_time_rows']
                    # 用实际行数给出内存上界，避免建立大量小样本对象或大型临时数据文件。
                    buffers = [np.empty((maximum, 32, 2), np.float32),
                               np.empty((maximum, 8, 2), np.float32),
                               np.empty(maximum, np.int64), [], 0, 0]
                    histories = {}
                present = set()
                active = int(count_row['active_vehicle_count'])
                if active < 0:
                    raise ValueError(f'Negative active vehicle count at {time}')
                for _ in range(active):
                    row = next(reader, None)
                    if row is None or float(row['time']) != time or row['vehicle_id'] in present:
                        raise ValueError('Trajectory/count alignment or vehicle-ID uniqueness failed')
                    vehicle = row['vehicle_id']
                    present.add(vehicle)
                    if index is None:
                        continue
                    rows_checked[index] += 1
                    if rows_checked[index] > windows[index]['statistics']['vehicle_time_rows']:
                        raise ValueError(f"Prepared source row count exceeds split {windows[index]['id']}")
                    try:
                        point = (float(row['x_model2']), float(row['y_model2']))
                        if not all(math.isfinite(x) for x in point):
                            raise ValueError('Nonfinite XY')
                    except (ValueError, TypeError):
                        buffers[5] += 1
                        histories.pop(vehicle, None)
                        continue
                    if windows[index]['role'] == 'train':
                        training_sum += point
                        training_square_sum += np.square(point)
                        training_count += 1
                    history = histories.get(vehicle)
                    if history is None or history[-1][0] != time-1:
                        history = deque(maxlen=40)
                        histories[vehicle] = history
                    history.append((time, point))
                    if len(history) == 40:
                        points = np.asarray([p for _, p in history], dtype=np.float32)
                        sample = buffers[4]
                        buffers[0][sample] = points[:32]
                        buffers[1][sample] = points[32:]
                        buffers[2][sample] = time-8
                        buffers[3].append(vehicle)
                        buffers[4] += 1
                histories = {v: h for v, h in histories.items() if v in present}
        if next_time != windows[-1]['end_time_s']+1 or current_index != 1:
            raise ValueError('Vehicle counts do not cover both preparation windows')
        finish(windows[current_index], buffers)
        del buffers
        if training_count == 0:
            raise ValueError('No valid training coordinates')
        mean = training_sum / training_count
        scale = np.sqrt(np.maximum(training_square_sum/training_count-mean*mean, 0.))
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Training coordinate standard deviations must be positive')
        identity = {'dataset_id': manifest['dataset_id'], 'source_files_sha256': manifest['source_files_sha256'],
                    'training_split_ids': [s['id'] for s in windows if s['role'] == 'train'],
                    'rule': 'Population mean/std over unique finite training vehicle-time XY rows; no window-duplication weighting'}
        statistics_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        stats = dict(identity, scene_id=manifest['scene_id'], coordinate_frame='model2_xy_m',
                     history_length=32, label_length=16, prediction_length=8, sample_interval_s=1,
                     training_statistics_id=statistics_id, mean_xy_m=mean.tolist(), scale_xy_m=scale.tolist(),
                     finite_training_vehicle_time_count=training_count,
                     status='training_statistics_only_no_trained_weights')
        statistics_path = staging / 'training_xy_statistics.json'
        statistics_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if rows_checked != [s['statistics']['vehicle_time_rows'] for s in windows]:
            raise ValueError('Prepared source row count mismatch')
        for path, digest in expected.items():
            if sha256(path) != digest:
                raise ValueError(f'Source changed during preparation: {path}')
        preparation = {'status': 'raw_supervised_arrays_and_frozen_XY_statistics_only',
                       'arrays': summaries, 'statistics_path': (destination/statistics_path.name).relative_to(root).as_posix(),
                       'statistics_sha256': sha256(statistics_path), 'training_statistics_id': statistics_id,
                       'source_rows_checked': sum(rows_checked), 'network_training_executed': False,
                       'label_caveat': 'Complete-future-window selection is offline supervision only; no future activity mask is supplied to online prediction'}
        manifest['informer_preparation'] = preparation
        publish_preparation(manifest_path, original_manifest, manifest, staging, destination)
        return preparation


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare declared Informer data without training')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.project_root, args.manifest), ensure_ascii=False, indent=2))
    return 0
