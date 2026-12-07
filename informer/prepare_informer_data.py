"""从明确划分的A1轨迹准备Informer原始XY样本与训练集标准化统计，不训练模型。"""
from collections import deque
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math

import numpy as np


def sha256(path):
    """流式计算文件指纹，不把未来活动信息传给任何决策模块。"""
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def prepare(root, manifest_path):
    """每个监督样本的32个输入点和8个标签点都严格位于同一数据窗口内。"""
    root = Path(root).resolve()
    manifest_path = root / manifest_path
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    source = root / manifest['source_directory']
    trajectory = source / 'trajectories/vehicle_trajectories_10h.csv'
    counts = source / 'statistics/vehicle_count_per_second.csv'
    for name, path in (('trajectory', trajectory), ('vehicle_count', counts)):
        if sha256(path) != manifest['source_files_sha256'][name]:
            raise ValueError(f'Source fingerprint mismatch: {name}')
    windows = sorted((s for s in manifest['splits'] if s['role'] in ('train', 'development')),
                     key=lambda s: s['start_time_s'])
    if len(windows) != 2 or [s['role'] for s in windows] != ['train', 'development']:
        raise ValueError('Preparation requires one declared train window followed by one development window')
    destination = manifest_path.parent / 'informer'
    destination.mkdir(exist_ok=False)
    generated = []
    summaries = []
    training_sum = np.zeros(2, dtype=np.float64)
    training_square_sum = np.zeros(2, dtype=np.float64)
    training_count = 0
    current_index = -1
    buffers = None
    histories = {}
    rows_checked = 0

    def finish(split, buffers):
        """只保存已填充的样本，保留车辆ID和历史末端源时间。"""
        history, future, times, vehicles, size, invalid = buffers
        path = destination / (split['role']+'.npz')
        if size == 0:
            raise ValueError(f'No continuous complete prediction samples in {split["id"]}')
        np.savez_compressed(path, history_xy_m=history[:size], future_xy_m=future[:size],
                            history_end_source_time_s=times[:size], vehicle_ids=np.asarray(vehicles))
        generated.append(path)
        summaries.append({'split_id': split['id'], 'role': split['role'], 'sample_count': size,
            'invalid_coordinate_rows': invalid, 'path': path.relative_to(root).as_posix(),
            'sha256': sha256(path), 'bytes': path.stat().st_size,
            'history_shape': [size, 32, 2], 'future_shape': [size, 8, 2],
            'history_end_min_s': int(times[:size].min()), 'history_end_max_s': int(times[:size].max()),
            'sample_policy': 'Same vehicle; 40 consecutive finite one-second XY samples; no cross-split sample'})

    try:
        with trajectory.open(encoding='utf-8-sig', newline='') as stream, counts.open(encoding='utf-8-sig', newline='') as counter:
            reader = csv.DictReader(stream)
            for count_row in csv.DictReader(counter):
                time = int(count_row['time'])
                if time < windows[0]['start_time_s']:
                    continue
                if time > windows[-1]['end_time_s']:
                    break
                index = next((i for i, s in enumerate(windows) if s['start_time_s'] <= time <= s['end_time_s']), None)
                if index is None:
                    raise ValueError('Preparation windows must cover a contiguous training/development prefix')
                if index != current_index:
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
                for _ in range(int(count_row['active_vehicle_count'])):
                    row = next(reader)
                    if float(row['time']) != time or row['vehicle_id'] in present:
                        raise ValueError('Trajectory/count alignment or vehicle-ID uniqueness failed')
                    vehicle = row['vehicle_id']
                    present.add(vehicle)
                    rows_checked += 1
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
        if buffers is None:
            raise ValueError('No training observations were read')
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
        statistics_path = destination / 'training_xy_statistics.json'
        statistics_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        generated.append(statistics_path)
        if rows_checked != sum(s['statistics']['vehicle_time_rows'] for s in windows):
            raise ValueError('Prepared source row count mismatch')
        for name, path in (('trajectory', trajectory), ('vehicle_count', counts)):
            if sha256(path) != manifest['source_files_sha256'][name]:
                raise ValueError(f'Source changed during preparation: {name}')
        preparation = {'status': 'raw_supervised_arrays_and_frozen_XY_statistics_only',
                       'arrays': summaries, 'statistics_path': statistics_path.relative_to(root).as_posix(),
                       'statistics_sha256': sha256(statistics_path), 'training_statistics_id': statistics_id,
                       'source_rows_checked': rows_checked, 'network_training_executed': False,
                       'label_caveat': 'Complete-future-window selection is offline supervision only; no future activity mask is supplied to online prediction'}
        manifest['informer_preparation'] = preparation
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        return preparation
    except BaseException:
        # 只清理本次独占创建的制品目录，不触碰原轨迹或旧制品。
        for path in destination.iterdir():
            if path.is_file():
                path.unlink()
        destination.rmdir()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare declared Informer data without training')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.project_root, args.manifest), ensure_ascii=False, indent=2))
