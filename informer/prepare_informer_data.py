"""Prepare aligned, chronological Grid3 Informer arrays without training."""
from collections import deque
from datetime import date
from pathlib import Path
import argparse
import hashlib
import json
from tempfile import TemporaryDirectory

import numpy as np

from core.project_configuration import DEFAULT_PROJECT_CONFIG, file_hash as sha256, read_project_config, resolved_path
from core.parameter_initialization import build_baseline_environment_kwargs
from preparation.prepare_task_arrivals import grid3_inputs
from simulation.trajectory_replay import GRID3_SECONDS, Grid3TrajectoryReplay


ROLES = ('train', 'validate', 'test')
HISTORY, LABEL, PREDICTION = 32, 16, 8


def chronological_boundaries(counts):
    """Approximate the requested sample ratios, then drop all boundary-crossing windows."""
    totals = np.cumsum(counts)
    if totals[-1] < 3:
        raise ValueError('Not enough complete vehicle windows for Informer preparation')
    a, b = (int(np.searchsorted(totals, totals[-1] * fraction, side='left')) + 1
            for fraction in (.70, .80))
    if not HISTORY+PREDICTION <= a < b < len(counts):
        raise ValueError('Insufficient disjoint chronological sample windows')
    return (a, b)


def time_features(source_seconds, calendar_origin):
    """Clock features indexed by source second; known calendar information only."""
    t = np.asarray(source_seconds, dtype=np.int64)
    day = date.fromisoformat(calendar_origin).weekday()
    return (np.stack((t % 60 / 59, t // 60 % 60 / 59, t // 3600 % 24 / 23,
                      (day + t // 86400) % 7 / 6), axis=-1) - .5).astype(np.float32)


def sample_windows(reader, start, end, observe=None):
    """Yield complete samples; neither past nor future may cross the declared source window."""
    reader.seek_slot(start)
    histories = {}
    for source_second in range(start, end+1):
        time, active = reader.read_slot(source_second)
        current = {}
        for vehicle in active:
            vid, point = vehicle.vehicle_id, vehicle.position_xy_m
            if point is None:
                raise ValueError(f'Invalid XY for {vid} at {time}')
            if observe is not None:
                observe(point)
            history = histories.pop(vid, deque(maxlen=HISTORY+PREDICTION))
            history.append(point)
            current[vid] = history
            if len(history) == HISTORY+PREDICTION:
                yield time-PREDICTION, vid, history
        histories = current


def prepare(root, config_path=DEFAULT_PROJECT_CONFIG):
    root, project, _ = read_project_config(root, config_path)
    inputs = grid3_inputs(root)
    if project['runtime']['data']['dataset_id'] != inputs['dataset_id']:
        raise ValueError('Informer configuration does not match frozen Grid3 data')
    topology = build_baseline_environment_kwargs(root, baseline=project['model2_baseline'],
                                                   network=project['network'])['topology']
    informer = project['uav_control']['informer']
    if tuple(informer[key] for key in ('history_length', 'decoder_label_length', 'prediction_length')) != (32, 16, 8):
        raise ValueError('Informer preparation requires its frozen 32/16/8 model interface')
    destination = resolved_path(root, informer['preparation_manifest_path']).resolve().parent
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if not destination.is_relative_to(root/'data/model2_preparation/grid3_10h'):
        raise ValueError('Informer preparation must use the designated Grid3 output directory')
    if any(resolved_path(root, informer[key]).resolve() != destination / name for key, name in
           (('training_statistics_path', 'training_xy_statistics.json'), ('offline_training_arrays_path', 'train.npz'),
            ('preparation_manifest_path', 'preparation_manifest.json'))):
        raise ValueError('Informer paths must name the matching files in one preparation directory')
    counts = np.zeros(GRID3_SECONDS, dtype=np.int64)
    reader = Grid3TrajectoryReplay(root, topology)
    try:
        for anchor, _, _ in sample_windows(reader, 1, GRID3_SECONDS):
            counts[anchor+PREDICTION-1] += 1
    finally:
        reader.close()
    first, second = chronological_boundaries(counts)
    bounds = ((1, first), (first+1, second), (second+1, GRID3_SECONDS))
    calendar = inputs['metadata']['calendar_origin']
    identity = dict(dataset_id=inputs['dataset_id'], source_files_sha256=inputs['source_files_sha256'])
    manifest = dict(**identity, schema_version=1, status='raw_supervised_arrays_and_frozen_XY_statistics_only',
                    arrays=[], requested_sample_ratios=[.7, .1, .2], network_training_executed=False)
    total = np.zeros(2, dtype=np.float64)
    square = total.copy()
    observations = 0

    def observe(point):
        nonlocal observations
        total[:] += point
        square[:] += np.square(point)
        observations += 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.grid3-informer-', dir=destination.parent) as folder:
        staging = Path(folder)/'informer'
        staging.mkdir()
        for role, (start, end) in zip(ROLES, bounds):
            n = int(counts[start+HISTORY+PREDICTION-2:end].sum())
            if n < 1:
                raise ValueError(f'No complete windows for {role}')
            history = np.empty((n, HISTORY, 2), dtype=np.float32)
            future = np.empty((n, PREDICTION, 2), dtype=np.float32)
            anchors = np.empty(n, dtype=np.int64)
            ids = []
            reader = Grid3TrajectoryReplay(root, topology)
            try:
                for k, (anchor, vid, points) in enumerate(
                        sample_windows(reader, start, end, observe if role == 'train' else None)):
                    values = np.asarray(points, dtype=np.float32)
                    history[k] = values[:HISTORY]
                    future[k] = values[HISTORY:]
                    anchors[k] = anchor
                    ids.append(vid)
            finally:
                reader.close()
            if len(ids) != n:
                raise ValueError(f'{role} sample recount differs from the chronological selection')
            # Store clock features once per second; each sample's anchor indexes all three alignments.
            seconds = np.arange(start, end+1, dtype=np.int64)
            path = staging/(role+'.npz')
            np.savez_compressed(path, history_xy_m=history, future_xy_m=future, vehicle_ids=np.asarray(ids),
                                history_end_source_time_s=anchors, time_feature_source_seconds=seconds,
                                time_features=time_features(seconds, calendar))
            manifest['arrays'].append(dict(role=role, split_id='informer_'+role, start_time_s=start,
                end_time_s=end, sample_count=n, path=(destination/path.name).relative_to(root).as_posix(),
                sha256=sha256(path)))
        mean = total / observations
        scale = np.sqrt(np.maximum(square/observations-mean*mean, 0.))
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError('Training-coordinate scales must be positive and finite')
        scene = project['network']['scenario_name']+'/'+project['model2_baseline']['traffic_name']
        basis = dict(**identity, training_split_ids=['informer_train'], training_window=list(bounds[0]),
                     training_array_sha256=manifest['arrays'][0]['sha256'])
        statistics_id = hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()
        stats = dict(**basis, training_statistics_id=statistics_id, scene_id=scene, coordinate_frame='model2_xy_m',
                     history_length=32, label_length=16, prediction_length=8, sample_interval_s=1,
                     mean_xy_m=mean.tolist(), scale_xy_m=scale.tolist(), finite_training_vehicle_time_count=observations,
                     status='training_statistics_only_no_trained_weights')
        path = staging/'training_xy_statistics.json'
        path.write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        manifest.update(statistics_sha256=sha256(path), training_statistics_id=statistics_id,
                        dropped_boundary_windows=int(counts.sum())-sum(item['sample_count'] for item in manifest['arrays']))
        (staging/'preparation_manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if any(sha256(path) != digest for path, digest in inputs['fingerprints'].items()):
            raise ValueError('Grid3 data changed during Informer preparation')
        staging.rename(destination)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare Grid3 Informer arrays without training')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.project_root, args.config), ensure_ascii=False, indent=2))
    return 0
