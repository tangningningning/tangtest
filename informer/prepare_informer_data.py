"""Prepare aligned, chronological Grid3 Informer arrays without training."""
from collections import deque
from datetime import date
from pathlib import Path
import argparse
import hashlib
import json
import math
from zipfile import BadZipFile
from tempfile import TemporaryDirectory

import numpy as np

from core.project_configuration import DEFAULT_PROJECT_CONFIG, file_hash as sha256, read_project_config, resolved_path
from core.parameter_initialization import build_baseline_environment_kwargs
from preparation.prepare_task_arrivals import grid3_inputs
from simulation.trajectory_replay import GRID3_SECONDS, Grid3TrajectoryReplay


ROLES = ('train', 'validate', 'test')
HISTORY, LABEL, PREDICTION = 32, 16, 8
DATA_DIRECTORY = Path('data/model2_preparation/grid3_10h/informer')
MANIFEST = 'preparation_manifest.json'
STATISTICS = 'training_xy_statistics.json'
STATUS = 'raw_supervised_arrays_and_frozen_XY_statistics_only'
ARTIFACT_FILES = {MANIFEST, STATISTICS, *(role+'.npz' for role in ROLES)}


def statistics_identity(basis):
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()


def verify_preparation(root, config, inputs, scene):
    """Verify one Grid3 artifact bundle and return canonical paths and metadata."""
    folder = (root / DATA_DIRECTORY).resolve()
    if folder != root / DATA_DIRECTORY:
        raise ValueError('Grid3 Informer folder cannot redirect to a different directory')
    for key, name in (('training_statistics_path', STATISTICS),
                      ('offline_training_arrays_path', 'train.npz'),
                      ('preparation_manifest_path', MANIFEST)):
        if resolved_path(root, config[key]).resolve() != folder / name:
            raise ValueError('Informer paths must name the official Grid3 artifacts')
    present = {p.name for p in folder.iterdir()}
    if present != ARTIFACT_FILES:
        raise ValueError(f'Expected the five Informer files; missing={sorted(ARTIFACT_FILES-present)}, '
                         f'unexpected={sorted(present-ARTIFACT_FILES)}')
    if any(not p.is_file() or p.is_symlink() or p.resolve() != p for p in folder.iterdir()):
        raise ValueError('Grid3 Informer files must be ordinary files in the preparation folder')
    manifest = json.loads((folder / MANIFEST).read_text(encoding='utf-8-sig'))
    stats_path = folder / STATISTICS
    stats = json.loads(stats_path.read_text(encoding='utf-8-sig'))
    for document in (manifest, stats):
        if (document['dataset_id'] != inputs['dataset_id']
                or document['source_files_sha256'] != inputs['source_files_sha256']):
            raise ValueError('Informer preparation or statistics differ from frozen Grid3 inputs')
    if (manifest['schema_version'] != 1 or manifest['status'] != STATUS
            or manifest['statistics_sha256'] != sha256(stats_path)):
        raise ValueError('Informer preparation schema or statistics digest mismatch')
    arrays = manifest['arrays']
    if [item['role'] for item in arrays] != list(ROLES):
        raise ValueError('Expected chronological train, validate and test roles')
    next_start = 1
    for item in arrays:
        role = item['role']
        start, end, count = (item[key] for key in ('start_time_s', 'end_time_s', 'sample_count'))
        path = folder / (role+'.npz')
        if (any(type(value) is not int for value in (start, end, count))
                or start != next_start or end-start+1 < HISTORY+PREDICTION or count < 1
                or item['split_id'] != 'informer_'+role
                or item['path'] != (DATA_DIRECTORY / path.name).as_posix()):
            raise ValueError(f'Invalid Informer {role} range, count or path')
        if sha256(path) != item['sha256']:
            raise ValueError(f'Informer {role} SHA256 mismatch')
        next_start = end + 1
    if next_start != GRID3_SECONDS+1:
        raise ValueError('Informer partitions must cover the frozen ten-hour source range')
    training = arrays[0]
    basis = dict(dataset_id=inputs['dataset_id'], source_files_sha256=inputs['source_files_sha256'],
                 training_split_ids=['informer_train'],
                 training_window=[training['start_time_s'], training['end_time_s']],
                 training_array_sha256=training['sha256'])
    expected = dict(**basis, training_statistics_id=statistics_identity(basis),
                    scene_id=scene, coordinate_frame='model2_xy_m', history_length=HISTORY,
                    label_length=LABEL, prediction_length=PREDICTION, sample_interval_s=1)
    if (any(stats.get(key) != value for key, value in expected.items())
            or manifest['training_statistics_id'] != expected['training_statistics_id']
            or type(stats['finite_training_vehicle_time_count']) is not int
            or stats['finite_training_vehicle_time_count'] < 1
            or any(len(stats[key]) != 2 or not all(math.isfinite(x) for x in stats[key])
                   for key in ('mean_xy_m', 'scale_xy_m'))
            or min(stats['scale_xy_m']) <= 0):
        raise ValueError('Informer normalization is not bound to the training-only Grid3 provenance')
    return manifest, stats, stats_path


def read_arrays(path, split, calendar):
    """Read one entire NPZ once, verifying shared sample and clock axes."""
    with np.load(path, allow_pickle=False) as source:
        history = source['history_xy_m']
        future = source['future_xy_m']
        anchors = source['history_end_source_time_s']
        vehicles = source['vehicle_ids']
        seconds = source['time_feature_source_seconds']
        marks = source['time_features']
    n = split['sample_count']
    start, end = split['start_time_s'], split['end_time_s']
    if (history.shape != (n, HISTORY, 2) or future.shape != (n, PREDICTION, 2)
            or not np.isfinite(history).all() or not np.isfinite(future).all()
            or anchors.shape != (n,) or not np.issubdtype(anchors.dtype, np.integer)
            or not (anchors >= start+HISTORY-1).all() or not (anchors <= end-PREDICTION).all()
            or (anchors[1:] < anchors[:-1]).any()
            or vehicles.shape != (n,) or vehicles.dtype.kind != 'U' or (vehicles == '').any()
            or not np.array_equal(seconds, np.arange(start, end+1))
            or not np.array_equal(marks, time_features(seconds, calendar))):
        raise ValueError(f"Informer {split['role']} samples do not align with the declared split")
    return history, future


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
    destination = root / DATA_DIRECTORY
    if (destination.resolve() != destination
            or any(resolved_path(root, informer[key]).resolve() != destination / name for key, name in
                   (('training_statistics_path', STATISTICS), ('offline_training_arrays_path', 'train.npz'),
                    ('preparation_manifest_path', MANIFEST)))):
        raise ValueError('Informer paths must name the matching files in the official Grid3 directory')
    calendar = inputs['metadata']['calendar_origin']
    scene = project['network']['scenario_name']+'/'+project['model2_baseline']['traffic_name']
    reuse_failure = None
    if destination.exists():
        try:
            existing, _, _ = verify_preparation(root, informer, inputs, scene)
            for item in existing['arrays']:
                read_arrays(root / item['path'], item, calendar)
            return {**existing, 'preparation_action': 'reused_verified_artifacts'}
        except (ValueError, OSError, KeyError, TypeError, BadZipFile) as error:
            if not destination.is_dir() or any(
                    path.name not in ARTIFACT_FILES or not path.is_file()
                    or path.is_symlink() or path.resolve() != path for path in destination.iterdir()):
                raise ValueError(f'Cannot replace unrelated files in {destination}: {error}') from error
            reuse_failure = str(error)
    counts = np.zeros(GRID3_SECONDS, dtype=np.int64)
    reader = Grid3TrajectoryReplay(root, topology)
    try:
        for anchor, _, _ in sample_windows(reader, 1, GRID3_SECONDS):
            counts[anchor+PREDICTION-1] += 1
    finally:
        reader.close()
    first, second = chronological_boundaries(counts)
    bounds = ((1, first), (first+1, second), (second+1, GRID3_SECONDS))
    identity = dict(dataset_id=inputs['dataset_id'], source_files_sha256=inputs['source_files_sha256'])
    manifest = dict(**identity, schema_version=1, status=STATUS,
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
        basis = dict(**identity, training_split_ids=['informer_train'], training_window=list(bounds[0]),
                     training_array_sha256=manifest['arrays'][0]['sha256'])
        statistics_id = statistics_identity(basis)
        stats = dict(**basis, training_statistics_id=statistics_id, scene_id=scene, coordinate_frame='model2_xy_m',
                     history_length=32, label_length=16, prediction_length=8, sample_interval_s=1,
                     mean_xy_m=mean.tolist(), scale_xy_m=scale.tolist(), finite_training_vehicle_time_count=observations,
                     status='training_statistics_only_no_trained_weights')
        path = staging/STATISTICS
        path.write_text(json.dumps(stats, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        manifest.update(statistics_sha256=sha256(path), training_statistics_id=statistics_id,
                        dropped_boundary_windows=int(counts.sum())-sum(item['sample_count'] for item in manifest['arrays']))
        (staging/MANIFEST).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        if any(sha256(path) != digest for path, digest in inputs['fingerprints'].items()):
            raise ValueError('Grid3 data changed during Informer preparation')
        if reuse_failure is None:
            staging.rename(destination)
        else:
            # Only replace the five files owned by this stage, with the manifest last.
            if any(path.name not in ARTIFACT_FILES or not path.is_file()
                   or path.resolve() != path for path in destination.iterdir()):
                raise ValueError('Informer directory contents changed during preparation')
            for name in sorted(ARTIFACT_FILES - {MANIFEST}) + [MANIFEST]:
                (staging / name).replace(destination / name)
    return {**manifest, 'preparation_action': 'generated', 'replaced_invalid_reason': reuse_failure}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare Grid3 Informer arrays without training')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.project_root, args.config), ensure_ascii=False, indent=2))
    return 0
