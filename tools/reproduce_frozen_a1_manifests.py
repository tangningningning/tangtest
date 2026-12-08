"""在临时目录从冻结 A1 输入重建并核对划分和回合计划。"""

import csv
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from informer.prepare_informer_data import prepare, sha256


SOURCE = Path('data/sumo/scenario_A_3x3/traffic/A1_10h')
SPLIT = Path('data/model2_preparation/A1_10h_stage6/split_manifest.json')
PLAN = Path('results/model2/A1_10h/mappo/episode_plan.json')
TRAJECTORY = SOURCE / 'trajectories/vehicle_trajectories_10h.csv'
COUNTS = SOURCE / 'statistics/vehicle_count_per_second.csv'
METADATA = SOURCE / 'run_metadata.json'
WINDOWS = (
    ('train_6h', 'train', 601, 22200),
    ('development_1h', 'development', 22201, 25800),
    ('calibration_1h', 'calibration', 25801, 29400),
    ('evaluate_2h', 'evaluate', 29401, 36600),
)
EPISODE_SECONDS = 60


def json_bytes(document):
    return (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def original_split(root):
    """复用 2026-12-01 记录的连续时间分区和实际计数。"""
    hashes = {'trajectory': sha256(root / TRAJECTORY), 'vehicle_count': sha256(root / COUNTS)}
    with (root / COUNTS).open(encoding='utf-8-sig', newline='') as stream:
        counts = {int(row['time']): int(row['active_vehicle_count']) for row in csv.DictReader(stream)}
    splits = []
    for split_id, role, start, end in WINDOWS:
        values = [counts[time] for time in range(start, end + 1)]
        splits.append(dict(id=split_id, role=role, start_time_s=start, end_time_s=end,
                           statistics=dict(slots=len(values), minimum_active_vehicles=min(values),
                                           maximum_active_vehicles=max(values),
                                           vehicle_time_rows=sum(values), empty_slots=values.count(0))))
    return dict(
        schema_version=1, dataset_id='A1_10h_development_candidate_' + hashes['trajectory'][:12],
        scene_id='scenario_A_3x3/A1_10h', source_directory=SOURCE.as_posix(),
        source_metadata_sha256=sha256(root / METADATA), source_files_sha256=hashes,
        source_status='development_candidate; formal_10h_ready_in_source_config=false',
        partition_nature='predeclared_chronological_baseline_design_not_optimized_on_evaluation',
        coordinate_frame='model2_xy_m', sample_interval_s=1, splits=splits,
        isolation_rules=[
            'No supervised input/target window crosses a split boundary',
            'XY normalization uses training rows only',
            'T0 calibration uses calibration_1h only after complete physical parameters exist',
            'No future activity masks enter online decisions',
            'Independent cache knapsack requires no vehicle sample',
        ],
        episode_plan_status='Partitions are declared; MAPPO complete-episode scheduling remains unconfigured; '
                            'no full partition is automatically scheduled for training',
    )


def episode_seed(master, phase, index, purpose):
    label = f'model2_mappo_episode_seed_v1:{master}:{phase}:{index}:{purpose}'
    return int.from_bytes(hashlib.sha256(label.encode('ascii')).digest()[:8], 'big') % (1 << 63)


def episode_jobs(master, phase, split, count):
    blocks, remainder = divmod(split['end_time_s'] - split['start_time_s'] + 1, EPISODE_SECONDS)
    if blocks < 1 or remainder:
        raise ValueError('The source split must contain whole 60-second blocks')
    sweeps, remaining = divmod(count, blocks)
    indices = list(range(blocks)) * sweeps
    indices.extend((2 * j + 1) * blocks // (2 * remaining) for j in range(remaining))
    jobs = []
    for index, block in enumerate(indices, 1):
        start = split['start_time_s'] + block * EPISODE_SECONDS
        jobs.append(dict(split_id=split['id'], window_time_s=[start, start + EPISODE_SECONDS - 1],
                         task_seed=episode_seed(master, phase, index, 'task'),
                         torch_seed=episode_seed(master, phase, index, 'torch')))
    return jobs


def original_plan(split_bytes, cache):
    """复用 2026-12-04 的回合算法及 12-07 的开发回放隔离变更。"""
    manifest = json.loads(split_bytes)
    splits = {split['id']: split for split in manifest['splits']}
    master = cache['torch_random_seed']
    batch = cache['complete_episodes_per_batch']
    schedule = cache['training_schedule']
    budget = schedule['max_episodes']
    planned = budget // batch * batch
    phases = dict(
        train=episode_jobs(master, 'train', splits['train_6h'], planned),
        selection=episode_jobs(master, 'selection', splits['development_1h'], schedule['evaluation_episodes']),
        evaluate=episode_jobs(master, 'evaluate', splits['evaluate_2h'], 20),
    )
    first_selection = phases['selection'][0]
    first_selection['history_start_time_s'] = first_selection['window_time_s'][0]
    return dict(schema_version=1, dataset_id=manifest['dataset_id'],
                split_manifest_sha256=hashlib.sha256(split_bytes).hexdigest(),
                master_seed=master, seed_derivation='model2_mappo_episode_seed_v1_sha256_u64_prefix_mod_2p63',
                window_slots=EPISODE_SECONDS, planned_training_episodes=planned,
                nominal_training_budget=budget, episodes_by_mode=phases)


def verify(root):
    project = json.loads((root / 'config/project_config.json').read_bytes())
    with TemporaryDirectory(prefix='a1-manifest-reproduction-') as directory:
        staged = Path(directory)
        for relative in (TRAJECTORY, COUNTS, METADATA):
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)

        split = staged / SPLIT
        split.parent.mkdir(parents=True)
        split.write_bytes(json_bytes(original_split(staged)))
        preparation = prepare(staged, SPLIT)
        # 现行制备器输出 LF。2026-12-01 的冻结清单保留 Windows CRLF。
        split_bytes = split.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        split.write_bytes(split_bytes)
        plan = original_plan(split_bytes, project['cache_mappo'])
        (staged / PLAN).parent.mkdir(parents=True)
        (staged / PLAN).write_bytes(json_bytes(plan))

        derived = [Path(item['path']) for item in preparation['arrays']]
        derived.append(Path(preparation['statistics_path']))
        digests = {}
        for relative in (SPLIT, PLAN, *derived):
            rebuilt = sha256(staged / relative)
            if rebuilt != sha256(root / relative):
                raise ValueError(f'Rebuilt bytes differ from the frozen file: {relative.as_posix()}')
            digests[relative.as_posix()] = rebuilt

    return dict(dataset_id=plan['dataset_id'], sha256=digests,
                episodes={key: len(jobs) for key, jobs in plan['episodes_by_mode'].items()})


if __name__ == '__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]), indent=2, ensure_ascii=False))
