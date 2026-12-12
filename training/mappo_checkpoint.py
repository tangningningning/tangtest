"""MAPPO 完整批次边界的保存和恢复。"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import random
import sys
import sysconfig
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from training.batch_results import ATOMIC_BATCH_LAYOUT, checkpoint_commit, result_jsonl, run_snapshot, selected_checkpoint


def training_source_paths(root):
    """复用训练快照与检查点的源码范围。"""
    files = (
        'simulation_runner.py', 'core/system_configuration.py',
        'experiments/artifacts.py', 'experiments/episode.py', 'experiments/execution.py',
        'experiments/system.py', 'experiments/training.py',
        'experiments/joint_slot.py',
        'core/geometry.py', 'core/prediction.py', 'core/task_records.py', 'core/run_diagnostics.py',
        'simulation/trajectory_replay.py', 'simulation/cache_manager.py',
        'simulation/simulation_environment.py', 'training/cache_lstm_mappo.py',
        'training/cache_mappo_training.py', 'training/mappo_checkpoint.py',
        'training/mappo_monitoring.py', 'training/training_rollout_workers.py', 'training/batch_results.py',
        'optimization/offloading_ga.py', 'optimization/offloading_inputs.py', 'optimization/cpu_kkt.py', 'optimization/cloud_kkt.py',
        'network/communication_model.py', 'simulation/task_generation.py',
        'uav/uav_mobility_controller.py', 'uav/uav_target_optimizer.py',
        'uav/uav_candidate_screening.py', 'uav/uav_predictive_greedy.py',
        'uav/uav_screening_proxy.py', 'informer/informer_predictor.py',
        'network/network_topology.py', 'simulation/rsu_service_popularity.py',
        'core/parameter_initialization.py', 'preparation/prepare_task_arrivals.py',
        'core/project_configuration.py', 'optimization/solve_snapshot.py',
        'simulation/request_prewarm.py', 'network/urban_propagation.py', 'network/urban_adaptation.py',
        'tools/plot_training_results.py',
    )
    sources = {'code:' + Path(name).name: root / name for name in files}
    for package in sorted({Path(name).parent for name in files if '/' in name}):
        initializer = package / '__init__.py'
        sources['code:' + initializer.as_posix()] = root / initializer
    return sources


def runtime_environment():
    """记录当前解释器、Conda 发布包及 pip 安装清单的可比较身份。"""
    conda_packages = []
    for path in (Path(sys.prefix) / 'conda-meta').glob('*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        conda_packages.append({key: record.get(key) for key in
                               ('name', 'version', 'build', 'subdir', 'fn', 'sha256')})
    pip_packages = []
    for package in distributions():
        if (package.read_text('INSTALLER') or '').strip() != 'pip':
            continue
        record = package.read_text('RECORD')
        pip_packages.append({'name': package.metadata['Name'], 'version': package.version,
                             'record_sha256': sha256(record.encode('utf-8')).hexdigest() if record else None})
    return {'python_version': sys.version.split()[0], 'implementation': sys.implementation.name,
            'abi': sys.implementation.cache_tag, 'platform': sysconfig.get_platform(),
            'conda_packages': sorted(conda_packages, key=lambda item: item['name']),
            'pip_packages': sorted(pip_packages, key=lambda item: (item['name'].lower(), item['version'],
                                                                  item['record_sha256'] or ''))}


def runtime_environment_sha256(environment):
    return sha256(json.dumps(environment, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


@dataclass
class TrainingProgress:
    completed_episodes: int = 0
    ppo_updates: int = 0
    trained: bool = False
    training_split_ids: list = field(default_factory=list)
    stage: str = 'between_batches'


def _training_configuration(documents):
    """只忽略冻结配置中已经废弃的选模调度字段。"""
    result = deepcopy(documents)
    result['system']['execution']['episodes_by_mode'].pop('selection', None)
    result['cache'].pop('training_schedule', None)
    return result


def training_identity(settings, source_files, rollout_workers):
    root = settings['root']
    return {
        'inputs': {path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path): digest
                   for path, digest in settings['input_fingerprints'].items()},
        'code': {key: item['sha256'] for key, item in source_files.items() if key.startswith('code:')},
        'jobs': settings['jobs'],
        'selection_jobs': settings['selection_jobs'],
        'batch_size': settings['documents']['cache']['complete_episodes_per_batch'],
        'checkpoint_interval_episodes': settings['documents']['cache']['checkpoint_interval_episodes'],
        'selection_interval_episodes': settings['documents']['cache']['selection_interval_episodes'],
        'schedule': vars(settings['training_schedule']),
        'model_configuration': _training_configuration(settings['documents']),
        'runtime': {'numpy': np.__version__, 'torch': str(torch.__version__),
                    'environment_sha256': runtime_environment_sha256(runtime_environment()),
                    'torch_cpu_threads': torch.get_num_threads(), 'rollout_workers': rollout_workers,
                    'ppo_epochs': settings['ppo'].epochs},
    }


def _random_state():
    kind, keys, cursor, has_gauss, cached = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (kind, keys.tolist(), cursor, has_gauss, cached),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def save_training_checkpoint(path, identity, trainer, progress, *, log_boundary=None):
    """先持久化同目录临时文件，再原子替换前一完整边界。"""
    payload = {
        'schema_version': 2, 'kind': 'model2_mappo_training_boundary', 'identity': identity,
        'progress': vars(progress),
        'networks': trainer.networks.state_dict(), 'policy_fingerprint': trainer.networks.fingerprint(),
        'actor_optimizers': {node: opt.state_dict() for node, opt in trainer.actor_optimizers.items()},
        'critic_optimizer': trainer.critic_optimizer.state_dict(),
        'random_state': _random_state(), 'log_boundary': log_boundary,
    }
    _atomic_save(path, payload)


def _atomic_save(path, payload, verify=None):
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=path.stem+'-', suffix='.pending', delete=False) as stream:
            pending = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if verify is not None:
            verify(torch.load(pending, map_location='cpu', weights_only=True))
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _identity_differences(saved, current):
    if not isinstance(saved, Mapping):
        return 'missing or invalid checkpoint identity'
    mismatches = []
    for field in ('code', 'inputs'):
        before, after = saved.get(field), current[field]
        if not isinstance(before, Mapping):
            mismatches.append(f'{field}: missing or invalid mapping')
            continue
        for name in sorted(before.keys() | after.keys()):
            label = name if field == 'code' else f'inputs/{name}'
            if name not in before:
                mismatches.append(f'{label} (missing in checkpoint)')
            elif name not in after:
                mismatches.append(f'{label} (absent from current run)')
            elif before[name] != after[name]:
                mismatches.append(f'{label} (SHA256 differs)')
    mismatches.extend(key for key in sorted(saved.keys() | current.keys())
                      if key not in ('code', 'inputs') and saved.get(key) != current.get(key))
    return ', '.join(mismatches) or 'identity keys differ'


def restore_training_checkpoint(path, identity, trainer):
    """严格核对冻结输入与边界账目，然后还原网络、优化器及随机状态。"""
    path = selected_checkpoint(path)
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('kind') != 'model2_mappo_training_boundary':
        raise ValueError('Unsupported training checkpoint kind')
    boundary = payload.get('log_boundary') or {}
    if boundary.get('result_layout') == ATOMIC_BATCH_LAYOUT:
        commit = checkpoint_commit(path)
        if (commit['run_id'] != boundary.get('run_id')
                or commit['batch_id'] != boundary.get('batch_id')
                or commit['policy_fingerprint'] != payload['policy_fingerprint']
                or any(commit[key] != payload['progress'][key]
                       for key in ('completed_episodes', 'ppo_updates', 'stage'))):
            raise ValueError('Training checkpoint does not match its committed batch')
    elif run_snapshot(path.parent).get('mode') == 'train' and payload['progress']['completed_episodes']:
        end = list(result_jsonl(path.parent / 'training_boundaries.jsonl'))
        if not end or any(end[-1].get(key) != payload['progress'][key]
                          for key in ('completed_episodes', 'ppo_updates', 'stage')):
            raise ValueError('Legacy training checkpoint is ahead of its recorded complete boundary')
    if payload.get('schema_version') != 2:
        raise ValueError('Unsupported training checkpoint schema version')
    saved_identity = payload.get('identity')
    if saved_identity != identity:
        # 历史身份允许已删除的选模配置与编排源码不同，其余冻结输入及算法源码必须相同。
        saved_jobs = saved_identity.get('jobs') if isinstance(saved_identity, Mapping) else None
        current_jobs = identity['jobs']
        runtime = ('numpy', 'torch', 'environment_sha256', 'torch_cpu_threads',
                   'rollout_workers', 'ppo_epochs')
        run = path.parent.parent.parent if boundary.get('result_layout') == ATOMIC_BATCH_LAYOUT else path.parent
        old_configuration = run_snapshot(run).get('configurations')
        old_inputs = saved_identity.get('inputs') if isinstance(saved_identity, Mapping) else None
        old_code = saved_identity.get('code') if isinstance(saved_identity, Mapping) else None
        cleanup_sources = {'code:simulation_runner.py', 'code:system_configuration.py',
                           'code:training.py', 'code:mappo_checkpoint.py',
                           'code:batch_results.py', 'code:plot_training_results.py'}
        source_keys = (old_code.keys() | identity['code'].keys()) if isinstance(old_code, Mapping) else ()
        input_keys = (old_inputs.keys() | identity['inputs'].keys()) if isinstance(old_inputs, Mapping) else ()
        if (not isinstance(saved_identity, Mapping)
                or not isinstance(saved_jobs, list) or not saved_jobs
                or saved_jobs != current_jobs[:len(saved_jobs)]
                or len(saved_jobs) > len(current_jobs)
                or saved_identity.get('batch_size') != identity['batch_size']
                or not isinstance(saved_identity.get('schedule'), Mapping)
                or type(saved_identity['schedule'].get('max_episodes')) is not int
                or not len(saved_jobs) <= saved_identity['schedule']['max_episodes'] <= identity['schedule']['max_episodes']
                or not isinstance(saved_identity.get('runtime'), Mapping)
                or any(saved_identity['runtime'].get(key) != identity['runtime'][key] for key in runtime)
                or not isinstance(old_configuration, Mapping)
                or _training_configuration(old_configuration) != identity['model_configuration']
                or not isinstance(old_inputs, Mapping)
                or any(old_inputs.get(key) != identity['inputs'].get(key) for key in input_keys
                       if key != 'config/project_config.json')
                or not isinstance(old_code, Mapping)
                or any(old_code.get(key) != identity['code'].get(key) for key in source_keys
                       if key not in cleanup_sources)):
            raise ValueError('Training checkpoint identity mismatch: '
                             + _identity_differences(saved_identity, identity))
    saved_progress = payload['progress']
    progress = TrainingProgress(**{key: saved_progress[key] for key in vars(TrainingProgress())})
    size, count = identity['batch_size'], len(identity['jobs'])
    completed = progress.completed_episodes
    if (type(completed) is not int or not 0 <= completed <= count or completed % size
            or type(progress.ppo_updates) is not int or not 0 <= progress.ppo_updates <= (completed + size - 1) // size):
        raise ValueError('Invalid completed batch progress in training checkpoint')
    expected_stage = 'completed' if completed == count else 'between_batches'
    old_complete_prefix = (progress.stage == 'completed'
                           and len(saved_identity['jobs']) == completed < count)
    if progress.stage != expected_stage and not old_complete_prefix:
        raise ValueError('Training checkpoint stage does not match settled progress')
    progress.stage = expected_stage
    if set(payload['actor_optimizers']) != set(trainer.actor_optimizers):
        raise ValueError('Training checkpoint actor optimizers do not match network nodes')
    trainer.networks.load_state_dict(payload['networks'], strict=True)
    if trainer.networks.fingerprint() != payload['policy_fingerprint']:
        raise ValueError('Training checkpoint weight fingerprint mismatch')
    for node, optimizer in trainer.actor_optimizers.items():
        optimizer.load_state_dict(payload['actor_optimizers'][node])
    trainer.critic_optimizer.load_state_dict(payload['critic_optimizer'])
    rng = payload['random_state']
    if rng['torch_cuda'] and len(rng['torch_cuda']) != torch.cuda.device_count():
        raise ValueError('Training checkpoint CUDA random state requires matching devices')
    kind, keys, cursor, has_gauss, cached = rng['numpy']
    random.setstate(rng['python'])
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), cursor, has_gauss, cached))
    torch.set_rng_state(rng['torch_cpu'])
    if rng['torch_cuda']:
        torch.cuda.set_rng_state_all(rng['torch_cuda'])
    return progress
