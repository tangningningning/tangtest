"""MAPPO 完整批次边界的保存和恢复。"""

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch


@dataclass
class TrainingProgress:
    completed_episodes: int = 0
    ppo_updates: int = 0
    selection_count: int = 0
    best_score: float | None = None
    stale_evaluations: int = 0
    best_candidate: dict | None = None
    trained: bool = False
    training_split_ids: list = field(default_factory=list)
    stage: str = 'between_batches'


def training_identity(settings, source_files, rollout_workers):
    root = settings['root']
    return {
        'inputs': {path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path): digest
                   for path, digest in settings['input_fingerprints'].items()},
        'code': {key: item['sha256'] for key, item in source_files.items() if key.startswith('code:')},
        'jobs': settings['jobs'],
        'selection_jobs': settings['selection_jobs'],
        'batch_size': settings['documents']['cache']['complete_episodes_per_batch'],
        'schedule': vars(settings['training_schedule']),
        'runtime': {'numpy': np.__version__, 'torch': str(torch.__version__),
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
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=path.stem+'-', suffix='.pending', delete=False) as stream:
            pending = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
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


def _verify_diagnostic_migration(path, payload, identity, compatibility):
    """一次性核对列明的旧检查点与诊断改动，未列字段逐项保持严格一致。"""
    original = payload['identity']
    snapshot = json.loads((path.parent/'configuration_snapshot.json').read_text(encoding='utf-8'))
    previous_code = {key: val['sha256'] for key,val in snapshot['source_files'].items() if key.startswith('code:')}
    if (compatibility['kind'] != 'model2_mappo_checkpoint_diagnostic_migration'
            or payload['schema_version'] != compatibility.get('source_schema_version',1)
            or path.parent.name != compatibility['source_run_id']
            or snapshot['experiment_version']['git']['commit'] != compatibility['source_git_commit']
            or payload['log_boundary']['run_id'] != path.parent.name
            or payload['progress']['completed_episodes'] != compatibility['source_completed_episodes']
            or payload['policy_fingerprint'] != compatibility['source_policy_fingerprint']
            or previous_code != original['code']):
        raise ValueError('旧检查点、原始日志与已审核的迁移范围不一致')
    runtime = dict(original['runtime'], rollout_workers=snapshot['rollout_workers'],
                   ppo_epochs=snapshot['configurations']['cache']['ppo']['epochs'])
    if runtime != identity['runtime'] or original['batch_size'] != snapshot['configurations']['cache']['complete_episodes_per_batch']:
        raise ValueError('检查点运行环境与原始 Worker、Torch 线程或 PPO 批次设置不一致')
    code = dict(original['code'])
    for key, entry in compatibility['code_changes'].items():
        if (code.get(key) != entry['before'] or identity['code'].get(key) != entry['after']
                or not entry['reason']):
            raise ValueError(f'迁移代码未通过逐文件绑定 {key}')
        code[key] = entry['after']
    migrated_identity = dict(original, code=code, runtime=runtime)
    if migrated_identity != identity:
        raise ValueError('迁移范围外的训练身份不匹配: ' + _identity_differences(migrated_identity, identity))


def restore_training_checkpoint(path, identity, trainer, *, compatibility=None):
    """严格核对冻结输入与边界账目，然后还原网络、优化器及随机状态。"""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('kind') != 'model2_mappo_training_boundary':
        raise ValueError('Unsupported training checkpoint kind')
    if compatibility is not None and payload.get('schema_version') in (1,2):
        _verify_diagnostic_migration(path, payload, identity, compatibility)
    elif payload.get('schema_version') != 2:
        raise ValueError('Unsupported training checkpoint schema version')
    elif payload.get('identity') != identity:
        raise ValueError('Training checkpoint identity mismatch: ' + _identity_differences(payload.get('identity'), identity))
    progress = TrainingProgress(**payload['progress'])
    size, count = identity['batch_size'], len(identity['jobs'])
    interval = identity['schedule']['evaluation_interval_episodes']
    patience = identity['schedule']['early_stopping_patience']
    completed = progress.completed_episodes
    if (type(completed) is not int or not 0 <= completed <= count or completed % size
            or type(progress.ppo_updates) is not int or not 0 <= progress.ppo_updates <= completed // size
            or progress.selection_count != completed // interval
            or not 0 <= progress.stale_evaluations <= max(0, progress.selection_count-1)
            or (progress.best_score is None) != (progress.selection_count == 0)
            or (progress.best_score is not None and not math.isfinite(progress.best_score))):
        raise ValueError('Invalid completed batch or model selection in training checkpoint')
    expected_stage = ('early_stopped' if progress.stale_evaluations >= patience else
                      'completed' if completed == count else 'between_batches')
    if progress.stage != expected_stage:
        raise ValueError('Training checkpoint stage does not match settled progress')
    candidate = progress.best_candidate
    if candidate is not None:
        metadata = candidate['policy']['metadata']
        selection = metadata['selection']
        scored_at = selection['training_episodes']
        if (metadata.get('trained') is not True or not progress.trained or not 0 < scored_at <= completed
                or scored_at % interval or not math.isfinite(selection['mean_utility_per_slot'])
                or selection['mean_utility_per_slot'] > progress.best_score):
            raise ValueError('Invalid best policy provenance in training checkpoint')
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
