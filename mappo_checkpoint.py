"""MAPPO 完整批次边界的保存和恢复。"""

from dataclasses import dataclass, field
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


def training_identity(settings, source_files):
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
                    'torch_cpu_threads': torch.get_num_threads()},
    }


def _random_state():
    kind, keys, cursor, has_gauss, cached = np.random.get_state()
    return {'python': random.getstate(), 'numpy': (kind, keys.tolist(), cursor, has_gauss, cached),
            'torch_cpu': torch.get_rng_state(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def save_training_checkpoint(path, identity, trainer, progress, *, log_boundary=None):
    """先持久化同目录临时文件，再原子替换前一完整边界。"""
    payload = {
        'schema_version': 1, 'kind': 'model2_mappo_training_boundary', 'identity': identity,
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


def restore_training_checkpoint(path, identity, trainer):
    """严格核对冻结输入与边界账目，然后还原网络、优化器及随机状态。"""
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('kind') != 'model2_mappo_training_boundary' or payload.get('schema_version') != 1
            or payload.get('identity') != identity):
        raise ValueError('Training checkpoint differs from the current code, configuration, frozen jobs or runtime')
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
