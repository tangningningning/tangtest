"""Orchestrate complete TRAIN batches and recoverable checkpoints."""

from copy import deepcopy
import json
import math
from pathlib import Path
import random
from time import perf_counter
import uuid

import numpy as np
import torch

from core.project_configuration import file_hash
from core.run_diagnostics import failure_details, write_failure
from core.system_configuration import ConfigurationError, load_policy
from experiments.artifacts import ExperimentLog
from experiments.episode import EpisodeOutcome, run_complete_episode
from training.batch_results import ATOMIC_BATCH_LAYOUT, CHECKPOINT_NAME, COMMIT_NAME, batch_directory, publish_batch
from training.cache_lstm_mappo import CACHE_TRAINING_SEMANTICS
from training.cache_mappo_training import FrozenCollectionBatch
from training.mappo_checkpoint import (
    TrainingProgress, restore_training_checkpoint, save_training_checkpoint,
)
from training.mappo_monitoring import (
    print_episode, print_ppo, print_progress,
)


def collect_training_batch(system, jobs, log, batch_id, trainer, workers=None, *, episode_offset, episode_total,
                           previous_ppo_updates):
    """同一旧策略完整采集后才调用原PPO；任一中断使本批不更新。"""
    fingerprint = system.networks.fingerprint()
    episode_ids = [f'{batch_id}-episode-{i+1}' for i in range(len(jobs))]
    def report(index, summary, _motion_metrics):
        print_episode(episode_offset+index+1, episode_total, summary)

    if workers is None:
        batch = FrozenCollectionBatch(system.networks)
        outcomes = []
        for index, (job, episode_id) in enumerate(zip(jobs, episode_ids, strict=True)):
            if system.networks.fingerprint() != fingerprint:
                raise ValueError('Policy changed during frozen collection')
            torch.manual_seed(job['torch_seed'])
            try:
                components = system.new_episode(batch, job)
            except (Exception, KeyboardInterrupt) as error:
                diagnostic = failure_details(log, error, 'initialization', episode_id=episode_id,
                                             ppo_eligible=False)
                write_failure(log, error, diagnostic)
                if isinstance(error, KeyboardInterrupt):
                    raise
                try:
                    log.write('episodes', diagnostic)
                except BaseException as log_error:
                    error.add_note(f'Could not write interrupted training episode: {log_error!r}')
                outcomes.append(EpisodeOutcome(episode_id, 'interrupted', None, diagnostic))
                report(index, diagnostic, None)
                return outcomes, None, None
            outcome = run_complete_episode(components, log, episode_id)
            report(index, outcome.summary, outcome.motion_metrics)
            outcomes.append(outcome)
            if outcome.status != 'completed':
                return outcomes, None, None
    else:
        outcomes = workers.collect(system, jobs, episode_ids, log, batch_id, keep_record=True, on_episode=report)
        if any(outcome.status != 'completed' for outcome in outcomes):
            return outcomes, None, None
    if system.networks.fingerprint() != fingerprint:
        raise ValueError('Policy changed before collection completed')
    if not outcomes or any(o.record is None or not o.record.terminal for o in outcomes):
        raise ValueError('Only nonempty complete-episode batches can reach PPO')
    started = perf_counter()
    metrics = trainer.update([o.record for o in outcomes])
    metrics['ppo_update_count'] = previous_ppo_updates + int(not metrics['skipped'])
    ppo_seconds = perf_counter()-started
    updated_fingerprint = system.networks.fingerprint()
    log.write('training', {'batch_id': batch_id, 'episode_ids': [o.episode_id for o in outcomes],
                           'ppo_seconds': ppo_seconds, 'metrics': metrics,
                           'collection_policy_fingerprint': fingerprint,
                           'updated_policy_fingerprint': updated_fingerprint})
    return outcomes, metrics, updated_fingerprint


def _publish_policy(system, directory, progress, checkpoint_path, *, training_environment_sha256,
                    scope, subdirectory, filename, extra_metadata=None):
    """复用正式策略元数据、原子写入和严格加载校验。"""
    if not progress.trained:
        raise ConfigurationError('No PPO update was applied; cannot publish an untrained policy')
    p = system.settings
    if training_environment_sha256 != p['policy_identity']['training_environment_sha256']:
        raise ConfigurationError('Policy publication environment differs from the locked training identity')
    metadata = {'topology_id': p['topology_id'], 'model_family': 'model2_cache_lstm_mappo_gae_v2',
        'trained': True, 'training_semantics': CACHE_TRAINING_SEMANTICS, 'lambda_gae': p['ppo'].lambda_gae,
        'node_ids': list(system.networks.node_ids), 'uav_ids': list(system.networks.uav_ids),
        'network': vars(system.networks.parameters_config),
        'feature_statistics_id': p['documents']['system']['data']['feature_statistics_id'],
        'training_split_ids': sorted(progress.training_split_ids),
        'dataset_id': p['documents']['system']['data']['dataset_id'],
        'artifact_scope': scope, 'policy_fingerprint': system.networks.fingerprint(),
        'completed_episodes': progress.completed_episodes, 'ppo_updates': progress.ppo_updates,
        'batch_size': p['documents']['cache']['complete_episodes_per_batch'],
        'training_checkpoint': (str(checkpoint_path.relative_to(directory))
                                if checkpoint_path.is_relative_to(directory) else str(checkpoint_path)),
        'training_configuration_sha256': p['input_fingerprints'][p['paths']['project']]}
    metadata.update(p['policy_identity'])
    metadata.update(extra_metadata or {})
    checkpoint = {'metadata': metadata, 'state_dict': system.networks.state_dict()}
    final = Path(directory)/subdirectory
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    pending = final.with_suffix('.pending')
    pending.mkdir()
    path, sidecar = pending/filename, pending/'metadata.json'
    try:
        torch.save(checkpoint, path)
        with sidecar.open('x',encoding='utf-8') as stream:
            json.dump({'checkpoint_sha256': file_hash(path), 'metadata': metadata}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        data = p['documents']['system']['data']
        load_policy(deepcopy(system.networks), path, data['feature_statistics_id'], p['splits'], data['dataset_id'],
                    require_formal=True, policy_identity=p['policy_identity'],
                    expected_training_episodes=len(p['jobs']))
        pending.rename(final)
    except BaseException as error:
        for artifact in (path, sidecar, pending):
            try:
                if artifact == pending:
                    pending.rmdir()
                else:
                    artifact.unlink(missing_ok=True)
            except BaseException as cleanup_error:
                error.add_note(f'Could not remove failed policy publication artifact {artifact}: {cleanup_error!r}')
        raise
    return final/path.name


def publish_final_policy(system, directory, progress, checkpoint_path, *, training_environment_sha256):
    """从最后一个已提交 PPO 边界保存正式最终策略。"""
    if progress.stage != 'completed' or progress.completed_episodes != len(system.settings['jobs']):
        raise ConfigurationError('Final policy requires the completed frozen TRAIN plan')
    return _publish_policy(system, directory, progress, checkpoint_path,
                           training_environment_sha256=training_environment_sha256,
                           scope='formal_final', subdirectory='mappo_formal',
                           filename='cache_policy_final.pt')


def evaluate_fixed_selection(system, log, progress, checkpoint_path, *, training_environment_sha256,
                             previous_best=None):
    """固定 DEV 任务与确定性策略，仅以平均归一化时延选模。"""
    jobs = system.settings['selection_jobs']
    if not jobs or any(system.settings['splits'][job['split_id']]['role'] != 'development' for job in jobs):
        raise ConfigurationError('Fixed independent DEV selection jobs are required')
    directory = log.directory/'mappo_selection'/f'episode-{progress.completed_episodes:06d}-{uuid.uuid4().hex[:8]}'
    selection_log = ExperimentLog(directory, {'mode': 'selection', 'log_profile': 'evaluation',
        'policy_fingerprint': system.networks.fingerprint(), 'completed_training_episodes': progress.completed_episodes,
        'selection_jobs': jobs})
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(), torch.no_grad():
            batch = FrozenCollectionBatch(system.networks, deterministic=True)
            records = []
            for index, job in enumerate(jobs, 1):
                torch.manual_seed(job['torch_seed'])
                outcome = run_complete_episode(system.new_episode(batch, job, selection=True), selection_log,
                                               f'selection-episode-{index:02d}')
                if outcome.status != 'completed':
                    raise ConfigurationError(f'Fixed DEV episode {index} did not complete')
                records.append(outcome.summary)
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        selection_log.close()
    slots = sum(record['slots'] for record in records)
    tasks = sum(record['tasks_evaluated'] for record in records)
    if slots <= 0 or tasks <= 0:
        raise ConfigurationError('Fixed DEV selection has no completed slots or tasks')
    score = math.fsum(record['mean_normalized_delay']*record['slots'] for record in records)/slots
    if not math.isfinite(score):
        raise ConfigurationError('Fixed DEV normalized delay must be finite')
    metrics = {'mean_normalized_delay': score,
        'system_utility': math.fsum(record['cumulative_utility'] for record in records),
        'actual_cache_hit_rate': math.fsum(record['mean_actual_hit_rate']*record['slots'] for record in records)/slots,
        'cloud_task_ratio': sum(record['cloud_tasks'] for record in records)/tasks,
        'cache_configuration_changes': sum(record['cache_configuration_changes'] for record in records),
        'uav_movement_cost': math.fsum(record['mean_uav_movement_cost']*record['slots'] for record in records),
        'episodes': len(records), 'slots': slots, 'tasks': tasks}
    improved = previous_best is None or score < previous_best['score']
    best = previous_best
    if improved:
        policy = _publish_policy(system, log.directory, progress, checkpoint_path,
            training_environment_sha256=training_environment_sha256,
            scope='formal_best_dev',
            subdirectory=f'mappo_selection/best-episode-{progress.completed_episodes:06d}',
            filename='cache_policy_best.pt',
            extra_metadata={'selection_split_ids': sorted({job['split_id'] for job in jobs}),
                'selection_score': score, 'selection_metrics': metrics,
                'selection_completed_episodes': progress.completed_episodes,
                'selection_interval_episodes': system.settings['documents']['cache']['selection_interval_episodes']})
        best = {'score': score, 'policy': str(policy), 'completed_episodes': progress.completed_episodes,
                'metrics': metrics}
        pointer = log.directory/'mappo_selection'/'best.json'
        pending = pointer.with_suffix('.pending')
        pending.write_text(json.dumps(best, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        pending.replace(pointer)
    log.write('selection', {'completed_episodes': progress.completed_episodes,
                            'policy_fingerprint': system.networks.fingerprint(), 'metrics': metrics,
                            'improved': improved, 'best_policy': best['policy']})
    log.sync('selection')
    print_progress(f'Fixed DEV | Episode: {progress.completed_episodes:03d} | '
                   f'NormDelay: {score:.4f} | Best: {best["score"]:.4f}')
    return best


def train_complete_batches(system, log, identity, *, max_train_batches=None, resume_train_checkpoint=None,
                           on_committed_boundary=None, workers=None):
    """只有已完成采集和 PPO 更新的批次对正式读取器可见。"""
    p = system.settings
    size, jobs = identity['batch_size'], p['jobs']
    checkpoint_interval = identity['checkpoint_interval_episodes']
    selection_interval = identity['selection_interval_episodes']
    if not jobs:
        raise ConfigurationError('Training requires frozen TRAIN episodes')
    trainer = system.make_trainer()
    checkpoint_path = resume_train_checkpoint
    if resume_train_checkpoint is None:
        initial = p['policy_metadata'] or {}
        progress = TrainingProgress(trained=bool(initial.get('trained')),
                                    training_split_ids=sorted(initial.get('training_split_ids', ())))
    else:
        progress = restore_training_checkpoint(resume_train_checkpoint, identity, trainer)
        if progress.stage not in ('between_batches', 'completed'):
            raise ConfigurationError(f'Cannot resume a terminal training checkpoint ({progress.stage})')
    starting_episode = progress.completed_episodes
    end = len(jobs) if max_train_batches is None else min(len(jobs), starting_episode + size*max_train_batches)
    batch_total = (len(jobs) + size - 1)//size
    checkpoint_total = (len(jobs) + checkpoint_interval - 1)//checkpoint_interval
    topology = p['topology']
    window = jobs[0].get('window_time_s') or [p['splits'][jobs[0]['split_id']]['start_time_s'],
                                            p['splits'][jobs[0]['split_id']]['end_time_s']]
    print_progress('================ MAPPO TRAINING ================\n'
                   f'Episodes: {len(jobs)} | Slots: {window[1]-window[0]+1} | Batch: {size}\n'
                   f'RSUs: {len(topology.rsus)} | UAVs: {len(topology.uavs)} | '
                   f'Radius: {topology.rsus[0].communication_radius_m:g}m\n'
                   f'PPO Updates: {batch_total} | Checkpoint Interval: {checkpoint_interval}\n'
                   '================================================')
    log.write('training_boundaries', {'completed_episodes': starting_episode, 'ppo_updates': progress.ppo_updates,
                                     'stage': progress.stage, 'resumed_from': resume_train_checkpoint,
                                     'policy_fingerprint': system.networks.fingerprint()})
    log.sync('training_boundaries')
    saved_count = 0
    best = None
    prior_selection_episodes = set()
    if resume_train_checkpoint is not None:
        previous_run = Path(resume_train_checkpoint).resolve().parents[2]
        pointer = previous_run/'mappo_selection'/'best.json'
        if pointer.is_file():
            candidate = json.loads(pointer.read_text(encoding='utf-8'))
            if candidate['completed_episodes'] <= starting_episode:
                if not Path(candidate['policy']).is_file():
                    raise ConfigurationError('Previously selected fixed-DEV policy is missing')
                best = candidate
        prior_log = previous_run/'selection.jsonl'
        if prior_log.is_file():
            prior_selection_episodes = {row['completed_episodes'] for line in prior_log.read_text(encoding='utf-8').splitlines()
                                        if (row := json.loads(line))['completed_episodes'] <= starting_episode}
        if (starting_episode and (starting_episode % selection_interval == 0 or starting_episode == len(jobs))
                and starting_episode not in prior_selection_episodes):
            best = evaluate_fixed_selection(system, log, progress, checkpoint_path,
                training_environment_sha256=identity['runtime']['environment_sha256'], previous_best=best)
    if starting_episode and on_committed_boundary is not None:
        on_committed_boundary()

    if progress.stage == 'between_batches':
        for start in range(starting_episode, end, size):
            completed = min(start + size, end)
            batch_number = start//size+1
            batch_id = f'batch-{batch_number}'
            destination = batch_directory(log.directory, completed)
            stage = destination.with_suffix('.pending')
            batch = ExperimentLog(stage, {'mode': 'train-batch', 'batch_id': batch_id,
                                          'log_profile': log.log_profile,
                                          'policy_fingerprint': system.networks.fingerprint()},
                                  diagnostic_log=log, run_id=log.run_id, batch_id=batch_id)
            operation, failure = 'training_rollout_or_ppo', None
            try:
                batch_jobs = jobs[start:completed]
                collected, metrics, updated_fingerprint = collect_training_batch(
                    system, batch_jobs, batch, batch_id, trainer, workers,
                    episode_offset=start, episode_total=len(jobs), previous_ppo_updates=progress.ppo_updates)
                if metrics is None or len(collected) != len(batch_jobs):
                    raise ConfigurationError(f'{batch_id} interrupted before a complete rollout batch; see diagnostics')
                batch.policy_fingerprint = updated_fingerprint
                progress.ppo_updates = metrics['ppo_update_count']
                if not metrics['skipped']:
                    progress.trained = True
                    progress.training_split_ids = sorted(
                        set(progress.training_split_ids).union(j['split_id'] for j in batch_jobs))
                boundary = {'result_layout': ATOMIC_BATCH_LAYOUT, 'run_id': log.directory.name, 'batch_id': batch_id,
                            'completed_episodes': completed}
                progress.completed_episodes = completed
                if completed == len(jobs):
                    progress.stage = 'completed'
                checkpoint_due = completed % checkpoint_interval == 0 or progress.stage == 'completed'
                operation = 'batch_checkpoint_and_publication'
                batch.sync()
                if checkpoint_due:
                    save_training_checkpoint(stage/CHECKPOINT_NAME, identity, trainer, progress,
                        log_boundary={**boundary, 'snapshot_count': len(batch.snapshot_ids),
                                      'local_log_files': sorted(batch.streams)})
                    check = torch.load(stage/CHECKPOINT_NAME, map_location='cpu', weights_only=True)
                    if (check['policy_fingerprint'] != updated_fingerprint
                            or check['progress']['completed_episodes'] != completed):
                        raise ValueError('Settled checkpoint does not match the candidate batch')
                batch.close()
                publish_batch(stage, destination, progress, start=start, batch_id=batch_id,
                              fingerprint=updated_fingerprint,
                              episode_ids=[o.episode_id for o in collected],
                              snapshot_count=len(batch.snapshot_ids), task_count=batch.task_count,
                              task_sha256=batch.task_digest.hexdigest(),
                              checkpoint_saved=checkpoint_due, checkpoint_interval=checkpoint_interval,
                              ppo_update_opportunity=batch_number)
                print_ppo(batch_number, batch_total, metrics)
                if checkpoint_due:
                    checkpoint_path = destination/CHECKPOINT_NAME
                    saved_count += 1
                    print_progress(f'Checkpoint Saved | Episode: {completed:03d}/{len(jobs)}')
                if completed % selection_interval == 0 or completed == len(jobs):
                    if not checkpoint_due:
                        raise ConfigurationError('Fixed DEV selection requires a complete training checkpoint')
                    best = evaluate_fixed_selection(system, log, progress, checkpoint_path,
                        training_environment_sha256=identity['runtime']['environment_sha256'],
                        previous_best=best)
            except BaseException as error:
                failure = error
                write_failure(log, error, failure_details(
                    batch, error, operation, batch_committed=destination.is_dir(),
                    worker_exit_status='not_applicable'))
                raise
            finally:
                try:
                    batch.close()
                except BaseException as close_error:
                    if failure is None:
                        raise
                    failure.add_note(f'Could not close training batch logs: {close_error!r}')

            # 根目录边界只是便于检查的镜像，提交和恢复以批次目录中的 commit.json 为准。
            log.write('training_boundaries', {'completed_episodes': completed, 'ppo_updates': progress.ppo_updates,
                'stage': progress.stage,
                'ppo_update_opportunity': batch_number, 'checkpoint_saved': checkpoint_due,
                'policy_fingerprint': updated_fingerprint,
                'commit_manifest': (destination / COMMIT_NAME).relative_to(log.directory).as_posix()})
            log.sync('training_boundaries')
            if on_committed_boundary is not None:
                on_committed_boundary()
            if progress.stage != 'between_batches':
                break

    status = 'paused' if progress.stage == 'between_batches' else 'completed'
    total_saved = starting_episode // checkpoint_interval + saved_count
    formal_policy = None
    if status == 'completed':
        formal_policy = publish_final_policy(system, log.directory, progress, checkpoint_path,
            training_environment_sha256=identity['runtime']['environment_sha256'])
    if status == 'completed':
        print_progress('================ TRAINING COMPLETED ================\n'
                       f'Episodes Completed: {progress.completed_episodes}/{len(jobs)}\n'
                       f'PPO Update Opportunities: {batch_total}/{batch_total}\n'
                       f'Actual PPO Updates: {progress.ppo_updates}\n'
                       f'Checkpoints Saved: {total_saved}/{checkpoint_total}\n'
                       f'Final Model: {formal_policy.name}\n'
                       f'Training Checkpoint: {checkpoint_path.name}\n'
                       '=====================================================')
    else:
        print_progress(f'[PAUSED] Episodes {progress.completed_episodes}/{end} | PPO Updates {progress.ppo_updates}'
                       f' | Training Checkpoint {checkpoint_path}')
    return {'status': status, 'training_stage': progress.stage,
            'episode_count': progress.completed_episodes-starting_episode,
            'completed_training_episodes': progress.completed_episodes, 'planned_training_episodes': len(jobs),
            'ppo_updates': progress.ppo_updates,
            'ppo_update_opportunities': progress.completed_episodes//size,
            'planned_ppo_update_opportunities': batch_total,
            'checkpoints_saved': saved_count, 'total_checkpoint_boundaries': total_saved,
            'planned_checkpoints': checkpoint_total,
            'training_checkpoint': checkpoint_path,
            'formal_policy': formal_policy, 'best_policy': best['policy'] if best else None,
            'best_dev_normalized_delay': best['score'] if best else None}
