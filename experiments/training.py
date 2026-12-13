"""Orchestrate complete TRAIN batches and recoverable checkpoints."""

from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch

from core.project_configuration import file_hash
from core.run_diagnostics import failure_details, write_failure
from core.system_configuration import ConfigurationError, load_policy
from experiments.artifacts import ExperimentLog
from experiments.episode import EpisodeOutcome, run_complete_episode
from training.batch_results import ATOMIC_BATCH_LAYOUT, CHECKPOINT_NAME, RECOVERY_NAME, COMMIT_NAME, batch_directory, publish_batch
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


def publish_final_policy(system, directory, progress, checkpoint_path, *, training_environment_sha256):
    """从最终完整 PPO 边界保存唯一正式推理策略。"""
    if progress.stage != 'completed' or progress.completed_episodes != len(system.settings['jobs']):
        raise ConfigurationError('Final policy requires the completed frozen TRAIN plan')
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
        'artifact_scope': 'formal_final', 'policy_fingerprint': system.networks.fingerprint(),
        'completed_episodes': progress.completed_episodes, 'ppo_updates': progress.ppo_updates,
        'batch_size': p['documents']['cache']['complete_episodes_per_batch'],
        'training_checkpoint': (str(checkpoint_path.relative_to(directory))
                                if checkpoint_path.is_relative_to(directory) else str(checkpoint_path)),
        'training_configuration_sha256': p['input_fingerprints'][p['paths']['project']]}
    metadata.update(p['policy_identity'])
    metadata.update(p.get('critic_initialization', {}))
    checkpoint = {'metadata': metadata, 'state_dict': system.networks.state_dict()}
    final = Path(directory)/'mappo_formal'
    if final.exists():
        raise FileExistsError(final)
    pending = final.with_suffix('.pending')
    pending.mkdir()
    path, sidecar = pending/'cache_policy_final.pt', pending/'metadata.json'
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


def train_complete_batches(system, log, identity, *, max_train_batches=None, resume_train_checkpoint=None,
                           on_committed_boundary=None, workers=None):
    """只有已完成采集和 PPO 更新的批次对正式读取器可见。"""
    p = system.settings
    size, jobs = identity['batch_size'], p['jobs']
    checkpoint_interval = identity['checkpoint_interval_episodes']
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
                state_name = CHECKPOINT_NAME if checkpoint_due else RECOVERY_NAME
                operation = 'batch_checkpoint_and_publication'
                batch.sync()
                save_training_checkpoint(stage/state_name, identity, trainer, progress,
                    log_boundary={**boundary, 'snapshot_count': len(batch.snapshot_ids),
                                  'local_log_files': sorted(batch.streams)})
                check = torch.load(stage/state_name, map_location='cpu', weights_only=True)
                if (check['policy_fingerprint'] != updated_fingerprint
                        or check['progress']['completed_episodes'] != completed):
                    raise ValueError('Settled recovery state does not match the candidate batch')
                batch.close()
                publish_batch(stage, destination, progress, start=start, batch_id=batch_id,
                              fingerprint=updated_fingerprint,
                              episode_ids=[o.episode_id for o in collected],
                              snapshot_count=len(batch.snapshot_ids), task_count=batch.task_count,
                              task_sha256=batch.task_digest.hexdigest(),
                              checkpoint_saved=checkpoint_due, checkpoint_interval=checkpoint_interval,
                              ppo_update_opportunity=batch_number)
                print_ppo(batch_number, batch_total, metrics)
                checkpoint_path = destination/state_name
                if checkpoint_due:
                    saved_count += 1
                    print_progress(f'Checkpoint Saved | Episode: {completed:03d}/{len(jobs)}')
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
            'formal_policy': formal_policy}
