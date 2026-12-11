"""Orchestrate TRAIN collection, DEV model selection and committed training batches."""

from copy import deepcopy
import json
import math
from pathlib import Path
from time import perf_counter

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
    TrainingProgress, restore_training_checkpoint, save_evaluation_policy, save_training_checkpoint,
)
from training.mappo_monitoring import (
    development_summary, print_episode, print_ppo, print_progress, system_summary,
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
    batch_size = system.settings['documents']['cache']['complete_episodes_per_batch']
    started = perf_counter()
    metrics = (trainer.update([o.record for o in outcomes]) if len(outcomes) == batch_size
               else {'skipped': True, 'reason': 'training_budget_remainder'})
    metrics['ppo_update_count'] = previous_ppo_updates + int(not metrics['skipped'])
    ppo_seconds = perf_counter()-started
    updated_fingerprint = system.networks.fingerprint()
    log.write('training', {'batch_id': batch_id, 'episode_ids': [o.episode_id for o in outcomes],
                           'ppo_seconds': ppo_seconds, 'metrics': metrics,
                           'collection_policy_fingerprint': fingerprint,
                           'updated_policy_fingerprint': updated_fingerprint})
    return outcomes, metrics, updated_fingerprint


def evaluate_model_selection(system, log, training_episodes, workers=None, *, evaluation_policy=None):
    """用独立开发回合评价固定策略，隔离评估采样对训练随机状态的影响。"""
    jobs = system.settings['selection_jobs']
    schedule = system.settings['training_schedule']
    if len(jobs) != schedule.evaluation_episodes:
        raise ConfigurationError('Model selection requires the configured number of development episodes')
    episode_ids = [f'selection-{training_episodes}-episode-{i+1}' for i in range(len(jobs))]

    with torch.random.fork_rng():
        if workers is None:
            policy = FrozenCollectionBatch(system.networks)
            if evaluation_policy is not None:
                saved = torch.load(evaluation_policy, map_location='cpu', weights_only=True)
                policy.networks.load_state_dict(saved['state_dict'], strict=True)
                if (policy.networks.fingerprint() != policy.fingerprint
                        or saved['metadata']['policy_fingerprint'] != policy.fingerprint):
                    raise ValueError('Evaluation policy fingerprint mismatch')
            outcomes = []
            for job, episode_id in zip(jobs, episode_ids, strict=True):
                torch.manual_seed(job['torch_seed'])
                outcome = run_complete_episode(system.new_episode(policy, job), log, episode_id)
                if outcome.status != 'completed':
                    raise ConfigurationError(f'Model-selection episode interrupted: {episode_id}')
                outcomes.append(outcome)
        else:
            outcomes = workers.collect(system, jobs, episode_ids, log, f'selection-{training_episodes}',
                                       keep_record=False, evaluation_policy=evaluation_policy)
    interrupted = next((o.episode_id for o in outcomes if o.status != 'completed'), None)
    if interrupted is not None:
        raise ConfigurationError(f'Model-selection episode interrupted: {interrupted}')
    score = math.fsum(o.summary['cumulative_utility']/o.summary['slots'] for o in outcomes)/len(outcomes)
    return score, outcomes


def save_policy(system, directory, batch_id, training_split_ids, trained, *, selection=None):
    """保存可校验的缓存策略权重；跳过更新不能把随机网络标为已训练。"""
    p = system.settings
    metadata = {'topology_id': p['topology_id'], 'model_family': 'model2_cache_lstm_mappo_gae_v2', 'trained': trained,
        'training_semantics': CACHE_TRAINING_SEMANTICS, 'lambda_gae': p['ppo'].lambda_gae,
        'node_ids': list(system.networks.node_ids), 'uav_ids': list(system.networks.uav_ids),
        'network': vars(system.networks.parameters_config),
        'feature_statistics_id': p['documents']['system']['data']['feature_statistics_id'],
        'training_split_ids': sorted(training_split_ids),
        'dataset_id': p['documents']['system']['data']['dataset_id'],
        'artifact_scope': 'selection_candidate' if selection is not None else 'training_checkpoint',
        'policy_fingerprint': system.networks.fingerprint()}
    if selection is not None:
        metadata['selection'] = selection
    path = Path(directory)/(batch_id+'_cache_policy.pt')
    torch.save({'metadata': metadata, 'state_dict': system.networks.state_dict()}, path)
    return path


def publish_selected_policy(system, directory, candidate, *, training_environment_sha256):
    """训练正常结束后，原子发布已通过开发集选择的真实策略。"""
    checkpoint = dict(candidate['policy'])
    metadata = checkpoint['metadata'] = dict(checkpoint['metadata'])
    if metadata.get('trained') is not True or metadata.get('artifact_scope') != 'selection_candidate':
        return None
    p = system.settings
    if training_environment_sha256 != p['policy_identity']['training_environment_sha256']:
        raise ConfigurationError('Policy publication environment differs from the locked training identity')
    metadata['artifact_scope'] = 'formal_selected'
    metadata['selection_source'] = candidate['source']
    metadata['training_configuration_sha256'] = p['input_fingerprints'][p['paths']['project']]
    metadata.update(p['policy_identity'])
    final = Path(directory)/'mappo_formal'
    if final.exists():
        raise FileExistsError(final)
    pending = final.with_suffix('.pending')
    pending.mkdir()
    path, sidecar = pending/'cache_policy_best.pt', pending/'metadata.json'
    try:
        torch.save(checkpoint, path)
        with sidecar.open('x',encoding='utf-8') as stream:
            json.dump({'checkpoint_sha256': file_hash(path), 'metadata': metadata}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        data = p['documents']['system']['data']
        load_policy(deepcopy(system.networks), path, data['feature_statistics_id'], p['splits'], data['dataset_id'],
                    require_formal=True, policy_identity=p['policy_identity'])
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
    """只有已完成采集、更新和应做评价的批次对正式读取器可见。"""
    p = system.settings
    size, jobs, schedule = identity['batch_size'], p['jobs'], p['training_schedule']
    if len(jobs) % size or schedule.evaluation_interval_episodes % size:
        raise ConfigurationError('Training and model selection must align with complete batch boundaries')
    trainer = system.make_trainer()
    checkpoint_path = resume_train_checkpoint
    if resume_train_checkpoint is None:
        initial = p['policy_metadata'] or {}
        progress = TrainingProgress(trained=bool(initial.get('trained')),
                                    training_split_ids=sorted(initial.get('training_split_ids', ())))
    else:
        progress = restore_training_checkpoint(resume_train_checkpoint, identity, trainer)
        if progress.stage != 'between_batches':
            raise ConfigurationError(f'Cannot resume a terminal training checkpoint ({progress.stage})')
    starting_episode = progress.completed_episodes
    end = len(jobs) if max_train_batches is None else min(len(jobs), starting_episode + size*max_train_batches)
    batch_total = end//size
    dev_total = end//schedule.evaluation_interval_episodes
    best_dev_return = final_dev_return = None
    print_progress(f'[RUN] MAPPO | Episodes {end} | Workers {identity["runtime"]["rollout_workers"]}'
                   f' | Batch {size} | Updates {batch_total}')
    log.write('training_boundaries', {'completed_episodes': starting_episode, 'ppo_updates': progress.ppo_updates,
                                     'stage': progress.stage, 'resumed_from': resume_train_checkpoint,
                                     'policy_fingerprint': system.networks.fingerprint()})
    log.sync('training_boundaries')
    if starting_episode and on_committed_boundary is not None:
        on_committed_boundary()

    if progress.stage == 'between_batches':
        for start in range(starting_episode, end, size):
            completed = start + size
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
                    episode_offset=start, episode_total=end, previous_ppo_updates=progress.ppo_updates)
                if metrics is None or len(collected) != size:
                    raise ConfigurationError(f'{batch_id} interrupted before a complete rollout batch; see diagnostics')
                batch.policy_fingerprint = updated_fingerprint
                progress.ppo_updates = metrics['ppo_update_count']
                if not metrics['skipped']:
                    progress.trained = True
                    progress.training_split_ids = sorted(
                        set(progress.training_split_ids).union(j['split_id'] for j in batch_jobs))
                print_ppo(batch_number, batch_total, metrics)

                boundary = {'result_layout': ATOMIC_BATCH_LAYOUT, 'run_id': log.directory.name, 'batch_id': batch_id,
                            'completed_episodes': completed}
                operation = 'candidate_checkpoint'
                candidate_path = stage / 'candidate_checkpoint.pt'
                save_training_checkpoint(candidate_path, identity, trainer, progress,
                                         log_boundary=boundary, candidate=True)

                selection = None
                development = []
                if completed % schedule.evaluation_interval_episodes == 0:
                    started = perf_counter()
                    operation = 'development_snapshot'
                    selection_id = f'selection-{completed}'
                    policy = log.directory / 'evaluation_strategies' / (selection_id + '.pt')
                    source = {'run_id': log.run_id, 'batch_id': batch_id,
                              'candidate_checkpoint': candidate_path.relative_to(log.directory).as_posix(),
                              'candidate_checkpoint_sha256': file_hash(candidate_path),
                              'previous_committed_checkpoint': str(checkpoint_path) if checkpoint_path else None,
                              'commit_manifest': (destination / COMMIT_NAME).relative_to(log.directory).as_posix()}
                    fingerprint = save_evaluation_policy(
                        policy, system.networks, selection_id=selection_id, ppo_updates=progress.ppo_updates,
                        source=source, jobs=p['selection_jobs'],
                        configuration_sha256=p['input_fingerprints'][p['paths']['project']],
                        code=identity['code'], inputs=identity['inputs'])
                    if fingerprint != updated_fingerprint:
                        raise ValueError('Development snapshot differs from the PPO candidate')
                    policy_sha256 = file_hash(policy)
                    operation = 'development_evaluation'
                    score, development = evaluate_model_selection(system, batch, completed, workers,
                                                                 evaluation_policy=policy)
                    if (not math.isfinite(score) or system.networks.fingerprint() != fingerprint
                            or file_hash(policy) != policy_sha256):
                        raise ConfigurationError('Model selection requires a finite score for the frozen policy')
                    progress.selection_count += 1
                    improved = progress.best_score is None or score > progress.best_score
                    progress.stale_evaluations = 0 if improved else progress.stale_evaluations+1
                    if improved:
                        progress.best_score = score
                    best = progress.best_candidate
                    improved_trained = progress.trained and (
                        best is None or score > best['policy']['metadata']['selection']['mean_utility_per_slot'])
                    if improved or improved_trained:
                        path = save_policy(system, stage, f'{selection_id}-best',
                            progress.training_split_ids, progress.trained,
                            selection={'training_episodes': completed, 'mean_utility_per_slot': score,
                                'evaluation_episodes': schedule.evaluation_episodes,
                                'split_ids': sorted({j['split_id'] for j in p['selection_jobs']})})
                        if improved_trained:
                            best_policy = torch.load(path, map_location='cpu', weights_only=True)
                            if best_policy['metadata']['policy_fingerprint'] != fingerprint:
                                raise ValueError('Selected policy differs from the evaluated policy')
                            progress.best_candidate = {'source': {'run_id': log.run_id,
                                'file': (destination.relative_to(log.directory) / path.name).as_posix()},
                                'policy': best_policy}
                    final_dev_return, dev_detail = development_summary(development)
                    best_dev_return = (final_dev_return if best_dev_return is None
                                       else max(best_dev_return, final_dev_return))
                    selection = {'selection_id': selection_id, 'training_episodes': completed,
                        'evaluation_episodes': schedule.evaluation_episodes, 'elapsed_seconds': perf_counter()-started,
                        'mean_utility_per_slot': score, 'mean_return': final_dev_return, 'improved': improved,
                        'policy_trained': progress.trained,
                        'early_stopped': progress.stale_evaluations >= schedule.early_stopping_patience,
                        'policy_fingerprint': fingerprint,
                        'evaluation_snapshot': policy.relative_to(log.directory).as_posix(),
                        'evaluation_snapshot_sha256': policy_sha256}
                    batch.write('model_selection', selection)
                    print_progress(f'[DEV {progress.selection_count:03d}/{dev_total:03d}] {dev_detail}')

                progress.completed_episodes = completed
                if progress.stale_evaluations >= schedule.early_stopping_patience:
                    progress.stage = 'early_stopped'
                elif completed == len(jobs):
                    progress.stage = 'completed'
                operation = 'batch_checkpoint_and_publication'
                batch.sync()
                save_training_checkpoint(stage/CHECKPOINT_NAME, identity, trainer, progress,
                    log_boundary={**boundary, 'snapshot_count': len(batch.snapshot_ids),
                                  'local_log_files': sorted(batch.streams)})
                check = torch.load(stage/CHECKPOINT_NAME, map_location='cpu', weights_only=True)
                if (check['policy_fingerprint'] != updated_fingerprint
                        or check['progress']['completed_episodes'] != completed):
                    raise ValueError('Settled checkpoint does not match the candidate batch')
                batch.close()
                candidate_path.unlink()
                publish_batch(stage, destination, progress, start=start, batch_id=batch_id,
                              fingerprint=updated_fingerprint, selection=selection,
                              episode_ids=[o.episode_id for o in (*collected, *development)],
                              snapshot_count=len(batch.snapshot_ids), task_count=batch.task_count,
                              task_sha256=batch.task_digest.hexdigest())
                checkpoint_path = destination/CHECKPOINT_NAME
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
                'stage': progress.stage, 'selection_count': progress.selection_count,
                'policy_fingerprint': updated_fingerprint,
                'commit_manifest': (destination / COMMIT_NAME).relative_to(log.directory).as_posix()})
            log.sync('training_boundaries')
            print_progress(f'[SYSTEM {batch_number:03d}/{batch_total:03d}] {system_summary(collected)}')
            if on_committed_boundary is not None:
                on_committed_boundary()
            if progress.stage != 'between_batches':
                break

    status = 'paused' if progress.stage == 'between_batches' else 'completed'
    formal_policy = None
    if status == 'completed' and progress.best_candidate is not None:
        formal_policy = publish_selected_policy(system, log.directory, progress.best_candidate,
            training_environment_sha256=identity['runtime']['environment_sha256'])
    heading = 'PAUSED' if status == 'paused' else 'DONE'
    best_return_text = 'n/a' if best_dev_return is None else f'{best_dev_return:.4f}'
    final_return_text = 'n/a' if final_dev_return is None else f'{final_dev_return:.4f}'
    dev_scope = ' | DEV scope: this run' if starting_episode else ''
    print_progress(f'[{heading}] Episodes {progress.completed_episodes}/{end} | PPO Updates {progress.ppo_updates}'
                   f' | Best DEV Return {best_return_text} | Final DEV Return {final_return_text}{dev_scope}')
    return {'status': status, 'training_stage': progress.stage,
            'episode_count': progress.completed_episodes-starting_episode,
            'completed_training_episodes': progress.completed_episodes, 'planned_training_episodes': len(jobs),
            'ppo_updates': progress.ppo_updates, 'selection_count': progress.selection_count,
            'best_selection_score': progress.best_score, 'best_run_dev_return': best_dev_return,
            'final_run_dev_return': final_dev_return, 'training_checkpoint': checkpoint_path,
            'formal_policy': formal_policy}
