"""Dispatch admitted runs and manage their workers, outputs and finalization."""

from datetime import datetime, timezone
import math
import os
import random
from statistics import quantiles
import sys
import uuid

import numpy as np
import torch

from core.system_configuration import ConfigurationError, episode_window
from experiments.artifacts import ExperimentLog, configuration_snapshot
from experiments.episode import EpisodeOutcome, run_complete_episode
from experiments.system import IntegratedSystem
from experiments.training import train_complete_batches
from training.batch_results import ATOMIC_BATCH_LAYOUT, COMMIT_NAME, committed_batches, latest_checkpoint, result_jsonl, selected_checkpoint
from training.cache_mappo_training import FrozenCollectionBatch
from training.cache_lstm_mappo import policy_state_fingerprint
from training.mappo_checkpoint import training_identity, critic_initialization_from, load_critic_initialization
from core.run_diagnostics import failure_details, write_failure


def prepare_warm_start(validation, path, *, diagnostics=False):
    """Use the same strict loading path for read-only admission and the subsequent new run."""
    try:
        warm = load_critic_initialization(path, validation)
    except (ValueError, KeyError, TypeError) as error:
        raise ConfigurationError(f'Warm-start admission failed: {error}') from error
    manifest = warm['manifest']
    init = critic_initialization_from(manifest)
    system = IntegratedSystem(validation, diagnostics=diagnostics, critic_initialization=init)
    nets = system.networks
    nets.load_state_dict(warm['networks'], strict=True)
    if (nets.actor_fingerprint() != init['source_actor_fingerprint']
            or nets.fingerprint() != manifest['policy_fingerprint']):
        raise ConfigurationError('Warm-start weights do not match the initialization')
    if 'warm_start' in init:
        critic_id = policy_state_fingerprint(nets.critic.state_dict(), nets.topology_id)
        trainer = system.make_trainer()
        if (critic_id != init['warm_start']['critic_fingerprint']
                or warm['critic_optimizer'] != trainer.critic_optimizer.state_dict()
                or warm['actor_optimizers'] != {n: opt.state_dict() for n, opt in trainer.actor_optimizers.items()}):
            raise ConfigurationError('Fitted Critic fingerprint or fresh optimizer state mismatch')
    return system


def execute_system(validation, *, max_train_batches=None, resume_train_checkpoint=None, joint_trial=False,
                   warm_start_checkpoint=None,
                   auto_plot=False, diagnostics=False, rollout_workers=1, command_line_arguments=None):
    """显式run/train/evaluate调度；调用前必须通过同模式预检查。"""
    init = {}
    if warm_start_checkpoint is not None:
        if resume_train_checkpoint is not None or joint_trial or validation.mode != 'train':
            raise ConfigurationError('Warm start requires a separate new TRAIN run')
        system = prepare_warm_start(validation, warm_start_checkpoint, diagnostics=diagnostics)
    elif resume_train_checkpoint is not None:
        resume_train_checkpoint = selected_checkpoint(resume_train_checkpoint)
        saved = torch.load(resume_train_checkpoint, map_location='cpu', weights_only=True)
        init = critic_initialization_from(saved['identity'])
        del saved
    elif validation.mode == 'evaluate':
        init = critic_initialization_from(validation.require_ready()['policy_metadata'])
    if warm_start_checkpoint is None:
        system = IntegratedSystem(validation, joint_trial=joint_trial, diagnostics=diagnostics,
                                  critic_initialization=init)
    p = system.settings
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    snapshot = configuration_snapshot(system)
    snapshot['run_id'] = run_id
    snapshot['log_profile'] = system.log_profile
    environment_digest = p['runtime_environment_sha256']
    if command_line_arguments is not None:
        snapshot['command_line_arguments'] = command_line_arguments
    snapshot['resume_training_checkpoint'] = resume_train_checkpoint
    if system.mode == 'train':
        snapshot['training_result_layout'] = ATOMIC_BATCH_LAYOUT
        snapshot['rollout_workers'] = rollout_workers
        snapshot['auto_plot'] = auto_plot
        snapshot['train_episodes_override'] = p['train_episodes_override']
        if resume_train_checkpoint is None and p['policy_path'] is None:
            seed = p['documents']['cache']['torch_random_seed']
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            snapshot['fresh_training_seed'] = seed
    jobs = p['jobs'][:1] if joint_trial else p['jobs']
    if joint_trial:
        job = jobs[0]
        begin, end = episode_window(job, p['splits'][job['split_id']])
        if end-begin+1 != 60:
            raise ConfigurationError('Joint trial requires the first complete frozen 60-slot training episode')
        snapshot['joint_trial'] = {'selected_job': job, 'ppo_update': False}
    log = ExperimentLog(p['output_directory']/run_id, snapshot)
    outcomes = []
    status = 'interrupted'
    plotter = None
    workers = None
    execution_error = None
    try:
        if system.mode == 'train':
            identity = training_identity(p, snapshot['source_files'], rollout_workers)
            if identity['runtime']['environment_sha256'] != environment_digest:
                raise ConfigurationError('Python environment changed while starting the run')
            log.write('run', {'status': 'running', 'mode': 'train', 'output_directory': log.directory,
                              'planned_training_episodes': len(jobs), 'rollout_workers': rollout_workers,
                              'fresh_training_seed': snapshot.get('fresh_training_seed'),
                              'resume_training_checkpoint': resume_train_checkpoint,
                              'process_id': os.getpid()})
            if rollout_workers > 1:
                from training.training_rollout_workers import EpisodeWorkers
                workers = EpisodeWorkers(
                    p, rollout_workers, torch.get_num_threads(), identity['runtime']['environment_sha256'],
                    system_factory=IntegratedSystem, log_factory=ExperimentLog,
                    run_episode=run_complete_episode, outcome_factory=EpisodeOutcome,
                    diagnostics=system.log_profile == 'diagnostic')
            try:
                from tools.plot_training_results import TrainingPlotUpdates
                plotter = TrainingPlotUpdates(log.directory)
            except Exception as error:
                _plot_warning(log, f'Could not initialize training plotting: {error}')
            summary = train_complete_batches(system, log, identity, max_train_batches=max_train_batches,
                                             resume_train_checkpoint=resume_train_checkpoint,
                                             on_committed_boundary=plotter.request if auto_plot and plotter else None,
                                             workers=workers)
            summary.update(mode=system.mode, output_directory=str(log.directory))
            if summary['status'] == 'completed' and plotter is not None:
                plotter.request()
        else:
            batch = FrozenCollectionBatch(system.networks, deterministic=system.mode == 'evaluate')
            for index, job in enumerate(jobs):
                torch.manual_seed(job['torch_seed'])
                episode_id = 'joint-trial-episode-1' if joint_trial else f'episode-{index+1}'
                try:
                    components = system.new_episode(batch, job)
                except (Exception, KeyboardInterrupt) as error:
                    diagnostic = {'episode_id': episode_id, 'status': 'interrupted',
                                  'phase': 'initialization', 'reason': str(error), 'ppo_eligible': False}
                    log.write('diagnostics', diagnostic)
                    log.write('episodes', diagnostic)
                    return {'status': 'interrupted', 'output_directory': str(log.directory), 'reason': str(error)}
                outcome = run_complete_episode(components, log, episode_id)
                outcomes.append(outcome)
                if outcome.status != 'completed':
                    return {'status': 'interrupted', 'output_directory': str(log.directory)}
            summary = {'status': 'completed', 'mode': system.mode, 'episode_count': len(outcomes),
                       'output_directory': str(log.directory)}
            if system.mode == 'evaluate':
                records = [outcome.summary for outcome in outcomes]
                slots = sum(row['slots'] for row in records)
                tasks = sum(row['tasks_evaluated'] for row in records)
                cloud_tasks = sum(row['cloud_tasks'] for row in records)
                task_delays = [task['completion_delay_s']
                               for slot in result_jsonl(log.directory/'slots.jsonl')
                               for task in slot['task_results'].values()]
                if len(task_delays) != tasks or not task_delays:
                    raise ConfigurationError('Independent EVALUATE task delays do not match settled task count')
                resources = [row.get('mean_resource_utilization') for row in records]
                if any(resource is None for resource in resources):
                    raise ConfigurationError('Independent EVALUATE resource utilization is incomplete')
                mean_resources = {
                    key: {node: math.fsum(resource[key][node]*row['slots']
                                          for row, resource in zip(records, resources))/slots
                          for node in resources[0][key]}
                    for key in ('cpu_by_node', 'edge_bandwidth_by_node')}
                mean_resources['cloud_upload'] = math.fsum(
                    resource['cloud_upload']*row['slots']
                    for row, resource in zip(records, resources))/slots
                summary['performance'] = {
                    'slots': slots, 'tasks': tasks,
                    'mean_slot_weighted_normalized_delay': math.fsum(row['mean_slot_weighted_normalized_delay'] * row['slots']
                                                                    for row in records) / slots,
                    'mean_task_weighted_normalized_delay': math.fsum(row['mean_task_weighted_normalized_delay'] * row['tasks_evaluated']
                                                                    for row in records) / tasks,
                    'mean_slot_completion_delay_s': math.fsum(row['mean_completion_delay_s']*row['slots']
                                                               for row in records)/slots,
                    'mean_task_completion_delay_s': math.fsum(row['mean_task_weighted_completion_delay_s']
                                                               * row['tasks_evaluated'] for row in records) / tasks,
                    'mean_task_weighted_completion_delay_s': math.fsum(task_delays)/tasks,
                    'p95_task_completion_delay_s': (quantiles(task_delays, n=100, method='inclusive')[94]
                                                    if len(task_delays) > 1 else task_delays[0]),
                    'actual_cache_hit_rate': math.fsum(row['mean_actual_hit_rate'] * row['slots']
                                                       for row in records) / slots,
                    'expected_cache_hit_rate': math.fsum(row['mean_expected_hit_rate'] * row['slots']
                                                         for row in records) / slots,
                    'cumulative_reward': math.fsum(row['cumulative_reward'] for row in records),
                    'cache_configuration_changes': sum(row['cache_configuration_changes'] for row in records),
                    'uav_control_events': sum(row['uav_events'] for row in records),
                    'uav_motion_intervals': sum(row['nonzero_motion_intervals'] for row in records),
                    'uav_total_distance_m': math.fsum(row['uav_total_distance_m'] for row in records),
                    'uav_movement_cost': math.fsum(row['mean_uav_movement_cost']*row['slots']
                                                   for row in records),
                    'cache_update_cost': math.fsum(row['mean_cache_update_cost']*row['slots']
                                                   for row in records),
                    'mean_resource_utilization': mean_resources,
                    'cloud_tasks': cloud_tasks, 'cloud_task_ratio': cloud_tasks / tasks,
                }
            if joint_trial:
                summary.update(ppo_updates=0, training_batches=0, episode=outcomes[0].summary)
        log.write('run', summary)
        status = summary['status']
        return summary
    except (Exception, KeyboardInterrupt) as error:
        execution_error = error
        write_failure(log, error, failure_details(log, error, 'schedule', worker_exit_status='not_applicable'))
        checkpoint = resume_train_checkpoint
        try:
            checkpoint = latest_checkpoint(log.directory) or checkpoint
        except Exception as checkpoint_error:
            error.add_note(f'Could not inspect committed batches: {checkpoint_error!r}')
        failure = {'status': 'interrupted', 'mode': system.mode, 'output_directory': str(log.directory),
                   'reason': str(error), 'training_checkpoint': checkpoint}
        try:
            log.write('run', failure)
        except BaseException as log_error:
            error.add_note(f'Could not record interrupted run: {log_error!r}')
        if isinstance(error, KeyboardInterrupt) and system.mode == 'train':
            raise
        return failure
    finally:
        try:
            if workers is not None:
                workers.close()
        except BaseException as error:
            if execution_error is None:
                execution_error = error
                raise
            execution_error.add_note(f'Could not close rollout workers: {error!r}')
        finally:
            try:
                if plotter is not None:
                    try:
                        for message in plotter.finish():
                            _plot_warning(log, message)
                    except Exception as error:
                        _plot_warning(log, f'Could not finish training plotting: {error}')
                log.close()
                _write_run_manifest(log, status)
            except BaseException as error:
                if execution_error is None:
                    raise
                execution_error.add_note(f'Could not finalize run output: {error!r}')


def _write_run_manifest(log, status):
    """交给日志写入器已经识别的策略文件和提交批次。"""
    files = []
    formal = log.directory / 'mappo_formal'
    if formal.is_dir():
        files.extend(formal / name for name in ('cache_policy_final.pt', 'metadata.json'))
    batches = committed_batches(log.directory)
    files.extend(directory / COMMIT_NAME for directory, _ in batches)
    tasks = [(directory.name, entry['snapshot_count'], entry['task_count'], entry['task_sha256'])
             for directory, entry in batches]
    log.write_manifest(status, artifact_files=files, committed_tasks=tasks)


def _plot_warning(log, message):
    try:
        print(message, file=sys.stderr)
    except OSError:
        pass
    try:
        log.write('plot_warnings', {'message': message})
    except OSError:
        pass
