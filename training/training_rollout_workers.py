"""用 Windows spawn 独立采集冻结策略回合，并按计划顺序交回日志。"""

from concurrent.futures import ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
from os.path import samestat
from pathlib import Path
from shutil import rmtree
import sys

import torch

from training.batch_results import result_jsonl
from training.mappo_checkpoint import runtime_environment, runtime_environment_sha256
from core.run_diagnostics import failure_details, write_failure


_system = _policy = _batch = None
_log_factory = _run_episode = None
_startup_error = None


def _verify_worker_identity(root, config_path, threads, train_episodes, input_fingerprints,
                            training_source_files, executable, environment_sha256):
    from core.system_configuration import validate_configuration
    if (Path(sys.executable).resolve() != executable
            or runtime_environment_sha256(runtime_environment()) != environment_sha256):
        raise ValueError('Rollout worker Python environment differs from the parent run')
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    validation = validate_configuration(root, config_path, mode='train', train_episodes=train_episodes)
    prepared = validation.require_ready()
    if prepared['input_fingerprints'] != input_fingerprints:
        raise ValueError('Rollout worker inputs differ from the parent run')
    if prepared['training_source_files'] != training_source_files:
        raise ValueError('Rollout worker training source differs from the parent run')
    return validation


def _initialize(identity, diagnostics, system_factory, log_factory, run_episode, critic_initialization):
    global _system, _log_factory, _run_episode, _startup_error
    try:
        validation = _verify_worker_identity(*identity)
        _system = system_factory(validation, diagnostics=diagnostics, critic_initialization=critic_initialization)
        _log_factory, _run_episode = log_factory, run_episode
    except Exception as error:
        # A raised initializer exception reaches the parent only as BrokenProcessPool.
        _startup_error = error


def _require_worker_ready():
    if _startup_error is not None:
        raise _startup_error


def _run(job, episode_id, directory, policy_path, fingerprint, keep_record, run_id=None, batch_id=None):
    _require_worker_ready()
    from training.cache_mappo_training import FrozenCollectionBatch
    global _policy, _batch
    directory = Path(directory)
    log = _log_factory(directory, {'mode': 'rollout-worker', 'log_profile': _system.log_profile,
                                   'policy_fingerprint': fingerprint},
                       run_id=run_id, batch_id=batch_id)
    failure = None
    try:
        if _policy != policy_path or _batch.fingerprint != fingerprint:
            state = torch.load(policy_path, map_location='cpu', weights_only=True)
            _system.networks.load_state_dict(state['state_dict'] if state.get('kind') == 'model2_mappo_evaluation_policy'
                                           else state, strict=True)
            _batch = FrozenCollectionBatch(_system.networks)
            if _batch.fingerprint != fingerprint:
                raise ValueError('Worker policy does not match the frozen batch')
            _policy = policy_path
        torch.manual_seed(job['torch_seed'])
        outcome = _run_episode(_system.new_episode(_batch, job), log, episode_id)
        if keep_record and outcome.status == 'completed':
            torch.save(outcome.record, directory/'episode_record.pt')
        return (outcome.status, outcome.summary, bytes(torch.get_rng_state().tolist()) if keep_record else None,
                outcome.motion_metrics)
    except (Exception, KeyboardInterrupt) as error:
        failure = error
        details = failure_details(log, error, 'worker_execution', episode_id=episode_id,
                                  worker_exit_status='task_failed', ppo_eligible=False)
        write_failure(log, error, details)
        try:
            log.write('episodes', details)
        except BaseException as log_error:
            error.add_note(f'Could not record interrupted episode: {log_error!r}')
        return 'interrupted', details, None, None
    finally:
        try:
            log.close()
        except BaseException as error:
            if failure is None:
                raise
            failure.add_note(f'Could not close worker log: {error!r}')


def _forward_child_diagnostics(log, directories, futures):
    """Forward each worker log once and use its returned summary if no row was written."""
    destination = getattr(log, 'diagnostic_log', None) or log
    errors = []
    for index, folder in enumerate(directories):
        fallback = None
        if index < len(futures):
            future = futures[index]
            if not future.cancelled() and future.exception() is None:
                status, summary, _, _ = future.result()
                if status != 'completed':
                    fallback = summary
        try:
            for row in result_jsonl(folder / 'diagnostics.jsonl'):
                destination.write('diagnostics', row)
                if row == fallback:
                    fallback = None
            if fallback is not None:
                destination.write('diagnostics', fallback)
        except Exception as error:
            error.add_note(f'Worker diagnostics source: {folder}')
            errors.append(error)
    if errors:
        raise ExceptionGroup('Could not forward all worker diagnostics', errors)


class EpisodeWorkers:
    def __init__(self, settings, workers, threads, environment_sha256, *,
                 system_factory, log_factory, run_episode, outcome_factory, diagnostics=False):
        identity = (settings['root'], settings['paths']['project'], threads,
                    settings.get('train_episodes_override'), settings['input_fingerprints'],
                    settings['training_source_files'], Path(sys.executable).resolve(),
                    environment_sha256)
        self.outcome_factory = outcome_factory
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=_initialize, initargs=(identity, diagnostics, system_factory, log_factory, run_episode,
                                                settings.get('critic_initialization')))

    def collect(self, system, jobs, episode_ids, log, phase, *, keep_record, on_episode=None,
                evaluation_policy=None):
        run_directory = log.directory.resolve()
        staging = run_directory / ('worker-' + phase)
        directories = [staging/episode_id for episode_id in episode_ids]
        if (staging.parent != run_directory or
                any(folder.parent != staging or folder.name == '..' for folder in directories)):
            raise ValueError('Worker temporary paths must remain within the current run')
        staging.mkdir()
        owned_directory = staging.stat(follow_symlinks=False)
        futures = []
        failure = None
        submitting = False
        worker_processes = {}
        operation, episode_id, fingerprint = 'worker_policy', None, None
        status = None

        try:
            fingerprint = system.networks.fingerprint()
            policy = evaluation_policy if evaluation_policy is not None else staging/'frozen_policy.pt'
            if evaluation_policy is None:
                torch.save(system.networks.state_dict(), policy)
            operation = 'worker_submit'
            submitting = True
            for job, episode_id, folder in zip(jobs, episode_ids, directories, strict=True):
                futures.append(self.pool.submit(_run, job, episode_id, folder, policy, fingerprint, keep_record,
                                                getattr(log, 'run_id', run_directory.name),
                                                getattr(log, 'batch_id', None) or phase))
                worker_processes.update(getattr(self.pool, '_processes', None) or {})
            submitting = False
            outcomes = []
            # Future 缓存先完成的结果，主进程只按冻结回合顺序输出及合并。
            for index, (episode_id, folder, future) in enumerate(zip(episode_ids, directories, futures, strict=True)):
                operation = 'worker_result'
                status = None
                status, summary, rng, motion_metrics = future.result()
                operation = 'worker_log_merge'
                if on_episode is not None:
                    on_episode(index, summary, motion_metrics)
                log.merge_episode_logs(folder)
                record = None
                if status == 'completed' and keep_record:
                    operation = 'worker_record_read'
                    # 文件只由本次运行的本地子进程生成，包含原 CacheEpisode 类型。
                    record = torch.load(folder/'episode_record.pt', map_location='cpu', weights_only=False)
                    if record.policy_fingerprint != fingerprint or not record.terminal:
                        raise ValueError('Worker returned an incomplete or foreign policy rollout')
                    torch.set_rng_state(torch.tensor(list(rng), dtype=torch.uint8))
                outcomes.append(self.outcome_factory(episode_id, status, record, summary, motion_metrics))
            return outcomes
        except BaseException as error:
            failure = error
            write_failure(log, error, failure_details(
                log, error, operation, episode_id=episode_id, batch_id=getattr(log, 'batch_id', None) or phase,
                policy_fingerprint=fingerprint, worker_id=None,
                task_completed=operation in ('worker_log_merge', 'worker_record_read') and status == 'completed',
                worker_exit_status='pool_broken' if isinstance(error, BrokenProcessPool) else 'unknown',
                worker_states=[{'worker_id': process.name, 'process_id': pid, 'exitcode': process.exitcode}
                               for pid, process in worker_processes.items()]))
            raise
        finally:
            try:
                if failure is not None:
                    # 已取消的 Future 无需等待；不能取消的任务可能仍在写文件。
                    running = [future for future in futures if not future.cancel()]
                    while running:
                        try:
                            wait(running)
                            break
                        except KeyboardInterrupt:
                            running = [future for future in running if not future.done()]
                    # 进程池损坏时 Future 可能先失败，子进程要等管理线程回收。
                    broken = isinstance(failure, BrokenProcessPool) or any(
                        isinstance(future.exception(), BrokenProcessPool)
                        for future in futures if not future.cancelled())
                    if (submitting and isinstance(failure, KeyboardInterrupt)) or broken:
                        self.close()
                    if broken:
                        write_failure(log, failure, failure_details(
                            log, failure, 'worker_pool_shutdown', policy_fingerprint=fingerprint,
                            worker_id=None, worker_exit_status='pool_closed',
                            worker_states=[{'worker_id': p.name, 'process_id': pid, 'exitcode': p.exitcode}
                                           for pid, p in worker_processes.items()]))
                if (staging.resolve() != staging or
                        not samestat(staging.stat(follow_symlinks=False), owned_directory)):
                    raise RuntimeError(f'Worker temporary directory identity changed: {staging}')
                # Keep all staged evidence if the destination fails or a worker log cannot be read.
                _forward_child_diagnostics(log, directories, futures)
                rmtree(staging)
            except BaseException as cleanup_error:
                write_failure(log, cleanup_error, failure_details(
                    log, cleanup_error, 'worker_cleanup', policy_fingerprint=fingerprint,
                    worker_states=[{'worker_id': process.name, 'process_id': pid, 'exitcode': process.exitcode}
                                   for pid, process in worker_processes.items()]))
                if failure is None:
                    raise
                failure.add_note(f'Could not clean worker temporary directory {staging}: {cleanup_error!r}')

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
