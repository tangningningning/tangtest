"""用 Windows spawn 独立采集冻结策略回合，并按计划顺序交回日志。"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import torch


_system = _policy = _batch = None


def _initialize(root, config_path, threads):
    from simulation_runner import IntegratedSystem
    from system_configuration import validate_configuration
    global _system
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _system = IntegratedSystem(validate_configuration(root, config_path, mode='train'))


def _run(job, episode_id, directory, policy_path, fingerprint, keep_record):
    from cache_mappo_training import FrozenCollectionBatch
    from simulation_runner import ExperimentLog, run_complete_episode
    global _policy, _batch
    directory = Path(directory)
    log = ExperimentLog(directory, {'mode': 'rollout-worker', 'policy_fingerprint': fingerprint})
    try:
        if _policy != policy_path:
            _system.networks.load_state_dict(torch.load(policy_path, map_location='cpu', weights_only=True))
            _batch = FrozenCollectionBatch(_system.networks)
            if _batch.fingerprint != fingerprint:
                raise ValueError('Worker policy does not match the frozen batch')
            _policy = policy_path
        torch.manual_seed(job['torch_seed'])
        outcome = run_complete_episode(_system.new_episode(_batch, job), log, episode_id)
        if keep_record and outcome.status == 'completed':
            torch.save(outcome.record, directory/'episode_record.pt')
        return outcome.status, outcome.summary, bytes(torch.get_rng_state().tolist()) if keep_record else None
    except (Exception, KeyboardInterrupt) as error:
        details = {'episode_id': episode_id, 'status': 'interrupted', 'phase': 'rollout_worker',
                   'error_type': type(error).__name__, 'reason': str(error), 'ppo_eligible': False}
        log.write('diagnostics', details)
        log.write('episodes', details)
        return 'interrupted', details, None
    finally:
        log.close()


class EpisodeWorkers:
    def __init__(self, settings, workers, threads):
        self.pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=_initialize, initargs=(settings['root'], settings['paths']['project'], threads))

    def collect(self, system, jobs, episode_ids, log, phase, *, keep_record):
        from simulation_runner import EpisodeOutcome
        staging = log.directory / ('worker-' + phase)
        staging.mkdir()
        policy = staging/'frozen_policy.pt'
        fingerprint = system.networks.fingerprint()
        torch.save(system.networks.state_dict(), policy)
        directories = [staging/episode_id for episode_id in episode_ids]
        futures = [self.pool.submit(_run, job, episode_id, folder, policy, fingerprint, keep_record)
                   for job, episode_id, folder in zip(jobs, episode_ids, directories, strict=True)]
        outcomes = []
        for episode_id, folder, future in zip(episode_ids, directories, futures, strict=True):
            status, summary, rng = future.result()
            log.merge_episode_logs(folder)
            record = None
            if status == 'completed' and keep_record:
                # 文件只由本次运行的本地子进程生成，包含原 CacheEpisode 类型。
                record = torch.load(folder/'episode_record.pt', map_location='cpu', weights_only=False)
                if record.policy_fingerprint != fingerprint or not record.terminal:
                    raise ValueError('Worker returned an incomplete or foreign policy rollout')
                torch.set_rng_state(torch.tensor(list(rng), dtype=torch.uint8))
            outcomes.append(EpisodeOutcome(episode_id, status, record, summary))
        for folder in directories:
            for path in folder.iterdir():
                path.unlink()
            folder.rmdir()
        policy.unlink()
        staging.rmdir()
        return outcomes

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
