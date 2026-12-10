"""Run artifacts, JSONL logs and reproducible experiment snapshots."""

from collections.abc import Mapping
from dataclasses import is_dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

import torch

from core.project_configuration import file_hash
from preparation.prepare_task_arrivals import task_record_rows
from training.batch_results import COMMIT_NAME, committed_batches


def json_value(value):
    """将不可变映射、数据类和张量转换为标准JSON值。"""
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if is_dataclass(value):
        return {k: json_value(getattr(value, k)) for k in value.__dataclass_fields__}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


class ExperimentLog:
    """标准库JSONL日志；每条记录立即刷新，保留中断诊断。"""
    def __init__(self, directory, snapshot, *, diagnostic_log=None, run_id=None, batch_id=None):
        mode = snapshot.get('mode')
        self.training_monitoring = mode in ('train', 'train-batch', 'rollout-worker')
        default_profile = 'training' if self.training_monitoring else 'evaluation'
        self.log_profile = snapshot.get('log_profile', default_profile)
        if self.log_profile not in ('training', 'evaluation', 'diagnostic'):
            raise ValueError(f'Unknown experiment log profile: {self.log_profile}')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.diagnostic_log = diagnostic_log
        self.run_id = run_id or self.directory.name
        self.batch_id = batch_id
        self.policy_fingerprint = snapshot.get('policy_fingerprint')
        self.propagate_interrupt = mode == 'train-batch'
        with (self.directory / 'configuration_snapshot.json').open('x', encoding='utf-8') as stream:
            json.dump(json_value(dict(snapshot, log_profile=self.log_profile)), stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        self.streams = {}
        self.snapshot_ids = set()
        self.task_digest = hashlib.sha256()
        self.task_count = 0

    def write(self, kind, record):
        if kind not in self.streams:
            self.streams[kind] = (self.directory / (kind+'.jsonl')).open('x', encoding='utf-8')
        stream = self.streams[kind]
        stream.write(json.dumps(json_value(record), ensure_ascii=False, allow_nan=False)+'\n')
        stream.flush()

    def close(self):
        for stream in self.streams.values():
            stream.close()

    def capture_snapshot(self, episode_id, snapshot):
        """保留任务规范摘要与快照身份，按需序列化完整求解输入。"""
        if not snapshot.ready_for_solve or snapshot.mode != 'dynamic_joint':
            raise ValueError('Actual input log requires a ready dynamic joint snapshot')
        slot = snapshot.environment
        record = {'episode_id': episode_id, 'slot': slot.slot, 'source_time_s': slot.source_time_s,
                  'snapshot_content_hash': snapshot.snapshot_content_hash,
                  'task_columns': ['task_id', 'vehicle_id', 'slot', 'service_type', 'data_bits', 'cpu_cycles'],
                  'tasks': task_record_rows(slot.slot, slot.tasks)}
        if self.log_profile == 'diagnostic':
            record['solve_snapshot'] = snapshot.to_record()
        self._write_snapshot_record(record)

    def _write_snapshot_record(self, record):
        key = (record['episode_id'], record['slot'])
        if key in self.snapshot_ids:
            raise ValueError(f'Duplicate snapshot: {key}')
        content = record['tasks']
        self.write('snapshots', record)
        for row in content:
            self.task_digest.update((json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n').encode('utf-8'))
        self.task_count += len(content)
        self.snapshot_ids.add(key)

    def merge_episode_logs(self, directory):
        """按冻结回合顺序追加工作进程日志与原始任务摘要。"""
        for path in sorted(directory.glob('*.jsonl')):
            if path.stem == 'diagnostics':
                continue  # EpisodeWorkers forwards these to the run diagnostic log.
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    if path.stem == 'snapshots':
                        self._write_snapshot_record(record)
                    else:
                        self.write(path.stem, record)

    def sync(self, kind=None):
        streams = self.streams.values() if kind is None else (self.streams[kind],)
        for stream in streams:
            stream.flush()
            os.fsync(stream.fileno())

    def write_manifest(self, status):
        """新运行目录只写一次清单，中断产物明确标记状态。"""
        path = self.directory/'manifest.json'
        if path.exists():
            raise FileExistsError(path)
        files = [file for file in self.directory.iterdir() if file.is_file()]
        formal = self.directory/'mappo_formal'
        if formal.is_dir():
            files.extend(formal/name for name in ('cache_policy_best.pt', 'metadata.json'))
        batches = committed_batches(self.directory)
        files.extend(directory / COMMIT_NAME for directory, _ in batches)
        strategies = self.directory / 'evaluation_strategies'
        if strategies.is_dir():
            files.extend(strategies.glob('selection-*.pt'))
        pending = self.directory/'manifest.pending'
        with pending.open('x', encoding='utf-8') as stream:
            json.dump({'schema_version': 1, 'run_id': self.directory.name, 'status': status,
                       'snapshot_count': (sum(entry['snapshot_count'] for _, entry in batches)
                                          if batches else len(self.snapshot_ids)),
                       'task_count': (sum(entry['task_count'] for _, entry in batches)
                                      if batches else self.task_count),
                       'canonical_task_order': 'capture order; vehicle_id ascending within snapshot',
                       'canonical_task_encoding': 'UTF-8 compact JSON arrays with LF',
                       'canonical_task_batch_sha256': None if batches else self.task_digest.hexdigest(),
                       'committed_task_digests': {directory.name: entry['task_sha256'] for directory, entry in batches},
                       'files_sha256': {file.relative_to(self.directory).as_posix(): file_hash(file)
                                        for file in sorted(files)}},
                      stream, ensure_ascii=False, indent=2, allow_nan=False)
        pending.rename(path)


def experiment_version(prepared):
    """记录实际代码、配置、冻结制品和 Conda 运行环境版本。"""
    root = prepared['root']
    def git_value(*arguments):
        try:
            result = subprocess.run(('git','-C',str(root),*arguments), capture_output=True,
                                    text=True,encoding='utf-8',errors='replace',check=False,timeout=15)
        except (OSError,subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git_value('rev-parse','HEAD')
    branch = git_value('branch','--show-current')
    git_status = git_value('status','--porcelain')
    environment = prepared['runtime_environment']
    runtime = {}
    for name in ('numpy','torch','PyMuPDF'):
        try:
            runtime[name] = version(name)
        except PackageNotFoundError:
            runtime[name] = None
    inputs = prepared['input_fingerprints']
    archive = prepared.get('task_arrival_archive')
    frozen = archive['records'].with_name('dataset_manifest.json') if archive else None
    weights = prepared['informer_artifact_paths'].get('weights_path')
    return {
        'git': {'commit':commit,'branch':branch or None,
                'working_tree_clean':None if git_status is None else not git_status},
        'python_sha256': {Path(item['path']).relative_to(root).as_posix(): item['sha256']
                          for item in prepared['training_source_files'].values()},
        'configuration_sha256': inputs[prepared['paths']['project']],
        'model2_pdf_sha256': inputs[root/'模型2.pdf'],
        'frozen_task_manifest_sha256': inputs.get(frozen),
        'informer_weights_sha256': inputs.get(weights),
        'conda': {'environment':Path(sys.prefix).name, 'python_version':sys.version.split()[0],
                  'packages':environment['conda_packages'], 'pip_packages':environment['pip_packages'],
                  'identity_sha256':prepared['runtime_environment_sha256'], 'runtime_distributions':runtime},
    }


def configuration_snapshot(system):
    """保存配置内容、代码和制品标识，不扫描或泄漏未来车辆状态。"""
    p = system.settings
    paths = dict(p['paths'])
    paths.update(p['informer_artifact_paths'])
    paths.update({path.name: path for path in p['reference_artifacts']})
    paths.update(model=p['root']/'模型2.pdf', source_metadata=p['metadata_path'], split_manifest=p['manifest_path'])
    if p['policy_path'] is not None:
        paths['cache_policy'] = p['policy_path']
        paths['cache_policy_metadata'] = p['policy_path'].with_name('metadata.json')
    source_files = {key: {'path': str(path), 'sha256': p['input_fingerprints'][path]} for key, path in paths.items()}
    source_files.update(p['training_source_files'])
    archive = p.get('task_arrival_archive')
    return {'topology_id': p['topology_id'], 'experiment_version': experiment_version(p),
            'effective_configuration_sha256': p['effective_configuration_sha256'],
            'node_index_by_id': dict(p['topology'].node_index_by_id),
            'edge_index_by_id': dict(p['topology'].edge_index_by_id),
            'mode': system.mode, 'uav_solver_mode': system.uav_solver_mode,
            'configurations': p['documents'], 'data_manifest': p['manifest'],
            'rsu_service_popularity': p['rsu_popularity_metadata'],
            'registered_task_arrivals': archive['manifest']['dataset_id'] if archive else None,
            'execution_episodes': p['jobs'], 'model_selection_episodes': p['selection_jobs'],
            'source_metadata': p['metadata'], 'validated_input_sha256': {
                str(path): digest for path, digest in p['input_fingerprints'].items()}, 'source_files': source_files,
            'initial_policy_fingerprint': system.networks.fingerprint(),
            'policy_training_provenance': p['policy_metadata'],
            'randomness': 'Explicit episode task/torch seeds; versioned GA master/snapshot seeds and independent lookahead GA namespace; candidate task streams retain their existing protocol'}
