"""训练结果的批次级发布与正式读取边界。"""

import hashlib
import json
import os
from pathlib import Path
import re


ATOMIC_BATCH_LAYOUT = 'atomic_batch_v1'
CHECKPOINT_NAME = 'training_checkpoint.pt'
COMMIT_NAME = 'commit.json'
_BATCH = re.compile(r'batch-[0-9]{6}')
_EPISODE = re.compile(r'(batch|selection)-(\d+)-episode-(\d+)')


def result_jsonl(path):
    if path.is_file():
        with path.open(encoding='utf-8-sig') as stream:
            for line in stream:
                if line.endswith('\n') and line.strip():
                    yield json.loads(line)


def run_snapshot(directory):
    path = Path(directory) / 'configuration_snapshot.json'
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}


def sha256_file(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def batch_directory(run, completed):
    return Path(run) / 'batches' / f'batch-{completed:06d}'


def _commit(directory):
    path = directory / COMMIT_NAME
    if not path.is_file():
        raise ValueError(f'Published training batch has no commit marker: {directory}')
    record = json.loads(path.read_text(encoding='utf-8'))
    files = record['files']
    if (record['layout'] != ATOMIC_BATCH_LAYOUT
            or record['run_id'] != directory.parent.parent.name
            or batch_directory(directory.parent.parent, record['completed_episodes']) != directory
            or record['completed_episodes'] <= record['start_episode']
            or not {'episodes.jsonl', 'training.jsonl', CHECKPOINT_NAME} <= files.keys()
            or any(Path(name).name != name or not (directory / name).is_file()
                   or (directory / name).stat().st_size != entry['size_bytes']
                   for name, entry in files.items())):
        raise ValueError(f'Invalid committed training batch: {directory}')
    return record


def committed_batches(run):
    run = Path(run)
    directory = run / 'batches'
    if not directory.is_dir():
        return []
    batches = [(path, _commit(path)) for path in sorted(directory.iterdir())
               if path.is_dir() and _BATCH.fullmatch(path.name)]
    for (_, previous), (path, record) in zip(batches, batches[1:]):
        if record['start_episode'] != previous['completed_episodes']:
            raise ValueError(f'Noncontiguous committed training batches: {path}')
    return batches


def publish_batch(stage, destination, progress, *, start, batch_id, fingerprint, selection, episode_ids,
                  snapshot_count, task_count, task_sha256):
    """关闭日志和权重文件后发布同卷目录。批次目录名与其中的提交记录共同界定可见性。"""
    checkpoint = stage / CHECKPOINT_NAME
    if destination.exists() or not checkpoint.is_file():
        raise ValueError(f'Training batch cannot be published: {destination}')
    files = {}
    for path in sorted(stage.iterdir()):
        if not path.is_file() or path.name == COMMIT_NAME:
            raise ValueError(f'Unexpected staged training file: {path}')
        with path.open('rb+') as stream:
            os.fsync(stream.fileno())
            if path.suffix == '.jsonl':
                digest, count = hashlib.sha256(), 0
                for line in stream:
                    if not line.strip() or not line.endswith(b'\n'):
                        raise ValueError(f'Incomplete staged JSONL record: {path}')
                    digest.update(line)
                    count += 1
                digest = digest.hexdigest()
            else:
                digest, count = hashlib.file_digest(stream, 'sha256').hexdigest(), None
        files[path.name] = {'size_bytes': path.stat().st_size, 'sha256': digest, 'records': count}
    episodes = list(result_jsonl(stage / 'episodes.jsonl'))
    update = list(result_jsonl(stage / 'training.jsonl'))
    development = list(result_jsonl(stage / 'model_selection.jsonl'))
    if ([entry['episode_id'] for entry in episodes] != episode_ids
            or any(entry['status'] != 'completed' for entry in episodes)
            or len(update) != 1 or update[0]['batch_id'] != batch_id
            or update[0]['updated_policy_fingerprint'] != fingerprint
            or development != ([selection] if selection is not None else [])
            or selection is not None and selection['policy_fingerprint'] != fingerprint):
        raise ValueError(f'Incomplete or inconsistent training records: {stage}')
    with (stage / COMMIT_NAME).open('x', encoding='utf-8') as stream:
        json.dump({'layout': ATOMIC_BATCH_LAYOUT, 'run_id': destination.parent.parent.name,
                   'batch_id': batch_id, 'start_episode': start,
                   'completed_episodes': progress.completed_episodes,
                   'ppo_updates': progress.ppo_updates, 'selection_count': progress.selection_count,
                   'stage': progress.stage, 'policy_fingerprint': fingerprint,
                   'selection_id': None if selection is None else selection['selection_id'],
                   'snapshot_count': snapshot_count, 'task_count': task_count, 'task_sha256': task_sha256,
                   'file_count': len(files), 'files': files}, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    stage.rename(destination)


def training_result_records(run, name, end):
    """新运行只读已发布批次，历史运行按已提交回合和已结算选模过滤。"""
    run = Path(run)
    snapshot = run_snapshot(run)
    if snapshot.get('training_result_layout') != ATOMIC_BATCH_LAYOUT:
        size = snapshot['configurations']['cache']['complete_episodes_per_batch']
        evaluations = {row['training_episodes'] for row in result_jsonl(run / 'model_selection.jsonl')
                       if 0 < row['training_episodes'] <= end}

        def eligible(episode_id):
            match = _EPISODE.fullmatch(episode_id or '')
            if match is None:
                return False
            kind, number, episode = match.groups()
            if kind == 'selection':
                return int(number) in evaluations
            return 0 < int(number) * size <= end and 1 <= int(episode) <= size

        if name == 'model_selection.jsonl':
            yield from (row for row in result_jsonl(run / name) if row['training_episodes'] in evaluations)
        else:
            complete = {row['episode_id'] for row in result_jsonl(run / 'episodes.jsonl')
                        if row.get('status') == 'completed' and eligible(row.get('episode_id'))}
            if name == 'training.jsonl':
                yield from (row for row in result_jsonl(run / name)
                            if row.get('episode_ids') and all(episode in complete for episode in row['episode_ids']))
            else:
                yield from (row for row in result_jsonl(run / name) if row.get('episode_id') in complete
                            and (name != 'episodes.jsonl' or row.get('status') == 'completed'))
        return
    for directory, record in committed_batches(run):
        if record['completed_episodes'] > end:
            break
        if name in record['files']:
            path = directory / name
            if sha256_file(path) != record['files'][name]['sha256']:
                raise ValueError(f'Committed training result digest mismatch: {path}')
            yield from result_jsonl(path)


def selected_checkpoint(path):
    """兼容旧文件路径，同时允许恢复新布局中的运行目录或具体已提交检查点。"""
    path = Path(path).resolve()
    if path.parent.parent.name == 'batches' and _BATCH.fullmatch(path.parent.name):
        run = path.parent.parent.parent
        batches = committed_batches(run)
        if not batches or path != batches[-1][0] / CHECKPOINT_NAME:
            raise ValueError(f'Only the latest committed training checkpoint may be resumed: {path}')
        return path
    run = path if path.is_dir() else path.parent
    if run_snapshot(run).get('training_result_layout') == ATOMIC_BATCH_LAYOUT:
        batches = committed_batches(run)
        if not batches:
            raise ValueError(f'No committed training batch: {run}')
        if path != run and path.name != CHECKPOINT_NAME:
            raise ValueError(f'Invalid training checkpoint path: {path}')
        return batches[-1][0] / CHECKPOINT_NAME
    return path


def checkpoint_commit(path):
    path = Path(path).resolve()
    directory = path.parent
    if directory.parent.name != 'batches' or not _BATCH.fullmatch(directory.name):
        raise ValueError(f'Training checkpoint is outside a committed batch: {path}')
    record = _commit(directory)
    if path.name != CHECKPOINT_NAME or sha256_file(path) != record['files'][CHECKPOINT_NAME]['sha256']:
        raise ValueError(f'Training checkpoint digest mismatch: {path}')
    return record
