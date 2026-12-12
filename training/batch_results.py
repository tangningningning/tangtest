"""训练结果的批次级发布与正式读取边界。"""

import hashlib
import json
import os
from pathlib import Path
import re


ATOMIC_BATCH_LAYOUT = 'atomic_batch_v1'
CHECKPOINT_NAME = 'training_checkpoint.pt'
RECOVERY_NAME = 'recovery_checkpoint.pt'
COMMIT_NAME = 'commit.json'
_BATCH = re.compile(r'batch-[0-9]{6}')
_EPISODE = re.compile(r'batch-(\d+)-episode-(\d+)')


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
    checkpoint_saved = record.get('checkpoint_saved', True)
    recovery_saved = record.get('recovery_state_saved', False)
    interval = record.get('checkpoint_interval_episodes')
    if (record['layout'] != ATOMIC_BATCH_LAYOUT
            or record['run_id'] != directory.parent.parent.name
            or batch_directory(directory.parent.parent, record['completed_episodes']) != directory
            or record['completed_episodes'] <= record['start_episode']
            or not {'episodes.jsonl', 'training.jsonl'} <= files.keys()
            or type(checkpoint_saved) is not bool
            or type(recovery_saved) is not bool
            or checkpoint_saved != (CHECKPOINT_NAME in files)
            or recovery_saved != (RECOVERY_NAME in files)
            or (checkpoint_saved and recovery_saved)
            or (interval is not None and (type(interval) is not int or interval < 1
                or checkpoint_saved != (record['completed_episodes'] % interval == 0
                                        or record['stage'] == 'completed')))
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
        if (record['start_episode'] != previous['completed_episodes']
                or record['ppo_updates'] not in (previous['ppo_updates'], previous['ppo_updates'] + 1)
                or (record.get('ppo_update_opportunity') is not None
                    and previous.get('ppo_update_opportunity') is not None
                    and record['ppo_update_opportunity'] != previous['ppo_update_opportunity'] + 1)):
            raise ValueError(f'Noncontiguous committed training batches: {path}')
    return batches


def latest_checkpoint(run):
    """返回最近已提交边界的周期检查点或中间批次恢复状态。"""
    for directory, record in reversed(committed_batches(run)):
        if record.get('checkpoint_saved', True):
            return directory / CHECKPOINT_NAME
        if record.get('recovery_state_saved', False):
            return directory / RECOVERY_NAME
    return None


def publish_batch(stage, destination, progress, *, start, batch_id, fingerprint, episode_ids,
                  snapshot_count, task_count, task_sha256, checkpoint_saved, checkpoint_interval,
                  ppo_update_opportunity):
    """关闭日志和权重文件后发布同卷目录。批次目录名与其中的提交记录共同界定可见性。"""
    checkpoint = stage / CHECKPOINT_NAME
    recovery = stage / RECOVERY_NAME
    if (destination.exists() or type(checkpoint_saved) is not bool
            or type(checkpoint_interval) is not int or checkpoint_interval < 1
            or type(ppo_update_opportunity) is not int or ppo_update_opportunity < 1
            or checkpoint_saved != (progress.completed_episodes % checkpoint_interval == 0
                                    or progress.stage == 'completed')
            or checkpoint.is_file() != checkpoint_saved
            or recovery.is_file() == checkpoint_saved):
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
    if ([entry['episode_id'] for entry in episodes] != episode_ids
            or any(entry['status'] != 'completed' for entry in episodes)
            or len(update) != 1 or update[0]['batch_id'] != batch_id
            or update[0]['updated_policy_fingerprint'] != fingerprint):
        raise ValueError(f'Incomplete or inconsistent training records: {stage}')
    with (stage / COMMIT_NAME).open('x', encoding='utf-8') as stream:
        json.dump({'layout': ATOMIC_BATCH_LAYOUT, 'run_id': destination.parent.parent.name,
                   'batch_id': batch_id, 'start_episode': start,
                   'completed_episodes': progress.completed_episodes,
                   'ppo_updates': progress.ppo_updates,
                   'ppo_update_opportunity': ppo_update_opportunity,
                   'checkpoint_saved': checkpoint_saved,
                   'recovery_state_saved': not checkpoint_saved,
                   'checkpoint_interval_episodes': checkpoint_interval,
                   'stage': progress.stage, 'policy_fingerprint': fingerprint,
                   'snapshot_count': snapshot_count, 'task_count': task_count, 'task_sha256': task_sha256,
                   'file_count': len(files), 'files': files}, stream, ensure_ascii=False, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    stage.rename(destination)


def training_result_records(run, name, end):
    """新运行只读已发布批次，历史运行按完整训练回合过滤。"""
    run = Path(run)
    snapshot = run_snapshot(run)
    if snapshot.get('training_result_layout') != ATOMIC_BATCH_LAYOUT:
        size = snapshot['configurations']['cache']['complete_episodes_per_batch']
        def eligible(episode_id):
            match = _EPISODE.fullmatch(episode_id or '')
            if match is None:
                return False
            number, episode = match.groups()
            return 0 < int(number) * size <= end and 1 <= int(episode) <= size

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
        current = latest_checkpoint(run)
        if current is None or path != current:
            raise ValueError(f'Only the latest committed training checkpoint may be resumed: {path}')
        return path
    run = path if path.is_dir() else path.parent
    if run_snapshot(run).get('training_result_layout') == ATOMIC_BATCH_LAYOUT:
        current = latest_checkpoint(run)
        if current is None:
            raise ValueError(f'No complete training checkpoint yet: {run}')
        if path != run and path.name not in (CHECKPOINT_NAME, RECOVERY_NAME):
            raise ValueError(f'Invalid training checkpoint path: {path}')
        return current
    return path


def checkpoint_commit(path):
    path = Path(path).resolve()
    directory = path.parent
    if directory.parent.name != 'batches' or not _BATCH.fullmatch(directory.name):
        raise ValueError(f'Training checkpoint is outside a committed batch: {path}')
    record = _commit(directory)
    valid_name = (CHECKPOINT_NAME if record.get('checkpoint_saved', True) else RECOVERY_NAME)
    if (path.name != valid_name or valid_name not in record['files']
            or sha256_file(path) != record['files'][valid_name]['sha256']):
        raise ValueError(f'Training checkpoint digest mismatch: {path}')
    for batch, entry in committed_batches(directory.parent.parent):
        if entry['completed_episodes'] > record['completed_episodes']:
            break
        for name in ('episodes.jsonl', 'training.jsonl'):
            if sha256_file(batch / name) != entry['files'][name]['sha256']:
                raise ValueError(f'Committed training log digest mismatch: {batch / name}')
    return record
