"""按 3×3 路网的一秒车辆轨迹生成任务，按时隙顺序回放。"""
import argparse
from collections import Counter
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from core.project_configuration import DEFAULT_PROJECT_CONFIG, file_hash, read_project_config
from core.task_records import TASK_COLUMNS, decode_tasks, task_record_rows
from simulation.task_generation import TASK_TYPES, ZIPF_EXPONENT, ZIPF_PROBABILITIES, TaskGenerator
from simulation.trajectory_replay import GRID3_DIR, GRID3_SECONDS, _csv_file_identity, grid3_rows


TASK_DIR = Path('data/tasks/3-3-grid/10h')


def vehicle_slots(trajectory, metadata):
    """逐秒读取在线车辆。只用车辆编号和时隙关联任务，坐标留在原轨迹中。"""
    seen = set()
    total = 0
    seconds = 0
    for seconds, rows in grid3_rows(trajectory):
        seen.update(rows)
        total += len(rows)
        yield seconds, list(rows)

    expected = metadata['seconds'], metadata['rows'], metadata['vehicles']
    if (seconds, total, len(seen)) != expected or seconds != GRID3_SECONDS:
        raise ValueError("轨迹时长、车辆时隙总数或车辆总数与 10 小时数据不一致")


@lru_cache(maxsize=4)
def _grid3_task_index(identity):
    """构建 JSONL 时隙偏移及全局任务序号，按文件身份在进程内复用。"""
    records = identity[0]
    digest = hashlib.sha256()
    index, sequence = [], 0
    with records.open('rb') as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            digest.update(line)
            row = json.loads(line)
            if not isinstance(row, list):
                raise ValueError("3×3 任务文件每行必须是一个时隙的任务列表")
            index.append((offset, sequence))
            sequence += len(row)
    if _csv_file_identity(records) != identity:
        raise ValueError("任务归档在建立索引时发生变化")
    return tuple(index), sequence, digest.hexdigest()


@lru_cache(maxsize=4)
def _trajectory_hash(identity):
    return file_hash(identity[0])


class FrozenTaskSource:
    """按当前车辆集合回放任务，不预取下一时隙，不重新采样。"""

    def __init__(self, archive, *, start_time_s=1, end_time_s=None, index=None):
        self.archive = archive
        self.start_time_s = start_time_s
        self.end_time_s = archive['manifest']['last_slot'] if end_time_s is None else end_time_s
        self.index = index
        self.last_slot = 0
        self.next_task_sequence = 0
        self.stream = None

    def read_slot(self, slot, source_time_s, vehicles):
        manifest = self.archive['manifest']
        last_slot = manifest['last_slot']
        expected_time = self.start_time_s + slot - 1 if type(slot) is int else None
        if (expected_time is None or slot != self.last_slot + 1
                or expected_time > self.end_time_s
                or source_time_s != expected_time or manifest['artifact_type'] != 'grid3_tasks'):
            raise ValueError("任务回放必须按窗口时隙及对应源秒顺序读取")
        if self.stream is None:
            self.stream = self.archive['records'].open(encoding='utf-8')
            if self.index is not None:
                offset, self.next_task_sequence = self.index[self.start_time_s - 1]
                self.stream.seek(offset)
        line = self.stream.readline()
        if not line:
            raise ValueError(f"任务文件缺少时隙 {slot}")
        row = json.loads(line)
        tasks = decode_tasks(row, expected_time, vehicles, self.next_task_sequence)
        if expected_time == last_slot and self.stream.readline():
            raise ValueError("任务文件包含额外时隙")
        if expected_time != slot:
            # 运行时 ID 前缀必须与局部槽一致；后缀保留归档的全局序号。
            tasks = tuple(replace(task, slot=slot, task_id=f'{slot}:{sequence}')
                          for sequence, task in enumerate(tasks, self.next_task_sequence))
        self.next_task_sequence += len(tasks)
        self.last_slot = slot
        return tasks

    def close(self):
        if self.stream is not None:
            self.stream.close()


def grid3_inputs(root):
    """唯一正式输入，校验实际字节并返回可复用任务索引及数据身份。"""
    root = Path(root).resolve()
    directory = root / TASK_DIR
    path = directory / 'dataset_manifest.json'
    raw = path.read_bytes()
    manifest = json.loads(raw)
    records = directory / 'task_records.jsonl'
    trajectory = root / GRID3_DIR / 'vehicle_simulation.csv'
    metadata_path = trajectory.with_name('generation.json')
    generation_bytes = metadata_path.read_bytes()
    metadata = json.loads(generation_bytes)
    index, total, digest = _grid3_task_index(_csv_file_identity(records))
    trajectory_digest = _trajectory_hash(_csv_file_identity(trajectory))
    if (manifest['artifact_type'] != 'grid3_tasks' or manifest['task_columns'] != list(TASK_COLUMNS)
            or manifest['last_slot'] != GRID3_SECONDS or manifest['zipf_exponent'] != ZIPF_EXPONENT
            or manifest['service_probabilities'] != ZIPF_PROBABILITIES.tolist()
            or manifest['trajectory_sha256'] != trajectory_digest
            or manifest['last_slot'] != len(index) or manifest['task_count'] != total
            or manifest['records_sha256'] != digest
            or (metadata['seconds'], metadata['rows']) != (GRID3_SECONDS, total)):
        raise ValueError("冻结任务与 3×3 轨迹或清单不一致")
    hashes = dict(trajectory=trajectory_digest, task_records=digest,
                  task_manifest=hashlib.sha256(raw).hexdigest(),
                  generation=hashlib.sha256(generation_bytes).hexdigest())
    return dict(dataset_id=f'grid3_10h_{trajectory_digest[:12]}', archive=dict(manifest=manifest, records=records),
                task_index=index, trajectory=trajectory, task_manifest=path, metadata_path=metadata_path,
                metadata=metadata, source_files_sha256=hashes,
                fingerprints={trajectory: hashes['trajectory'], records: hashes['task_records'],
                              path: hashes['task_manifest'], metadata_path: hashes['generation']})


def open_task_source(root, *, start_time_s=1, end_time_s=GRID3_SECONDS, inputs=None):
    """按源秒打开窗口；复用已验证的冻结任务身份。"""
    if (type(start_time_s) is not int or type(end_time_s) is not int
            or not 1 <= start_time_s <= end_time_s <= GRID3_SECONDS):
        raise ValueError("任务回放窗口超出 3×3 数据范围")
    data = grid3_inputs(root) if inputs is None else inputs
    return FrozenTaskSource(data['archive'], start_time_s=start_time_s, end_time_s=end_time_s,
                            index=data['task_index'])


def grid3_task_count(inputs, start_time_s, end_time_s):
    """用已验证的任务序号差计数，与正式归档的任务权重严格一致。"""
    if not 1 <= start_time_s <= end_time_s <= GRID3_SECONDS:
        raise ValueError("任务计数窗口超出 3×3 数据范围")
    stop = (inputs['task_index'][end_time_s][1] if end_time_s < GRID3_SECONDS
            else inputs['archive']['manifest']['task_count'])
    return stop - inputs['task_index'][start_time_s-1][1]


def verify_tasks(archive, trajectory, metadata):
    """用正式回放接口逐车核验，并独立重置随机序列检查可复现性。"""
    generator = TaskGenerator(seed=archive['manifest']['task_seed'], slot_duration_s=1)
    counts = Counter()
    with closing(FrozenTaskSource(archive)) as source:
        for slot, vehicles in vehicle_slots(trajectory, metadata):
            tasks = source.read_slot(slot, slot, vehicles)
            if tasks != tuple(generator.generate_slot_tasks(vehicles, slot)):
                raise ValueError(f"时隙 {slot} 的任务与固定种子重放结果不同")
            counts.update(task.service_type for task in tasks)
    return {service: counts[service] for service in TASK_TYPES}


def generate_archive(root, config_path):
    """先写临时目录，通过整批回放校验后一次发布，拒绝覆盖已有任务。"""
    root, config, _ = read_project_config(root, config_path)
    seed = config['experiment']['task_arrivals']['task_seed']
    if type(seed) is not int or seed < 0:
        raise ValueError("任务生成需要固定的非负整数种子")
    directory = root / TASK_DIR
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"任务目录已存在，未覆盖：{directory}")

    trajectory = root / GRID3_DIR / 'vehicle_simulation.csv'
    metadata = json.loads((trajectory.parent / 'generation.json').read_text(encoding='utf-8'))
    generator = TaskGenerator(seed=seed, slot_duration_s=1)
    manifest = {
        'artifact_type': 'grid3_tasks', 'task_columns': list(TASK_COLUMNS),
        'trajectory_sha256': file_hash(trajectory), 'last_slot': metadata['seconds'],
        'task_seed': seed, 'zipf_exponent': ZIPF_EXPONENT,
        'service_probabilities': ZIPF_PROBABILITIES.tolist(), 'numpy_version': np.__version__,
    }
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        staging = Path(temp)
        records = staging / 'task_records.jsonl'
        with records.open('x', encoding='utf-8', newline='\n') as stream:
            for slot, vehicles in vehicle_slots(trajectory, metadata):
                tasks = generator.generate_slot_tasks(vehicles, slot)
                rows = task_record_rows(slot, tasks)
                stream.write(json.dumps(rows, separators=(',', ':'), ensure_ascii=False) + '\n')

        manifest['records_sha256'] = file_hash(records)
        counts = verify_tasks({'manifest': manifest, 'records': records}, trajectory, metadata)
        if file_hash(trajectory) != manifest['trajectory_sha256'] or file_hash(records) != manifest['records_sha256']:
            raise ValueError("任务生成期间轨迹或任务文件发生变化")
        manifest['task_count'] = sum(counts.values())
        manifest['service_type_counts'] = counts
        (staging / 'dataset_manifest.json').write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        staging.rename(directory)
    return directory, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description='从 3×3 路网完整轨迹生成 10 小时任务')
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--config', default=DEFAULT_PROJECT_CONFIG)
    args = parser.parse_args(argv)
    path, manifest = generate_archive(args.project_root, args.config)
    print(f"已核验 {manifest['last_slot']} 个时隙，生成 {manifest['task_count']} 个任务，保存至 {path}")
