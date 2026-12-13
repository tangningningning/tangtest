"""从已提交的 MAPPO 实验日志生成论文图和可复核的 CSV。"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from training.batch_results import ATOMIC_BATCH_LAYOUT, committed_batches, training_result_records


EPISODE_FIELDS = ('episode', 'reward', 'mean_task_delay_s', 'mean_task_weighted_normalized_delay',
                  'mean_slot_weighted_normalized_delay',
                  'actual_cache_hit_rate', 'cache_configuration_changes',
                  'uav_distance_m', 'cloud_offload_ratio', 'p95_task_delay_s',
                  'uav_movement_cost', 'cache_update_cost', 'completed_tasks')
PPO_FIELDS = ('ppo_update', 'completed_episodes', 'actor_loss', 'critic_loss',
              'approx_kl', 'clip_fraction', 'entropy', 'actor_valid_samples',
              'actual_ppo_epochs', 'explained_variance')
EPISODE_FIGURES = (
    ('01_reward', 'reward', 'Episode Reward', False),
    ('02_task_delay', 'mean_task_delay_s', 'Mean Task Delay (s)', False),
    ('03_normalized_delay', 'mean_task_weighted_normalized_delay', 'Mean Task-Weighted Normalized Delay', False),
    ('04_cache_hit_rate', 'actual_cache_hit_rate', 'Actual Cache Hit Rate (%)', True),
    ('05_cache_updates', 'cache_configuration_changes', 'Cache Configuration Changes', False),
    ('06_uav_distance', 'uav_distance_m', 'UAV Travel Distance (m)', False),
    ('07_cloud_offload_ratio', 'cloud_offload_ratio', 'Cloud Offloading Ratio (%)', True),
)
PPO_FIGURES = (
    ('08_actor_loss', 'actor_loss', 'Actor Loss'),
    ('09_critic_loss', 'critic_loss', 'Critic Loss'),
    ('10_approx_kl', 'approx_kl', 'Approximate KL'),
    ('11_clip_fraction', 'clip_fraction', 'Clip Fraction'),
    ('12_entropy', 'entropy', 'Actor Entropy'),
    ('13_actor_valid_samples', 'actor_valid_samples', 'Valid Actor Samples'),
    ('14_ppo_epochs', 'actual_ppo_epochs', 'Executed PPO Epochs'),
    ('15_explained_variance', 'explained_variance', 'Explained Variance'),
)


def _jsonl(path):
    if not path.is_file():
        return
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            if line.endswith('\n') and line.strip():
                yield json.loads(line)


def _snapshot(run_dir):
    path = run_dir / 'configuration_snapshot.json'
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _finite(value):
    if type(value) in (int, float) and math.isfinite(value):
        return value
    return None


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values and all(v is not None for v in values) else None


def _complete(summary):
    slots = summary.get('slots')
    return summary.get('status') == 'completed' and type(slots) is int and slots > 0 and slots == summary.get('declared_slots')


def _complete_slots(rows, count):
    return (len(rows) == count and all(r.get('status') == 'completed' for r in rows)
            and {r.get('slot') for r in rows} == set(range(1, count + 1)))


def episode_metrics(episode, summary, slot_rows):
    """优先读取已结算回合汇总；缺失时只从完整逐时隙记录补足。"""
    if not _complete(summary):
        raise ValueError('Training curve requires a completed, fully settled episode')
    complete_rows = slot_rows if _complete_slots(slot_rows, summary['slots']) else ()
    reward = _finite(summary.get('cumulative_reward', summary.get('cumulative_utility')))
    if reward is None and complete_rows:
        values = [_finite(row.get('delay_reward', row.get('system_utility'))) for row in complete_rows]
        reward = math.fsum(values) if all(value is not None for value in values) else None
    delay = _finite(summary.get('mean_task_weighted_completion_delay_s'))
    if delay is None and complete_rows and all(
            isinstance(row.get('task_results'), dict) and len(row['task_results']) == row.get('task_count')
            for row in complete_rows):
        delay = _mean(_finite(task.get('completion_delay_s'))
                      for row in complete_rows for task in row['task_results'].values())
    normalized = _finite(summary.get('mean_task_weighted_normalized_delay'))
    slot_normalized = _finite(summary.get('mean_slot_weighted_normalized_delay', summary.get('mean_normalized_delay')))
    hit = _finite(summary.get('mean_actual_hit_rate'))
    if complete_rows:
        if normalized is None and all(isinstance(row.get('task_results'), dict) for row in complete_rows):
            normalized = _mean(_finite(task.get('normalized_completion_delay'))
                               for row in complete_rows for task in row['task_results'].values()
                               if isinstance(task, dict))
        if slot_normalized is None:
            slot_normalized = _mean(_finite(row.get('normalized_mean_delay')) for row in complete_rows)
        if normalized is None and all(
                type(row.get('task_count')) is int and row['task_count'] > 0
                and _finite(row.get('normalized_mean_delay')) is not None for row in complete_rows):
            total_tasks = sum(row['task_count'] for row in complete_rows)
            normalized = math.fsum(row['normalized_mean_delay']*row['task_count'] for row in complete_rows)/total_tasks
        if hit is None:
            hit = _mean(_finite(row.get('actual_hit_rate')) for row in complete_rows)
    changes = _finite(summary.get('cache_configuration_changes'))
    if changes is None and complete_rows and all(isinstance(row.get('cache_changed_nodes'), list) for row in complete_rows):
        changes = sum(bool(row['cache_changed_nodes']) for row in complete_rows)
    distance = _finite(summary.get('uav_total_distance_m'))
    if distance is None and complete_rows and all(isinstance(row.get('interval_displacements'), dict) for row in complete_rows):
        distance = math.fsum(math.hypot(*vector) for row in complete_rows
                             for vector in row['interval_displacements'].values())
    cloud, tasks = summary.get('cloud_tasks'), summary.get('tasks_evaluated')
    ratio = cloud / tasks if type(cloud) is int and type(tasks) is int and tasks > 0 and 0 <= cloud <= tasks else None
    if ratio is None and complete_rows and all(isinstance(row.get('task_assignments'), dict) for row in complete_rows):
        assigned = [node for row in complete_rows for node in row['task_assignments'].values()]
        if assigned:
            ratio = sum(str(node).upper() == 'CLOUD' or str(node).upper().startswith('CLOUD:') for node in assigned) / len(assigned)
    return {'episode': episode, 'reward': reward, 'mean_task_delay_s': delay,
            'mean_task_weighted_normalized_delay': normalized,
            'mean_slot_weighted_normalized_delay': slot_normalized,
            'actual_cache_hit_rate': hit,
            'cache_configuration_changes': changes, 'uav_distance_m': distance,
            'cloud_offload_ratio': ratio,
            'p95_task_delay_s': _finite(summary.get('p95_static_task_delay_s')),
            'uav_movement_cost': (summary['mean_uav_movement_cost']*summary['slots']
                                  if _finite(summary.get('mean_uav_movement_cost')) is not None else None),
            'cache_update_cost': (summary['mean_cache_update_cost']*summary['slots']
                                  if _finite(summary.get('mean_cache_update_cost')) is not None else None),
            'completed_tasks': _finite(summary.get('tasks_evaluated'))}


def _resume_directory(run_dir, checkpoint):
    location = Path(checkpoint)
    if location.is_absolute():
        parent = location.parent
        return (parent.parent.parent if parent.parent.name == 'batches' else parent).resolve()
    for parent in (run_dir, *run_dir.parents):
        resolved = parent / location
        candidate = resolved.parent
        if candidate.parent.name == 'batches':
            candidate = candidate.parent.parent
        if (candidate / 'configuration_snapshot.json').is_file():
            return candidate.resolve()
    raise ValueError(f'Cannot locate the parent training run for checkpoint {checkpoint}')


def _lineage(run_dir, limit=None, visited=None):
    """只追溯各段恢复时实际继承的完整批次边界。"""
    visited = set() if visited is None else visited
    if run_dir in visited:
        raise ValueError('Circular training checkpoint lineage')
    visited.add(run_dir)
    snapshot = _snapshot(run_dir)
    if snapshot.get('mode') != 'train':
        raise ValueError(f'Not a MAPPO training run: {run_dir}')
    boundaries = list(_jsonl(run_dir / 'training_boundaries.jsonl'))
    atomic = snapshot.get('training_result_layout') == ATOMIC_BATCH_LAYOUT
    batches = committed_batches(run_dir) if atomic else ()
    if not boundaries and not batches and limit is None:
        return
    batch_size = snapshot['configurations']['cache']['complete_episodes_per_batch']
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('Training batch size missing from the run snapshot')
    start = batches[0][1]['start_episode'] if batches else (
        boundaries[0]['completed_episodes'] if boundaries else 0)
    recorded_end = (batches[-1][1]['completed_episodes'] if batches else start) if atomic else (
        boundaries[-1]['completed_episodes'] if boundaries else 0)
    # 子段已成功载入的检查点也能证明父段的提交位置，即使父段在追加边界日志前中断。
    end = recorded_end if limit is None else limit
    if atomic and (end > recorded_end or batches and end != start
                   and not any(row['completed_episodes'] == end for _, row in batches)):
        raise ValueError(f'No published training boundary for inherited episode {end}: {run_dir}')
    if any(type(n) is not int or n < 0 or n % batch_size for n in (start, end)) or end < start:
        raise ValueError('Invalid training boundary in the run lineage')
    resume = snapshot.get('resume_training_checkpoint') or (boundaries[0].get('resumed_from') if boundaries else None)
    if resume and start:
        yield from _lineage(_resume_directory(run_dir, resume), start, visited)
    elif start:
        raise ValueError(f'Missing checkpoint lineage for resumed training at episode {start}')
    yield run_dir, snapshot, start, end, batch_size


def _indexed(entries, field):
    found = {}
    duplicates = set()
    for entry in entries:
        if field not in entry:
            continue
        key = entry[field]
        if key in found:
            duplicates.add(key)
        found[key] = entry
    return {key: row for key, row in found.items() if key not in duplicates}


def ppo_metrics(metrics, completed_episodes):
    """一次实际 PPO 更新取各 epoch 和各节点损失的算术平均。"""
    number, epochs = metrics.get('ppo_update_count'), metrics.get('epochs')
    if type(number) is not int or number < 1 or not isinstance(epochs, list) or not epochs:
        return None
    actor, critic = [], []
    for epoch in epochs:
        losses = epoch.get('actor_losses') if isinstance(epoch, dict) else None
        if not isinstance(losses, dict):
            return None
        values = [_finite(value) for value in losses.values()]
        value = _finite(epoch.get('critic_loss'))
        if value is None or any(item is None for item in values):
            return None
        actor.append(math.fsum(values) / len(values) if values else None)
        critic.append(value)
    last = epochs[-1]
    return {'ppo_update': number, 'completed_episodes': completed_episodes,
            'actor_loss': _mean(item for item in actor if item is not None),
            'critic_loss': math.fsum(critic) / len(critic),
            'approx_kl': _finite(last.get('approximate_kl')),
            'clip_fraction': _finite(last.get('clip_fraction')),
            'entropy': _finite(last.get('entropy')),
            'actor_valid_samples': _finite(metrics.get('actor_valid_samples_total')),
            'actual_ppo_epochs': _finite(metrics.get('actual_ppo_epochs')),
            'explained_variance': _finite(last.get('explained_variance'))}


def read_training_curves(run_dir, notice=print):
    """只从已提交批次提取完整回合和实际 PPO 更新。"""
    run_dir = Path(run_dir).resolve()
    mode = _snapshot(run_dir).get('mode')
    if mode != 'train':
        notice(f'No formal MAPPO training data in {run_dir} (mode: {mode or "unknown"}).')
        return [], []
    train, ppo = [], []
    seen_updates = set()
    summary_fields = ('cumulative_reward', 'mean_task_weighted_completion_delay_s',
                      'mean_task_weighted_normalized_delay', 'mean_slot_weighted_normalized_delay',
                      'mean_actual_hit_rate',
                      'cache_configuration_changes', 'uav_total_distance_m',
                      'cloud_tasks', 'tasks_evaluated')

    for directory, _, start, end, size in _lineage(run_dir):
        summaries = _indexed(training_result_records(directory, 'episodes.jsonl', end), 'episode_id')
        updates = _indexed(training_result_records(directory, 'training.jsonl', end), 'batch_id')
        selected_summaries = []
        for completed in range(start + size, end + 1, size):
            batch = f'batch-{completed // size}'
            ids = [f'{batch}-episode-{i + 1}' for i in range(size)]
            update = updates.get(batch, {})
            metrics = update.get('metrics') or {}
            if (update.get('episode_ids') != ids or type(metrics.get('skipped')) is not bool
                    or not all(_complete(summaries.get(identifier, {})) for identifier in ids)):
                notice(f'Skipping {directory.name}/{batch}: incomplete or inconsistent committed batch logs.')
                continue
            selected_summaries.extend((completed-size+i+1, summaries[identifier]) for i, identifier in enumerate(ids))
            if not metrics['skipped']:
                row = ppo_metrics(metrics, completed)
                if row is None or row['ppo_update'] in seen_updates:
                    notice(f'Skipping {directory.name}/{batch} PPO loss: missing or duplicate update data.')
                else:
                    ppo.append(row)
                    seen_updates.add(row['ppo_update'])
        need = {s['episode_id']: [] for _, s in selected_summaries
                if any(_finite(s.get(f)) is None for f in summary_fields)}
        if need:
            for row in training_result_records(directory, 'slots.jsonl', end):
                if row.get('episode_id') in need:
                    need[row['episode_id']].append(row)
        for number, summary in selected_summaries:
            train.append(episode_metrics(number, summary, need.get(summary['episode_id'], ())))
    return train, ppo


def with_moving_averages(rows, fields, window):
    if type(window) is not int or window < 1:
        raise ValueError('The smoothing window must be a positive integer')
    result = []
    for i, row in enumerate(rows):
        recent = rows[max(0, i-window+1):i+1]
        values = {f'{field}_ma{window}': (_mean(r[field] for r in recent if r[field] is not None)
                                         if row[field] is not None else None) for field in fields}
        result.append({**row, **values})
    return result


def _replace_output(path, write):
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix='.pending', delete=False) as stream:
            pending = Path(stream.name)
        write(pending)
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _csv(path, fields, rows):
    def write(pending):
        with pending.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    _replace_output(path, write)


def _save_figure(figure, directory, name):
    for extension in ('png', 'pdf'):
        _replace_output(directory / f'{name}.{extension}',
                        lambda pending: figure.savefig(pending, format=extension, dpi=300, facecolor='white'))


def _draw_series(axes, rows, x_field, field, window, percent):
    x = [row[x_field] for row in rows]
    scale = 100. if percent else 1.
    for key, color, width, alpha, label in (
            (field, '#416b91', 1.0, 0.5, 'Raw'),
            (f'{field}_ma{window}', '#b24b35', 2.0, 1.0,
             f'{window}-point moving average')):
        y = [math.nan if row[key] is None else row[key] * scale for row in rows]
        if any(math.isfinite(value) for value in y):
            axes.plot(x, y, color=color, linewidth=width, alpha=alpha,
                      marker='o' if len(rows) == 1 else None, markersize=4, label=label)


def write_results(run_dir, train, ppo, episode_window=20, ppo_window=5, notice=print):
    """由已提交日志输出原始值、尾随算术平均和正式训练曲线。"""
    train = with_moving_averages(train, EPISODE_FIELDS[1:], episode_window)
    ppo = with_moving_averages(ppo, PPO_FIELDS[2:], ppo_window)
    data = Path(run_dir) / 'plot_data'
    data.mkdir(parents=True, exist_ok=True)
    _csv(data / 'training_curves.csv', (*EPISODE_FIELDS,
        *(f'{field}_ma{episode_window}' for field in EPISODE_FIELDS[1:])), train)
    _csv(data / 'ppo_curves.csv', (*PPO_FIELDS,
        *(f'{field}_ma{ppo_window}' for field in PPO_FIELDS[2:])), ppo)
    def write_metadata(pending):
        with pending.open('w', encoding='utf-8') as stream:
            json.dump({'method': 'trailing arithmetic mean of available completed observations',
                       'episode_window': episode_window, 'ppo_update_window': ppo_window,
                       'completed_episodes': len(train), 'plotted_ppo_updates': len(ppo)},
                      stream, indent=2, allow_nan=False)
    _replace_output(data / 'plot_metadata.json', write_metadata)
    if not train:
        notice('No completed, committed training episodes. Training figures skipped.')
        return 0

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figures = Path(run_dir) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    style = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
             'font.size': 11, 'axes.labelsize': 12, 'xtick.labelsize': 10,
             'ytick.labelsize': 10, 'legend.fontsize': 10,
             'figure.facecolor': 'white', 'axes.facecolor': 'white',
             'axes.spines.top': False, 'axes.spines.right': False,
             'pdf.fonttype': 42, 'savefig.dpi': 300}
    count = 0
    with plt.rc_context(style):
        plans = [(name, train, 'episode', field, 'Episode', label, episode_window, percent)
                 for name, field, label, percent in EPISODE_FIGURES]
        plans.extend((name, ppo, 'ppo_update', field, 'PPO Update', label, ppo_window, False)
                     for name, field, label in PPO_FIGURES)
        for name, rows, x_field, field, xlabel, ylabel, window, percent in plans:
            if not any(row[field] is not None for row in rows):
                notice(f'{name}: no recorded observations; figure skipped.')
                continue
            figure, axes = plt.subplots(figsize=(7, 4.5), layout='constrained')
            try:
                _draw_series(axes, rows, x_field, field, window, percent)
                axes.set(xlabel=xlabel, ylabel=ylabel)
                if percent:
                    axes.set_ylim(0, 100)
                axes.xaxis.set_major_locator(MaxNLocator(integer=True))
                axes.set_axisbelow(True)
                axes.grid(True, color='#dddddd', linewidth=0.6)
                axes.legend(loc='best', frameon=False)
                _save_figure(figure, figures, name)
                count += 1
            finally:
                plt.close(figure)
    return count


class TrainingPlotUpdates:
    """单一后台工作者更新图表，训练进程无需导入 Matplotlib。"""

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='training-plot')
        self.pending = None
        self.messages = []

    def request(self):
        try:
            if self.pending is not None:
                self.pending.cancel()
            self.pending = self.worker.submit(self._run)
        except Exception as error:
            self.messages.append(f'Could not schedule training plotting: {error}')

    def _run(self):
        try:
            runner = Path(__file__).resolve().parents[1] / 'simulation_runner.py'
            result = subprocess.run(
                [sys.executable, '-B', str(runner), 'plot-training-results', '--run-dir', str(self.run_dir)],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding='utf-8', errors='replace',
                timeout=120, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode:
                self.messages.append(result.stderr.strip() or f'Training plotting exited with code {result.returncode}.')
            elif result.stderr.strip():
                self.messages.append(result.stderr.strip())
        except Exception as error:
            self.messages.append(f'Training plotting failed: {error}')

    def finish(self):
        self.worker.shutdown(wait=True)
        return tuple(self.messages)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Plot committed MAPPO training results.')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--smooth-window', type=int, default=20,
                        help='Trailing arithmetic mean over completed Episodes (default: 20)')
    parser.add_argument('--ppo-smooth-window', type=int, default=5,
                        help='Trailing arithmetic mean over actual PPO Updates (default: 5)')
    args = parser.parse_args(argv)
    if args.smooth_window < 1 or args.ppo_smooth_window < 1:
        parser.error('Smoothing windows must be positive')
    if not args.run_dir.is_dir():
        parser.error(f'Run directory does not exist: {args.run_dir}')
    try:
        mode = _snapshot(args.run_dir).get('mode')
        if mode != 'train':
            print(f'No formal MAPPO training data in {args.run_dir} (mode: {mode or "unknown"}).')
            return 0
        train, ppo = read_training_curves(args.run_dir,
                                          notice=lambda message: print(message, file=sys.stderr))
        count = write_results(args.run_dir, train, ppo, args.smooth_window,
                              args.ppo_smooth_window)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        print(f'Could not plot training results: {error}', file=sys.stderr)
        return 1
    print(f'Wrote {count} training figures (PNG and PDF) and two curve CSV files.')
    return 0
