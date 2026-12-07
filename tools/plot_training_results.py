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


TRAIN_FIELDS = (
    'episode', 'completed_slots', 'mean_system_utility', 'mean_completion_delay_s',
    'mean_task_weighted_completion_delay_s', 'mean_normalized_delay', 'mean_expected_hit_rate',
    'mean_actual_hit_rate', 'mean_cache_update_cost', 'mean_uav_movement_cost',
    'mean_weighted_cache_cost', 'mean_weighted_movement_cost', 'cache_update_count',
    'uav_control_count', 'episode_runtime_s',
)
DEV_FIELDS = ('training_episodes', 'evaluation_episodes', 'mean_system_utility',
              'best_trained_utility_so_far', 'is_best_trained_policy', 'policy_trained')
TRAINING_FIGURES = (
    ('01_system_utility', 'Average System Utility', (('mean_system_utility', 'System utility'),)),
    ('02_task_completion_delay', 'Average Task Completion Delay (s)',
     (('mean_completion_delay_s', 'Completion delay'),)),
    ('03_service_hit_rate', 'Service Hit Rate (%)',
     (('mean_expected_hit_rate', 'Expected hit rate'), ('mean_actual_hit_rate', 'Actual hit rate'))),
    ('04_adjustment_cost', 'Average Weighted Cost',
     (('mean_weighted_cache_cost', 'Cache update'), ('mean_weighted_movement_cost', 'UAV movement'))),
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


def _product(value, weight):
    return value * weight if value is not None and weight is not None else None


def _weight(snapshot, field):
    utility = snapshot.get('configurations', {}).get('cache', {}).get('utility', {})
    value = _finite(utility.get(field))
    return value if value is not None and value >= 0 else None


def _complete(summary):
    slots = summary.get('slots')
    return summary.get('status') == 'completed' and type(slots) is int and slots > 0 and slots == summary.get('declared_slots')


def _complete_slots(rows, count):
    return (len(rows) == count and all(r.get('status') == 'completed' for r in rows)
            and {r.get('slot') for r in rows} == set(range(1, count + 1)))


def episode_metrics(episode, summary, slot_rows, snapshot):
    """把完整回合和可用的逐时隙记录转成同一口径，缺失项保留空值。"""
    if not _complete(summary):
        raise ValueError('Training curve requires a completed, fully settled episode')
    slots = summary['slots']
    complete_rows = slot_rows if _complete_slots(slot_rows, slots) else ()
    total = _finite(summary.get('cumulative_utility'))
    utility = total / slots if total is not None else _mean(_finite(r.get('system_utility')) for r in complete_rows)

    def statistic(field, slot_field):
        value = _finite(summary.get(field))
        if value is None:
            value = _mean(_finite(r.get(slot_field)) for r in complete_rows)
        return value

    task_weighted = _finite(summary.get('mean_task_weighted_completion_delay_s'))
    if task_weighted is None and complete_rows and all(
            isinstance(row.get('task_results'), dict) and len(row['task_results']) == row.get('task_count')
            for row in complete_rows):
        task_weighted = _mean(_finite(task['completion_delay_s']) if 'completion_delay_s' in task else None
                              for row in complete_rows for task in row['task_results'].values())
    cache_cost = statistic('mean_cache_update_cost', 'cache_update_cost')
    movement_cost = statistic('mean_uav_movement_cost', 'previous_actual_movement_cost')
    if any(v is not None and v < 0 for v in (cache_cost, movement_cost)):
        raise ValueError(f'Negative raw adjustment cost in episode {episode}')

    def event_count(field, slot_field):
        value = _finite(summary.get(field))
        if value is None and complete_rows and all(type(row.get(slot_field)) is bool for row in complete_rows):
            value = sum(row[slot_field] for row in complete_rows)
        return value

    return {
        'episode': episode, 'completed_slots': slots, 'mean_system_utility': utility,
        'mean_completion_delay_s': statistic('mean_completion_delay_s', 'mean_completion_delay_s'),
        'mean_task_weighted_completion_delay_s': task_weighted,
        'mean_normalized_delay': statistic('mean_normalized_delay', 'normalized_mean_delay'),
        'mean_expected_hit_rate': statistic('mean_expected_hit_rate', 'expected_hit_rate'),
        'mean_actual_hit_rate': statistic('mean_actual_hit_rate', 'actual_hit_rate'),
        'mean_cache_update_cost': cache_cost, 'mean_uav_movement_cost': movement_cost,
        'mean_weighted_cache_cost': _product(cache_cost, _weight(snapshot, 'beta_cache')),
        'mean_weighted_movement_cost': _product(movement_cost, _weight(snapshot, 'beta_movement')),
        'cache_update_count': event_count('cache_events', 'cache_event'),
        'uav_control_count': event_count('uav_events', 'uav_event'),
        'episode_runtime_s': _finite(summary.get('episode_wall_seconds')),
    }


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


def read_training_curves(run_dir, notice=print):
    """只从正式训练边界、完整回合以及正式开发评价提取曲线。"""
    run_dir = Path(run_dir).resolve()
    mode = _snapshot(run_dir).get('mode')
    if mode != 'train':
        notice(f'No formal MAPPO training data in {run_dir} (mode: {mode or "unknown"}).')
        return [], []
    train, development = [], []
    trained = False
    best_trained = None
    future_slot_fields = ('mean_completion_delay_s', 'mean_task_weighted_completion_delay_s',
                          'mean_normalized_delay', 'mean_expected_hit_rate', 'mean_actual_hit_rate',
                          'mean_cache_update_cost', 'mean_uav_movement_cost', 'cache_events', 'uav_events',
                          'cumulative_utility')

    for directory, snapshot, start, end, size in _lineage(run_dir):
        summaries = _indexed(training_result_records(directory, 'episodes.jsonl', end), 'episode_id')
        updates = _indexed(training_result_records(directory, 'training.jsonl', end), 'batch_id')
        evaluations = _indexed(training_result_records(directory, 'model_selection.jsonl', end), 'training_episodes')
        selected_summaries, valid_evaluations = [], []
        trained |= (snapshot.get('policy_training_provenance') or {}).get('trained') is True
        expected_selection_count = len(snapshot.get('model_selection_episodes') or ())
        for completed in range(start + size, end + 1, size):
            batch = f'batch-{completed // size}'
            ids = [f'{batch}-episode-{i + 1}' for i in range(size)]
            update = updates.get(batch, {})
            metrics = update.get('metrics') or {}
            if (update.get('episode_ids') != ids or type(metrics.get('skipped')) is not bool
                    or not all(_complete(summaries.get(identifier, {})) for identifier in ids)):
                notice(f'Skipping {directory.name}/{batch}: incomplete or inconsistent committed batch logs.')
                continue
            trained |= metrics['skipped'] is False
            selected_summaries.extend((completed-size+i+1, summaries[identifier]) for i, identifier in enumerate(ids))
            evaluation = evaluations.get(completed)
            if evaluation is not None:
                count = evaluation.get('evaluation_episodes')
                score = _finite(evaluation.get('mean_utility_per_slot'))
                if (type(count) is int and count > 0 and score is not None
                        and (not expected_selection_count or count == expected_selection_count)):
                    evaluated_trained = evaluation.get('policy_trained', trained) is True
                    valid_evaluations.append((completed, count, score, evaluated_trained))
                else:
                    notice(f'Skipping {directory.name} development evaluation at episode {completed}: invalid log.')
        if selected_summaries and any(_weight(snapshot, field) is None for field in ('beta_cache', 'beta_movement')):
            notice(f'Missing adjustment weights in {directory.name}; unavailable weighted costs remain blank.')
        need = {s['episode_id']: [] for _, s in selected_summaries
                if any(_finite(s.get(f)) is None for f in future_slot_fields)}
        if need:
            for row in training_result_records(directory, 'slots.jsonl', end):
                if row.get('episode_id') in need:
                    need[row['episode_id']].append(row)
        for number, summary in selected_summaries:
            train.append(episode_metrics(number, summary, need.get(summary['episode_id'], ()), snapshot))
        for completed, count, score, evaluated_trained in valid_evaluations:
            improved = evaluated_trained and (best_trained is None or score > best_trained)
            if improved:
                best_trained = score
            development.append(dict(training_episodes=completed, evaluation_episodes=count,
                                    mean_system_utility=score, best_trained_utility_so_far=best_trained,
                                    is_best_trained_policy=improved, policy_trained=evaluated_trained))
    return train, development


def with_moving_averages(rows, window):
    if type(window) is not int or window < 1:
        raise ValueError('The smoothing window must be a positive integer')
    result = []
    for i, row in enumerate(rows):
        recent = rows[max(0, i-window+1):i+1]
        values = {f'{field}_ma{window}': (_mean(r[field] for r in recent if r[field] is not None)
                                         if row[field] is not None else None) for field in TRAIN_FIELDS[1:]}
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


def _draw_training(axes, rows, series, window, percent):
    colors = ('#245b83', '#ac4b23')
    lines = ('-', '--')
    episodes = [r['episode'] for r in rows]
    scale = 100. if percent else 1.
    for index, (field, label) in enumerate(series):
        for raw, value_key in ((True, field), (False, f'{field}_ma{window}')):
            values = [math.nan if r[value_key] is None else r[value_key] * scale for r in rows]
            if any(math.isfinite(v) for v in values):
                axes.plot(episodes, values, color=colors[index], linestyle=lines[index],
                          linewidth=0.9 if raw else 1.9, alpha=0.42 if raw else 1.,
                          marker='o' if sum(math.isfinite(v) for v in values) == 1 else None, markersize=4,
                          label=f'{label} (raw)' if raw else f'{label} ({window}-episode average)')


def _draw_development(axes, rows):
    episodes = [r['training_episodes'] for r in rows]
    axes.plot(episodes, [r['mean_system_utility'] for r in rows], 'o-', color='#245b83',
              linewidth=1.9, markersize=4, label='Development utility')
    best_rows = [r for r in rows if r['is_best_trained_policy']]
    if best_rows:
        axes.step(episodes, [math.nan if r['best_trained_utility_so_far'] is None
                             else r['best_trained_utility_so_far'] for r in rows],
                  where='post', color='#555555', linestyle='--', linewidth=1.8, label='Best trained so far')
        best = best_rows[-1]
        axes.plot(best['training_episodes'], best['mean_system_utility'], marker='*',
                  color='#ac4b23', markersize=11, linestyle='None', label='Best trained policy')


def write_results(run_dir, train, development, window=20, notice=print):
    """只在有指标数据时输出对应图，报告缺失项并保留 CSV 空值。"""
    train = with_moving_averages(train, window)
    data = Path(run_dir) / 'plot_data'
    data.mkdir(parents=True, exist_ok=True)
    _csv(data / 'training_curves.csv', (*TRAIN_FIELDS, *(f'{f}_ma{window}' for f in TRAIN_FIELDS[1:])), train)
    _csv(data / 'development_curves.csv', DEV_FIELDS, development)
    if not train:
        notice('No completed, committed training episodes. Training figures skipped.')
    else:
        missing = [f for f in TRAIN_FIELDS if any(r[f] is None for r in train)]
        if missing:
            notice(f'Unavailable training fields are blank: {", ".join(missing)}.')
    if not development:
        notice('No completed development evaluations. Development figure skipped.')
    if not train and not development:
        return 0

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    figures = Path(run_dir) / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    style = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],
             'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
             'figure.facecolor': 'white', 'axes.facecolor': 'white', 'axes.spines.top': False,
             'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 300}
    count = 0
    with plt.rc_context(style):
        plans = [(name, 'Episode', label, series) for name, label, series in TRAINING_FIGURES]
        plans.append(('05_development_utility', 'Training Episodes', 'Average Development Utility', ()))
        for name, xlabel, ylabel, series in plans:
            if series and not any(r[field] is not None for r in train for field, _ in series):
                if train:
                    notice(f'{name}: no valid observations. Figure skipped.')
                continue
            if not series and not development:
                continue
            figure, axes = plt.subplots(figsize=(7, 5), layout='constrained')
            try:
                percent = name == '03_service_hit_rate'
                if series:
                    _draw_training(axes, train, series, window, percent)
                else:
                    _draw_development(axes, development)
                axes.set(xlabel=xlabel, ylabel=ylabel)
                if percent:
                    axes.set_ylim(0, 100)
                elif name == '04_adjustment_cost' and axes.get_ylim()[0] < 0:
                    axes.set_ylim(bottom=0)
                axes.xaxis.set_major_locator(MaxNLocator(integer=True))
                axes.set_axisbelow(True)
                axes.grid(True, color='#dedede', linewidth=0.6)
                axes.legend(loc='best', frameon=False)
                _save_figure(figure, figures, name)
                count += 1
            finally:
                plt.close(figure)
    return count


def write_batch_diagnostics(run_dir, train, development):
    """沿正式提交边界绘制训练、损失、缓存及运动诊断。"""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    figures = Path(run_dir)/'figures'
    figures.mkdir(exist_ok=True)
    updates, movement, gains, changes = [], {}, {}, {}
    for directory, _, start, end, size in _lineage(Path(run_dir).resolve()):
        episode_numbers = {f'batch-{completed//size}-episode-{i}':completed-size+i
                           for completed in range(start+size, end+1, size) for i in range(1,size+1)}
        for entry in training_result_records(directory, 'training.jsonl', end):
            if all(eid in episode_numbers for eid in entry['episode_ids']):
                updates.extend(entry['metrics'].get('epochs', ()))
        for entry in training_result_records(directory, 'episodes.jsonl', end):
            if entry['episode_id'] in episode_numbers:
                changes[episode_numbers[entry['episode_id']]] = entry['cache_configuration_changes']
        for slot in training_result_records(directory, 'slots.jsonl', end):
            if slot['episode_id'] in episode_numbers:
                n = episode_numbers[slot['episode_id']]
                distance = math.fsum(math.hypot(*d) for d in (slot['interval_displacements'] or {}).values())
                movement[n] = movement.get(n,0.) + distance
        for item in training_result_records(directory, 'uav_candidates.jsonl', end):
            if item['episode_id'] in episode_numbers:
                n = episode_numbers[item['episode_id']]
                values = [c['net_gain'] for round_ in item['rounds'] for c in round_['exact']]
                if values:
                    gains[n] = max(gains.get(n,-math.inf),max(values))
    numbers = [r['episode'] for r in train]

    def save(name, panels, xlabel):
        fig, axes = plt.subplots(len(panels),1,sharex=True,figsize=(7, 4+len(panels)),layout='constrained',squeeze=False)
        try:
            for ax,(label,series) in zip(axes[:,0],panels,strict=True):
                for x,y,legend in series:
                    if any(value is not None for value in y):
                        ax.plot(x,y,marker='o',markersize=3,label=legend)
                ax.set_ylabel(label)
                ax.grid(alpha=.25)
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(loc='best',frameon=False)
            axes[-1,0].set_xlabel(xlabel)
            _save_figure(fig,figures,name)
        finally:
            plt.close(fig)

    with plt.rc_context({'font.family':'serif','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False}):
        save('01_batch_utility',[('Mean utility',[
            (numbers,[r['mean_system_utility'] for r in train],'Training'),
            ([r['training_episodes'] for r in development],[r['mean_system_utility'] for r in development],'Development')])],
            'Training episode')
        epochs = list(range(1,len(updates)+1))
        save('02_batch_ppo_losses',[
            ('Actor loss',[(epochs,[math.fsum(u['actor_losses'].values())/len(u['actor_losses']) for u in updates],'Node mean')]),
            ('Critic loss',[(epochs,[u['critic_loss'] for u in updates],'Shared critic')])],'PPO epoch')
        save('03_batch_cache_and_hits',[
            ('Cache changes',[(numbers,[changes.get(n) for n in numbers],'Actual change slots')]),
            ('Hit rate (%)',[(numbers,[100*r['mean_actual_hit_rate'] for r in train],'Actual'),
                              (numbers,[100*r['mean_expected_hit_rate'] for r in train],'Expected')])],'Training episode')
        save('04_batch_uav',[
            ('UAV events',[(numbers,[r['uav_control_count'] for r in train],'Load triggers')]),
            ('Distance (m)',[(numbers,[movement.get(n) for n in numbers],'Actual movement')]),
            ('Forecast gain',[(numbers,[gains.get(n) for n in numbers],'Best evaluated alternative')])],'Training episode')
    return 4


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
        except (OSError, RuntimeError) as error:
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
        except (OSError, subprocess.SubprocessError) as error:
            self.messages.append(f'Training plotting failed: {error}')

    def finish(self):
        self.worker.shutdown(wait=True)
        return tuple(self.messages)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Plot committed MAPPO training and development results.')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--smooth-window', type=int, default=20)
    parser.add_argument('--batch-diagnostics', action='store_true', help='Plot four committed-batch diagnostic figures')
    args = parser.parse_args(argv)
    if args.smooth_window < 1:
        parser.error('--smooth-window must be positive')
    if not args.run_dir.is_dir():
        parser.error(f'Run directory does not exist: {args.run_dir}')
    try:
        mode = _snapshot(args.run_dir).get('mode')
        if mode != 'train':
            print(f'No formal MAPPO training data in {args.run_dir} (mode: {mode or "unknown"}).')
            return 0
        train, development = read_training_curves(args.run_dir, notice=lambda message: print(message, file=sys.stderr))
        if args.batch_diagnostics:
            print(f'Wrote {write_batch_diagnostics(args.run_dir, train, development)} batch diagnostic figures (PDF and PNG).')
            return 0
        count = write_results(args.run_dir, train, development, args.smooth_window)
    except (ValueError, KeyError, TypeError, OSError, ImportError) as error:
        print(f'Could not plot training results: {error}', file=sys.stderr)
        return 1
    print(f'Wrote {count} training figures (PDF and PNG) and two curve CSV files.')
    return 0
