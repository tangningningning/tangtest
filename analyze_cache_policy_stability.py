"""只读复用正式回合入口，比较冻结缓存策略的随机动作和联合众数动作。"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from analyze_archived_uav_candidates import json_lines


_SYSTEM = _POLICY = None
SLOT_FIELDS = (
    'slot', 'source_time_s', 'cache_event', 'cache_signal', 'cache_changed_nodes',
    'cache_by_node', 'actual_hit_rate', 'expected_hit_rate', 'system_utility',
    'cache_update_cost', 'mean_completion_delay_s', 'normalized_mean_delay', 'uav_event',
)


def action_distribution(actor, hidden, sizes, capacity):
    import torch
    from task_generation import TASK_TYPES

    prefixes = hidden.new_empty((1, 0))
    remaining = torch.full((1,), capacity, dtype=torch.long, device=hidden.device)
    scores = hidden.new_zeros(1)
    choices = torch.tensor([0, 1], device=hidden.device)
    for service, head in zip(TASK_TYPES, actor.service_heads, strict=True):
        inputs = torch.cat((hidden.expand(len(prefixes), -1), prefixes), dim=1)
        mask = remaining[:, None] >= sizes[service] * choices
        logits = head(inputs)
        if not torch.isfinite(logits).all():
            raise ValueError('Actor输出包含非有限值')
        child_scores = scores[:, None] + logits.masked_fill(~mask, -torch.inf).log_softmax(-1)
        parent, bit = mask.nonzero(as_tuple=True)
        prefixes = torch.cat((prefixes[parent], bit[:, None].to(hidden.dtype)), dim=1)
        scores = child_scores[parent, bit]
        remaining = remaining[parent] - sizes[service] * bit
    return prefixes, scores


def mode_configuration(actor, hidden, sizes, capacity):
    prefixes, scores = action_distribution(actor, hidden, sizes, capacity)
    best = tuple(int(v) for v in prefixes[scores.argmax()].tolist())
    return type(actor).configuration(actor, hidden, sizes, capacity, action=best)


def frame_digest(tasks, positions):
    frame = [tasks, [(v, *positions[v]) for v in sorted(positions)]]
    return hashlib.sha256(json.dumps(frame, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class DevelopmentLog:
    def __init__(self):
        self.slots = []
        self.inputs = {}

    def write(self, kind, record):
        if kind == 'slots':
            from simulation_runner import json_value

            self.slots.append(json_value({key: record[key] for key in SLOT_FIELDS}))

    def capture_snapshot(self, episode_id, snapshot):
        from simulation_runner import task_record_rows

        slot = snapshot.environment
        if slot.slot in self.inputs:
            raise ValueError('重复记录实际任务槽')
        self.inputs[slot.slot] = frame_digest(task_record_rows(slot.slot, slot.tasks),
            {v: state.position_xy_m for v, state in slot.vehicles.items()})


def initialize(root, config, weights, fingerprint):
    import torch
    from cache_mappo_training import FrozenCollectionBatch
    from simulation_runner import IntegratedSystem
    from system_configuration import load_policy, validate_configuration

    global _SYSTEM, _POLICY
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _SYSTEM = IntegratedSystem(validate_configuration(root, config, mode='train'))
    p = _SYSTEM.settings
    data = p['documents']['system']['data']
    load_policy(_SYSTEM.networks, weights, data['feature_statistics_id'], p['splits'], data['dataset_id'])
    _POLICY = FrozenCollectionBatch(_SYSTEM.networks)
    if _POLICY.fingerprint != fingerprint:
        raise ValueError('开发集历史策略与权重指纹不符')
    for actor in _POLICY.networks.actors.values():
        actor.configuration = partial(mode_configuration, actor)


def evaluate(job, episode_id, expected_inputs):
    import torch
    from simulation_runner import run_complete_episode

    torch.manual_seed(job['torch_seed'])
    components = _SYSTEM.new_episode(_POLICY, job)
    components.optimizer.record_diagnostics = False
    log = DevelopmentLog()
    outcome = run_complete_episode(components, log, episode_id)
    if outcome.status != 'completed':
        raise ValueError(outcome.summary)
    if log.inputs != expected_inputs:
        raise ValueError(f'冻结任务或实际车辆坐标不一致 {episode_id}')
    return {'episode_id': episode_id, 'job': job, 'policy_fingerprint': _POLICY.fingerprint,
            'matched_frames': len(log.inputs), 'summary': outcome.summary, 'slots': log.slots}


def trace_events(rows, trigger):
    events, reversals, dwell = [], [], []
    outcomes = defaultdict(list)
    for row in rows:
        outcomes[row['episode_id']].append(row)
    for episode, sequence in outcomes.items():
        sequence.sort(key=lambda row: row['slot'])
        if [row['slot'] for row in sequence] != list(range(1, 61)):
            raise ValueError(f'事件统计需要完整回合 {episode}')
        condition = False
        prev_event = None
        previous = sequence[0]
        last_change = {}
        since = dict.fromkeys(previous['cache_by_node'], 1)
        hit_ema = None
        for index, row in enumerate(sequence):
            slot = row['slot']
            signal = row['cache_signal']
            hit, gap = trigger.conditions(signal['previous_hit_ema'], signal['previous_supply_gap_ema'])
            active = slot >= 2 and (hit or gap)
            event = active and (not trigger.rising_edge_only or not condition)
            ema_before = signal['previous_hit_ema']
            if ((hit, gap, active, event) != (signal['hit_low'], signal['gap_high'], signal['condition'], row['cache_event'])
                    or ((ema_before is None) != (hit_ema is None))
                    or (ema_before is not None and not math.isclose(ema_before, hit_ema, abs_tol=1e-12))):
                raise ValueError(f'触发判据与历史时序不符 {episode}/{slot}')
            hit_ema = row['actual_hit_rate'] if hit_ema is None else (
                trigger.ema_delta*hit_ema+(1.-trigger.ema_delta)*row['actual_hit_rate'])
            condition = active
            before, after = previous['cache_by_node'], row['cache_by_node']
            changed = [node for node in before if before[node] != after[node]]
            if set(changed) != set(row['cache_changed_nodes']) or (changed and not event):
                raise ValueError(f'有效缓存与事件未对齐 {episode}/{slot}')
            if event:
                branch = 'both' if hit and gap else 'low_hit' if hit else 'high_gap'
                record = dict(episode_id=episode, slot=slot, source_time_s=row['source_time_s'],
                    signal_before=signal, observed_actual_hit_after=row['actual_hit_rate'],
                    signal_next=sequence[index+1]['cache_signal'] if index+1 < len(sequence) else None,
                    previous_event_slot=prev_event and prev_event['slot'],
                    previous_event_source=prev_event and prev_event['source'],
                    interval=slot-prev_event['slot'] if prev_event else None,
                    source=branch, before=before, after=after, added={}, removed={}, changed_nodes=changed,
                    cost=row['cache_update_cost'])
                for node in changed:
                    dwell.append(slot-since[node])
                    since[node] = slot
                    for service, new in after[node].items():
                        if new == before[node][service]:
                            continue
                        column = 'added' if new else 'removed'
                        record[column].setdefault(node, []).append(int(service))
                        key = node, service
                        if key in last_change:
                            old_slot, old_branch, old_value = last_change[key]
                            if old_value == new:
                                raise ValueError('同一实例相邻变更应为相反方向')
                            if slot-old_slot <= 20:
                                reversals.append(dict(episode_id=episode, node=node, service=int(service),
                                    slots=[old_slot, slot], branches=[old_branch, branch], interval=slot-old_slot,
                                    direction='1-0-1' if new else '0-1-0'))
                        last_change[key] = slot, branch, new
                events.append(record)
                prev_event = record
            previous = row
    return events, reversals, dwell


def archived_slot(env, cache):
    from simulation_environment import RSUState, UAVState, VehicleReachability, VehicleState
    from task_generation import Task

    return SimpleNamespace(slot=env['slot'],
        rsus=tuple(RSUState(**(r | {'position_xy_m': tuple(r['position_xy_m'])})) for r in env['rsus']),
        uavs=tuple(UAVState(**(u | {'position_xy_m': tuple(u['position_xy_m'])})) for u in env['uavs']),
        active_vehicle_ids=env['active_vehicle_ids'], region_bounds_xy_m=env['region_bounds_xy_m'],
        vehicles={v: VehicleState(**row) for v, row in env['vehicles'].items()},
        reachability_by_vehicle={v: VehicleReachability(**row) for v, row in env['reachability_by_vehicle'].items()},
        tasks=tuple(Task(**t) for t in env['tasks']), cache_state=cache)


def cache_vectors(values):
    return {node: SimpleNamespace(service_instances={int(f): x for f, x in vector.items()})
            for node, vector in values.items()}


def measure_action_feedback(run, events, channel, references, delta):
    from cache_lstm_mappo import hit_rates
    from urban_adaptation import supply_gap_value

    by_slot = {(row['episode_id'], row['slot']): row for row in events}
    for snapshot in json_lines(run/'snapshots.jsonl'):
        record = by_slot.pop((snapshot['episode_id'], snapshot['slot']), None)
        if record is None:
            continue
        slot = archived_slot(snapshot['solve_snapshot']['environment'], cache_vectors(record['before']))
        rates = channel.potential_solo_rates(slot)
        for phase in ('before', 'after'):
            slot.cache_state = cache_vectors(record[phase])
            gap = supply_gap_value(slot, rates, references)
            _, hit = hit_rates(slot, potential_rates=rates)
            signals = record['signal_before']
            record[f'same_task_{phase}'] = dict(actual_hit=hit, supply_gap=gap,
                hit_ema=delta*signals['previous_hit_ema']+(1.-delta)*hit,
                gap_ema=delta*signals['previous_supply_gap_ema']+(1.-delta)*gap)
        after = record['same_task_after']
        subsequent = record['signal_next']
        if (not math.isclose(after['actual_hit'], record['observed_actual_hit_after'], abs_tol=1e-12)
                or (subsequent and not math.isclose(after['gap_ema'], subsequent['previous_supply_gap_ema'], abs_tol=1e-12))):
            raise ValueError(f'同槽反馈与正式记录不符 {record["episode_id"]}/{record["slot"]}')
    if by_slot:
        raise ValueError('历史事件缺少实际求解快照')


def cache_statistics(rows, events, reversals, dwell):
    count = len(rows)
    return dict(slots=count, events=len(events), changed_nodes=sum(len(e['changed_nodes']) for e in events),
        initial_to_change_dwell_median_s=median(dwell) if dwell else None,
        added=sum(len(v) for e in events for v in e['added'].values()),
        removed=sum(len(v) for e in events for v in e['removed'].values()),
        reverse_8s=sum(row['interval'] <= 8 for row in reversals), reverse_20s=len(reversals),
        branches=dict(Counter(row['source'] for row in events)),
        mean={key: math.fsum(row[key] for row in rows)/count for key in
              ('system_utility', 'actual_hit_rate', 'expected_hit_rate', 'cache_update_cost',
               'mean_completion_delay_s', 'normalized_mean_delay')})


def summarize(root, run, second_run, mode_records, output):
    from communication_model import CommunicationModel
    from parameter_initialization import build_baseline_environment_kwargs
    from system_configuration import load_configuration, load_ga_reference_policy, load_task_reference_provider
    from cache_mappo_training import TriggerParameters

    _, docs, _ = load_configuration(root, root/'config/project_config.final_candidate.json')
    trigger = TriggerParameters(**docs['cache']['trigger'])
    topology = build_baseline_environment_kwargs(root, baseline=docs['baseline'], network=docs['topology'])['topology']
    channel = CommunicationModel(topology.communication_parameters(docs['system']['communication'], project_root=root))
    forward = docs['uav']['forward_evaluation']
    refs = load_task_reference_provider(forward, load_ga_reference_policy(forward), require_lookahead=True)
    cohorts = {
        'batch2_train': (second_run, [row for row in json_lines(second_run/'slots.jsonl')
                                     if row['episode_id'].startswith('batch-2-')]),
        'batch3_train': (run, [row for row in json_lines(run/'slots.jsonl')
                              if row['episode_id'].startswith('batch-3-')]),
        'batch3_development_random': (run, [row for row in json_lines(run/'slots.jsonl')
                                          if row['episode_id'].startswith('selection-24-')]),
    }
    modes = list(json_lines(mode_records))
    stochastic = cohorts['batch3_development_random'][1]
    names = {r['episode_id'] for r in stochastic}
    if len(modes) != len(names) or {r['episode_id'] for r in modes} != names or any(r['matched_frames'] != 60 for r in modes):
        raise ValueError('需要完整的配对开发集动作试验')
    cohorts['batch3_development_mode'] = (None, [row | {'episode_id': episode['episode_id']}
                for episode in modes for row in episode['slots']])
    combined = {}
    for name, (directory, rows) in cohorts.items():
        events, reversals, dwell = trace_events(rows, trigger)
        if directory is not None:
            episode_ids = {s['episode_id'] for s in rows}
            archived = {(r['episode_id'], r['event']['slot']): r['event']
                        for r in json_lines(directory/'cache_events.jsonl') if r['episode_id'] in episode_ids}
            if len(archived) != len(events) or any(
                {n: [v[str(f)] for f in range(1, 11)] for n, v in e['after'].items()}
                    != archived[e['episode_id'], e['slot']]['actions']
                for e in events):
                raise ValueError('重建事件与正式Actor配置记录不一致')
            measure_action_feedback(directory, events, channel, refs.service_reference_times_s, trigger.ema_delta)
        combined[name] = dict(statistics=cache_statistics(rows, events, reversals, dwell),
                              events=events, reverse_transitions=reversals)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(combined, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


def marginal_demands(root, run, output):
    """重建第三批开发随机策略的动作前隐藏状态，按节点求各服务入缓存概率。"""
    import torch
    from cache_lstm_mappo import slot_local_inputs, slot_local_reports
    from task_generation import TASK_TYPES

    selection, = json_lines(run/'model_selection.jsonl')
    suffix = f'selection-{selection["training_episodes"]}'
    initialize(root, root/'config/project_config.final_candidate.json',
               run/f'{suffix}-best_cache_policy.pt', selection['policy_fingerprint'])
    settings = _SYSTEM.settings
    actors = _POLICY.networks.actors
    refs = settings['reference_provider'].service_reference_times_s
    channel = settings['communication']
    feature_stats = settings['documents']['cache']['training_feature_statistics_by_node']
    rows = {(r['episode_id'], r['slot']): r for r in json_lines(run/'slots.jsonl')
            if r['episode_id'].startswith(suffix+'-')}
    events = {(r['episode_id'], r['event']['slot']): r['event'] for r in json_lines(run/'cache_events.jsonl')
              if r['episode_id'].startswith(suffix+'-')}
    states, result = {}, []
    with torch.no_grad():
        for archive in json_lines(run/'snapshots.jsonl'):
            episode, t = archive['episode_id'], archive['slot']
            key = episode, t
            if key not in rows:
                continue
            if t == 1:
                states[episode] = {n: actor.zero_state() for n, actor in actors.items()}
            settled = rows[key]
            before = rows[episode, t-1]['cache_by_node'] if t > 1 else settled['cache_by_node']
            slot = archived_slot(archive['solve_snapshot']['environment'], cache_vectors(before))
            rates = channel.potential_solo_rates(slot)
            features = slot_local_inputs(slot, settled['previous_actual_node_loads'], feature_stats,
                                         potential_rates=rates, references=refs)
            state = states[episode]
            for n, actor in actors.items():
                state[n] = actor.encode(features[n], state[n])
            if key not in events:
                continue
            event = events[key]
            reports = slot_local_reports(slot, potential_rates=rates)
            by_node = {}
            for node in (*slot.rsus, *slot.uavs):
                n = node.node_id
                actor = actors[n]
                action = event['actions'][n]
                _, logp, masks = type(actor).configuration(actor, state[n][0], settings['sizes'],
                                                           node.cache_capacity_bit, action=action)
                if (abs(float(logp)-event['old_log_probabilities'][n]) > 1e-6
                        or [list(m) for m in masks] != event['masks'][n]):
                    raise ValueError(f'历史Actor的动作前状态未复现 {episode}/{t}/{n}')
                vectors, scores = action_distribution(actor, state[n][0], settings['sizes'], node.cache_capacity_bit)
                marginal = (scores.softmax(0)[:, None]*vectors).sum(0).tolist()
                counts = Counter(task.service_type for _, task in reports[n])
                by_node[n] = {str(f): {'local_requests': counts[f], 'cache_probability': marginal[i],
                                      'cache_before': before[n][str(f)], 'sampled_cache': action[i]}
                              for i, f in enumerate(TASK_TYPES)}
            result.append(dict(episode_id=episode, slot=t, by_node=by_node))
    if len(result) != len(events):
        raise ValueError('归档中的动作概率样本不完整')
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--summarize-from', type=Path)
    parser.add_argument('--second-run-dir', type=Path)
    parser.add_argument('--marginal-demands', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if args.marginal_demands:
        marginal_demands(root, args.run_dir, args.output)
        return
    if args.summarize_from:
        if not args.second_run_dir:
            parser.error('--summarize-from 需要 --second-run-dir')
        summarize(root, args.run_dir, args.second_run_dir, args.summarize_from, args.output)
        return
    configuration = json.loads((args.run_dir/'configuration_snapshot.json').read_text(encoding='utf-8'))
    selection, = json_lines(args.run_dir/'model_selection.jsonl')
    suffix = f'selection-{selection["training_episodes"]}'
    jobs = {f'{suffix}-episode-{i}': job
            for i, job in enumerate(configuration['model_selection_episodes'], 1)}
    config = root/'config/project_config.final_candidate.json'
    if hashlib.sha256(config.read_bytes()).hexdigest() != configuration['source_files']['project']['sha256']:
        raise ValueError('候选配置与开发集历史运行不一致')
    selected = {episode: {} for episode in jobs}
    for row in json_lines(args.run_dir/'snapshots.jsonl'):
        if row['episode_id'] not in selected:
            continue
        positions = {v: [state['x_m'], state['y_m']]
                     for v, state in row['solve_snapshot']['environment']['vehicles'].items()}
        selected[row['episode_id']][row['slot']] = frame_digest(row['tasks'], positions)
    if any(len(frames) != 60 for frames in selected.values()):
        raise ValueError('开发集冻结快照缺少完整回合')
    for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[variable] = '1'
    with args.output.open('x', encoding='utf-8', newline='\n') as stream, ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize,
            initargs=(root, config, args.run_dir/f'{suffix}-best_cache_policy.pt',
                      selection['policy_fingerprint'])) as pool:
        pending = [pool.submit(evaluate, job, episode, selected[episode]) for episode, job in jobs.items()]
        for future in as_completed(pending):
            result = future.result()
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n')
            stream.flush()
            print(result['episode_id'], result['summary']['episode_wall_seconds'], flush=True)


if __name__ == '__main__':
    main()
