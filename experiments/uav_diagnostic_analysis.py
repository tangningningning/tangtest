"""Offline log analysis: python -m experiments.uav_diagnostic_analysis RUN_DIRECTORY.

Reads only manifest/snapshot and root or batch slots/episodes in that run.
No simulator imports, interpolation, solver calls, training or output mutations.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median

from uav.uav_mobility_controller import load_imbalance


def distribution(values):
    values = sorted(values)
    if not values:
        return None
    def q(p):
        index = (len(values)-1)*p
        lo = int(index)
        return values[lo]+(values[min(lo+1, len(values)-1)]-values[lo])*(index-lo)
    return dict(count=len(values), mean=mean(values), median=median(values), p90=q(.9), p95=q(.95),
                min=values[0], max=values[-1])


def read_rows(directory, name):
    batched = sorted((directory/'batches').glob('*/'+name+'.jsonl'))
    root = directory/(name+'.jsonl')
    for path in batched or ([root] if root.is_file() else []):
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                yield json.loads(line)


def analyze(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
    snapshot = json.loads((directory/'configuration_snapshot.json').read_text(encoding='utf-8'))
    config = snapshot['configurations']
    uavs = config['topology']['node_groups']['uav']['nodes']
    initial = {u['id']: (u['position']['x_m'], u['position']['y_m']) for u in uavs if u.get('enabled', True)}
    energy = {u['id']: u['energy']['movement_j_per_meter'] for u in uavs}
    refs = {u['id']: u['energy']['reference_energy_j'] for u in uavs}
    node_ids = set(initial) | {r['id'] for r in config['topology']['node_groups']['rsu']['nodes'] if r.get('enabled', True)}
    cloud_ids = {n['id'] for n in config['topology']['node_groups'].get('cloud', {}).get('nodes', ())
                 if n.get('enabled', True)}
    threshold = config['uav']['control']['load_imbalance_threshold']
    episodes = list(read_rows(directory, 'episodes'))
    grouped = defaultdict(list)
    for row in read_rows(directory, 'slots'):
        grouped[row['episode_id']].append(row)
    missing = Counter()
    imbalances, eligible_imbalances = [], []
    mismatch, triggers, slots, recovered, changed_unmoved = 0, 0, 0, 0, 0
    distance, model_energy, model_cost, actual_cost = 0., 0., 0., 0.
    candidate_counts, stops, outcomes = Counter(), Counter(), Counter()
    search_sources = Counter()
    solver_counts = Counter()
    search_seconds = []
    cloud_counts = []
    position_extents = {u: [list(p), list(p)] for u, p in initial.items()}
    position_agreement = []
    episode_checks = []
    for eid, rows in grouped.items():
        rows.sort(key=lambda r: r['slot'])
        contiguous = [r['slot'] for r in rows] == list(range(1, len(rows)+1))
        positions = dict(initial) if contiguous else None
        ep_distance = 0.
        for row in rows:
            slots += 1
            triggers += bool(row.get('uav_event'))
            cloud_count = row.get('cloud_task_count')
            if cloud_count is None and cloud_ids and isinstance(row.get('task_assignments'), dict):
                cloud_count = sum(node in cloud_ids for node in row['task_assignments'].values())
            if cloud_count is not None:
                cloud_counts.append(cloud_count)
            for key in ('previous_actual_node_loads', 'node_loads', 'uav_targets', 'uav_current_positions',
                        'uav_search', 'uav_trigger', 'uav_comparison'):
                missing[key] += key not in row
            if positions is not None:
                recovered += 1
                if row.get('uav_current_positions') is not None:
                    position_agreement.append(all(math.dist(positions[u], row['uav_current_positions'][u]) < 1e-7
                                                  for u in positions))
                disp = row.get('interval_displacements')
                if row['slot'] < len(rows) and (disp is None or set(disp) != set(initial)):
                    positions = None  # no fabricated continuation through a missing displacement
                elif disp:
                    for u, v in disp.items():
                        positions[u] = tuple(positions[u][i]+v[i] for i in (0, 1))
                        for i in (0, 1):
                            position_extents[u][0][i] = min(position_extents[u][0][i], positions[u][i])
                            position_extents[u][1][i] = max(position_extents[u][1][i], positions[u][i])
            loads = row.get('previous_actual_node_loads')
            if loads and set(loads) == node_ids and all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in loads.values()):
                value = load_imbalance(loads, node_ids)
                imbalances.append(value)
                eligible = 1 < row['slot'] < len(rows)
                if eligible:
                    eligible_imbalances.append(value)
                trigger_info = row.get('uav_trigger') or {}
                recorded_load_event = trigger_info.get('load_event_triggered', bool(row.get('uav_event')))
                mismatch += (eligible and value > threshold) != recorded_load_event
            for u, v in (row.get('interval_displacements') or {}).items():
                d = math.hypot(*v)
                distance += d
                ep_distance += d
                model_energy += d*energy[u]
                model_cost += d*energy[u]/refs[u]
            actual_cost += row.get('previous_actual_movement_cost', 0.)
            search = row.get('uav_search') or {}
            trigger = row.get('uav_trigger') or {}
            if trigger.get('search_started'):
                search_sources[trigger.get('source')] += 1
                if search.get('search_seconds') is not None:
                    search_seconds.append(search['search_seconds'])
            legacy_summary = (row.get('uav_lookahead') or {}).get('search_summary') or {}
            work = search.get('greedy_work') or legacy_summary.get('greedy_work') or {}
            for field in ('snapshots', 'complete_kkt_evaluations', 'exact_target_cache_hits', 'exact_step_cache_hits'):
                if field in work:
                    solver_counts[field] += work[field]
            if search.get('ga_calls') is not None:
                solver_counts['lookahead_ga_calls'] += search['ga_calls']
            for field in ('actual_solver_work', 'lookahead_solver_work'):
                for metric, count in (row.get(field) or {}).items():
                    solver_counts[field + ':' + metric] += count
            if search.get('snapshot_cache_hits') is not None:
                solver_counts['lookahead_snapshot_cache_hits'] += search['snapshot_cache_hits']
            if search:
                outcomes[search.get('outcome')] += 1
            if search.get('termination_reason'):
                stops[search['termination_reason']] += 1
            changed_unmoved += bool(search.get('target_changed_without_displacement'))
            for candidate in search.get('candidate_scores', []):
                candidate_counts[candidate['status']] += 1
                if all(key in candidate for key in ('net_gain', 'gain_before_movement_cost',
                                                    'predicted_hit_improvement', 'predicted_delay_improvement')):
                    candidate_counts['cost_eliminated_positive_candidate'] += (candidate['gain_before_movement_cost'] > 1e-12
                                                                               and candidate['net_gain'] <= 1e-12)
                    candidate_counts['hit_up_delay_worse'] += (candidate['predicted_hit_improvement'] > 1e-12
                                                               and candidate['predicted_delay_improvement'] < -1e-12)
                    candidate_counts['delay_up_hit_worse'] += (candidate['predicted_delay_improvement'] > 1e-12
                                                               and candidate['predicted_hit_improvement'] < -1e-12)
                elif 'normalized_delay' in candidate and 'net_gain' in candidate:
                    candidate_counts['delay_objective_exact_candidates'] += 1
                    candidate_counts['delay_objective_positive_improvement'] += candidate['net_gain'] > 0
        summary = next((e for e in episodes if e['episode_id'] == eid), {})
        episode_checks.append(dict(episode_id=eid, contiguous=contiguous, positions_reconstructed=positions is not None,
            final_positions=positions, distance_matches_summary=math.isclose(ep_distance,
                summary.get('uav_total_distance_m', float('nan')), abs_tol=1e-7)))
    gains = [g for e in episodes for g in e.get('training_monitoring', {}).get('uav', {}).get(
        'predicted_delay_improvements', e.get('training_monitoring', {}).get('uav', {}).get('accepted_forecast_utility_gains', []))]
    if not gains:
        gains = [g for rows in grouped.values() for row in rows
                 if (g := (row.get('uav_search') or {}).get('forecast_gain')) is not None]
    complete_loads = slots > 0 and len(imbalances) == slots
    return dict(run_id=snapshot['run_id'], slots=slots, episodes=len(episodes), manifest_slots=manifest['snapshot_count'],
        missing_fields=dict(missing), actual_trigger_count=triggers, threshold=threshold,
        load_distribution=distribution(eligible_imbalances) if complete_loads else None,
        load_distribution_unavailable_reason=None if complete_loads else 'incomplete_previous_actual_node_loads',
        expected_trigger_count=sum(x > threshold for x in eligible_imbalances) if complete_loads else None,
        trigger_mismatch_count=mismatch if complete_loads else None,
        threshold_exceed_ratio=sum(x > threshold for x in eligible_imbalances)/len(eligible_imbalances)
            if complete_loads and eligible_imbalances else None,
        historical_forecast_gain_distribution=distribution(gains),
        forecast_gain_signs=dict(positive=sum(x > 1e-12 for x in gains), zero=sum(abs(x) <= 1e-12 for x in gains),
                                 negative=sum(x < -1e-12 for x in gains)),
        total_distance_m=distance, model_energy_j=model_energy, reconstructed_normalized_cost=model_cost,
        logged_normalized_cost=actual_cost, cost_matches=math.isclose(model_cost, actual_cost, abs_tol=1e-7),
        recovered_position_slots=recovered, position_extents_xy_m=position_extents,
        recorded_position_comparisons=len(position_agreement), recorded_position_mismatches=position_agreement.count(False),
        episode_position_checks=episode_checks, search_outcomes=dict(outcomes), termination_reasons=dict(stops),
        recorded_search_sources=dict(search_sources),
        search_seconds_distribution=distribution(search_seconds), logged_search_work=dict(solver_counts),
        cloud_tasks=sum(cloud_counts) if slots and len(cloud_counts) == slots else None,
        cloud_task_slots_with_counts=len(cloud_counts),
        evaluated_candidate_diagnostics=dict(candidate_counts),
        changed_target_without_displacement=changed_unmoved if missing['uav_search'] == 0 else None,
        counterfactual_scope='same_evaluated_targets_same_forecast_only_not_actual_causal_effect')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_directory', type=Path)
    parser.add_argument('--positions', action='store_true', help='Emit reconstructed per-slot positions as JSONL to stdout')
    args = parser.parse_args()
    if args.positions:
        for row in reconstruct_positions(args.run_directory):
            print(json.dumps(row, ensure_ascii=True, allow_nan=False))
        return
    print(json.dumps(analyze(args.run_directory), ensure_ascii=True, indent=2, allow_nan=False))


def reconstruct_positions(directory):
    directory = Path(directory)
    config = json.loads((directory/'configuration_snapshot.json').read_text(encoding='utf-8'))['configurations']
    initial = {u['id']: (u['position']['x_m'], u['position']['y_m'])
               for u in config['topology']['node_groups']['uav']['nodes'] if u.get('enabled', True)}
    positions, last_slots = {}, {}
    for row in read_rows(directory, 'slots'):
        eid, slot = row['episode_id'], row['slot']
        if slot == 1:
            positions[eid] = dict(initial)
        elif last_slots.get(eid) != slot-1:
            positions[eid] = None
        points = positions.get(eid)
        yield dict(episode_id=eid, slot=slot, uav_current_positions=dict(points) if points is not None else None,
                   source='snapshot_initial_plus_logged_displacements',
                   unavailable_reason=None if points is not None else 'missing_displacement_or_slot_gap')
        delta = row.get('interval_displacements')
        if points is not None and delta is not None and set(delta) == set(initial):
            positions[eid] = {u: tuple(p[i]+delta[u][i] for i in (0, 1)) for u, p in points.items()}
        else:
            positions[eid] = None
        last_slots[eid] = slot


if __name__ == '__main__':
    main()
