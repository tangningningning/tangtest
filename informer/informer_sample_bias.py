"""只读统计完整未来标签带来的样本筛选偏差，不构造预测输入或未来活动掩码。"""
from collections import Counter, deque
from pathlib import Path
import csv
import json
import math

from informer.prepare_informer_data import sha256


def analyze_sample_selection(root, manifest_path):
    """以车辆时间锚点为样本，区分已确认驶出记录、窗口删失及其他缺失。"""
    root = Path(root).resolve()
    manifest = json.loads((root / manifest_path).read_text(encoding='utf-8'))
    source = root / manifest['source_directory']
    scenario = manifest['scene_id'].split('/')[0]
    network = json.loads((root / 'data/sumo' / scenario / 'config/network_config.json').read_text(encoding='utf-8-sig'))
    lower, upper = network['grid']['model2_area_bounds_xy_m']
    def boundary_distance(point):
        return min(point[0]-lower[0], point[1]-lower[1], upper[0]-point[0], upper[1]-point[1])
    windows = sorted((s for s in manifest['splits'] if s['role'] in ('train', 'development')),
                     key=lambda s: s['start_time_s'])
    arrival_path = source / 'statistics/vehicle_events.csv'
    arrivals = {}
    with arrival_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['event_type'] == 'arrived' and float(row['time']) <= windows[-1]['end_time_s']:
                vehicle = row['vehicle_id']
                if vehicle in arrivals:
                    raise ValueError('Duplicate arrival event')
                arrivals[vehicle] = int(float(row['time']))
    summaries = []
    for split in windows:
        summaries.append({'split_id': split['id'], 'role': split['role'], 'totals': Counter(),
                          'hours': {}, 'confirmed_exit_vehicle_ids': set(),
                          'eligible_boundary_distance_sum_m': 0., 'exit_excluded_boundary_distance_sum_m': 0.})
    active = {}
    current_index = None

    def add(index, anchor, key, amount=1):
        split = windows[index]
        hour = (anchor-split['start_time_s'])//3600+1
        item = summaries[index]
        item['totals'][key] += amount
        if hour not in item['hours']:
            item['hours'][hour] = Counter()
        item['hours'][hour][key] += amount

    def finish(vehicle, state, index, cause):
        start, end, points = state
        first = max(start+31, end-7)
        for anchor, point in points:
            if anchor < first:
                continue
            add(index, anchor, 'excluded_full8')
            add(index, anchor, cause)
            if cause == 'confirmed_arrival_before_window_end':
                summaries[index]['confirmed_exit_vehicle_ids'].add(vehicle)
                summaries[index]['exit_excluded_boundary_distance_sum_m'] += boundary_distance(point)
            horizon = min(8, windows[index]['end_time_s']-anchor)
            if horizon == 0:
                add(index, anchor, 'terminal_no_online_forecast')
            elif end >= anchor+horizon:
                add(index, anchor, 'online_short_horizon_labels_observed_but_no_full8_sample')
            else:
                add(index, anchor, 'online_required_future_unobserved')

    counts_path = source / 'statistics/vehicle_count_per_second.csv'
    trajectory_path = source / 'trajectories/vehicle_trajectories_10h.csv'
    if sha256(trajectory_path) != manifest['source_files_sha256']['trajectory'] or sha256(counts_path) != manifest['source_files_sha256']['vehicle_count']:
        raise ValueError('Bias audit source fingerprints differ from prepared data')
    previous_time = None
    with trajectory_path.open(encoding='utf-8-sig', newline='') as stream, counts_path.open(encoding='utf-8-sig', newline='') as counter:
        reader = csv.DictReader(stream)
        for count in csv.DictReader(counter):
            time = int(count['time'])
            if time < windows[0]['start_time_s']:
                continue
            if time > windows[-1]['end_time_s']:
                break
            if previous_time is not None and time != previous_time+1:
                raise ValueError('Nonconsecutive source observations')
            previous_time = time
            index = next((i for i, s in enumerate(windows) if s['start_time_s'] <= time <= s['end_time_s']), None)
            if index is None:
                raise ValueError('Unexpected gap between declared audit windows')
            if index != current_index:
                for vehicle, state in active.items():
                    finish(vehicle, state, current_index, 'split_boundary_censoring')
                active = {}
                current_index = index
            present = set()
            for _ in range(int(count['active_vehicle_count'])):
                row = next(reader)
                vehicle = row['vehicle_id']
                if int(float(row['time'])) != time or vehicle in present:
                    raise ValueError('Source time/vehicle identity mismatch')
                present.add(vehicle)
                try:
                    point = (float(row['x_model2']), float(row['y_model2']))
                    if not all(math.isfinite(x) for x in point):
                        raise ValueError('Nonfinite coordinate')
                except (ValueError, TypeError):
                    if vehicle in active:
                        finish(vehicle, active.pop(vehicle), index, 'invalid_coordinate_break')
                    add(index, time, 'invalid_coordinate_rows')
                    continue
                if not all(lower[i] <= point[i] <= upper[i] for i in (0, 1)):
                    add(index, time, 'observed_outside_region_rows')
                state = active.get(vehicle)
                if state is None:
                    state = [time, time, deque(maxlen=40)]
                    active[vehicle] = state
                state[1] = time
                state[2].append((time, point))
                length = time-state[0]+1
                if length >= 32:
                    add(index, time, 'history_eligible_anchors')
                    summaries[index]['eligible_boundary_distance_sum_m'] += boundary_distance(point)
                if length >= 40:
                    add(index, time-8, 'retained_full8')
            for vehicle in set(active)-present:
                state = active.pop(vehicle)
                cause = 'confirmed_arrival_before_window_end' if arrivals.get(vehicle) == time else 'unexplained_record_disappearance'
                finish(vehicle, state, index, cause)
    for vehicle, state in active.items():
        finish(vehicle, state, current_index, 'split_boundary_censoring')
    output = []
    for split, item in zip(windows, summaries):
        total = item['totals']
        for key in ('invalid_coordinate_rows', 'observed_outside_region_rows',
                    'unexplained_record_disappearance', 'invalid_coordinate_break'):
            total.setdefault(key, 0)
        if total['history_eligible_anchors'] != total['retained_full8']+total['excluded_full8']:
            raise ValueError('History/retained/excluded accounting mismatch')
        expected = next(x for x in manifest['informer_preparation']['arrays'] if x['split_id'] == split['id'])
        if total['retained_full8'] != expected['sample_count']:
            raise ValueError('Bias audit does not reproduce the actual prepared dataset')
        for hour, counts in item['hours'].items():
            counts['exclusion_fraction'] = counts['excluded_full8']/counts['history_eligible_anchors'] if counts['history_eligible_anchors'] else None
        output.append({'split_id': split['id'], 'role': split['role'], 'counts': dict(total),
            'exclusion_fraction': total['excluded_full8']/total['history_eligible_anchors'],
            'confirmed_exit_vehicle_count': len(item['confirmed_exit_vehicle_ids']),
            'mean_history_eligible_boundary_distance_m': item['eligible_boundary_distance_sum_m']/total['history_eligible_anchors'],
            'mean_confirmed_exit_excluded_boundary_distance_m': item['exit_excluded_boundary_distance_sum_m']/total['confirmed_arrival_before_window_end'] if total['confirmed_arrival_before_window_end'] else None,
            'hours': {str(h): dict(c) for h, c in sorted(item['hours'].items())}})
    return {'unit': 'vehicle-time anchor, not unique vehicle', 'splits': output,
            'arrivals_evidence': {'path': arrival_path.relative_to(root).as_posix(), 'sha256': sha256(arrival_path)},
            'future_activity_mask_created': False, 'training_data_modified': False,
            'boundary_definition': 'If an observed segment ends at split end, classify as right-censored; do not attribute an unseen post-boundary exit',
            'online_definition': 'Current active vehicle with 32 continuous finite history points; no survival requirement, H0=min(8,T-t), terminal H0=0 excluded from actual forecasting'}
