"""一次性冻结验证。冻结开发记录用于选择，独立计划只评估选中的环境。"""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from analyze_cache_capacity import diversified_cache
from analyze_rsu_deployment import DelayDiagnostic, as_config, calibration_slots, training_records, xy_by_task
from analyze_urban_candidate import catalog, forecast_probe, geometry_mask, nodes_at_radius
from analyze_urban_final import RADIO_PROFILE, patch_for_radius, quality_cache, radio_candidate
from cache_lstm_mappo import cache_update_cost
from cache_mappo_training import TriggerParameters
from informer_predictor import InformerParameters, InformerPredictor
from prepare_run_inputs import calibration_quantile, load_inputs
from project_configuration import DEFAULT_PROJECT_CONFIG
from request_prewarm import history_start, prewarm_seed
from simulation_environment import A1TrajectoryReplay, Model2Environment
from system_configuration import episode_identity, load_task_reference_provider, validate_configuration
from task_generation import TASK_TYPES, ZIPF_PROBABILITIES, task_parameters
from urban_adaptation import centered_ema
from urban_propagation import load_candidate


RESULTS = Path('results/model2/A1_10h')
OUTPUT = RESULTS/'urban_freeze'
SOURCE_RUN = RESULTS/'20261205T034533Z-9a580bb5'
FINAL = Path('config/project_config.final_candidate.json')
PATCH = Path('config/project_config.final_candidate.patch.json')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def setup(root, initial_radius=300):
    inputs = load_inputs(root, DEFAULT_PROJECT_CONFIG)
    diag = DelayDiagnostic(inputs)
    profile = read_json(root/RADIO_PROFILE)
    cfg, _, urban = load_candidate(root, root/'config/scenarios/A1_urban_candidate.json')
    diag.comm = radio_candidate(diag.comm, urban, profile)
    training, _ = training_records(root/SOURCE_RUN, inputs)
    dev, logs = training_records(root/SOURCE_RUN, inputs, development=True)
    train_frames = [frame for episode in training.values() for frame in episode]
    dev_frames = sorted({frame[1]:frame for episode in dev.values() for frame in episode}.values(),key=lambda f:f[1])
    indices = [part[len(part)//2] for part in np.array_split(np.arange(len(dev_frames)),12)]
    matched = {dev_frames[i][1] for i in indices}
    controls = {}
    for episode, frame, row in logs:
        if frame[1] in matched and frame is next(f for f in dev_frames if f[1]==frame[1]):
            controls[frame[1]] = (episode, frame, row)
    edges = nodes_at_radius(diag.topology, initial_radius)
    capacities = np.array([6 if n.kind=='rsu' else 5 for n in edges])
    popular = np.arange(len(TASK_TYPES)) < capacities[:,None]
    train_catalog = catalog(xy_by_task(train_frames), edges, diag.comm)
    geom = geometry_mask(train_catalog,edges,initial_radius)
    types = np.array([t.service_type-1 for f in train_frames for t in f[3]])
    diverse, _ = diversified_cache(geom, types, capacities, np.asarray(ZIPF_PROBABILITIES))
    quality = quality_cache(np.where(geom, train_catalog[3], 0.), types, capacities)
    return SimpleNamespace(root=root,inputs=inputs,diag=diag,profile=profile,radii=cfg['rsu_radii_m'],
                           dev=dev,controls=controls,capacities=capacities,
                           layouts=dict(popular=popular,diverse=diverse,quality=quality))


def summarize(state, rows, samples, cache_cost):
    keys = ('actual_hit','mean_completion_s','mean_upload_s','mean_compute_s','mean_normalized_delay',
            'utility','mean_legal_nodes','single_legal_fraction')
    data = {key:fmean(row[key] for row in rows) for key in keys}
    data.update(p95_completion_s=float(np.quantile(samples,.95)), one_time_cache_cost=cache_cost,
                adjusted_utility=data['utility']-state.diag.weights['beta_cache']*cache_cost/len(rows),
                cloud=fmean(row['by_class']['cloud'] for row in rows),
                uav=fmean(row['by_class']['uav'] for row in rows))
    data['resources'] = {node:{field:{'mean':fmean(r['resource_use'][node][field] for r in rows),
        'maximum':max(r['resource_use'][node][field] for r in rows)}
        for field in ('cpu','uplink')} for node in rows[0]['resource_use']}
    return data


def replay(state, frames, radius, flags, label):
    edges = nodes_at_radius(state.diag.topology,radius)
    bits, = set(state.diag.topology.service_sizes_bit.values())
    edges, cache = as_config(edges,flags,state.capacities,bits)
    changed = (flags & ~state.layouts['popular']).sum(axis=1)
    cost = cache_update_cost({n.node_id:int(c)*bits for n,c in zip(edges,changed)},
        state.diag.settings['cache_cost']['backhaul_rate_bps'],state.diag.topology.cache_reference_times_s_by_node)
    rows, samples = [], []
    for frame in frames:
        row, result = state.diag.evaluate(frame,edges,cache,label)
        rows.append(row)
        samples.extend(v['completion_delay_s'] for v in result.task_delays.values())
    return dict(metrics=summarize(state,rows,samples,cost), slots=rows)


def paired(left, right, weights, samples):
    result = {}
    for label in left:
        a, b = left[label], right[label]
        n = len(a['slots'])
        costs = weights['beta_cache']*(a['metrics']['one_time_cache_cost']-b['metrics']['one_time_cache_cost'])/n
        result[label] = {}
        for key, source, cost in (('utility','utility',0.),('adjusted_utility','utility',costs),
                                  ('mean_completion_s','mean_completion_s',0.),('p95_completion_s','p95_completion_s',0.)):
            delta = np.asarray([i[source]-j[source]-cost for i,j in zip(a['slots'],b['slots'],strict=True)])
            result[label][key] = dict(mean=float(delta.mean()),
                                      interval_95=np.quantile(delta[samples].mean(axis=1),[.025,.975]).tolist())
    return result


def development(root):
    state = setup(root)
    frames = [state.controls[t][1] for t in sorted(state.controls)]
    if len(frames)!=12:
        raise ValueError('必须使用已登记的12个开发匹配槽')
    result = {radius:{label:replay(state,frames,radius,cache,f'development-{label}')
                      for label,cache in state.layouts.items()} for radius in state.radii}
    n = len(frames)
    samples = np.random.default_rng(20261205).integers(n,size=(10000,n))
    differences = {radius:paired(result[radius],result[300],state.diag.weights,samples)
                   for radius in state.radii if radius!=300}
    # 仅在替代半径的开发配对结果在三种部署下均支持净效用提升时替换批准值。
    eligible = [r for r,comparison in differences.items()
                if all(stats['adjusted_utility']['interval_95'][0] > 0 for stats in comparison.values())]
    selected = max(eligible,key=lambda r:fmean(v['metrics']['adjusted_utility'] for v in result[r].values())) if eligible else 300
    write_json(root/OUTPUT/'development.json',dict(matching_times_s=[f[1] for f in frames],selected_radius_m=selected,
        paired_versus_300=differences,results=result,layouts={key:val.astype(int).tolist() for key,val in state.layouts.items()}))
    patch = patch_for_radius(root,state.diag.topology,state.profile,selected)
    patch.append(dict(op='add',path='/runtime/synthetic_request_prewarm',value=True))
    print(json.dumps(dict(selected_radius_m=selected,matching_times_s=[f[1] for f in frames])))
    write_json(root/PATCH,patch)


def validate_prewarm(root, inputs, jobs):
    data = inputs['docs']['system']['data']
    coverage, seeds = {}, set()
    for role, plan in jobs.items():
        seconds = []
        for job in plan:
            start = job['window_time_s'][0]
            split = inputs['splits'][job['split_id']]
            first = history_start(inputs['metadata']['observation_time_start_s'],split['start_time_s'],start,120)
            seconds.append(start-first)
            identity = (data['dataset_id'],job['split_id'],job['task_seed'],episode_identity(job))
            seeds.add(prewarm_seed(identity))
        coverage[role] = dict(full=seconds.count(120),partial=sum(x<120 for x in seconds),minimum_s=min(seconds),
                              partial_seconds=[x for x in seconds if x<120])
    if len(seeds) != sum(map(len,jobs.values())):
        raise ValueError('冻结回合的预热种子存在重复')
    example = {}
    settings = inputs['kwargs']
    for role, plan in jobs.items():
        split = inputs['splits'][plan[0]['split_id']]
        for case,job in (('earliest',min(plan,key=lambda j:j['window_time_s'][0])),('full',plan[-1])):
            identity = (data['dataset_id'],job['split_id'],job['task_seed'],episode_identity(job))
            kwargs = dict(seed=job['task_seed'], observation_window_time_s=tuple(job['window_time_s']),
                          history_split_start_time_s=split['start_time_s'],topology=settings['topology'],
                          popularity_window_slots=120,rsu_request_association_strategy='nearest_covered_rsu')
            observations = []
            for source in (None,identity,identity):
                with Model2Environment.from_project(root,request_prewarm_identity=source,**kwargs) as env:
                    first = env.step()
                    pop = first.rsu_popularity
                    assert len(pop.events)==len(first.tasks) and all('synthetic_prewarm' not in e.task_id for e in pop.events)
                    assert sum(len(v) for v in first.position_history_by_vehicle.values()) >= len(first.tasks)
                    if source is not None:
                        duration = pop.observed_slots*env.step_length_s
                        for local in pop.by_rsu.values():
                            assert all(local.requests_per_second[f]==local.window_counts[f]/duration for f in TASK_TYPES)
                    history = tuple((node,dict(local.window_counts)) for node,local in pop.by_rsu.items())
                    observations.append((first.tasks,history,dict(pop.metadata)))
                    remaining_tasks = tuple(env.step().tasks for _ in range(env.num_slots-1))
                    if source is None:
                        baseline = remaining_tasks
                    else:
                        assert remaining_tasks==baseline
            assert observations[0][0]==observations[1][0] and observations[1]==observations[2]
            example[role+'_'+case] = observations[1][2] | {'slots_of_exact_task_comparison':60}
    return dict(coverage=coverage,distinct_prewarm_seeds=len(seeds),examples=example)


def frame_observations(state, frames, radius, references):
    edges = nodes_at_radius(state.diag.topology,radius)
    geo = catalog(xy_by_task(frames),edges,state.diag.comm)
    rates = np.where(geometry_mask(geo,edges,radius),geo[3],0.)
    services = np.asarray([task.service_type-1 for frame in frames for task in frame[3]])
    sizes = np.asarray([task_parameters(f)[0]/references[f] for f in TASK_TYPES])[services]
    counts = np.asarray([len(f[3]) for f in frames])
    starts = np.r_[0,counts.cumsum()[:-1]]
    average = lambda values: np.add.reduceat(values,starts)/counts
    best = rates.max(axis=1)
    inv_best = np.divide(1.,best,out=np.zeros_like(best),where=best>0)
    states = {}
    for label,flags in state.layouts.items():
        available = np.where(flags[:,services].T,rates,0.).max(axis=1)
        has_service = available>0
        inverse = np.divide(1.,available,out=inv_best.copy(),where=has_service)
        states[label] = dict(hit=average(has_service.astype(float)),gap=average(sizes*(inverse-inv_best)))
    ground_ceiling = state.diag.comm.parameters.max_spectral_efficiency_bps_hz*20e6
    ground = average(1.-np.minimum(1.,rates[:,:9].max(axis=1)/ground_ceiling))
    service_mix = np.stack([np.add.reduceat((services==f-1).astype(int),starts) for f in TASK_TYPES],axis=1)
    return states,ground,service_mix


def trigger_replay(observations, thresholds, mixes, *, action_target=None):
    settings = TriggerParameters(.8,thresholds['hit_threshold']['value'],thresholds['supply_gap_threshold']['value'],
                                 rising_edge_only=True)
    counts = Counter()
    last_condition, last_slot, longest, run = False, None, 0, 0
    em_hit = em_gap = None
    intervals, changes, flagged_full_hit, by_service = [], [], 0, np.zeros(10,dtype=int)
    active = next(iter(observations))
    for i,mix in enumerate(mixes):
        hit_low,gap_high = settings.conditions(em_hit,em_gap)
        condition = hit_low or gap_high
        counts.update({'hit':int(hit_low),'gap':int(gap_high),'both':int(hit_low and gap_high),
                       'either':int(condition),'repeated':int(condition and last_condition)})
        if gap_high:
            counts['preceding_slot_full_hit'] += int(observations[active]['hit'][i-1]==1)
        if condition:
            run += 1
            longest = max(run,longest)
        else:
            run = 0
        if condition and not last_condition:
            counts['rising'] += 1
            by_service += mix
            if last_slot is not None:
                intervals.append(i-last_slot)
            last_slot = i
            if action_target is not None and active!=action_target:
                changes.append(dict(slot=i+1,source=active,target=action_target,
                    prior_layout_gap=float(observations[active]['gap'][i]),new_gap=float(observations[action_target]['gap'][i]),
                    prior_layout_hit=float(observations[active]['hit'][i]),new_hit=float(observations[action_target]['hit'][i])))
                active = action_target
        hit, gap = (float(observations[active][key][i]) for key in ('hit','gap'))
        flagged_full_hit += int(gap_high and hit==1)
        em_hit = hit if em_hit is None else .8*em_hit+.2*hit
        em_gap = gap if em_gap is None else .8*em_gap+.2*gap
        last_condition = condition
    return dict(counts=dict(counts),slots=len(mixes),intervals_s=intervals,longest_condition_run_s=longest,
                current_full_hit_gap_slots=flagged_full_hit,changes=changes,request_mix_at_rising=by_service.tolist())


def thresholds_and_prewarm(root):
    state = setup(root)
    selection = read_json(root/OUTPUT/'development.json')
    radius = selection['selected_radius_m']
    calibrated = load_inputs(root,FINAL)
    refs = {int(k):v for k,v in calibrated['docs']['uav']['forward_evaluation']['task_reference']['by_service_s'].items()}
    calibration = read_json(root/RESULTS/'urban_calibration'/'calibration_manifest.json')
    thresholds = calibration['event_thresholds']
    cal, _ = calibration_slots(state.inputs)
    observations, _, mixes = frame_observations(state,cal,radius,refs)
    popular_gap = thresholds['supply_gap_threshold']
    assert np.allclose(centered_ema(observations['popular']['gap'],.8),0.,rtol=0,atol=1e-14)
    diverse_gap = calibration_quantile(centered_ema(observations['diverse']['gap'],.8),.75)
    if popular_gap['maximum']==0 and diverse_gap['value']>0:
        thresholds = thresholds | {'supply_gap_threshold':diverse_gap}
    cases = ('popular','diverse','quality','popular_to_diverse','diverse_to_quality')
    protocols = {label:{'layout':label,'target':None} for label in cases[:3]}
    protocols.update(popular_to_diverse={'layout':'popular','target':'diverse'},
                     diverse_to_quality={'layout':'diverse','target':'quality'})

    def runs(signals, request_mix):
        return {case:trigger_replay({protocol['layout']:signals[protocol['layout']]} |
            ({protocol['target']:signals[protocol['target']]} if protocol['target'] else {}),
            thresholds,request_mix,action_target=protocol['target']) for case,protocol in protocols.items()}

    cal_counts = runs(observations,mixes)
    developments, ground_by_time = {}, {}
    for episode,frames in state.dev.items():
        observed, ground, service_mix = frame_observations(state,frames,radius,refs)
        developments[episode] = runs(observed,service_mix)
        ground_by_time.update({f[1]:{'raw':float(g),'ema':float(s)} for f,g,s in zip(frames,ground,centered_ema(ground,.8))
                               if f[1] in state.controls and state.controls[f[1]][0]==episode})
    plan = read_json(root/calibrated['docs']['system']['execution']['episode_plan_path'])['episodes_by_mode']
    prewarm = validate_prewarm(root,calibrated,plan)
    write_json(root/OUTPUT/'trigger_prewarm.json',dict(selected_radius_m=radius,thresholds=thresholds,
        original_popular_supply_threshold=popular_gap,ground_at_controls=ground_by_time,calibration=cal_counts,
        development=developments,prewarm=prewarm))
    print(json.dumps(dict(supply_gap=thresholds['supply_gap_threshold'],prewarm=prewarm['coverage'])))


def forecast(root):
    state = setup(root)
    radius = read_json(root/OUTPUT/'development.json')['selected_radius_m']
    prepared = load_inputs(root,FINAL)
    state.diag.provider = load_task_reference_provider(prepared['docs']['uav']['forward_evaluation'],state.diag.policy,
                                                       require_lookahead=True)
    edges = nodes_at_radius(state.diag.topology,radius)
    bits, = set(state.diag.topology.service_sizes_bit.values())
    edges, cache = as_config(edges,state.layouts['diverse'],state.capacities,bits)
    info = prepared['docs']['uav']['informer']
    predictor = InformerPredictor(InformerParameters(**info['architecture']),root/info['weights_path'],
                                 root/info['training_statistics_path'],info['scene_id'])
    predictor.load()
    results = []
    meta = state.inputs['metadata']
    logs = {(episode,frame[0]):row for episode,frame,row in training_records(root/SOURCE_RUN,state.inputs,development=True)[1]}
    for time,(episode,frame,row) in sorted(state.controls.items()):
        slot = frame[0]
        first = max(state.inputs['splits']['development_1h']['start_time_s'],int(time)-31)
        reader = A1TrajectoryReplay(state.inputs['trajectory'],state.inputs['vehicle_count'],
            start_time_s=meta['observation_time_start_s'],end_time_s=meta['observation_time_end_s'],
            step_length_s=1,observation_timestamp_count=meta['observation_timestamp_count'])
        try:
            reader.seek_slot(first-reader.start_time_s+1)
            history = []
            for t in range(first,int(time)+1):
                stamp,vehicles = reader.read_slot(t-reader.start_time_s+1)
                history.append((slot+t-int(time),stamp,{v.vehicle_id:v for v in vehicles},()))
        finally:
            reader.close()
        positioned = tuple(replace(n,position_xy_m=tuple(row['uav_current_positions'][n.node_id]))
                           if n.kind=='uav' else n for n in edges)
        preceding = logs.get((episode,slot-1))
        previous_targets = ({n:tuple(p) for n,p in preceding['uav_targets'].items()}
                            if preceding and preceding['uav_targets'] else None)
        imbalance = None
        if preceding is not None:
            before = tuple(replace(n,position_xy_m=tuple(preceding['uav_current_positions'][n.node_id]))
                           if n.kind=='uav' else n for n in edges)
            old, _ = state.diag.evaluate(state.dev[episode][slot-2],before,cache,episode)
            imbalance = old['edge_imbalance']
        probed = forecast_probe(root,state.inputs,state.diag,positioned,(),frame,cache,cache,0.,compare_paths=True,
            history_frames=history,predictor=predictor,previous_targets=previous_targets,episode_id=episode)
        probed.update(episode=episode,slot=slot,previous_imbalance=imbalance,logged_previous_targets=previous_targets)
        results.append(probed)
        print(f"{int(time)} {probed['status']} {probed['optimization_s']:.2f}s",flush=True)
    write_json(root/OUTPUT/'uav_forecast.json',dict(results=results))


def independent_evaluation(root):
    output = root/OUTPUT/'independent_evaluation.json'
    if output.exists():
        raise FileExistsError('独立评价已有封存结果，请读取现有记录')
    state = setup(root)
    selected = read_json(root/OUTPUT/'development.json')['selected_radius_m']
    prepared = load_inputs(root,FINAL)
    system = prepared['docs']['system']
    plan = read_json(root/system['execution']['episode_plan_path'])['episodes_by_mode']
    # 这些保留回合首次按冻结窗口和种子读取。正式任务流只在内存消费一次。
    used = []
    for logfile in (root/RESULTS).glob('*/run.jsonl'):
        with logfile.open(encoding='utf-8') as stream:
            if any(json.loads(line).get('mode')=='evaluate' for line in stream if line.strip()):
                used.append(logfile.parent.name)
    if used:
        write_json(output,dict(status='previously_used',runs=used))
        return
    rows, samples, episodes = [], [], []
    edges = nodes_at_radius(state.diag.topology,selected)
    bits, = set(state.diag.topology.service_sizes_bit.values())
    edges, cache = as_config(edges,state.layouts['popular'],state.capacities,bits)
    started = perf_counter()
    for job in plan['evaluate']:
        split = prepared['splits'][job['split_id']]
        identity = episode_identity(job)
        current = []
        with Model2Environment.from_project(root,seed=job['task_seed'],
                observation_window_time_s=tuple(job['window_time_s']),
                history_split_start_time_s=split['start_time_s'],
                urban_propagation=state.diag.comm.parameters.urban,
                **prepared['kwargs']) as env:
            for _ in range(env.num_slots):
                slot = env.step()
                frame = slot.slot,slot.source_time_s,slot.vehicles,slot.tasks
                metric,result = state.diag.evaluate(frame,edges,cache,identity)
                current.append(metric)
                samples.extend(v['completion_delay_s'] for v in result.task_delays.values())
        rows.extend(current)
        episodes.append(dict(episode=identity,window=job['window_time_s'],slots=len(current),
                             tasks=sum(r['tasks'] for r in current),
                             utility=fmean(r['utility'] for r in current),
                             mean_completion_s=fmean(r['mean_completion_s'] for r in current)))
        print(f'{len(episodes)}/{len(plan["evaluate"])}',flush=True)
    write_json(output,dict(status='verified',radius_m=selected,cache='popular',
        common_previous_reference=True,policy='static_greedy_kkt',wall_seconds=perf_counter()-started,
        completed_slots=len(rows),tasks=sum(r['tasks'] for r in rows),metrics=summarize(state,rows,samples,0.),
        episodes=episodes))


def update_json(path, data):
    pending = path.with_suffix('.json.pending')
    write_json(pending,data)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def freeze(root):
    result = read_json(root/OUTPUT/'trigger_prewarm.json')
    uav = read_json(root/OUTPUT/'uav_forecast.json')['results']
    evaluation = read_json(root/OUTPUT/'independent_evaluation.json')
    if len(uav)!=12 or any('selected_path' not in row for row in uav):
        raise ValueError('12个开发槽须完成有效的UAV前瞻')
    if evaluation['status'] not in ('verified','previously_used'):
        raise ValueError('独立评价集状态未知')
    directory = root/RESULTS/'urban_calibration'
    candidate = read_json(root/FINAL)
    statistics = read_json(directory/'cache_statistics.json')
    calibration = read_json(directory/'calibration_manifest.json')
    thresholds = result['thresholds']
    ground_threshold = thresholds['ground_quality_gap_diagnostic_threshold']['value']
    load_threshold = thresholds['load_imbalance_threshold']['value']
    comparisons = []
    for row in uav:
        original = row['previous_imbalance'] is not None and row['previous_imbalance']>load_threshold
        ground = result['ground_at_controls'][str(row['source_time_s'])]
        net = row['selected_path']['utility']-row['hold']['utility']
        comparisons.append(dict(source_time_s=row['source_time_s'],previous_imbalance=row['previous_imbalance'],
            ground=ground,load_trigger=original,extended_trigger=original or ground['ema']>ground_threshold,
            selected_net_gain=net))
    quality_only = [row for row in comparisons if row['extended_trigger'] and not row['load_trigger']]
    if any(row['selected_net_gain']>1e-12 for row in quality_only):
        raise ValueError('通信质量补充触发出现独立正收益，须先按报告口径核对新增评价成本')
    update_json(root/OUTPUT/'uav_trigger_decision.json',dict(final='load_imbalance_only',
        added_events=len(quality_only),ground_threshold_diagnostic=ground_threshold,controls=comparisons))
    trigger = candidate['cache_mappo']['trigger']
    trigger['supply_gap_threshold'] = thresholds['supply_gap_threshold']['value']
    trigger['rising_edge_only'] = any(policy['counts']['repeated']>0 for policy in result['calibration'].values())
    candidate['runtime']['data']['feature_statistics_id'] = statistics['provenance']['sha256']
    update_json(root/FINAL,candidate)
    published_hash = hashlib.sha256((root/FINAL).read_bytes()).hexdigest()
    calibration['event_thresholds'] = thresholds
    calibration['event_threshold_provenance'].update(
        supply_gap_layout='training_only_diversified',popular_gap_quantile=result['original_popular_supply_threshold'],
        diagnostics_path=(OUTPUT/'trigger_prewarm.json').as_posix())
    calibration['configuration_sha256'] = published_hash
    calibration['input_fingerprints'][FINAL.as_posix()] = published_hash
    update_json(directory/'calibration_manifest.json',calibration)
    patch = read_json(root/PATCH)
    final_edits = {
        '/uav_control/forward_evaluation/task_reference/by_service_s':candidate['uav_control']['forward_evaluation']['task_reference']['by_service_s'],
        '/runtime/data/feature_statistics_id':statistics['provenance']['sha256'],
        '/cache_mappo/trigger/supply_gap_threshold':trigger['supply_gap_threshold']}
    for entry in patch:
        if entry['path'] in final_edits:
            entry['value'] = final_edits[entry['path']]
    extra_edits = (
        ('replace','/cache_mappo/trigger/hit_threshold',trigger['hit_threshold']),
        ('add','/cache_mappo/trigger/rising_edge_only',trigger['rising_edge_only']),
        ('replace','/uav_control/control/load_imbalance_threshold',load_threshold))
    extra_paths = {path for _,path,_ in extra_edits}
    patch = [entry for entry in patch if entry['path'] not in extra_paths]
    patch.extend(dict(op=op,path=path,value=value) for op,path,value in extra_edits)
    update_json(root/PATCH,patch)
    validation = validate_configuration(root,FINAL,mode='train')
    print(json.dumps(dict(ready=validation.ready,issues=validation.issues,
                          warnings=validation.warnings,configuration_sha256=published_hash),ensure_ascii=False))
    if not validation.ready:
        raise ValueError('独立最终候选未通过正式训练只读预检')


def main(root, stage):
    if stage=='development':
        development(root)
    elif stage=='forecast':
        forecast(root)
    elif stage=='trigger-prewarm':
        thresholds_and_prewarm(root)
    elif stage=='independent-evaluation':
        independent_evaluation(root)
    elif stage=='freeze':
        freeze(root)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('development','forecast','trigger-prewarm','independent-evaluation','freeze'))
    main(Path(__file__).resolve().parent,parser.parse_args().stage)
