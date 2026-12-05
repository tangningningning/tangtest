"""A1 城市候选的冻结回放诊断及两张场景图。"""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import fmean

import numpy as np

from analyze_cache_capacity import diversified_cache, distribution, task_metrics
from analyze_rsu_deployment import (DelayDiagnostic, as_config, calibration_slots, road_shapes, training_geometry,
                                    training_records, xy_by_task)
from cache_lstm_mappo import UtilityWeights, cache_update_cost, hit_rates, node_demand_loads
from cloud_kkt import allocate_cloud
from communication_model import CommunicationModel
from informer_predictor import InformerParameters, InformerPredictor
from offloading_ga import FitnessEvaluator, solve_task_offloading_ga
from prepare_run_inputs import load_inputs
from project_configuration import DEFAULT_PROJECT_CONFIG
from rsu_service_popularity import RSUServicePopularity, NEAREST_COVERED_RSU
from simulation_environment import CacheManager, VehicleManager
from task_generation import TASK_TYPES, ZIPF_PROBABILITIES, task_parameters
from uav_candidate_screening import GreedyUAVTargetOptimizer
from uav_mobility_controller import MotionParameters, load_imbalance, movement_cost
from uav_predictive_greedy import GreedyForwardEvaluator
from uav_target_optimizer import ForwardEvaluationParameters, predicted_demand
from urban_adaptation import coordination_signals, coordination_values, motion_for_scene, quality_features, request_history
from urban_propagation import load_candidate


def nodes_at_radius(topology, radius):
    return tuple(replace(r, communication_radius_m=radius) for r in topology.rsus) + topology.uavs


def catalog(xy, nodes, model):
    """用正式速率核批量得到单车满带宽链路预算。"""
    p = model.parameters
    arrays = [np.empty((len(xy), len(nodes)), dtype=kind) for kind in (float, float, bool, float, float)]
    d2, d3, los, rate, snr = arrays
    power = p.vehicle_transmit_power_w
    if not isinstance(power, (float, int)):
        raise ValueError('离线链路目录要求当前正式统一终端发射功率')
    for j, node in enumerate(nodes):
        for start in range(0, len(xy), 20000):
            span = slice(start, start+20000)
            points = xy[span]
            d2[span, j] = np.hypot(*(points-np.asarray(node.position_xy_m)).T)
            distance, clear, _, gain = p.urban.links(points, node)
            _, _, s, r = model._orthogonal_rate(power*gain, p.noise_power_spectral_density_w_per_hz,
                                               p.edge_bandwidth_hz_by_node[node.node_id], 1)
            d3[span, j], los[span, j], rate[span, j], snr[span, j] = distance, clear, r, s
    return arrays


def geometry_mask(catalogue, nodes, radius):
    d2, d3 = catalogue[:2]
    nr = sum(n.kind == 'rsu' for n in nodes)
    return np.column_stack((d2[:, :nr] <= radius,
        d3[:, nr:] <= [n.max_3d_communication_distance_m for n in nodes[nr:]]))


def catalogue_metrics(cat, nodes, radii, *, tasks=(), cache=None, snr_gate_db, noise_density):
    d2, d3, los, rate, snr = cat
    nr = sum(n.kind == 'rsu' for n in nodes)
    rsu = np.arange(len(nodes)) < nr
    demand = np.asarray([task_parameters(f+1)[0] for f in tasks]) if len(tasks) else None
    result = {}
    for radius in radii:
        geo = geometry_mask(cat, nodes, radius)
        item = dict(rsu_geo=float(geo[:, rsu].any(axis=1).mean()),
                    rsu_count=float(geo[:, rsu].sum(axis=1).mean()), layers={})
        for kind, side in [('rsu', rsu), ('uav', ~rsu)]:
            available, clear = geo[:, side], los[:, side]
            d = (d2 if kind == 'rsu' else d3)[:, side]
            delay = []
            for low, high in [(0,100),(100,150),(150,200),(200,250),(250,300)]:
                for state in (True, False):
                    mask = available & (clear == state) & (d > low) & (d <= high)
                    if not mask.any():
                        continue
                    r = rate[:, side][mask]
                    delay.append(dict(lower_m=low, upper_m=high, los=state, links=len(r),
                        median_rate_mbps=float(np.median(r)/1e6),
                        median_upload_s_10_mbit=float(np.median(1e7/r)),
                        median_frozen_task_solo_upload_s=float(np.median(demand[np.nonzero(mask)[0]]/r))
                        if demand is not None else None))
            item['layers'][kind] = dict(los_rate=float(clear[available].mean()),
                nlos_rate=float((~clear[available]).mean()), mean_los_per_vehicle=float((available & clear).sum(axis=1).mean()),
                los_count_distribution=np.bincount((available & clear).sum(axis=1)).tolist(),
                solo_rate_mbps=distribution(rate[:, side][available]/1e6),
                full_band_snr_db=distribution(10*np.log10(snr[:, side][available])), distance_bins=delay,
                noise_figure_sensitivity={str(nf):int((snr[:,side][available] < (10**(snr_gate_db/10)) *
                    (1.380649e-23*290*10**(nf/10))/noise_density).sum()) for nf in (5,9)})
        if len(tasks):
            svc = np.asarray(tasks, dtype=np.intp)
            item['eligibility'] = {}
            for policy, admitted in [('C0', geo), ('C1', geo & (snr >= 10**(snr_gate_db/10)))]:
                stats = task_metrics(admitted, svc, cache, rsu, np.asarray(ZIPF_PROBABILITIES))
                item['eligibility'][policy] = dict(
                    cloud=float(stats['cloud'].mean()), uav_only=float(stats['uav_only'].mean()),
                    mean_legal_nodes=float(stats['edge_nodes_per_task'].mean()),
                    rejected_geometry_links=int((geo & ~admitted).sum()),
                    per_service={i+1: dict(tasks=int((svc==i).sum()),
                        mean_nodes=float(stats['edge_nodes_per_task'][svc==i].mean()),
                        cloud=float(stats['cloud'][svc==i].mean())) for i in range(len(TASK_TYPES)) if np.any(svc==i)})
        result[str(radius)] = item
    return result


def cloud_alternative(snapshot, initial):
    """C2 单次单向局部搜索；每次移动重算受影响边缘组及 Cloud 两项共享资源。"""
    env = snapshot.environment
    current = dict(initial.assignments)
    memberships = {n.node_id: [t for t,nid in current.items() if nid == n.node_id] for n in (*env.rsus,*env.uavs,env.cloud)}
    cloud = env.cloud.node_id
    evaluator = FitnessEvaluator(snapshot)
    evaluator.prepare()

    def cloud_group(ids):
        allocation = allocate_cloud(env, (evaluator.tasks[t] for t in ids), evaluator.references)
        if not allocation.ready:
            raise ValueError(allocation.issues)
        return {t: (x.upload_delay_s,x.compute_delay_s) for t,x in allocation.by_task.items()}

    def cost(rows):
        return math.fsum((a+b)/evaluator.references[t] for t,(a,b) in rows.items())

    def edge_rows(node, ids):
        delays = evaluator.node_evaluation(node, tuple(ids))[1]
        return {t: (d['upload_delay_s'],d['compute_delay_s']) for t,d in delays.items()}

    group_delays = {node: cloud_group(ids) if node == cloud else edge_rows(node,ids) for node,ids in memberships.items()}
    moved = 0
    for task, original in initial.assignments.items():
        if original == cloud:
            continue
        edge_ids = [t for t in memberships[original] if t != task]
        cloud_ids = [*memberships[cloud], task]
        new_edge, new_cloud = edge_rows(original, edge_ids), cloud_group(cloud_ids)
        if cost(new_edge)+cost(new_cloud)+1e-12 < cost(group_delays[original])+cost(group_delays[cloud]):
            current[task] = cloud
            memberships[original], memberships[cloud] = edge_ids, cloud_ids
            group_delays[original], group_delays[cloud] = new_edge, new_cloud
            moved += 1
    delays = {k:v for rows in group_delays.values() for k,v in rows.items()}
    n = len(delays)
    expected, hit = hit_rates(env)
    loads = node_demand_loads(env, current, 1.)
    return dict(moved=moved, expected_hit=expected, actual_hit=hit, completed=len(delays),
                mean_upload_s=fmean(a for a,_ in delays.values()), mean_compute_s=fmean(b for _,b in delays.values()),
                mean_completion_s=fmean(a+b for a,b in delays.values()), normalized=cost(delays)/n,
                cloud_share=len(memberships[cloud])/n, uav_share=sum(len(memberships[u.node_id]) for u in env.uavs)/n,
                load_imbalance=load_imbalance(loads, loads))


def matched(diag, frames, nodes, caches, label, *, c2=False):
    rows, alternatives = [], []
    for frame in frames:
        metrics, outcome = diag.evaluate(frame, nodes, caches, label)
        rows.append(metrics)
        if c2:
            snapshot = diag.snapshot(frame, nodes, caches, label)
            selected_links = [(task, link) for task, link in outcome.links_by_task.items()
                              if link.node_id != snapshot.environment.cloud.node_id]
            if selected_links:
                tid, weakest = min(selected_links, key=lambda row: row[1].rate_bps)
                gain = snapshot.candidate_links[(weakest.vehicle_id,weakest.node_id)]['gain']
                metrics['weakest_selected_edge'] = dict(task_id=tid, receiver=weakest.node_id, rate_bps=weakest.rate_bps,
                    is_los=gain.is_los, path_loss_db=gain.path_loss_db, distance_m=gain.distance_m)
            alt = cloud_alternative(snapshot, outcome)
            alt['source_time_s'] = frame[1]
            alt['utility'] = diag.weights['alpha_hit']*alt['expected_hit'] - diag.weights['alpha_delay']*alt['normalized']
            alternatives.append(alt)
    summary = {key:fmean(r[key] for r in rows) for key in ('mean_completion_s','mean_upload_s','mean_compute_s',
        'mean_normalized_delay','expected_hit','actual_hit','utility','edge_imbalance')}
    summary.update(uav_share=fmean(r['by_class']['uav'] for r in rows), cloud_share=fmean(r['by_class']['cloud'] for r in rows))
    return dict(summary=summary, slots=rows, c2=alternatives)


def plots(output, lanes, scene, nodes, xy, urban, radii, chosen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Rectangle

    def map_axes(ax):
        for lane in lanes:
            ax.plot(*lane.T, c='#ccd2d8', lw=1, zorder=0)
        for node in nodes:
            color, marker = ('#254c69','s') if node.kind=='rsu' else ('#a04b21','^')
            ax.scatter(*node.position_xy_m, marker=marker, s=26, color=color, zorder=5)
            ax.annotate(node.source_id, node.position_xy_m, xytext=(4,4), textcoords='offset points', fontsize=7)
        ax.set(xlim=(-7,534), ylim=(-7,534), aspect='equal', xlabel='X (m)', ylabel='Y (m)')

    def buildings(ax, labels):
        for b in scene['buildings']:
            low=np.array(b['lower_xy_m']); high=np.array(b['upper_xy_m'])
            ax.add_patch(Rectangle(low, *(high-low), fc=plt.colormaps['Blues'](b['roof_m']/60), ec='#365671', alpha=.75))
            if labels:
                ax.text(*((low+high)/2), f"{b['id']}\n{b['roof_m']} m", ha='center', va='center', fontsize=8)

    def save(fig, name):
        for suffix in ('png','pdf'):
            fig.savefig(output/f'{name}.{suffix}', dpi=250, facecolor='white')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,6.5), constrained_layout=True)
    map_axes(ax); buildings(ax, True)
    fig.legend(handles=[Line2D([],[], marker=s,color=c,ls='',label=l) for s,c,l in
        [('s','#254c69','RSU'),('^','#a04b21','Initial UAV')]], loc='outside upper center', frameon=True, ncol=2)
    save(fig,'01_A1_urban_buildings')
    examples = []
    for home in ((265,15),(262,368),(450,261)):
        examples.append(xy[np.argmin(np.linalg.norm(xy-np.asarray(home),axis=1))])
    fig, axes = plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
    for ax, point in zip(axes,examples):
        map_axes(ax); buildings(ax,False)
        ax.scatter(*point,c='#172027',marker='o',s=25,zorder=6)
        nearest = min((n for n in nodes if n.kind=='rsu'),key=lambda n:math.dist(point,n.position_xy_m))
        for radius, ls in zip(radii,(':','--','-')):
            ax.add_patch(Circle(nearest.position_xy_m,radius,fill=False,ec='#717980',lw=.65,ls=ls))
        for node in nodes:
            distance, los, _, _=urban.links([point],node)
            eligible = (math.dist(point,node.position_xy_m)<=max(radii) if node.kind=='rsu'
                        else distance[0]<=node.max_3d_communication_distance_m)
            if eligible:
                wide = (node.kind=='rsu' and math.dist(point,node.position_xy_m)<=chosen) or node.kind=='uav'
                ax.plot(*np.array([point,node.position_xy_m]).T,color='#1a775d' if los[0] else '#ad392a',
                        ls='-' if los[0] else '--',lw=1.7 if wide else .7,zorder=4)
    fig.legend(handles=[Line2D([],[],color=c,ls=l,label=k) for k,c,l in [('LoS','#1a775d','-'),('NLoS','#ad392a','--'),
        ('300 m','#717980',':'),('250 m','#717980','--'),('200 m','#717980','-')]],loc='outside upper center',ncol=5)
    save(fig,'02_los_nlos_coverage')


def run_diagnostic(root, args):
    inputs = load_inputs(root, DEFAULT_PROJECT_CONFIG)
    cfg, scene, urban = load_candidate(root, root/args.candidate)
    output = root/args.output
    topology = inputs['kwargs']['topology']
    nodes = topology.edge_nodes
    original_cache = {n:dict(c) for n,c in topology.initial_cache_by_node.items()}
    cache = np.array([[original_cache[n.node_id][f] for f in TASK_TYPES] for n in nodes],dtype=bool)
    radii = tuple(cfg['rsu_radii_m'])
    all_cal, frozen = calibration_slots(inputs)
    train, _ = training_records(root/args.training_run, inputs)
    dev, _ = training_records(root/args.training_run, inputs, development=True)
    train_frames = [row for episode in train.values() for row in episode]
    dev_frames = [row for episode in dev.values() for row in episode]
    cal_xy = xy_by_task(all_cal)
    diag = DelayDiagnostic(inputs)
    baseline = diag.comm
    candidate = lambda p: CommunicationModel(replace(baseline.parameters, urban=p))
    diag.comm = candidate(urban)
    gate = cfg['minimum_full_band_snr_db']
    tables = {}
    for label, x, frames in [('train_geometry',training_geometry(inputs),()),
        ('frozen_train_requests',xy_by_task(train_frames),train_frames),('calibration',cal_xy,all_cal),
        ('heldout_development_requests',xy_by_task(dev_frames),dev_frames)]:
        services = [t.service_type-1 for row in frames for t in row[3]]
        tables[label] = dict(observations=len(x), schemes=catalogue_metrics(catalog(x,nodes,diag.comm),nodes,radii,
            tasks=services,cache=cache,snr_gate_db=gate,noise_density=diag.comm.parameters.noise_power_spectral_density_w_per_hz))
    prior = json.loads((root/'results/model2/A1_10h/rsu_deployment_analysis/summary.json').read_text(encoding='utf-8'))
    match_times = set(prior['matched_calibration_slots'])
    frames = [f for f in all_cal if f[1] in match_times]
    if len(frames)!=24:
        raise ValueError('必须使用已登记的 24 个匹配时隙')
    diag.comm = baseline
    comparison = {'original_300':matched(diag,frames,nodes,original_cache,'original_300')}
    diag.comm = candidate(urban)
    for radius in radii:
        comparison[f'urban_{radius}'] = matched(diag,frames,nodes_at_radius(topology,radius),original_cache,f'urban_{radius}')
    # 先保留训练和校准的完整道路覆盖，再用冻结校准匹配效用排序，开发集不参与。
    eligible = [r for r in radii if all(tables[k]['schemes'][str(r)]['rsu_geo']==1
                                       for k in ('train_geometry','calibration'))]
    chosen = max(eligible, key=lambda r:(comparison[f'urban_{r}']['summary']['utility'], -r))
    edges = nodes_at_radius(topology,chosen)
    mask = np.array([n.kind=='rsu' for n in edges]); capacity = cache.sum(axis=1)
    train_cover = geometry_mask(catalog(xy_by_task(train_frames),edges,diag.comm),edges,chosen)
    services = np.array([t.service_type-1 for row in train_frames for t in row[3]])
    diversified, _ = diversified_cache(train_cover,services,capacity,np.array(ZIPF_PROBABILITIES))
    bits, = set(topology.service_sizes_bit.values())
    _, diverse_cache = as_config(edges,diversified,capacity,bits)
    comparison['selected_diversified'] = matched(diag,frames,edges,diverse_cache,'selected_diversified',c2=True)
    comparison['selected_popular_C2'] = matched(diag,frames,edges,original_cache,'selected_popular_C2',c2=True)
    diag.comm = candidate(replace(urban, minimum_full_band_snr_db=gate))
    comparison['selected_C1'] = matched(diag,frames,edges,diverse_cache,'selected_C1')
    # 一个实际 GA-B 快照检查入口，仍使用原参数及预算。
    ga_frame=frames[len(frames)//2]
    ga = solve_task_offloading_ga(diag.snapshot(ga_frame,edges,original_cache,'urban-actual-ga-check',mode='static_initial'))
    if ga.evaluation is None:
        raise ValueError(f'城市实际任务 GA-B 未完成 {ga.status} {ga.missing_parameters}')
    ga_record = dict(source_time_s=ga_frame[1], fields={key:getattr(ga,key) for key in
        ('status','iterations','full_evaluations','delta_evaluations','stop_reason')})
    diag.comm = candidate(urban)
    old_cost = cache_update_cost({n.node_id:int((diversified[i] & ~cache[i]).sum())*bits for i,n in enumerate(edges)},
                               diag.settings['cache_cost']['backhaul_rate_bps'],topology.cache_reference_times_s_by_node)
    focal=frames[8]
    motion = forecast_probe(root, inputs, diag, edges, all_cal, focal, original_cache, diverse_cache, old_cost)
    preload = {}
    split = inputs['splits']['train_6h']; window=(split['start_time_s'],split['end_time_s'])
    for episode in list(train.values())[:3]:
        f=episode[0]
        # 首批各回合的任务种子独立，不能用相邻其他回合填历史。
        identity = ('first_batch', split['id'], str(f[1]), f[1])
        history=request_history(episode,source_identity=identity,episode_identity=identity,
                                start_s=int(f[1]),split=window,rsus=edges[:9])
        ledger=RSUServicePopularity(120,1.,strategy=NEAREST_COVERED_RSU)
        ledger.seed_history(history,int(f[1]),edges[:9])
        observation=ledger.advance(diag.snapshot(f,edges,original_cache,'preload-check').environment)
        preload[str(int(f[1]))]=dict(history=len(history),observed=observation.observed_slots,
                                      ready_nodes=sum(v.status=='ready' for v in observation.by_rsu.values()))
    output.mkdir(parents=True,exist_ok=True)
    grid,_,lanes=road_shapes(inputs)
    verify_buildings(scene, lanes, nodes, grid)
    plots(output,lanes,scene,edges,cal_xy,urban,radii,chosen)
    summary=dict(calibration_batch=frozen['batch_id'], split_link_statistics=tables,
        matched=comparison, selected_radius_m=chosen, diverse_cache=diverse_cache,
        selected_cache_switch_cost=old_cost, ga_check=ga_record, forecast_check=motion, request_preload=preload)
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def verify_buildings(scene, lanes, nodes, grid):
    from itertools import combinations
    from urban_propagation import Building, flight_segment_blocked

    blocks=tuple(Building(**b) for b in scene['buildings'])
    if tuple(scene['sumo_to_model2_shift_m']) != tuple(grid['sumo_to_model2_coordinate_shift_xy_m']):
        raise ValueError('建筑物与道路坐标转换不一致')
    # 同时外扩车道半宽，保证中心线两侧实际路面不被建筑占用。
    half_lane = 1.75
    grown = tuple(replace(b,lower_xy_m=tuple(x-half_lane for x in b.lower_xy_m),
                          upper_xy_m=tuple(x+half_lane for x in b.upper_xy_m)) for b in blocks)
    if any(flight_segment_blocked(a,z,grown) for lane in lanes for a,z in zip(lane,lane[1:])):
        raise ValueError('建筑物占用机动车道')
    if any(flight_segment_blocked(n.position_xy_m,n.position_xy_m,blocks) for n in nodes if n.kind=='rsu'):
        raise ValueError('建筑物占用 RSU 安装位置')
    lower, upper = grid['model2_area_bounds_xy_m']
    if any(any(a < c or b > d for a,b,c,d in zip(block.lower_xy_m,block.upper_xy_m,lower,upper)) for block in blocks):
        raise ValueError('建筑物越出研究区域')
    if any(all(b.lower_xy_m[i] < a.upper_xy_m[i] and a.lower_xy_m[i] < b.upper_xy_m[i] for i in (0,1))
           for a,b in combinations(blocks,2)):
        raise ValueError('建筑物平面范围相互重叠')


def forecast_probe(root, inputs, diag, edges, frames, focal, original, diverse, switch_cost, *,
                   compare_paths=False, history_frames=None, predictor=None, previous_targets=None,
                   episode_id='urban-prediction-check'):
    from time import perf_counter

    docs=inputs['docs']; control=docs['uav']; info=control['informer']; top=diag.topology
    if predictor is None:
        predictor=InformerPredictor(InformerParameters(**info['architecture']),root/info['weights_path'],
                                   root/info['training_statistics_path'],info['scene_id'])
        predictor.load()
    index=focal[0]
    manager=VehicleManager()
    for slot,time,vehicles,_ in frames[max(0,index-32):index] if history_frames is None else history_frames:
        _,_,_,histories,eligible=manager.update(slot,float(time),vehicles.values())
    snapshot=diag.snapshot(focal,edges,original,episode_id)
    slot=replace(snapshot.environment,position_history_by_vehicle=histories,history_eligible_vehicle_ids=eligible)
    motion = motion_for_scene(MotionParameters(1.,top.bounds_xy_m,top.minimum_separation_m,
        {u.node_id:u.max_horizontal_speed_m_per_s for u in slot.uavs},top.energy_j_per_meter_by_node,
        top.energy_reference_j_by_node),slot.uavs,diag.comm.parameters.urban)
    p=ForwardEvaluationParameters(diag.comm,diag.ga,None,UtilityWeights(**diag.weights),
        control['forward_evaluation']['scenario_count'],control['forward_evaluation']['random_seed'],
        diag.policy,diag.protocol,dict(dataset_id=diag.dataset,topology_id=slot.topology_id,episode_id=episode_id),
        diag.provider,diag.provenance)
    total_slots=index+10
    started = perf_counter()
    forecast=predictor.predict(slot,total_slots)
    prediction_s = perf_counter()-started
    optimizer=GreedyUAVTargetOptimizer(motion,total_slots,p,control['control']['coordination_rounds'])
    initial=previous_targets if previous_targets is not None else {u.node_id:u.position_xy_m for u in slot.uavs}
    started = perf_counter()
    selection=optimizer.select(slot,forecast,initial)
    optimization_s = perf_counter()-started
    if selection.predicted_utility is None:
        if compare_paths:
            return dict(source_time_s=focal[1],status=selection.status, prediction_horizon=forecast.horizon,
                        forecast_vehicles=len(forecast.positions_by_vehicle),prediction_s=prediction_s,
                        optimization_s=optimization_s)
        raise ValueError('城市 UAV 定向快照未产生可用前瞻结果')
    result=optimizer.last_selection
    evaluator=GreedyForwardEvaluator(slot,predicted_demand(slot,forecast,total_slots),motion,total_slots,p,{},initial)
    evaluator.prepare()
    movement = selection.targets
    if movement == initial:
        alternatives = [c for round_ in result.rounds for c in round_.exact_candidates if c.screened.targets != initial]
        if alternatives:
            movement = max(alternatives, key=lambda c:c.utility).screened.targets
    if compare_paths:
        accepted = measure_paths(evaluator,selection.targets)
        hold = accepted if selection.targets == initial else measure_paths(evaluator,initial)
        alternate = accepted if movement == selection.targets else measure_paths(evaluator,movement)
        if not math.isclose(accepted['utility'],selection.predicted_utility,rel_tol=1e-9,abs_tol=1e-9):
            raise ValueError('候选复测与控制器最优结果不一致')
        return dict(source_time_s=focal[1],status=selection.status,prediction_horizon=forecast.horizon,forecast_vehicles=len(forecast.positions_by_vehicle),
                    rounds=len(result.rounds),candidate_budget=3,scenarios=p.scenario_count,accepted=selection.targets,
                    movement_candidate=movement,hold=hold,move=alternate,selected_path=accepted,
                    prediction_s=prediction_s,optimization_s=optimization_s,
                    proxy_candidates=sum(r.screening.proxy_evaluations for r in result.rounds),
                    exact_candidates=sum(len(r.exact_candidates) for r in result.rounds),
                    ga_calls=selection.ga_calls)
    edited=CacheManager(edges,initial_cache_by_node=diverse,service_sizes_bit=top.service_sizes_bit).snapshot(slot.slot)
    values=coordination_values(evaluator,edited,initial,movement,switch_cost)
    refs=diag.provider.service_reference_times_s
    features=quality_features(slot,diag.comm,refs,{})
    return dict(source_time_s=focal[1],history_eligible=len(eligible),forecast_vehicles=len(forecast.positions_by_vehicle),
        prediction_horizon=forecast.horizon,selected=selection.targets,greedy_score=selection.predicted_utility,
        rounds=len(result.rounds),proxy_candidates=sum(r.screening.proxy_evaluations for r in result.rounds),
        ga_calls=selection.ga_calls, diagnostic_movement_candidate=movement, coordination=values,
        features=features, signals=coordination_signals(slot.slot,(),features,docs['cache']['trigger']['ema_delta']))


def measure_paths(evaluator, targets):
    rows=[]
    model=evaluator.parameters.communication_model

    def observe(step,scenario,snapshot,result):
        slot=snapshot.environment
        air={n.node_id:n for n in slot.uavs}
        gains=model.precompute_channel_gains(slot,gain_cache=evaluator.gain_cache)
        links=[g for (_,n),g in gains.items() if n in air and g.status=='computed']
        rates=[model.solo_edge_rate_bps(air[g.node_id],g.vehicle_id,g.distance_m,channel_gain=g.channel_gain)/1e6
               for g in links]
        loads=node_demand_loads(slot,result.assignments,1.)
        eligible=sum(any(n in air for n in domain) for domain in snapshot.legal.nodes_by_task.values())
        assigned=[l.rate_bps/1e6 for l in result.links_by_task.values() if l.node_id in air]
        rows.append(dict(step=step,scenario=scenario,los=sum(g.is_los for g in links),links=len(links),
            median_solo_uav_mbps=float(np.median(rates)) if rates else None,eligible_uav_tasks=eligible,
            uav_tasks=len(assigned),uav_shared_rate_mbps=float(np.mean(assigned)) if assigned else None,
            peak_rsu_load=max(loads[n.node_id] for n in slot.rsus), normalized_delay=result.fitness))

    score=evaluator.evaluate(targets,observe=observe)
    feasible,reason,path,vel=evaluator.trajectory(targets)
    if not feasible:
        raise ValueError(f'UAV 对照轨迹不可行 {reason}')
    horizon=evaluator.demand.horizon
    return dict(utility=score,final_reached_positions=path[horizon],
        movement_cost=math.fsum(movement_cost(v,evaluator.motion) for v in vel[:horizon]),
        los_links=sum(r['los'] for r in rows), uav_geometric_links=sum(r['links'] for r in rows),
        eligible_uav_tasks=sum(r['eligible_uav_tasks'] for r in rows),uav_executed_tasks=sum(r['uav_tasks'] for r in rows),
        mean_normalized_delay=fmean(r['normalized_delay'] for r in rows),mean_peak_rsu_load=fmean(r['peak_rsu_load'] for r in rows),
        rows=rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,default=Path('config/scenarios/A1_urban_candidate.json'))
    parser.add_argument('--training-run',type=Path,default=Path('results/model2/A1_10h/20261205T034533Z-9a580bb5'))
    parser.add_argument('--output',type=Path,default=Path('results/model2/A1_10h/urban_candidate'))
    args=parser.parse_args()
    run_diagnostic(Path(__file__).resolve().parent,args)
