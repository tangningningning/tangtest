"""7 dB、单流调制受限的城市候选定型。全程仅回放冻结数据。"""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from analyze_cache_capacity import diversified_cache, distribution, task_metrics
from analyze_rsu_deployment import DelayDiagnostic, as_config, calibration_slots, training_geometry, training_records, xy_by_task
from analyze_urban_candidate import catalog, catalogue_metrics, forecast_probe, geometry_mask, nodes_at_radius
from cache_lstm_mappo import cache_update_cost, slot_local_inputs, slot_local_reports
from communication_model import CommunicationModel
from prepare_run_inputs import load_inputs
from project_configuration import DEFAULT_PROJECT_CONFIG
from task_generation import TASK_TYPES, ZIPF_PROBABILITIES, task_parameters
from urban_adaptation import service_supply_gap
from urban_propagation import load_candidate


BOLTZMANN = 1.380649e-23
RADIO_PROFILE = 'config/scenarios/A1_urban_radio_profile.json'


def radio_candidate(baseline, urban, profile, *, limited=True):
    density = BOLTZMANN*profile['reference_temperature_k']*10**(profile['receiver_noise_figure_db']/10)
    totals = {n:density*b for n,b in baseline.parameters.edge_bandwidth_hz_by_node.items()}
    return CommunicationModel(replace(baseline.parameters,urban=urban,
        noise_power_spectral_density_w_per_hz=density,noise_power_w_by_node=totals,
        max_spectral_efficiency_bps_hz=profile['max_spectral_efficiency_bps_hz'] if limited else None))


def quality_cache(history_rates, services, capacities):
    """按实际历史请求的可达独占速率相对最佳潜在链路的比例做边际补供。"""
    ceiling = history_rates.max(axis=1,keepdims=True)
    quality = np.divide(history_rates,ceiling,out=np.zeros_like(history_rates),where=ceiling>0)
    best = np.zeros(len(services))
    placed = np.zeros((len(capacities),len(TASK_TYPES)),dtype=bool)
    remaining = capacities.copy()
    for _ in range(int(remaining.sum())):
        gains = np.zeros((len(TASK_TYPES),len(capacities)))
        np.add.at(gains,services,np.maximum(0,quality-best[:,None]))
        eligible = ~placed.T & (remaining > 0)
        f,n = np.unravel_index(np.argmax(np.where(eligible,gains,-np.inf)), gains.shape)
        placed[n,f] = True
        remaining[n] -= 1
        requesting = services == f
        best[requesting] = np.maximum(best[requesting], quality[requesting,n])
    return placed


def static_metrics(geometry, services, frames, flags, nodes, rates, references):
    rsu = np.array([n.kind=='rsu' for n in nodes])
    metrics = task_metrics(geometry,services,flags,rsu,np.asarray(ZIPF_PROBABILITIES))
    counts = np.asarray([len(f[3]) for f in frames])
    origins = np.r_[0,counts.cumsum()[:-1]]
    hit = np.add.reduceat(metrics['actual_hit'].astype(float),origins)/counts
    available=np.where(geometry,rates,0.)
    ideal=available.max(axis=1)
    actual=np.where(flags[:,services].T,available,0.).max(axis=1)
    has_service=actual>0
    inv_ideal=np.divide(1.,ideal,out=np.zeros_like(ideal),where=has_service)
    inv_actual=np.divide(1.,actual,out=np.zeros_like(actual),where=has_service)
    demand=np.array([task_parameters(f)[0]/references[f] for f in TASK_TYPES])[services]
    gap=demand*(inv_actual-inv_ideal)
    slot_gap=np.add.reduceat(gap,origins)/counts
    return dict(**{k:float(np.mean(v)) for k,v in metrics.items()},
                exact_full_hit_slot_fraction=float(np.mean(hit==1)), slot_hit=distribution(hit),
                cache_induced_gap=distribution(slot_gap),fraction_full_hit_but_positive_gap=float(np.mean((hit==1)&(slot_gap>0))))


def diagnose(diag, frames, nodes, flags, capacities, label, *, no_service_baseline=False):
    topology = diag.topology
    bits, = set(topology.service_sizes_bit.values())
    nodes, cache = as_config(nodes,flags,capacities,bits)
    matched, rates, displaced, weakest = [], [], [], []
    for frame in frames:
        metrics,outcome = diag.evaluate(frame,nodes,cache,label)
        matched.append(metrics)
        for t in frame[3]:
            link = outcome.links_by_task[t.task_id]
            if link.node_id != topology.cloud.node_id:
                rates.append(link.rate_bps/1e6)
                weakest.append((link.rate_bps/1e6,frame[1],t.task_id,link.node_id))
                if t.service_type > 6 and not no_service_baseline:
                    delay = outcome.task_delays[t.task_id]
                    displaced.append((frame[1],t.task_id,t.service_type,link.rate_bps/1e6,delay['upload_delay_s'],
                                      delay['compute_delay_s'],delay['completion_delay_s']))
    summary = {key:fmean(r[key] for r in matched) for key in ('mean_completion_s','mean_upload_s','mean_compute_s',
        'mean_normalized_delay','expected_hit','actual_hit','utility','edge_imbalance')}
    summary.update({xx+'_execution':fmean(r['by_class'][xx] for r in matched) for xx in ('rsu','uav','cloud')})
    summary['shared_edge_rate_mbps'] = distribution(np.asarray(rates))
    return dict(summary=summary, slots=matched, edge_rate_minimum=min(weakest),edge_rate_mbps_p01=float(np.quantile(rates,.01)),
                lost_cloud_eligibility=displaced)


def history_audit(inputs):
    base=inputs['root']
    config=inputs['docs']['system']
    plan=json.loads((base/config['execution']['episode_plan_path']).read_text(encoding='utf-8'))
    reference_path=config['reference_calibration']['frozen_task_manifest_path']
    calibration=json.loads((base/reference_path).read_text(encoding='utf-8'))
    from prepare_task_arrivals import archive_spec
    archive_dir,_,_=archive_spec(base,inputs['docs']['experiment']['task_arrivals'],inputs['manifest'])
    continuous=json.loads((archive_dir/'dataset_manifest.json').read_text(encoding='utf-8'))
    candidates=[(w['split_id'],calibration['task_seed'],w['start_s'],w['end_s']) for w in calibration['windows']]
    span=continuous['source_split']
    candidates.append((span['id'],continuous['task_seed'],span['start_time_s'],span['end_time_s']))
    result={}
    for role,jobs in plan['episodes_by_mode'].items():
        def covered(job):
            start,end=job['window_time_s']
            return any((job['split_id'],job['task_seed'])==(split,seed) and left <= start-120 and end <= right
                       for split,seed,left,right in candidates)
        identities=[(j['split_id'],j['task_seed'],j['torch_seed'],tuple(j['window_time_s'])) for j in jobs]
        result[role]=dict(episodes=len(jobs),unique_seeds=len({j['task_seed'] for j in jobs}),
                          unique_identities=len(set(identities)),compatible_full_prefix=sum(map(covered,jobs)))
    return dict(planned=result,continuous_batch_seeds=[(s,seed) for s,seed,_,_ in candidates],
                note='现有正式回合原始请求同槽数据无同源前置段，禁止拼接跨种子日志')


def patch_for_radius(root,topology,profile,radius):
    density = BOLTZMANN*profile['reference_temperature_k']*10**(profile['receiver_noise_figure_db']/10)
    scenario = 'config/scenarios/A1_urban_candidate.json'
    definitions = json.loads((root/scenario).read_text(encoding='utf-8'))
    scenario_digest = hashlib.sha256((root/scenario).read_bytes()).hexdigest()
    buildings_digest = hashlib.sha256((root/definitions['buildings_path']).read_bytes()).hexdigest()
    operations = [
        ('add','/runtime/communication/urban_scenario_path',scenario),
        ('add','/runtime/communication/urban_scenario_sha256',scenario_digest),
        ('add','/runtime/communication/urban_buildings_sha256',buildings_digest),
        ('add','/runtime/communication/max_spectral_efficiency_bps_hz',profile['max_spectral_efficiency_bps_hz']),
        ('replace','/runtime/communication/noise_power_spectral_density_w_per_hz',density),
        ('replace','/runtime/reference_calibration/output_directory','results/model2/A1_10h/urban_calibration'),
        ('replace','/cache_mappo/training_feature_statistics_path','results/model2/A1_10h/urban_calibration/cache_statistics.json'),
        ('replace','/runtime/data/feature_statistics_id',None),
        ('replace','/uav_control/forward_evaluation/task_reference/by_service_s',{str(f):None for f in TASK_TYPES}),
        ('add','/cache_mappo/state_feature_mode','communication_quality_45'),
        ('add','/cache_mappo/trigger/supply_gap_threshold',None),
    ]
    groups = topology.document['node_groups']
    for kind in ('rsu','uav'):
        for i,node in enumerate(groups[kind]['nodes']):
            key = f'/network/node_groups/{kind}/nodes/{i}/communication'
            comm = node['communication']
            operations.append(('replace',key+'/uplink_noise_power_w',density*comm['uplink_bandwidth_hz']))
            if kind=='rsu' and comm['coverage_radius_m']!=radius:
                operations.append(('replace',key+'/coverage_radius_m',radius))
    return [dict(op=op,path=path,value=value) for op,path,value in operations]


def materialize(root, patch, output):
    current = json.loads((root/DEFAULT_PROJECT_CONFIG).read_text(encoding='utf-8'))
    for entry in json.loads(patch.read_text(encoding='utf-8')):
        target = current
        path = entry['path'].lstrip('/').split('/')
        for key in path[:-1]:
            target = target[int(key)] if isinstance(target,list) else target[key]
        key=path[-1]
        if (entry['op']=='replace') != (key in target) or entry['op'] not in ('add','replace'):
            raise ValueError(f'配置差异与正式基线不符 {entry["path"]}')
        target[key]=entry['value']
    with output.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(current,stream,ensure_ascii=False,indent=2)
        stream.write('\n')


def run(root, args):
    inputs=load_inputs(root,DEFAULT_PROJECT_CONFIG)
    profile=json.loads((root/RADIO_PROFILE).read_text(encoding='utf-8'))
    cfg,_,urban=load_candidate(root,root/'config/scenarios/A1_urban_candidate.json')
    diag=DelayDiagnostic(inputs)
    model=radio_candidate(diag.comm,urban,profile)
    uncapped=radio_candidate(diag.comm,urban,profile,limited=False)
    diag.comm=model
    topology=diag.topology
    targets=topology.edge_nodes
    radii=tuple(cfg['rsu_radii_m'])
    cal,manifest=calibration_slots(inputs)
    train,_=training_records(root/args.training_run,inputs)
    dev,_=training_records(root/args.training_run,inputs,development=True)
    train=[f for ep in train.values() for f in ep]
    dev=[f for ep in dev.values() for f in ep]
    cal_cat=catalog(xy_by_task(cal),targets,model)
    train_cat=catalog(xy_by_task(train),targets,model)
    dev_cat=catalog(xy_by_task(dev),targets,model)
    train_geom=catalog(training_geometry(inputs),targets,model)
    capacities=np.array([6 if n.kind=='rsu' else 5 for n in targets])
    base=np.arange(len(TASK_TYPES))<capacities[:,None]
    prior=json.loads((root/'results/model2/A1_10h/rsu_deployment_analysis/summary.json').read_text(encoding='utf-8'))
    frames=[f for f in cal if f[1] in set(prior['matched_calibration_slots'])]
    if len(frames)!=24:
        raise ValueError('缺少原登记的24个匹配时隙')
    train_f=np.asarray([t.service_type-1 for f in train for t in f[3]])
    cal_f=np.asarray([t.service_type-1 for f in cal for t in f[3]])
    dev_f=np.asarray([t.service_type-1 for f in dev for t in f[3]])
    gate=cfg['minimum_full_band_snr_db']
    density=model.parameters.noise_power_spectral_density_w_per_hz
    cal_catalog=catalogue_metrics(cal_cat,targets,radii,tasks=cal_f,cache=base,snr_gate_db=gate,noise_density=density)
    result={}
    configurations={}
    for radius in radii:
        edges=nodes_at_radius(topology,radius)
        geom=geometry_mask(cal_cat,edges,radius)
        geom_train=geometry_mask(train_cat,edges,radius)
        diverse,_=diversified_cache(geom_train,train_f,capacities,np.asarray(ZIPF_PROBABILITIES))
        quality=quality_cache(np.where(geom_train,train_cat[3],0),train_f,capacities)
        configurations[radius]=dict(popular=base,diverse=diverse,quality=quality)
        per=dict(train_geometry_covered=float(geometry_mask(train_geom,edges,radius)[:,:9].any(axis=1).mean()),
                 catalogue=cal_catalog[str(radius)],analyses={})
        for label,flags in configurations[radius].items():
            values=diagnose(diag,frames,edges,flags,capacities,f'{radius}-{label}',no_service_baseline=label=='popular')
            size,=set(topology.service_sizes_bit.values())
            additions=(flags & ~base).sum(axis=1)
            values['added_instances']=int(additions.sum())
            values['cache_cost']=cache_update_cost({n.node_id:int(additions[i])*size for i,n in enumerate(edges)},
                diag.settings['cache_cost']['backhaul_rate_bps'],topology.cache_reference_times_s_by_node)
            values['calibration_static']=static_metrics(geom,cal_f,cal,flags,edges,cal_cat[3],diag.provider.service_reference_times_s)
            per['analyses'][label]=values
        result[radius]=per
    # 用校准窗口共同匹配的三种不随半径另挑策略的均值排序，再复核开发集。
    eligible=[r for r in radii if result[r]['train_geometry_covered']==1 and result[r]['catalogue']['rsu_geo']==1]
    chosen=max(eligible,key=lambda r:(fmean(v['summary']['utility'] for v in result[r]['analyses'].values()),-r))
    nodes=nodes_at_radius(topology,chosen)
    geom_dev=geometry_mask(dev_cat,nodes,chosen)
    dev_unique=sorted({f[1]:f for f in dev}.values(),key=lambda f:f[1])
    dev_match=[part[len(part)//2] for part in np.array_split(np.arange(len(dev_unique)),12)]
    development={k:dict(static=static_metrics(geom_dev,dev_f,dev,v,nodes,dev_cat[3],diag.provider.service_reference_times_s),
        matched=diagnose(diag,[dev_unique[int(i)] for i in dev_match],nodes,v,capacities,'development-'+k,
                         no_service_baseline=k=='popular')) for k,v in configurations[chosen].items()}
    diag.comm=uncapped
    shannon=diagnose(diag,frames,nodes,base,capacities,'uncapped-theory',no_service_baseline=True)
    diag.comm=CommunicationModel(replace(model.parameters,urban=replace(urban,minimum_full_band_snr_db=gate)))
    c1=diagnose(diag,frames,nodes,configurations[chosen]['diverse'],capacities,'diagnostic-c1')
    diag.comm=model
    _,old=as_config(nodes,base,capacities,next(iter(topology.service_sizes_bit.values())))
    forecast=[]
    for frame in (frames[8],frames[13]):
        forecast.append(forecast_probe(root,inputs,diag,nodes,cal,frame,old,old,0.,compare_paths=True))
    actor=observe_actor(diag,frames[8],nodes,old)
    patch=patch_for_radius(root,topology,profile,chosen)
    out=root/args.output
    out.mkdir(parents=True,exist_ok=True)
    summary=dict(calibration_batch=manifest['batch_id'], noise_density_w_per_hz=density,
        full_band_noise_w=density*20e6, selected_radius_m=chosen, comparison=result,development=development,
        uncapped_shannon=shannon, c1_diagnostic=c1,forecast=forecast,actor_observation=actor,
        request_history_audit=history_audit(inputs))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (out/'project_config.candidate.patch.json').write_text(json.dumps(patch,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def observe_actor(diag, frame, nodes, cache):
    env=diag.snapshot(frame,nodes,cache,'candidate-actor-state').environment
    rates=diag.comm.potential_solo_rates(env)
    references=diag.provider.service_reference_times_s
    seconds,status=service_supply_gap(env,rates)
    reports=slot_local_reports(env,potential_rates=rates)
    # 仅在导出状态时检查输入维数。正式标准化统计等待统一校准。
    stats={n:dict(upload_mean=[0.]*10,upload_scale=[1.]*10,cycles_mean=[0.]*10,cycles_scale=[1.]*10) for n in reports}
    actor=slot_local_inputs(env,dict.fromkeys(reports,0.),stats,potential_rates=rates,references=references)
    redundant=all(sum(t.data_bits for _,t in pairs if t.service_type==f)==sum(t.service_type==f for _,t in pairs)*task_parameters(f)[0]
              and sum(t.cpu_cycles for _,t in pairs if t.service_type==f)==sum(t.service_type==f for _,t in pairs)*task_parameters(f)[1]
              for pairs in reports.values() for f in TASK_TYPES)
    if not redundant or {len(v) for v in actor.values()}!={45}:
        raise ValueError('候选状态没有通过维度或固定服务需求检查')
    return dict(actor_dimensions=45,critic_dimensions=499,identical_task_demand_by_service=redundant,
                seconds_by_service=seconds,supply_categories=status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results/model2/A1_10h/urban_final'))
    parser.add_argument('--training-run',type=Path,default=Path('results/model2/A1_10h/20261205T034533Z-9a580bb5'))
    parser.add_argument('--materialize-config',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    if args.materialize_config:
        materialize(root,root/args.output/'project_config.candidate.patch.json',root/args.materialize_config)
    else:
        run(root,args)
