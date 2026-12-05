"""复评已归档的UAV候选，直接使用原预测坐标与任务，不调用预测器或GA。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path


EPSILON = 1e-10
_PARAMETERS = None


def json_lines(path):
    with path.open(encoding='utf-8') as source:
        yield from map(json.loads, source)


def read_control_cases(run):
    cases = {}
    for control in json_lines(run/'uav_candidates.jsonl'):
        key = control['snapshot_content_hash']
        if key in cases:
            raise ValueError(f'归档中重复的控制快照 {key}')
        cases[key] = control
    with (run/'snapshots.jsonl').open(encoding='utf-8') as source:
        for raw_line in source:
            head, separator, _ = raw_line.partition(', "solve_snapshot":')
            if not separator:
                raise ValueError('实际快照日志格式不符')
            key = json.loads(head+'}')['snapshot_content_hash']
            if key not in cases:
                continue
            snapshot = json.loads(raw_line)
            if (snapshot['episode_id'],snapshot['slot'],snapshot['source_time_s']) != (
                    cases[key]['episode_id'],cases[key]['slot'],cases[key]['source_time_s']):
                raise ValueError(f'预测归档和实际快照身份不一致 {key}')
            yield cases.pop(key),snapshot['solve_snapshot']
    if cases:
        raise ValueError('部分预测档案缺少绑定的实际快照')


def initialize(root, config_path):
    global _PARAMETERS
    from cache_lstm_mappo import UtilityWeights
    from communication_model import CommunicationModel
    from offloading_ga import GAParameters
    from parameter_initialization import build_baseline_environment_kwargs
    from system_configuration import load_configuration, load_ga_randomness, load_ga_reference_policy, load_task_reference_provider
    from urban_adaptation import motion_for_scene
    from uav_mobility_controller import MotionParameters

    _,docs,_ = load_configuration(root,config_path)
    topology = build_baseline_environment_kwargs(root,baseline=docs['baseline'],network=docs['topology'])['topology']
    channel = CommunicationModel(topology.communication_parameters(docs['system']['communication'],project_root=root))
    if channel.quality_gate or set(channel.parameters.edge_bandwidth_hz_by_node.values()) != {20e6}:
        raise ValueError('当前上界核验要求归档中的C0及节点内正交等分环境')
    forward = docs['uav']['forward_evaluation']
    policy = load_ga_reference_policy(forward)
    _PARAMETERS = dict(channel=channel, weights=UtilityWeights(**docs['cache']['utility']), forward=forward,
        ga=GAParameters(**docs['experiment']['ga_selection']['parameters']), policy=policy,
        randomness=load_ga_randomness(forward), references=load_task_reference_provider(forward,policy,require_lookahead=True),
        motion=motion_for_scene(MotionParameters(1.,topology.bounds_xy_m,topology.minimum_separation_m,
            {n.node_id:n.max_horizontal_speed_m_per_s for n in topology.uavs},topology.energy_j_per_meter_by_node,
            topology.energy_reference_j_by_node),topology.uavs,channel.parameters.urban))


def restore_evaluator(case, snapshot):
    from simulation_environment import CacheSnapshot, CloudState, EnvironmentSlot, RSUState, UAVState
    from task_generation import Task
    from uav_predictive_greedy import GreedyForwardEvaluator, _PreparedReferences
    from uav_target_optimizer import ForwardEvaluationParameters, PredictedDemand

    env = snapshot['environment']
    xy = lambda points: {node:tuple(pos) for node,pos in points.items()}
    cache = {node:CacheSnapshot(**(record|{'service_instances':{int(f):flag for f,flag in record['service_instances'].items()}}))
             for node,record in env['cache_state'].items()}
    slot = EnvironmentSlot(slot=env['slot'], source_time_s=env['source_time_s'], active_vehicle_ids=tuple(env['active_vehicle_ids']),
        vehicles={}, entered_vehicle_ids=(), departed_vehicle_ids=(), tasks=(),
        rsus=tuple(RSUState(**(r|{'position_xy_m':tuple(r['position_xy_m'])})) for r in env['rsus']),
        uavs=tuple(UAVState(**(u|{'position_xy_m':tuple(u['position_xy_m'])})) for u in env['uavs']),
        cloud=CloudState(**(env['cloud']|{'stored_service_ids':tuple(env['cloud']['stored_service_ids'])})),
        cache_state=cache, reachability_by_vehicle={}, position_history_by_vehicle={}, history_eligible_vehicle_ids=(),
        coordinate_anomalies=(), region_bounds_xy_m=tuple(map(tuple,env['region_bounds_xy_m'])), topology_id=env['topology_id'],
        coordinate_frame=env['coordinate_frame'], coordinate_unit=env['coordinate_unit'],
        uav_position_version_slot=env['uav_position_version_slot'])
    data = case['evaluation_inputs']
    positions = tuple(xy(step) for step in data['predicted_positions_by_step'])
    count = _PARAMETERS['forward']['scenario_count']
    horizon = data['horizon']
    tasks = {(g['scenario'],g['step']):tuple(Task(**t) for t in g['tasks']) for g in data['scenarios']}
    if (len(data['scenarios']) != count*horizon or len(positions) != horizon or not all(positions)
            or set(tasks) != {(s,h) for s in range(count) for h in range(1,horizon+1)}
            or any(tuple(t.vehicle_id for t in group) != tuple(sorted(positions[step-1]))
                   or any(t.slot != slot.slot+step for t in group) for (_,step),group in tasks.items())
            or data['previous_labels'] != snapshot['previous_labels_by_vehicle']
            or xy(case['current_positions']) != {n.node_id:n.position_xy_m for n in slot.uavs}):
        raise ValueError('归档中的预测、任务、历史分配或当前UAV坐标不一致')
    context = {k:snapshot['ga_identity'][k] for k in ('dataset_id','topology_id','episode_id')}
    p = _PARAMETERS
    parameters = ForwardEvaluationParameters(p['channel'],p['ga'],None,p['weights'],count,p['forward']['random_seed'],
        p['policy'],p['randomness'],context,p['references'],snapshot['provenance'])
    previous = xy(case['previous_targets']) if case['previous_targets'] is not None else None
    evaluator = GreedyForwardEvaluator(slot,PredictedDemand(horizon,positions,(),True),p['motion'],60,
                                       parameters,data['previous_labels'],previous)
    # 直接注入归档场景，避免原prepare重新采样任务。
    evaluator.tasks = tasks
    evaluator.reference_provider = _PreparedReferences(p['references'])
    evaluator.references_by_step = {k:evaluator.reference_provider.resolve(v,lookahead=True) for k,v in tasks.items()}
    evaluator.evaluation_details = {}
    return evaluator


def audit_control(pair):
    from uav_mobility_controller import movement_cost

    case,snapshot = pair
    evaluator = restore_evaluator(case,snapshot)
    if len(case['rounds']) != 1:
        raise ValueError('本次冻结制品预期每个控制槽仅有一轮合法替换')
    round_, = case['rounds']
    baseline = round_['baseline_utility']
    initial = {node:tuple(pos) for node,pos in round_['initial_targets'].items()}
    if initial != {node:tuple(pos) for node,pos in case['current_positions'].items()}:
        raise ValueError('与原地基准不同，不可直接计算本任务临界值')
    if not math.isclose(evaluator.evaluate(initial),baseline,rel_tol=1e-11,abs_tol=1e-11):
        raise ValueError('复评原地基准不复现原日志')
    base = round_['baseline_components']
    weights = evaluator.parameters.utility_weights
    horizon = evaluator.demand.horizon
    cost_factors = {n:evaluator.motion.energy_j_per_meter_by_node[n]/evaluator.motion.energy_reference_j_by_node[n]
                    for n in initial}
    if not math.isclose(base['cumulative_movement_cost'],0.,abs_tol=EPSILON):
        raise ValueError('当前基准并非零移动')
    exact = {c['top_k_rank']:c for c in round_['exact']}
    ranked = sorted((c for c in round_['screening'] if c['feasible'] is True),key=lambda c:-c['proxy_score'])
    if len(ranked)!=round_['feasible'] or set(exact)!={1,2,3}:
        raise ValueError('候选数量或原Top-3名单不完整')
    targets_seen = {tuple(sorted(initial.items()))}
    if any(ranked[rank-1]['proxy_score']+EPSILON<entry['utility'] for rank,entry in exact.items()):
        raise ValueError('归档Top-3违反代理上界')
    rows = []
    best_exact = max(c['utility'] for c in exact.values())
    for rank,s in enumerate(ranked,1):
        targets = initial|{s['uav_id']:tuple(s['target'])}
        target_key = tuple(sorted(targets.items()))
        if target_key in targets_seen:
            raise ValueError(f'归档中重复的合法联合目标 {s["id"]}')
        targets_seen.add(target_key)
        ok,reason,path,vel = evaluator.trajectory(targets)
        if not ok:
            raise ValueError(f'归档可行轨迹未复现 {reason}')
        distance = {n:math.fsum(math.hypot(*v[n])*evaluator.motion.slot_duration_s for v in vel[:horizon]) for n in initial}
        raw_cost = math.fsum(movement_cost(v,evaluator.motion) for v in vel[:horizon])
        if not math.isclose(raw_cost,math.fsum(distance[n]*cost_factors[n] for n in initial),rel_tol=1e-11,abs_tol=1e-11):
            raise ValueError('分机距离和预测移动成本不一致')
        upper = s['proxy_score']
        upper_pre = upper-baseline+weights.beta_movement*raw_cost
        row = dict(id=s['id'],uav_id=s['uav_id'],targets=targets,proxy_rank=rank,utility_upper=upper,
            current_positive_ruled_out=upper<baseline-EPSILON, preliminary_upper=upper_pre,
            distance_m_by_uav=distance,cost_by_uav={n:distance[n]*cost_factors[n] for n in initial},
            movement_cost_raw=raw_cost)
        if rank in exact:
            original = exact[rank]
            if original['targets']!={n:list(xy) for n,xy in targets.items()}:
                raise ValueError('原Top-3目标与候选排名不一致')
            utility,detail = original['utility'],original['components']
            row['status']='archived_top3'
        elif upper>=baseline-EPSILON or upper_pre>=-EPSILON or upper>=best_exact-EPSILON:
            utility = evaluator.evaluate(targets)
            detail = evaluator.evaluation_details[target_key]
            row['status']='replayed'
        else:
            rows.append(row|dict(status='upper_bound',utility=None,net_gain=None,beta_critical=None))
            continue
        if utility>upper+EPSILON or not math.isclose(detail['cumulative_movement_cost'],raw_cost,rel_tol=1e-11,abs_tol=1e-11):
            raise ValueError('候选复评违反上界或计费不一致')
        hit = detail['weighted_hit']-base['weighted_hit']
        delay = base['weighted_delay']-detail['weighted_delay']
        cache = base['weighted_cache_cost']-detail['weighted_cache_cost']
        pre = math.fsum((hit,delay,cache))
        crit = pre/raw_cost if pre>0 and raw_cost>0 else None
        if not math.isclose(utility-baseline,pre-weights.beta_movement*raw_cost,rel_tol=1e-11,abs_tol=1e-11):
            raise ValueError('候选效用分解不一致')
        best_exact = max(best_exact,utility)
        row.update(utility=utility,net_gain=utility-baseline,pre_movement_gain=pre,beta_critical=crit,
            break_even_distance_m_by_uav={n:d*crit/weights.beta_movement for n,d in distance.items()} if crit is not None else None,
            weighted_hit_delta=hit,weighted_delay_delta=delay,weighted_cache_delta=cache,
            weighted_movement_delta=-weights.beta_movement*raw_cost,
            forecast_delay_delta_s=detail['mean_forecast_completion_delay_s']-base['mean_forecast_completion_delay_s'])
        rows.append(row)
    best = max((r for r in rows if r['utility'] is not None),key=lambda r:r['utility'])
    if any(r['utility_upper'] >= best['utility']-EPSILON for r in rows if r['utility'] is None):
        raise ValueError('存在尚未精评且可能胜过当前最佳候选的目标')
    return dict(episode_id=case['episode_id'],slot=case['slot'],source_time_s=case['source_time_s'],
        snapshot_content_hash=case['snapshot_content_hash'],baseline_utility=baseline,
        best_candidate_id=best['id'],top3_reused=len(exact),solver_snapshots=evaluator.greedy_work.snapshots,candidates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    config_path=root/'config/project_config.final_candidate.json'
    config_snapshot = json.loads((args.run_dir/'configuration_snapshot.json').read_text(encoding='utf-8'))
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != config_snapshot['source_files']['project']['sha256']:
        raise ValueError('候选配置与归档运行的项目配置不一致')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='1'
    rows=list(read_control_cases(args.run_dir))
    with args.output.open('x',encoding='utf-8',newline='\n') as out, ProcessPoolExecutor(
            max_workers=args.workers,initializer=initialize,initargs=(root,config_path)) as pool:
        tasks = [pool.submit(audit_control,row) for row in rows]
        for done, task in enumerate(as_completed(tasks),1):
            value=task.result()
            out.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
            out.flush()
            print(done,len(tasks),value['episode_id'],value['slot'],value['solver_snapshots'],flush=True)


if __name__=='__main__':
    main()
