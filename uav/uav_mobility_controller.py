"""模型2式(7)—(13)、(43)—(44)、(116)—(117)、(128)：目标跟踪。"""
from dataclasses import asdict, dataclass
from itertools import combinations
import math
from time import perf_counter


class MotionUnavailable(ValueError):
    pass


def positive(value,name):
    if value is None or isinstance(value,bool) or not math.isfinite(float(value)) or float(value)<=0:
        raise MotionUnavailable(f'{name} is missing or invalid')
    return float(value)


@dataclass(frozen=True)
class MotionParameters:
    slot_duration_s: float
    bounds_xy_m: tuple
    minimum_separation_m: float
    max_speed_by_node: dict
    energy_j_per_meter_by_node: dict
    energy_reference_j_by_node: dict
    no_fly_by_node: dict | None = None

    def validate(self,node_ids):
        positive(self.slot_duration_s,'delta_t')
        if node_ids and (self.minimum_separation_m is None or not math.isfinite(float(self.minimum_separation_m)) or self.minimum_separation_m<0):
            raise MotionUnavailable('d_min is missing or invalid')
        if len(self.bounds_xy_m)!=2 or any(len(p)!=2 for p in self.bounds_xy_m) or any(not math.isfinite(float(x)) for p in self.bounds_xy_m for x in p) or any(self.bounds_xy_m[1][i]<=self.bounds_xy_m[0][i] for i in (0,1)):
            raise MotionUnavailable('Flight bounds are missing or invalid')
        if set(self.max_speed_by_node)!=set(node_ids):raise MotionUnavailable('Need maximum speed for every UAV')
        for node in node_ids:positive(self.max_speed_by_node[node],f'Vmax[{node}]')


def tracking_velocity(position,target,max_speed,dt):
    speed=positive(max_speed,'Vmax');dt=positive(dt,'delta_t')
    if len(position)!=2 or len(target)!=2 or not all(math.isfinite(float(v)) for v in (*position,*target)):
        raise MotionUnavailable('Actual/target XY must be finite')
    dx,dy=target[0]-position[0],target[1]-position[1];distance=math.hypot(dx,dy)
    if distance==0:return (0.,0.)
    factor=min(speed,distance/dt)/distance
    return (dx*factor,dy*factor)


def inside(point,bounds):
    return len(point)==2 and all(math.isfinite(float(v)) for v in point) and all(bounds[0][i]<=point[i]<=bounds[1][i] for i in (0,1))


def interval_separation_is_safe(a_start, a_end, b_start, b_end, minimum):
    """检查两架 UAV 同步直线飞行区间内的最小水平间距。"""
    dx, dy = a_start[0] - b_start[0], a_start[1] - b_start[1]
    vx, vy = a_end[0] - b_end[0] - dx, a_end[1] - b_end[1] - dy
    squared_speed = vx * vx + vy * vy
    closest = max(0., min(1., -(dx * vx + dy * vy) / squared_speed)) if squared_speed else 0.
    return math.hypot(dx + closest * vx, dy + closest * vy) + 1e-9 >= minimum


def joint_trajectory(positions,targets,total_slots,current_slot,parameters,old_targets,horizon,*,track_cache=None,
                     diagnostic=None):
    """返回可行标记、原因、全部离散位置及区间速度。
    
    新目标受预测时域可达距离限制；原目标仅豁免该项，所有目标均检查直到T的各端点。
    """
    parameters.validate(positions)
    if set(targets)!=set(positions):raise MotionUnavailable('Incomplete joint UAV target')
    if not 1<=current_slot<=total_slots:raise MotionUnavailable('Invalid motion time index')
    if diagnostic is not None:
        diagnostic.update(safe_spacing=None, speed_and_reach=None, inside_bounds=None, motion_feasible=False, failure_step=None)
    for node,target in targets.items():
        if not inside(target,parameters.bounds_xy_m):
            if diagnostic is not None:
                diagnostic['inside_bounds'] = False
            return False,'target_out_of_bounds',(),()
        if old_targets is None or target!=old_targets.get(node):
            if math.dist(positions[node],target)>parameters.max_speed_by_node[node]*horizon*parameters.slot_duration_s+1e-9:
                if diagnostic is not None:
                    diagnostic['speed_and_reach'] = False
                return False,'new_target_outside_prediction_reach',(),()
    if diagnostic is not None:
        diagnostic['speed_and_reach'] = True
    path=[dict(positions)];velocities=[]
    pairs = tuple(combinations(sorted(positions), 2))
    def valid(points):
        return all(inside(p,parameters.bounds_xy_m) for p in points.values()) and all(
            math.dist(points[a], points[b])+1e-9 >= parameters.minimum_separation_m for a,b in pairs)
    def record_failed_endpoint(points, step):
        if diagnostic is not None:
            ids = sorted(points)
            diagnostic.update(failure_step=step,
                inside_bounds=all(inside(p,parameters.bounds_xy_m) for p in points.values()),
                safe_spacing=all(math.dist(points[a],points[b])+1e-9>=parameters.minimum_separation_m
                                 for i,a in enumerate(ids) for b in ids[i+1:]))
    if not valid(path[0]):
        record_failed_endpoint(path[0],0)
        return False,'current_joint_position_infeasible',(),()
    if parameters.no_fly_by_node:
        from network.urban_propagation import flight_segment_blocked
        if any(flight_segment_blocked(p, p, parameters.no_fly_by_node.get(n, ())) for n,p in positions.items()):
            return False,'current_position_within_building_clearance',(),()
    steps = total_slots-current_slot
    tracks = None
    if track_cache is not None:
        tracks = {}
        dt = parameters.slot_duration_s
        for node, position in positions.items():
            speed = parameters.max_speed_by_node[node]
            key = (node, tuple(position), tuple(targets[node]), speed, dt, steps)
            if key not in track_cache:
                track = []
                point = position
                for _ in range(steps):
                    velocity = tracking_velocity(point, targets[node], speed, dt)
                    point = tuple(point[i] + velocity[i]*dt for i in (0,1))
                    track.append((point, velocity))
                track_cache[key] = tuple(track)
            tracks[node] = track_cache[key]
    for step in range(steps):
        if tracks is None:
            speeds={n:tracking_velocity(path[-1][n],targets[n],parameters.max_speed_by_node[n],parameters.slot_duration_s) for n in positions}
            new={n:tuple(path[-1][n][i]+speeds[n][i]*parameters.slot_duration_s for i in (0,1)) for n in positions}
        else:
            new={n:tracks[n][step][0] for n in positions}
            speeds={n:tracks[n][step][1] for n in positions}
        if not valid(new):
            record_failed_endpoint(new,step+1)
            return False,'remaining_discrete_trajectory_infeasible',(),()
        if new != path[-1] and not all(interval_separation_is_safe(path[-1][a], new[a], path[-1][b], new[b],
                                               parameters.minimum_separation_m) for a,b in pairs):
            if diagnostic is not None:
                diagnostic.update(safe_spacing=False, inside_bounds=True, failure_step=step+1)
            return False,'unsafe_continuous_separation',(),()
        if parameters.no_fly_by_node and any(flight_segment_blocked(path[-1][n], point,
                parameters.no_fly_by_node.get(n, ())) for n,point in new.items()):
            if diagnostic is not None:
                diagnostic['failure_step'] = step+1
            return False,'trajectory_crosses_building_clearance',(),()
        velocities.append(speeds);path.append(new)
    if diagnostic is not None:
        diagnostic.update(safe_spacing=True, inside_bounds=True, motion_feasible=True)
    return True,'feasible',tuple(path),tuple(velocities)


def movement_cost(velocities,parameters):
    """计算一个已完成运动区间的成本，各UAV分别归一化。"""
    cost=0.
    for node,velocity in velocities.items():
        distance=math.hypot(*velocity)*parameters.slot_duration_s
        # 实际零位移的能耗为零，不据此填造能耗系数。
        if distance:
            cost+=positive(parameters.energy_j_per_meter_by_node.get(node),f'xi_mov[{node}]')*distance/positive(parameters.energy_reference_j_by_node.get(node),f'E_mov_ref[{node}]')
    return cost


def load_imbalance(loads,node_ids):
    if set(loads)!=set(node_ids) or not loads:raise MotionUnavailable('Need actual previous load for every edge node')
    values=[float(v) for v in loads.values()]
    if any(not math.isfinite(v) or v<0 for v in values):raise MotionUnavailable('Invalid actual node demand load')
    return max(values)-sum(values)/len(values)


@dataclass(frozen=True)
class MotionDecision:
    slot: int
    targets: dict
    velocities: dict | None
    next_positions: dict
    previous_interval_cost: float
    remaining_distance_by_node: dict
    status: str
    triggered: bool
    forecast_status: str
    current_positions: dict
    interval_displacements: dict
    lookahead_ga_calls: int = 0
    lookahead_ga_seconds: float = 0.
    lookahead: dict | None = None


class UAVMobilityController:
    def __init__(self,parameters,trigger_threshold,total_slots):
        self.parameters,self.threshold,self.total_slots=parameters,trigger_threshold,total_slots
        if parameters.max_speed_by_node and (trigger_threshold is None or not math.isfinite(float(trigger_threshold)) or trigger_threshold<0):raise MotionUnavailable('UAV load imbalance threshold is missing')
        if total_slots<2:raise MotionUnavailable('Model 2 requires T>=2')
        self.targets=None;self.last_slot=0;self.previous_velocities={};self.expected_positions=None

    def decide(self,slot,previous_actual_loads,predictor,optimizer):
        if slot.slot!=self.last_slot+1:raise MotionUnavailable('UAV controller slots must be sequential')
        positions={u.node_id:u.position_xy_m for u in slot.uavs};self.parameters.validate(positions)
        if self.parameters.bounds_xy_m!=slot.region_bounds_xy_m or not math.isclose(self.parameters.slot_duration_s,1.,rel_tol=0,abs_tol=1e-12):
            raise MotionUnavailable('Motion must use the existing flight bounds and one-second base slot')
        if not positions:
            # 空UAV集合不调用预测或搜索，也不产生移动成本。
            self.last_slot=slot.slot;self.targets={};self.expected_positions={};self.previous_velocities={}
            return MotionDecision(slot.slot,{},None if slot.slot==self.total_slots else {},{},0.,{},
                'no_active_uavs',False,'not_requested',{}, {})
        for u in slot.uavs:
            height=positive(u.fixed_altitude_m,f'H[{u.node_id}]')
            if positive(u.max_3d_communication_distance_m,f'dcom[{u.node_id}]')<=height:
                raise MotionUnavailable('UAV communication distance must exceed fixed altitude')
            if positive(u.max_horizontal_speed_m_per_s,f'Vmax[{u.node_id}]')!=self.parameters.max_speed_by_node[u.node_id]:
                raise MotionUnavailable('Scene and controller UAV speed parameters disagree')
            if u.minimum_horizontal_separation_m!=self.parameters.minimum_separation_m:
                raise MotionUnavailable('Scene and controller minimum separation parameters disagree')
        if self.expected_positions is not None and any(math.dist(positions[n],self.expected_positions[n])>1e-7 for n in positions):
            raise MotionUnavailable('Current actual position does not match completed motion')
        previous_cost=0. if slot.slot==1 else movement_cost(self.previous_velocities,self.parameters)
        if slot.slot==self.total_slots:
            decision=MotionDecision(slot.slot,dict(self.targets or positions),None,positions,previous_cost,
                {n:math.dist(positions[n],(self.targets or positions)[n]) for n in positions},'terminal_no_control',False,'not_requested',
                dict(positions),{})
            self.last_slot=slot.slot;return decision
        triggered=slot.slot>1 and load_imbalance(previous_actual_loads,[n.node_id for n in (*slot.rsus,*slot.uavs)])>self.threshold
        forecast_status='not_requested';status='target_held'
        horizon=min(8,self.total_slots-slot.slot)
        lookahead_ga_calls,lookahead_ga_seconds=0,0.
        lookahead = None
        if slot.slot==1 or triggered:
            from informer.informer_predictor import PredictionUnavailable
            started = perf_counter()
            try:
                forecast=predictor.predict(slot,self.total_slots)
                forecast_status=forecast.status
            except PredictionUnavailable as error:
                forecast=None;forecast_status=str(error)
            prediction_seconds = perf_counter()-started
            result=optimizer.select(slot,forecast,self.targets)
            targets,status=result.targets,result.status
            lookahead_ga_calls,lookahead_ga_seconds=result.ga_calls,result.ga_seconds
            summary = result.search_summary or {}
            window = result.prediction_window
            lookahead = {
                'seconds': perf_counter()-started, 'prediction_seconds': prediction_seconds,
                'effective': result.predicted_utility is not None, 'horizon': horizon,
                'forecast_history_count': len(forecast.history_vehicle_ids) if forecast else 0,
                'actual_task_offloading_method': 'ga_b_kkt', 'evaluation_method': result.evaluation_method,
                'evaluation_is_approximate': result.evaluation_method == 'greedy_kkt',
                # 旧调用计数仅作入口次数的兼容别名。
                'used_full_ga_b': result.solver_work.ga_evolution_runs > 0, 'ga_calls': result.ga_calls,
                'solver_work': asdict(result.solver_work),
                'prediction_task_window': dict(first_slot=window[0], last_slot=window[1],
                    first_source_time_s=slot.source_time_s+(window[0]-slot.slot)*self.parameters.slot_duration_s,
                    last_source_time_s=slot.source_time_s+(window[1]-slot.slot)*self.parameters.slot_duration_s,
                    scenarios=optimizer.forward_parameters.scenario_count) if window else None,
                'screening_seconds': summary.get('proxy_seconds', 0.),
                'predicted_gain': summary.get('forecast_gain'), 'predicted_utility': result.predicted_utility,
                'search_summary': result.search_summary,
            }
            if result.diagnostic is not None:
                lookahead['diagnostic'] = result.diagnostic
        else:targets=self.targets
        feasible,reason,path,vel=joint_trajectory(positions,targets,self.total_slots,slot.slot,self.parameters,self.targets,horizon)
        if not feasible:raise MotionUnavailable(reason)
        self.targets=dict(targets);self.previous_velocities=dict(vel[0]);self.expected_positions=dict(path[1]);self.last_slot=slot.slot
        return MotionDecision(slot.slot,dict(targets),dict(vel[0]),dict(path[1]),previous_cost,
            {n:math.dist(positions[n],targets[n]) for n in positions},status,triggered,forecast_status,
            dict(positions),{n:tuple(path[1][n][i]-positions[n][i] for i in (0,1)) for n in positions},
            lookahead_ga_calls,lookahead_ga_seconds,lookahead)


def run_joint_slot(environment,cache_runner,controller,predictor,target_optimizer,
                   communication_model,reference_time_s,ga_parameters,previous_labels,observer=None,
                   *,reference_policy=None,ga_randomness=None,ga_identity_context=None,
                   reference_provider=None,snapshot_provenance=None):
    """执行一个因果联合时隙，不启动循环或训练，不填造物理参数。
    
    仅在当前实际GA及finish_slot完成后提交新位置；该顺序优先于非正式流程图箭头。
    """
    from core.parameter_initialization import TaskReferenceProvider
    from optimization.offloading_ga import (solve_task_offloading_ga, normalized_fitness_for_system,
                              GARandomness, ga_snapshot_identity,
                              validate_ga_identity_context, validate_current_tasks,
                              EvaluationUnavailable as OffloadingEvaluationUnavailable)
    from optimization.cpu_kkt import reference_context
    from optimization.solve_snapshot import build_solve_snapshot
    from training.cache_lstm_mappo import node_demand_loads
    from uav.uav_target_optimizer import EvaluationUnavailable
    # 正式效用必须有参考值；在推进环境或产生任务之前拒绝缺失值。
    if reference_provider is None:
        reference_provider = TaskReferenceProvider({'mode': 'uniform', 'uniform_s': reference_time_s})
    elif reference_time_s is not None:
        raise MotionUnavailable('Conflicting task reference sources')
    elif controller.parameters.max_speed_by_node:
        reference_provider.require_lookahead()
        if target_optimizer.forward_parameters.reference_provider is not reference_provider:
            raise MotionUnavailable('Actual and forecast tasks must share a reference provider')
    episode_id = (ga_identity_context or {}).get('episode_id')
    reference_provider.require_episode(episode_id)
    reference_context((),None,reference_policy)
    if ga_randomness is not None:
        if not isinstance(ga_randomness, GARandomness) or ga_randomness.issues():
            raise MotionUnavailable('Invalid GA random protocol')
        if ga_randomness.protocol == 'snapshot_sha256_v2':
            validate_ga_identity_context(ga_identity_context)
    if controller.total_slots != environment.num_slots or target_optimizer.total_slots != environment.num_slots:
        raise MotionUnavailable('Controller, lookahead and environment observation horizons must agree')
    if target_optimizer.motion != controller.parameters or cache_runner.environment is not environment:
        raise MotionUnavailable('Joint components must share the actual environment and motion parameters')
    if controller.parameters.max_speed_by_node and target_optimizer.forward_parameters.communication_model is not communication_model:
        raise MotionUnavailable('Actual and forecast tasks must share the communication model')
    started=perf_counter()
    raw=environment.step()
    timings={'environment':perf_counter()-started}
    def emit(phase, **payload):
        if observer is not None:
            observer(phase, payload)
    emit('environment', snapshot=raw)
    started=perf_counter()
    validate_current_tasks(raw)
    previous_velocity={u.node_id:controller.previous_velocities.get(u.node_id,(0.,0.)) for u in raw.uavs}
    effective,cache_triggered,cache_cost=cache_runner.begin_slot(raw,previous_velocity)
    timings['cache']=perf_counter()-started
    emit('cache', snapshot=effective, triggered=cache_triggered, cost=cache_cost,
         previous_velocities=previous_velocity, previous_loads=dict(cache_runner.loads),
         signal=getattr(cache_runner,'cache_signal',None))
    target_optimizer.previous_labels = dict(previous_labels or {})
    started=perf_counter()
    decision = controller.decide(effective, cache_runner.loads, predictor, target_optimizer)
    timings['uav_control']=perf_counter()-started
    emit('motion', decision=decision)
    current_positions = {u.node_id: u.position_xy_m for u in effective.uavs}
    if decision.slot != effective.slot or decision.current_positions != current_positions:
        raise MotionUnavailable('UAV control decision does not match the current actual position')
    started=perf_counter()
    identity = ga_snapshot_identity(effective, ga_identity_context) if ga_identity_context is not None else None
    snapshot = build_solve_snapshot(
        effective, communication_model, mode='dynamic_joint', reference_policy=reference_policy,
        reference_provider=reference_provider, provenance=snapshot_provenance, identity=identity,
        previous_by_vehicle=previous_labels, cache_before=raw.cache_state,
        cache_event_triggered=cache_triggered, cache_update_cost=cache_cost, ga_parameters=ga_parameters,
        ga_randomness=ga_randomness, uav_motion={
            'velocities_m_per_s': decision.velocities,
            'next_positions_xy_m': decision.next_positions if decision.velocities is not None else None,
            'previous_velocities_m_per_s': previous_velocity,
            'previous_movement_cost': decision.previous_interval_cost,
            'targets_xy_m': decision.targets, 'control_status': decision.status, 'triggered': decision.triggered,
        })
    if not snapshot.ready_for_solve:
        emit('snapshot_diagnostic', snapshot=snapshot)
        raise EvaluationUnavailable(snapshot.readiness_issues)
    timings['actual_snapshot']=perf_counter()-started
    emit('input_ready', snapshot=snapshot)
    binding = {'slot': snapshot.environment.slot, 'snapshot_content_hash': snapshot.snapshot_content_hash}
    emit('ga_started', **binding)
    started=perf_counter()
    actual = solve_task_offloading_ga(snapshot)
    timings['actual_ga_kkt']=perf_counter()-started
    if actual.snapshot_content_hash != snapshot.snapshot_content_hash:
        raise EvaluationUnavailable(('GA result does not match the supplied snapshot',))
    try:
        normalized_actual_delay=normalized_fitness_for_system(actual)
    except OffloadingEvaluationUnavailable as error:
        raise EvaluationUnavailable(error.issues) from error
    loads=node_demand_loads(effective,actual.best_assignments,environment.step_length_s)
    emit('ga_completed', result=actual, loads=loads, **binding)
    utility=cache_runner.finish_slot(normalized_actual_delay,decision.previous_interval_cost,loads)
    emit('slot_settled', utility=utility, **binding)
    if decision.velocities is not None:environment.commit_uav_motion(effective,decision.next_positions)
    emit('committed', terminal=decision.velocities is None, seconds_by_stage=timings)
    return effective,decision,actual,utility
