"""模型2式(110)—(127)：共同场景下的联合UAV目标评价与搜索。"""
from collections.abc import Mapping
from dataclasses import dataclass,field,replace
from types import MappingProxyType
import hashlib
import math
from time import perf_counter

from simulation.task_generation import TaskGenerator,TASK_TYPES,ZIPF_PROBABILITIES,task_parameters
from simulation.simulation_environment import VehicleState,calculate_vehicle_reachability
from core.parameter_initialization import TaskReferenceProvider
from optimization.offloading_ga import (solve_task_offloading_ga, normalized_fitness_for_system,
                          GARandomness, SolverWork, ga_snapshot_identity,
                          validate_ga_identity_context,
                          EvaluationUnavailable as OffloadingEvaluationUnavailable)
from optimization.cpu_kkt import ReferenceTimePolicy
from optimization.solve_snapshot import build_solve_snapshot
from training.cache_lstm_mappo import hit_rates,UtilityWeights
from uav.uav_mobility_controller import joint_trajectory,inside,movement_cost,positive,MotionUnavailable


class EvaluationUnavailable(ValueError):
    def __init__(self,issues):
        self.issues=tuple(issues)
        super().__init__('Prediction utility unavailable: '+', '.join(map(str,self.issues)))


@dataclass(frozen=True)
class PredictedDemand:
    horizon: int
    inside_by_step: tuple
    regions_by_step: tuple
    evaluation_feasible: bool


def predicted_demand(slot,forecast,total_slots):
    if forecast is None or forecast.horizon==0:return PredictedDemand(0,(),(),False)
    if forecast.control_slot!=slot.slot:raise ValueError('Forecast time does not match current control slot')
    expected=min(8,total_slots-slot.slot)
    if forecast.horizon!=expected:raise ValueError('Do not shorten prediction horizon to hide an empty future slot')
    if not set(forecast.positions_by_vehicle)<=set(forecast.history_vehicle_ids)<=set(slot.active_vehicle_ids):
        raise ValueError('Prediction sets must be subsets of current causal histories')
    rsus=sorted(slot.rsus,key=lambda node:node.node_id)
    if not rsus:raise ValueError('RSU statistical regions are required')
    mean_bits=sum(float(p)*task_parameters(f)[0] for f,p in zip(TASK_TYPES,ZIPF_PROBABILITIES))
    mean_cycles=sum(float(p)*task_parameters(f)[1] for f,p in zip(TASK_TYPES,ZIPF_PROBABILITIES))
    inside_steps,region_steps=[],[]
    for tau in range(expected):
        points={}
        for vehicle,path in forecast.positions_by_vehicle.items():
            if len(path)!=8 or any(len(p)!=2 or not all(math.isfinite(v) for v in p) for p in path[:expected]):
                raise ValueError('Effective predictions must be finite over the complete evaluation window')
            if inside(path[tau],slot.region_bounds_xy_m):points[vehicle]=path[tau]
        groups={r.node_id:[] for r in rsus}
        for vehicle,point in sorted(points.items()):
            region=min(rsus,key=lambda r:(math.dist(point,r.position_xy_m),r.node_id))
            groups[region.node_id].append(vehicle)
        regions={}
        for r in rsus:
            ids=tuple(groups[r.node_id]);count=len(ids)
            center=tuple(sum(points[v][i] for v in ids)/count for i in (0,1)) if count else r.position_xy_m
            regions[r.node_id]={'vehicle_ids':ids,'count':count,'cycles':count*mean_cycles,'bits':count*mean_bits,'center_xy_m':center}
        inside_steps.append(points);region_steps.append(regions)
    return PredictedDemand(expected,tuple(inside_steps),tuple(region_steps),all(bool(p) for p in inside_steps))


def _additional_targets(slot, demand, uav, motion):
    """以单槽可达距离、半个预测窗及覆盖交界补充需求中心投影。"""
    origin = uav.position_xy_m
    step_distance = motion.max_speed_by_node[uav.node_id]*motion.slot_duration_s
    reach = step_distance*demand.horizon
    ground_range = math.sqrt(uav.max_3d_communication_distance_m**2 - uav.fixed_altitude_m**2)

    def project(point, budget):
        distance = math.dist(origin, point)
        scale = min(1., budget/distance) if distance else 0.
        return tuple(origin[i] + scale*(point[i]-origin[i]) for i in (0, 1))

    for heading in range(8):
        angle = heading*math.pi/4
        yield (origin[0]+step_distance*.5*math.cos(angle),
               origin[1]+step_distance*.5*math.sin(angle)), 'local_direction'
    # 首步和末步的边界分别补充近期及预测窗后段的服务机会。
    for step in sorted({0, demand.horizon-1}):
        points = demand.inside_by_step[step]
        for rsu in sorted(slot.rsus, key=lambda node: node.node_id):
            region = demand.regions_by_step[step][rsu.node_id]
            if not region['count']:
                continue
            yield project(region['center_xy_m'], step_distance*.5), 'local_demand'
            yield project(region['center_xy_m'], reach*.5), 'midrange_demand'
            _, point = min(((abs(math.dist(points[v], rsu.position_xy_m)-rsu.communication_radius_m), points[v])
                            for v in region['vehicle_ids']))
            gap = math.dist(point, origin)
            if gap:
                # 朝覆盖该边界车辆所需的最近接入位置移动，并留半槽距离余量。
                budget = min(reach, max(step_distance*.5, gap-ground_range+step_distance*.5))
                yield project(point, budget), 'coverage_boundary'


def candidate_targets(slot,demand,motion,old_targets, *, origins=None, diversify=False):
    if not demand.evaluation_feasible:raise ValueError('Do not generate candidates when e_eval=0')
    candidates={}
    for u in sorted(slot.uavs,key=lambda u:u.node_id):
        entries=[(u.position_xy_m,0.,(-2,))]
        if old_targets is not None:entries.append((old_targets[u.node_id],0.,(-1,)))
        for tau,regions in enumerate(demand.regions_by_step,1):
            for region,indexed in sorted(regions.items()):
                if indexed['cycles']<=0:continue
                center=indexed['center_xy_m'];distance=math.dist(center,u.position_xy_m)
                for budget in (tau,demand.horizon):
                    factor=min(1.,motion.max_speed_by_node[u.node_id]*budget*motion.slot_duration_s/distance) if distance else 0.
                    point=tuple(u.position_xy_m[i]+factor*(center[i]-u.position_xy_m[i]) for i in (0,1))
                    entries.append((point,indexed['cycles'],(tau,region,budget)))
        # 相同坐标保留需求最高的来源，同需求按固定来源顺序处理。
        ordered=sorted(entries,key=lambda entry:(-entry[1],entry[2]))
        unique=[]
        for point,_,source in ordered:
            if point not in unique:
                unique.append(point)
                if origins is not None:
                    kind = 'current_position' if source == (-2,) else 'previous_target' if source == (-1,) else 'demand_center_projection'
                    origins.setdefault(u.node_id, []).append(dict(point=point, source=kind,
                        projection=None if len(source)==1 else dict(step=source[0], region=source[1], reach_budget_steps=source[2])))
        if diversify:
            seen = set(unique)
            for point, source in _additional_targets(slot, demand, u, motion):
                if point not in seen:
                    seen.add(point)
                    unique.append(point)
                    if origins is not None:
                        origins.setdefault(u.node_id, []).append(dict(point=point, source=source, projection=None))
        candidates[u.node_id]=tuple(unique)
    return candidates


@dataclass(frozen=True)
class ForwardEvaluationParameters:
    communication_model: object
    ga_parameters: object
    reference_time_s: float
    utility_weights: object
    scenario_count: int
    random_seed: int
    reference_policy: object = None
    ga_randomness: object = None
    ga_identity_context: object = None
    reference_provider: TaskReferenceProvider | None = None
    snapshot_provenance: object = None


def stream_seed(master,*labels):
    return int.from_bytes(hashlib.sha256(repr((master,*labels)).encode()).digest()[:8],'little')


class ForwardEvaluator:
    def __init__(self,slot,demand,motion,total_slots,parameters,previous_labels,old_targets):
        self.slot,self.demand,self.motion,self.total_slots=slot,demand,motion,total_slots
        self.parameters,self.previous_labels,self.old_targets=parameters,dict(previous_labels or {}),old_targets
        self.cache={};self.tasks={}
        self.work = SolverWork()
        self.ga_seconds=0.

    def prepare(self):
        p=self.parameters;issues=[]
        if p is None:raise EvaluationUnavailable(('forward_evaluation_parameters',))
        try:
            if p.reference_provider is not None and p.reference_time_s is not None:
                raise ValueError('Conflicting task reference sources')
            self.reference_provider = p.reference_provider or TaskReferenceProvider(
                {'mode': 'uniform', 'uniform_s': p.reference_time_s})
            self.reference_provider.require_lookahead()
            policy = ReferenceTimePolicy() if p.reference_policy is None else p.reference_policy
            if not isinstance(policy, ReferenceTimePolicy):
                issues.append('reference_policy')
            else:
                issues.extend(policy.issues())
            if p.ga_randomness is not None:
                if not isinstance(p.ga_randomness, GARandomness):
                    issues.append('ga_randomness')
                else:
                    issues.extend(p.ga_randomness.issues())
                    if p.ga_randomness.protocol == 'snapshot_sha256_v2':
                        validate_ga_identity_context(p.ga_identity_context)
            if isinstance(p.scenario_count,bool) or not isinstance(p.scenario_count,int) or p.scenario_count<1:issues.append('scenario_count')
            if isinstance(p.random_seed,bool) or not isinstance(p.random_seed,int):issues.append('scenario_random_seed')
            if p.ga_parameters is None:issues.append('GAParameters')
            else:issues.extend(p.ga_parameters.issues())
            if not isinstance(p.utility_weights,UtilityWeights):issues.append('validated system utility weights')
            for u in self.slot.uavs:
                positive(u.fixed_altitude_m,f'H[{u.node_id}]')
                if positive(u.max_3d_communication_distance_m,f'dcom[{u.node_id}]')<=u.fixed_altitude_m:issues.append('UAV range must exceed H')
                positive(self.motion.energy_j_per_meter_by_node.get(u.node_id),f'xi_mov[{u.node_id}]')
                positive(self.motion.energy_reference_j_by_node.get(u.node_id),f'E_mov[{u.node_id}]')
            for node in (*self.slot.rsus,*self.slot.uavs):
                cache=self.slot.cache_state[node.node_id]
                if cache.capacity_feasible is not True or cache.service_instances is None:issues.append(f'verified_cache[{node.node_id}]')
                if cache.service_instances is not None and any(cache.service_instances.values()):
                    positive(node.compute_capacity_cycle_per_s,f'W[{node.node_id}]')
                    issues.extend(p.communication_model.parameters.missing_gain_parameters(node))
                    for vehicle in set().union(*(set(x) for x in self.demand.inside_by_step)):
                        issues.extend(p.communication_model.parameters.missing_rate_parameters(vehicle,node.node_id))
            # 若每步均有固定RSU保证全部可请求服务可用，
            # 则无需云参数。
            cloud_possible=False
            for points in self.demand.inside_by_step:
                for point in points.values():
                    guaranteed=set()
                    for rsu in self.slot.rsus:
                        if math.dist(point,rsu.position_xy_m)<=rsu.communication_radius_m:
                            c=self.slot.cache_state[rsu.node_id].service_instances
                            if c is not None:guaranteed.update(f for f in TASK_TYPES if c[f])
                    if set(TASK_TYPES)-guaranteed:cloud_possible=True
            if cloud_possible:
                positive(self.slot.cloud.shared_upload_capacity_bit_per_s,'cloud.shared_upload_capacity_bit_per_s')
                positive(self.slot.cloud.shared_cpu_capacity_cycle_per_s,'cloud.shared_cpu_capacity_cycle_per_s')
        except (ValueError,TypeError,AttributeError) as error:issues.append(str(error))
        if issues:raise EvaluationUnavailable(tuple(dict.fromkeys(issues)))
        # 随机流由控制时刻、场景及预测时隙标识固定。
        for scenario in range(p.scenario_count):
            for tau,points in enumerate(self.demand.inside_by_step,1):
                generator=TaskGenerator(seed=stream_seed(p.random_seed,self.slot.slot,scenario,tau,'tasks'),slot_duration_s=self.motion.slot_duration_s)
                self.tasks[(scenario,tau)]=tuple(replace(task,task_id=f'pred:{self.slot.slot}:{scenario}:{tau}:{task.task_id}') for task in generator.generate_slot_tasks(sorted(points),self.slot.slot+tau))

    def step_inputs(self, tau):
        slot = self.slot
        future_slot = slot.slot + tau
        vehicles = {v: VehicleState(v, future_slot, slot.source_time_s + tau, *xy, None, None)
                    for v, xy in self.demand.inside_by_step[tau-1].items()}
        caches = {n: replace(c, applies_to_slot=future_slot) for n, c in slot.cache_state.items()}
        return MappingProxyType(vehicles), MappingProxyType(caches)

    def state(self,path,tau,tasks,*,link_geometry_cache=None):
        slot=self.slot;future_slot=slot.slot+tau
        vehicles, caches = self.step_inputs(tau)
        uavs=tuple(replace(u,position_xy_m=path[tau][u.node_id],fixed_position=False) for u in slot.uavs)
        urban=self.parameters.communication_model.parameters.urban
        reach={v:calculate_vehicle_reachability(vehicle,(*slot.rsus,*uavs),link_geometry_cache=link_geometry_cache,
               vehicle_antenna_height_m=urban.vehicle_antenna_m if urban else 0.)
               for v,vehicle in vehicles.items()}
        return replace(slot,slot=future_slot,source_time_s=slot.source_time_s+tau,
            active_vehicle_ids=tuple(sorted(vehicles)),vehicles=vehicles,tasks=tasks,
            uavs=uavs,cache_state=caches,reachability_by_vehicle=MappingProxyType(reach),
            entered_vehicle_ids=(),departed_vehicle_ids=(),position_history_by_vehicle=MappingProxyType({}),
            history_eligible_vehicle_ids=(),coordinate_anomalies=(),
            rsu_popularity=None,uav_rsu_demand=None,uav_position_version_slot=future_slot-1)

    def evaluate(self,targets):
        key=tuple((n,tuple(targets[n])) for n in sorted(targets))
        if key in self.cache:return self.cache[key]
        positions={u.node_id:u.position_xy_m for u in self.slot.uavs}
        ok,reason,path,velocities=joint_trajectory(positions,targets,self.total_slots,self.slot.slot,self.motion,self.old_targets,self.demand.horizon)
        if not ok:raise MotionUnavailable(reason)
        p=self.parameters;averages=[[] for _ in range(self.demand.horizon)]
        for scenario in range(p.scenario_count):
            warm=dict(self.previous_labels)
            for tau in range(1,self.demand.horizon+1):
                future=self.state(path,tau,self.tasks[(scenario,tau)])
                ga_parameters = p.ga_parameters
                random_policy = p.ga_randomness
                context = dict(p.ga_identity_context or {})
                identity = None
                if context:
                    context.update(control_slot=self.slot.slot, scenario=scenario, prediction_step=tau)
                    identity = ga_snapshot_identity(future, context)
                if random_policy is not None and random_policy.protocol == 'snapshot_sha256_v2':
                    random_policy = replace(random_policy, namespace=random_policy.namespace+'.lookahead')
                else:
                    seed=stream_seed(p.random_seed,self.slot.slot,scenario,tau,'GA')
                    ga_parameters=replace(p.ga_parameters,random_seed=seed)
                    random_policy = GARandomness() if random_policy is None else random_policy
                snapshot = build_solve_snapshot(
                    future, p.communication_model, mode='lookahead', reference_policy=p.reference_policy,
                    reference_provider=self.reference_provider, provenance=p.snapshot_provenance,
                    identity=identity, previous_by_vehicle=warm, cache_update_cost=0.,
                    ga_parameters=ga_parameters, ga_randomness=random_policy, uav_motion={
                        'velocities_m_per_s': velocities[tau] if tau < len(velocities) else None,
                        'next_positions_xy_m': path[tau+1] if tau+1 < len(path) else None,
                        'previous_velocities_m_per_s': velocities[tau-1],
                        'targets_xy_m': targets,
                    })
                if not snapshot.ready_for_solve:
                    raise EvaluationUnavailable(snapshot.readiness_issues)
                started=perf_counter()
                try:
                    result=solve_task_offloading_ga(snapshot)
                finally:
                    self.ga_seconds+=perf_counter()-started
                self.work.add(result.work)
                try:
                    normalized_delay = normalized_fitness_for_system(result)
                except OffloadingEvaluationUnavailable as error:
                    raise EvaluationUnavailable(error.issues) from error
                averages[tau-1].append(normalized_delay);warm=dict(result.next_by_vehicle)
        score=0.
        for tau,values in enumerate(averages,1):
            future=self.state(path,tau,self.tasks[(0,tau)])
            expected,_=hit_rates(future,communication=p.communication_model)
            score+=p.utility_weights.alpha_hit*expected-p.utility_weights.alpha_delay*sum(values)/p.scenario_count-p.utility_weights.beta_movement*movement_cost(velocities[tau-1],self.motion)
        # 前瞻冻结当前有效缓存，未来缓存更新成本为零。
        self.cache[key]=score
        return score


@dataclass(frozen=True)
class TargetSelection:
    targets: dict
    status: str
    predicted_utility: float | None
    ga_calls: int
    evaluated_joint_targets: int
    ga_seconds: float = 0.
    evaluation_method: str = 'ga_b_kkt'
    prediction_window: tuple[int, int] | None = None
    search_summary: dict | None = None
    diagnostic: dict | None = None
    solver_work: SolverWork = field(default_factory=SolverWork)


def safe_fallback_targets(positions, old_targets, motion, total_slots, current_slot):
    """无有效前瞻时继续可行旧计划；旧计划失效时才原地停留。"""
    horizon = min(8, total_slots - current_slot)
    if isinstance(old_targets, Mapping) and set(old_targets) == set(positions):
        try:
            if joint_trajectory(positions, old_targets, total_slots, current_slot, motion,
                                old_targets, horizon)[0]:
                return dict(old_targets)
        except (TypeError, ValueError):
            # 无法解释的旧坐标不能继续追踪，原地方案仍按同一套约束核查。
            pass
    if joint_trajectory(positions, positions, total_slots, current_slot, motion, None, horizon)[0]:
        return dict(positions)
    raise MotionUnavailable('Current joint geometry is infeasible; no safe fallback can be declared')


class UAVTargetOptimizer:
    def __init__(self,motion,total_slots,forward_parameters,coordination_rounds):
        self.motion,self.total_slots,self.forward_parameters=motion,total_slots,forward_parameters
        self.rounds=coordination_rounds;self.previous_labels={}
        self.last_candidate_count=0
    def select(self,slot,forecast,old_targets):
        self.last_candidate_count=0
        positions={u.node_id:u.position_xy_m for u in slot.uavs}
        self.motion.validate(positions)
        demand=predicted_demand(slot,forecast,self.total_slots)
        def feasible(target):return joint_trajectory(positions,target,self.total_slots,slot.slot,self.motion,old_targets,demand.horizon)[0]
        def fallback(status):
            targets = safe_fallback_targets(positions, old_targets, self.motion, self.total_slots, slot.slot)
            return TargetSelection(targets,status,None,0,0)
        if not demand.evaluation_feasible:return fallback('e_eval_zero_no_search')
        evaluator=ForwardEvaluator(slot,demand,self.motion,self.total_slots,self.forward_parameters,self.previous_labels,old_targets)
        try:evaluator.prepare()
        except EvaluationUnavailable as error:return fallback(str(error))
        if isinstance(self.rounds,bool) or not isinstance(self.rounds,int) or self.rounds<1:return fallback('coordination_budget_missing')
        candidates=candidate_targets(slot,demand,self.motion,old_targets)
        self.last_candidate_count=sum(map(len,candidates.values()))
        if not feasible(positions):raise MotionUnavailable('Current joint positions violate the model constraints')
        current=dict(positions)
        try:
            score=evaluator.evaluate(current)
            if old_targets is not None and feasible(old_targets):
                old_score=evaluator.evaluate(old_targets)
                if old_score>score:current,score=dict(old_targets),old_score
            for _ in range(self.rounds):
                best_target,best_score=None,score
                for node in sorted(candidates):
                    for target in candidates[node]:
                        trial=dict(current);trial[node]=target
                        if not feasible(trial):continue
                        trial_score=evaluator.evaluate(trial)
                        if trial_score>best_score:best_target,best_score=trial,trial_score
                if best_target is None:break
                current,score=best_target,best_score
            return TargetSelection(current,'coordinated_target_selected',score,evaluator.work.ga_solver_entry_calls,
                                   len(evaluator.cache), evaluator.ga_seconds,
                                   prediction_window=(slot.slot+1, slot.slot+demand.horizon), solver_work=evaluator.work)
        except EvaluationUnavailable as error:
            # 链路奇异或就绪状态变化不能转成惩罚适应度。
            targets = safe_fallback_targets(positions, old_targets, self.motion, self.total_slots, slot.slot)
            return TargetSelection(targets,
                                   str(error),None,evaluator.work.ga_solver_entry_calls,len(evaluator.cache),
                                   evaluator.ga_seconds, prediction_window=(slot.slot+1, slot.slot+demand.horizon),
                                   solver_work=evaluator.work)
