"""模型2式(110)—(127)：共同场景下的联合UAV目标评价与搜索。

正式评价目标：预测窗口内全部场景、全部预测步的任务等权平均归一化任务时延
J_pred(Q)（越小越好）；正式求解算法唯一为 GA-B + KKT。命中率、缓存成本和
移动成本仅作诊断，
硬运动约束（速度、区域、间距、建筑净空、连续航段）保持不变。
"""
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
import hashlib
import math
from time import perf_counter

from simulation.task_generation import TaskGenerator,TASK_TYPES,ZIPF_PROBABILITIES,task_parameters
from simulation.simulation_environment import calculate_vehicle_reachability
from simulation.trajectory_replay import VehicleState
from core.parameter_initialization import TaskReferenceProvider
from optimization.offloading_ga import (solve_task_offloading_ga, normalized_fitness_for_system,
                          SolverWork,
                          EvaluationUnavailable as OffloadingEvaluationUnavailable)
from optimization.offloading_inputs import GARandomness, ga_snapshot_identity, validate_ga_identity_context
from optimization.cpu_kkt import ReferenceTimePolicy
from optimization.solve_snapshot import (
    build_solve_snapshot, prepare_lookahead_geometry, prepare_lookahead_tasks,
)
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
    # Validate complete paths once; any out-of-bounds point is excluded only from
    # its prediction step, never replaced with a future observed position.
    for path in forecast.positions_by_vehicle.values():
        if len(path)!=8 or any(len(p)!=2 or not all(math.isfinite(v) for v in p) for p in path[:expected]):
            raise ValueError('Effective predictions must be finite over the complete evaluation window')
    inside_steps,region_steps=[],[]
    for tau in range(expected):
        points={vehicle: path[tau] for vehicle,path in forecast.positions_by_vehicle.items()
                if inside(path[tau],slot.region_bounds_xy_m)}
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
               origin[1]+step_distance*.5*math.sin(angle))
    # 首步和末步的边界分别补充近期及预测窗后段的服务机会。
    for step in sorted({0, demand.horizon-1}):
        points = demand.inside_by_step[step]
        for rsu in sorted(slot.rsus, key=lambda node: node.node_id):
            region = demand.regions_by_step[step][rsu.node_id]
            if not region['count']:
                continue
            yield project(region['center_xy_m'], step_distance*.5)
            yield project(region['center_xy_m'], reach*.5)
            _, point = min(((abs(math.dist(points[v], rsu.position_xy_m)-rsu.communication_radius_m), points[v])
                            for v in region['vehicle_ids']))
            gap = math.dist(point, origin)
            if gap:
                # 朝覆盖该边界车辆所需的最近接入位置移动，并留半槽距离余量。
                budget = min(reach, max(step_distance*.5, gap-ground_range+step_distance*.5))
                yield project(point, budget)


def candidate_targets(slot,demand,motion,old_targets):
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
        unique = dict.fromkeys(point for point, _, _ in ordered)
        for point in _additional_targets(slot, demand, u, motion):
            unique.setdefault(point, None)
        candidates[u.node_id]=tuple(unique)
    return candidates


@dataclass(frozen=True)
class ForwardEvaluationParameters:
    communication_model: object
    ga_parameters: object
    scenario_count: int
    random_seed: int
    reference_provider: TaskReferenceProvider
    reference_policy: object = None
    ga_randomness: object = None
    ga_identity_context: object = None
    snapshot_provenance: object = None


def stream_seed(master,*labels):
    return int.from_bytes(hashlib.sha256(repr((master,*labels)).encode()).digest()[:8],'little')


def expected_scenario_delay(sums, counts):
    """Equal-probability scenario expectation, each scenario normalized by its own tasks."""
    if (not sums or len(sums) != len(counts)
            or any(type(n) is not int or n <= 0 for n in counts)
            or any(not math.isfinite(value) or value < 0 for value in sums)):
        raise EvaluationUnavailable(('invalid_scenario_task_counts',))
    return math.fsum(value / count for value, count in zip(sums, counts, strict=True)) / len(sums)


class ForwardEvaluator:
    """共同场景下用正式 GA-B+KKT 评价联合目标的任务等权预测时延。"""

    def __init__(self,slot,demand,motion,total_slots,parameters,previous_labels,old_targets):
        self.slot,self.demand,self.motion,self.total_slots=slot,demand,motion,total_slots
        self.parameters,self.previous_labels,self.old_targets=parameters,dict(previous_labels or {}),old_targets
        self.cache={};self.tasks={}
        self.movement_by_key={};self.delay_by_key={}
        self.work = SolverWork()
        self.ga_seconds=0.
        self.snapshot_results = {}
        self.snapshot_cache_hits = 0
        self.step_input_cache = {}
        self.prepared_tasks = {}
        self.communication_fingerprints = {}
        self.target_cache_hits = 0

    def prepare(self):
        p=self.parameters;issues=[]
        if p is None:raise EvaluationUnavailable(('forward_evaluation_parameters',))
        try:
            if not isinstance(p.reference_provider, TaskReferenceProvider):
                raise ValueError('Lookahead requires an explicit by_service reference provider')
            p.reference_provider.require_by_service()
            self.reference_provider = p.reference_provider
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
            for u in self.slot.uavs:
                positive(u.fixed_altitude_m,f'H[{u.node_id}]')
                if positive(u.max_3d_communication_distance_m,f'dcom[{u.node_id}]')<=u.fixed_altitude_m:issues.append('UAV range must exceed H')
                positive(self.motion.energy_j_per_meter_by_node.get(u.node_id),f'xi_mov[{u.node_id}]')
                positive(self.motion.energy_reference_j_by_node.get(u.node_id),f'E_mov[{u.node_id}]')
            forecast_vehicles = set().union(*self.demand.inside_by_step)
            for node in (*self.slot.rsus,*self.slot.uavs):
                cache=self.slot.cache_state[node.node_id]
                if cache.capacity_feasible is not True or cache.service_instances is None:issues.append(f'verified_cache[{node.node_id}]')
                if cache.service_instances is not None and any(cache.service_instances.values()):
                    positive(node.compute_capacity_cycle_per_s,f'W[{node.node_id}]')
                    issues.extend(p.communication_model.parameters.missing_gain_parameters(node))
                    for vehicle in forecast_vehicles:
                        issues.extend(p.communication_model.parameters.missing_rate_parameters(vehicle,node.node_id))
            # 若每步均有固定RSU保证全部可请求服务可用，则无需云参数。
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
        if tau in self.step_input_cache:
            return self.step_input_cache[tau]
        slot = self.slot
        future_slot = slot.slot + tau
        vehicles = {v: VehicleState(v, future_slot, slot.source_time_s + tau, *xy, None, None)
                    for v, xy in self.demand.inside_by_step[tau-1].items()}
        caches = {n: replace(c, applies_to_slot=future_slot) for n, c in slot.cache_state.items()}
        values = MappingProxyType(vehicles), MappingProxyType(caches)
        self.step_input_cache[tau] = values
        return values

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

    def evaluate(self,targets, *, _checked_trajectory=None):
        """返回预测任务等权平均归一化时延的相反数（越大越好）。

        对每个场景、每个预测步执行正式 GA-B+KKT，得到逐任务归一化完成时延；
        每个场景内跨预测步任务等权，再按等概率聚合场景；移动成本仅用于诊断。
        """
        key=tuple((n,tuple(targets[n])) for n in sorted(targets))
        if key in self.cache:
            self.target_cache_hits += 1
            return self.cache[key]
        positions={u.node_id:u.position_xy_m for u in self.slot.uavs}
        ok,reason,path,velocities = (_checked_trajectory if _checked_trajectory is not None else
            joint_trajectory(positions,targets,self.total_slots,self.slot.slot,self.motion,self.old_targets,self.demand.horizon))
        if not ok:raise MotionUnavailable(reason)
        p=self.parameters
        # Geometry is invariant across scenarios for each candidate and prediction step.
        geometries = {}
        link_geometry_cache, gain_cache = {}, {}
        scenario_sums=[]
        scenario_counts=[]
        for scenario in range(p.scenario_count):
            warm=dict(self.previous_labels)
            weighted_delay=0.
            total_tasks=0
            for tau in range(1,self.demand.horizon+1):
                if tau not in geometries:
                    base = self.state(path,tau,(),link_geometry_cache=link_geometry_cache)
                    geometries[tau] = prepare_lookahead_geometry(
                        base,p.communication_model,geometry_cache=link_geometry_cache,gain_cache=gain_cache)
                geometry = geometries[tau]
                task_key = (scenario,tau)
                tasks = self.prepared_tasks.get(task_key)
                if tasks is None:
                    tasks = prepare_lookahead_tasks(self.tasks[task_key])
                    self.prepared_tasks[task_key] = tasks
                future=geometry.environment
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
                    }, lookahead_geometry=geometry, lookahead_scenario_tasks=tasks,
                    lookahead_fingerprint_cache=self.communication_fingerprints)
                if not snapshot.ready_for_solve:
                    raise EvaluationUnavailable(snapshot.readiness_issues)
                result = self.snapshot_results.get(snapshot.snapshot_content_hash)
                if result is None:
                    started=perf_counter()
                    try:
                        result=solve_task_offloading_ga(snapshot)
                    finally:
                        self.ga_seconds+=perf_counter()-started
                    self.work.add(result.work)
                    self.snapshot_results[snapshot.snapshot_content_hash] = result
                else:
                    self.snapshot_cache_hits += 1
                if result.snapshot_content_hash != snapshot.snapshot_content_hash:
                    raise EvaluationUnavailable(('candidate_result_snapshot_mismatch',))
                try:
                    normalized_fitness_for_system(result)
                except OffloadingEvaluationUnavailable as error:
                    raise EvaluationUnavailable(error.issues) from error
                state=result.evaluation
                if state is None or state.task_delays is None:
                    raise EvaluationUnavailable(('missing_task_delays_for_candidate',))
                if set(state.task_delays) != {task.task_id for task in tasks.tasks}:
                    raise EvaluationUnavailable(('incomplete_candidate_task_delays',))
                step_sum=math.fsum(d['normalized_completion_delay'] for d in state.task_delays.values())
                weighted_delay+=step_sum
                total_tasks+=len(state.task_delays)
                warm=dict(result.next_by_vehicle)
            scenario_sums.append(weighted_delay)
            scenario_counts.append(total_tasks)
        movement_total=math.fsum(movement_cost(velocities[tau-1],self.motion) for tau in range(1,self.demand.horizon+1))
        score=-expected_scenario_delay(scenario_sums, scenario_counts)
        self.movement_by_key[key]=movement_total
        self.delay_by_key[key]=-score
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
    """正式 UAV 目标搜索：唯一求解算法 GA-B+KKT，目标为任务等权预测时延。"""

    def __init__(self,motion,total_slots,forward_parameters,coordination_rounds):
        self.motion,self.total_slots,self.forward_parameters=motion,total_slots,forward_parameters
        self.rounds=coordination_rounds;self.previous_labels={}
        self.record_diagnostics=False

    def _key(self,targets):
        return tuple((n,tuple(targets[n])) for n in sorted(targets))

    def select(self,slot,forecast,old_targets):
        started=perf_counter()
        positions={u.node_id:u.position_xy_m for u in slot.uavs}
        self.motion.validate(positions)
        demand=predicted_demand(slot,forecast,self.total_slots)

        def base_summary():
            return dict(search_scope='coordinate_neighborhood_unique_feasible_candidates',
                        candidate_search_started=True, global_optimality_certified=False,
                        representative_selection_is_heuristic=False,
                        comparison_scope='same_frozen_forecast_scenarios_not_actual_counterfactual',
                        used_safe_pruning=False, stopped_by_evaluation_failure=False,
                        feasible_by_order={})
        def fallback(status, reason):
            targets = safe_fallback_targets(positions, old_targets, self.motion, self.total_slots, slot.slot)
            summary=base_summary()
            summary.update(candidate_search_started=False,termination_reason=reason,
                           stopped_by_evaluation_failure=reason=='evaluation_unavailable')
            return TargetSelection(targets,status,None,0,0,evaluation_method='ga_b_kkt',
                                   search_summary=summary)
        if not demand.evaluation_feasible:return fallback('e_eval_zero_no_search','forecast_unavailable')
        evaluator=ForwardEvaluator(slot,demand,self.motion,self.total_slots,self.forward_parameters,self.previous_labels,old_targets)
        try:evaluator.prepare()
        except EvaluationUnavailable as error:return fallback(str(error),'evaluation_unavailable')
        if isinstance(self.rounds,bool) or not isinstance(self.rounds,int) or self.rounds<1:return fallback('coordination_budget_missing','invalid_coordination_budget')
        candidates = candidate_targets(slot,demand,self.motion,old_targets)
        # Exact per-UAV tracks are local to this decision. The joint validation
        # result is passed directly to its evaluation; no full paths are kept
        # in a second per-candidate cache.
        tracks, infeasible, seen, trials = {}, set(), set(), []

        def validate_target(target):
            return joint_trajectory(positions,target,self.total_slots,slot.slot,self.motion,
                                    old_targets,demand.horizon,track_cache=tracks)

        def add(trial, key):
            if key not in seen:
                seen.add(key)
                trials.append(dict(trial))

        current=dict(positions)
        start_path=validate_target(current)
        if not start_path[0]:
            raise MotionUnavailable('Current joint positions violate the model constraints')
        add(current,self._key(current))
        try:
            score=evaluator.evaluate(current,_checked_trajectory=start_path)
        except EvaluationUnavailable as error:
            return fallback(str(error),'evaluation_unavailable')
        position_score=score;old_score=None
        if old_targets is not None:
            key=self._key(old_targets)
            try:
                old_path = None if key in evaluator.cache else validate_target(old_targets)
                if old_path is None or old_path[0]:
                    add(old_targets,key)
                    old_score=evaluator.evaluate(old_targets,_checked_trajectory=old_path)
                    if old_score>score:
                        current=dict(old_targets);score=old_score
                else:
                    infeasible.add(key)
            except EvaluationUnavailable:
                pass
        baseline_score=max(x for x in (position_score,old_score) if x is not None)
        skipped=0
        budget_exhausted = False
        completed_rounds = 0
        for _ in range(self.rounds):
            completed_rounds += 1
            round_seen = set()
            best_target, best_score = current, score
            incumbent_key = self._key(current)
            for node in sorted(candidates):
                for target in candidates[node]:
                    trial = dict(current)
                    trial[node] = target
                    key = self._key(trial)
                    if key == incumbent_key or key in round_seen or key in infeasible:
                        continue
                    checked = None if key in evaluator.cache else validate_target(trial)
                    if checked is not None and not checked[0]:
                        infeasible.add(key)
                        continue
                    round_seen.add(key)
                    add(trial,key)
                    try:
                        trial_score=evaluator.evaluate(trial,_checked_trajectory=checked)
                    except (EvaluationUnavailable,MotionUnavailable):
                        skipped+=1
                        continue
                    if trial_score > best_score:
                        best_target, best_score = trial, trial_score
            if best_score <= score:
                break
            current, score = dict(best_target), best_score
            budget_exhausted = completed_rounds == self.rounds
        selected=dict(current)
        termination = 'coordination_round_limit' if budget_exhausted else 'no_improving_target'
        rows=[]
        if self.record_diagnostics:
            for trial in trials:
                kt=self._key(trial)
                if kt in evaluator.cache:
                    rows.append(dict(targets=dict(trial),status='complete',
                        normalized_delay=evaluator.delay_by_key[kt],
                        movement_cost=evaluator.movement_by_key[kt],
                        utility=evaluator.cache[kt],
                        is_current_position=kt==self._key(positions),
                        is_previous_target=old_targets is not None and kt==self._key(old_targets),
                        is_selected=kt==self._key(selected),
                        net_gain=evaluator.cache[kt]-baseline_score))
        summary=base_summary()
        summary.update(termination_reason=termination,
            candidate_count=len(trials)-1,
            unique_candidates=len(trials),
            feasible_by_order={'single': max(0,len(trials)-1)},
            exact_evaluations=len(evaluator.cache),
            snapshot_cache_hits=evaluator.snapshot_cache_hits,
            exact_reused=evaluator.target_cache_hits,
            search_iterations=completed_rounds,
            skipped_evaluations=skipped,
            stopped_by_evaluation_failure=skipped > 0,
            search_complete=skipped == 0,
            stopped_by_budget=budget_exhausted,
            current_position_utility=position_score,
            previous_target_utility=old_score,
            selected_target_utility=score,
            forecast_gain=score-baseline_score,
            search_seconds=perf_counter()-started,
            ga_calls=evaluator.work.ga_solver_entry_calls,
            ga_seconds=evaluator.ga_seconds,
            diagnostic_scope='evaluated_unique_feasible_candidates_no_pruning')
        diagnostic=None
        if self.record_diagnostics:
            summary['candidate_scores'] = rows
            diagnostic=dict(current_positions=positions, previous_targets=old_targets,
                candidates={n:[dict(point=p, source='candidate_targets') for p in pts] for n,pts in candidates.items()},
                final_targets=selected, status='coordinated_target_selected', final_utility=score,
                search_strategy='full',
                current_position_utility=position_score, previous_target_utility=old_score,
                evaluation_inputs=dict(horizon=demand.horizon,
                    predicted_positions_by_step=demand.inside_by_step,
                    scenarios=[dict(scenario=scenario, step=step, tasks=tasks)
                               for (scenario, step), tasks in evaluator.tasks.items()],
                    previous_labels=evaluator.previous_labels))
        return TargetSelection(selected,'coordinated_target_selected',score,evaluator.work.ga_solver_entry_calls,
                               len(evaluator.cache),evaluator.ga_seconds,'ga_b_kkt',
                               (slot.slot+1, slot.slot+demand.horizon), summary, diagnostic, evaluator.work)
