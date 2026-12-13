"""联合基础时隙调度，协调缓存、UAV、实际卸载和环境提交。"""
from time import perf_counter

from uav.uav_mobility_controller import MotionUnavailable
from core.parameter_initialization import InitializationParameterError, TaskReferenceProvider
from optimization.offloading_ga import (solve_task_offloading_ga, normalized_fitness_for_system,
                          EvaluationUnavailable as OffloadingEvaluationUnavailable)
from optimization.offloading_inputs import (
    GARandomness, ga_snapshot_identity, validate_ga_identity_context, validate_current_tasks,
)
from optimization.cpu_kkt import reference_context
from optimization.solve_snapshot import build_solve_snapshot
from training.cache_lstm_mappo import node_demand_loads, delay_utility
from uav.uav_target_optimizer import EvaluationUnavailable


def run_joint_slot(environment,cache_runner,controller,predictor,target_optimizer,
                   communication_model,ga_parameters,previous_labels,observer=None,
                   *,reference_provider,reference_policy=None,ga_randomness=None,
                   ga_identity_context=None,snapshot_provenance=None):
    """执行一个因果联合时隙，不启动循环或训练，不填造物理参数。
    
    仅在当前实际GA及finish_slot完成后提交新位置；该顺序优先于非正式流程图箭头。
    """
    # 正式效用必须有参考值；在推进环境或产生任务之前拒绝缺失值。
    if not isinstance(reference_provider, TaskReferenceProvider):
        raise MotionUnavailable('Joint execution requires an explicit by_service reference provider')
    try:
        reference_provider.require_by_service()
    except InitializationParameterError as error:
        raise MotionUnavailable(str(error)) from error
    if controller.parameters.max_speed_by_node:
        if target_optimizer.forward_parameters.reference_provider is not reference_provider:
            raise MotionUnavailable('Actual and forecast tasks must share a reference provider')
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
    identity = ga_snapshot_identity(raw, ga_identity_context) if ga_identity_context is not None else None

    def current_snapshot(slot, changed, cost, motion):
        snapshot = build_solve_snapshot(
            slot, communication_model, mode='dynamic_joint', reference_policy=reference_policy,
            reference_provider=reference_provider, provenance=snapshot_provenance, identity=identity,
            previous_by_vehicle=previous_labels, cache_before=raw.cache_state,
            cache_event_triggered=changed, cache_update_cost=cost, ga_parameters=ga_parameters,
            ga_randomness=ga_randomness, uav_motion=motion)
        if not snapshot.ready_for_solve:
            emit('snapshot_diagnostic', snapshot=snapshot)
            raise EvaluationUnavailable(snapshot.readiness_issues)
        return snapshot

    def normalized_delay(snapshot, result):
        if result.snapshot_content_hash != snapshot.snapshot_content_hash:
            raise EvaluationUnavailable(('GA result does not match the supplied snapshot',))
        try:
            return normalized_fitness_for_system(result)
        except OffloadingEvaluationUnavailable as error:
            raise EvaluationUnavailable(error.issues) from error

    def score_cache(slot, cost, _observation_rates):
        # 缓存提案只按当前时隙归一化平均任务时延比较；任务集合相同，N_t 相消，
        # 缓存更新成本按模型式（3）-（4）不计入任务时延，仅作诊断。
        snapshot = current_snapshot(slot, slot is not raw, cost,
                                    {'previous_velocities_m_per_s': previous_velocity})
        delay = normalized_delay(snapshot, solve_task_offloading_ga(snapshot))
        return delay_utility(delay)

    effective,cache_triggered,cache_cost=cache_runner.begin_slot(raw,previous_velocity,score_cache)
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
    snapshot = current_snapshot(effective, effective is not raw, cache_cost, {
            'velocities_m_per_s': decision.velocities,
            'next_positions_xy_m': decision.next_positions if decision.velocities is not None else None,
            'previous_velocities_m_per_s': previous_velocity,
            'previous_movement_cost': decision.previous_interval_cost,
            'targets_xy_m': decision.targets, 'control_status': decision.status, 'triggered': decision.triggered,
        })
    timings['actual_snapshot']=perf_counter()-started
    emit('input_ready', snapshot=snapshot)
    binding = {'slot': snapshot.environment.slot, 'snapshot_content_hash': snapshot.snapshot_content_hash}
    emit('ga_started', **binding)
    started=perf_counter()
    # A cache trial omits the motion decision metadata bound by this actual
    # snapshot. Do not transplant its result or mark it as settled work.
    actual = solve_task_offloading_ga(snapshot)
    timings['actual_ga_kkt']=perf_counter()-started
    normalized_actual_delay=normalized_delay(snapshot,actual)
    loads=node_demand_loads(effective,actual.best_assignments,environment.step_length_s)
    emit('ga_completed', result=actual, loads=loads, **binding)
    reward=cache_runner.finish_slot(normalized_actual_delay,decision.previous_interval_cost,loads)
    emit('slot_settled', reward=reward, **binding)
    if decision.velocities is not None:
        environment.commit_uav_motion(effective,decision.next_positions)
    emit('committed', terminal=decision.velocities is None, seconds_by_stage=timings)
    return effective,decision,actual,reward
