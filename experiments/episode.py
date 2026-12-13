"""Complete episodes and the observer for settled simulation slots."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
import math
from statistics import quantiles
from time import perf_counter

from informer.informer_predictor import extract_histories
from experiments.joint_slot import run_joint_slot
from core.run_diagnostics import failure_details, slot_monitoring, write_failure
from core.uav_diagnostics import search_diagnostic
from uav.uav_mobility_controller import movement_cost


class RecordedPredictor:
    """仅记录本次实际调用的预测群体；未调用不虚报预测数量。"""
    def __init__(self, predictor):
        self.predictor = predictor
        self.last_forecast = None
        self.last_slot = None
        self.seconds = 0.

    def predict(self, slot, total_slots):
        self.last_slot = slot.slot
        self.last_forecast = None
        started = perf_counter()
        try:
            self.last_forecast = self.predictor.predict(slot, total_slots)
            return self.last_forecast
        finally:
            self.seconds = perf_counter()-started


@dataclass
class EpisodeComponents:
    """同一完整回合的模块实例，全部共享一个真实环境。"""
    environment: object
    collector: object
    controller: object
    predictor: object
    optimizer: object
    communication: object
    ga_parameters: object
    reference_provider: object
    reference_policy: object = None
    ga_randomness: object = None
    ga_identity_context: object = None
    snapshot_provenance: object = None
    monitor_episode: Callable | None = None


class SlotTrace:
    """观察单槽各阶段，不修改算法状态，也不重复计算系统效用。"""
    def __init__(self, components, log, episode_id):
        self.components, self.log, self.episode_id = components, log, episode_id
        self.payloads = {}
        self.phase = None

    def observe(self, phase, payload):
        detailed = self.log.log_profile == 'diagnostic'
        if phase == 'environment':
            self.payloads = {}
        self.payloads[phase] = payload
        self.phase = phase
        if detailed and phase == 'environment':
            snapshot = payload['snapshot']
            popularity = snapshot.rsu_popularity
            if popularity is not None:
                self.log.write('rsu_service_popularity', {
                    'episode_id': self.episode_id, 'topology_id': snapshot.topology_id,
                    'rsu': popularity, 'unassociated_request_count': sum(popularity.unassociated_counts.values()),
                    'unassociated_task_ids': [event.task_id for event in popularity.unassociated_requests],
                    'unresolved_request_count': sum(popularity.unresolved_counts.values()),
                    'unresolved_task_ids': [event.task_id for event in popularity.unresolved_requests],
                    'uav_future_rsu_weights_used': False})
        if phase == 'input_ready':
            snapshot = payload['snapshot']
            self.log.capture_snapshot(self.episode_id, snapshot)
            if detailed:
                self.log.write('solve_stages', {
                    'episode_id': self.episode_id, 'stage': phase, 'slot': snapshot.environment.slot,
                    'snapshot_content_hash': snapshot.snapshot_content_hash})
        elif phase == 'failed' or (detailed and phase in ('ga_started', 'ga_completed', 'slot_settled')):
            self.log.write('solve_stages', {'episode_id': self.episode_id, 'stage': phase, **{
                key: payload[key] for key in ('slot', 'snapshot_content_hash', 'reason', 'last_phase')
                if key in payload}})
            if phase == 'ga_completed':
                result = payload['result']
                self.log.write('best_links', {'episode_id': self.episode_id, 'slot': payload['slot'],
                   'snapshot_content_hash': result.snapshot_content_hash, 'best_individual_id': result.best_individual_id,
                    'records_by_task': result.best_link_records})
        elif phase == 'snapshot_diagnostic':
            self.log.write('snapshot_diagnostics', {'episode_id': self.episode_id,
                                                    'snapshot': payload['snapshot'].to_record()})

    def complete(self, slot, motion, result, reward):
        profile = self.log.log_profile
        expected, actual = self.components.collector.settled_hit_rates(slot.slot)
        cache = self.payloads['cache']
        forecast = self.components.predictor.last_forecast
        current_forecast = forecast if forecast is not None and forecast.control_slot == slot.slot else None
        tasks = result.evaluation.task_delays
        if set(tasks) != {t.task_id for t in slot.tasks}:
            raise ValueError('Incomplete actual static task results')
        delay_s = math.fsum(d['completion_delay_s'] for d in tasks.values())/len(tasks)
        normalized_delay_sum = math.fsum(d['normalized_completion_delay'] for d in tasks.values())
        if not math.isclose(normalized_delay_sum / len(tasks), result.best_fitness, abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('Per-task normalized delays disagree with the settled GA-B objective')
        before = self.payloads['environment']['snapshot']
        changed = [n for n in slot.cache_state if before.cache_state[n].service_instances != slot.cache_state[n].service_instances]
        row = {'topology_id': self.components.environment.topology_id, 'episode_id': self.episode_id, 'slot': slot.slot, 'source_time_s': slot.source_time_s,
            'status': 'completed', 'active_vehicle_count': len(slot.active_vehicle_ids),
            'predicted_vehicle_count': len(current_forecast.positions_by_vehicle) if current_forecast else None,
            'prediction_status': motion.forecast_status, 'task_count': len(slot.tasks),
            'cloud_task_count': sum(node == slot.cloud.node_id for node in result.best_assignments.values()),
            'cache_event': cache['triggered'], 'cache_update_applied': bool(changed), 'cache_changed_nodes': changed,
            **({'cache_signal': cache['signal']} if cache.get('signal') is not None else {}),
            'uav_event': motion.triggered, 'uav_control_status': motion.status,
            'actual_task_offloading_method': 'ga_b_kkt',
            'uav_lookahead': ({k:v for k,v in motion.lookahead.items() if k != 'diagnostic'}
                              if motion.lookahead else None),
            'uav_current_positions': motion.current_positions, 'uav_targets': motion.targets,
            'previous_actual_velocities': cache['previous_velocities'],
            'interval_velocities': motion.velocities, 'interval_displacements': motion.interval_displacements,
            'next_positions': motion.next_positions, 'remaining_target_distance_m': motion.remaining_distance_by_node,
            'cache_by_node': {n: c.service_instances for n, c in slot.cache_state.items()},
            'cache_version_slot_by_node': {n: c.version_slot for n, c in slot.cache_state.items()},
            'expected_hit_rate': expected, 'actual_hit_rate': actual,
            'mean_completion_delay_s': delay_s, 'normalized_mean_delay': result.best_fitness,
            'cache_update_cost': cache['cost'], 'previous_actual_movement_cost': motion.previous_interval_cost,
            'previous_actual_node_loads': cache['previous_loads'],
            'node_loads': self.payloads['ga_completed']['loads'],
            'ga_status': result.status, 'ga_stop_reason': result.stop_reason,
            'ga_iterations': result.iterations, 'ga_full_evaluations': result.full_evaluations,
            'ga_delta_evaluations': result.delta_evaluations, 'ga_missing_parameters': result.missing_parameters,
            'actual_solver_work': asdict(result.work),
            'lookahead_solver_work': motion.lookahead['solver_work'] if motion.lookahead else None,
            'ga_objective_scale': result.objective_scale,
            'ga_best_objective_value': result.best_objective_value,
            'ga_best_mean_completion_delay_s': result.best_mean_completion_delay_s,
            'ga_random_seed_protocol': result.random_seed_protocol,
            'preloaded_history_slots': self.components.environment.preloaded_history_slots,
            'seconds_by_stage': {**self.payloads['committed']['seconds_by_stage'],
                'informer': self.components.predictor.seconds if self.components.predictor.last_slot == slot.slot else 0.,
                'lookahead_ga_kkt': motion.lookahead_ga_seconds,
                'uav_lookahead': motion.lookahead['seconds'] if motion.lookahead else 0.,
                'candidate_screening': motion.lookahead['screening_seconds'] if motion.lookahead else 0.},
            'lookahead_ga_calls': motion.lookahead_ga_calls,
            'ga_master_random_seed': result.master_random_seed,
            'ga_effective_random_seed': result.effective_random_seed,
            'ga_effective_random_seed_hex': format(result.effective_random_seed, '016x') if result.effective_random_seed is not None else None,
            'ga_snapshot_identity': result.snapshot_identity,
            'snapshot_content_hash': result.snapshot_content_hash, 'best_individual_id': result.best_individual_id,
            'task_assignments': result.best_assignments, 'task_results': tasks,
            'cpu_by_task': result.evaluation.cpu_by_task, 'delay_reward': reward,
            'slot_task_count': len(slot.tasks),
            'task_weighted_delay_sum': normalized_delay_sum,
            'anomalies': slot.coordinate_anomalies, 'completed_phases': list(self.payloads)}
        row['uav_trigger'] = motion.trigger_diagnostic
        row['uav_search'] = search_diagnostic(motion)
        if row['uav_lookahead'] and row['uav_lookahead'].get('search_summary'):
            # Candidate scalars are serialized once, under uav_search.
            row['uav_lookahead']['search_summary'] = {
                k: v for k, v in row['uav_lookahead']['search_summary'].items() if k != 'candidate_scores'}
        if getattr(self.log, 'training_monitoring', False) or profile in ('evaluation', 'diagnostic'):
            try:
                bandwidth = self.components.communication.parameters.edge_bandwidth_hz_by_node or {}
                monitoring = slot_monitoring(slot, result.evaluation, motion.lookahead, bandwidth)
                if getattr(self.log, 'training_monitoring', False):
                    row['training_monitoring'] = monitoring
                else:
                    row['resource_utilization'] = monitoring['resource_utilization']
            except (ArithmeticError, TypeError, ValueError, KeyError, AttributeError) as error:
                self.log.write('monitoring_warnings', {'episode_id': self.episode_id, 'slot': slot.slot,
                                                       'reason': str(error)})
        if profile == 'training':
            # 汇总仍使用完整的内存结算值；落盘供绘图和定位任务摘要。
            slot_fields = ('topology_id', 'episode_id', 'slot', 'source_time_s', 'status', 'task_count',
                           'delay_reward', 'slot_task_count', 'task_weighted_delay_sum',
                           'mean_completion_delay_s', 'normalized_mean_delay', 'cloud_task_count',
                           'expected_hit_rate', 'actual_hit_rate', 'cache_event', 'cache_update_applied', 'uav_event',
                           'cache_update_cost', 'previous_actual_movement_cost', 'interval_displacements',
                           'snapshot_content_hash', 'seconds_by_stage', 'previous_actual_node_loads',
                           'uav_current_positions', 'uav_targets', 'node_loads',
                           'uav_trigger', 'uav_search')
            if motion.lookahead:
                summary = motion.lookahead.get('search_summary') or {}
                row['uav_comparison'] = {key: summary.get(key) for key in (
                    'current_position_utility', 'previous_target_utility', 'selected_target_utility',
                    'comparison_scope', 'forecast_gain', 'trajectory_cache_hits')}
                slot_fields = (*slot_fields, 'uav_comparison')
            self.log.write('slots', {name: row[name] for name in (*slot_fields, 'cache_signal') if name in row})
        else:
            row['history_eligible_vehicle_count'] = len(extract_histories(slot)[0])
            if profile == 'diagnostic':
                row['ga_objective_history'] = result.objective_history
            self.log.write('slots', row)
        if profile == 'diagnostic' and motion.lookahead and motion.lookahead.get('diagnostic') is not None:
            velocities = motion.velocities or {}
            self.log.write('uav_candidates', dict(episode_id=self.episode_id, slot=slot.slot,
                source_time_s=slot.source_time_s, snapshot_content_hash=result.snapshot_content_hash,
                uav_event=motion.triggered,
                actual_distance_m={node:math.hypot(*delta) for node,delta in motion.interval_displacements.items()},
                next_actual_positions=motion.next_positions,
                actual_interval_movement_cost=movement_cost(velocities,self.components.controller.parameters),
                previous_interval_movement_cost=motion.previous_interval_cost,
                target_equals_current={node:motion.targets[node]==position
                                       for node,position in motion.current_positions.items()},
                **{name: motion.lookahead[name] for name in (
                    'actual_task_offloading_method', 'evaluation_method', 'evaluation_is_approximate',
                    'used_full_ga_b', 'solver_work', 'prediction_task_window', 'search_summary')},
                **motion.lookahead['diagnostic']))
        return row


@dataclass
class EpisodeOutcome:
    """中断回合不携带可供PPO使用的终止经验。"""
    episode_id: str
    status: str
    record: object | None
    summary: dict
    motion_metrics: dict | None = None


def run_complete_episode(components, log, episode_id):
    """经联合时隙调度执行完整回合，只有完整观察期才结算事件区间奖励。"""
    env = components.environment
    trace = SlotTrace(components, log, episode_id)
    rows = []
    labels = {}
    attempted_slot = 0
    started = perf_counter()
    failure = None
    try:
        if env.current_slot != 0 or components.controller.last_slot != 0:
            raise ValueError('A new complete episode requires fresh environment/control state')
        for _ in range(env.num_slots):
            attempted_slot = env.current_slot + 1
            trace.payloads = {}
            trace.phase = 'environment_read'
            slot, motion, result, reward = run_joint_slot(env, components.collector,
                components.controller, components.predictor, components.optimizer,
                components.communication, components.ga_parameters,
                labels, observer=trace.observe, reference_policy=components.reference_policy,
                ga_randomness=components.ga_randomness,ga_identity_context=components.ga_identity_context,
                reference_provider=components.reference_provider, snapshot_provenance=components.snapshot_provenance)
            rows.append(trace.complete(slot, motion, result, reward))
            labels = dict(result.next_by_vehicle)
        record = components.collector.end_episode()
        if log.log_profile == 'diagnostic':
            for event in record.events:
                log.write('cache_events', {'episode_id': episode_id, 'event': event})
        total = math.fsum(r['delay_reward'] for r in rows)
        if not math.isclose(total, math.fsum(record.rewards), abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('Logged rewards differ from complete episode rewards')
        episode_task_total = sum(r['slot_task_count'] for r in rows)
        if episode_task_total != components.collector.episode_task_total:
            raise ValueError('Settled task count differs from the fixed episode task total')
        reward_components = {
            'task_weighted_delay': total,
            'task_weighted_delay_sum': math.fsum(r['task_weighted_delay_sum'] for r in rows),
            'episode_task_total': episode_task_total,
        }
        if not math.isclose(total, -reward_components['task_weighted_delay_sum']/episode_task_total,
                            abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('Settled rewards do not reconstruct the task-weighted delay target')
        task_delays = [delay['completion_delay_s'] for r in rows for delay in r['task_results'].values()]
        task_norm = [delay['normalized_completion_delay'] for r in rows for delay in r['task_results'].values()]
        if not math.isclose(total, -math.fsum(task_norm)/len(task_norm), abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('Episode rewards do not equal the negative completed-task mean delay')
        summary = {'episode_id': episode_id, 'status': 'completed', 'slots': len(rows),
            'episode_wall_seconds': perf_counter()-started,
            'seconds_by_stage': {name: math.fsum(r['seconds_by_stage'][name] for r in rows)
                                 for name in rows[0]['seconds_by_stage']},
            'lookahead_ga_calls': sum(r['lookahead_ga_calls'] for r in rows),
            **{scope: {name: sum((r[scope] or {}).get(name, 0) for r in rows)
                       for name in rows[0]['actual_solver_work']}
               for scope in ('actual_solver_work', 'lookahead_solver_work')},
            'declared_slots': env.num_slots, 'cumulative_reward': total,
            'episode_task_total': episode_task_total,
            'reward_components': reward_components,
            'mean_expected_hit_rate': math.fsum(r['expected_hit_rate'] for r in rows)/len(rows),
            'mean_actual_hit_rate': math.fsum(r['actual_hit_rate'] for r in rows)/len(rows),
            'mean_slot_weighted_normalized_delay': math.fsum(r['normalized_mean_delay'] for r in rows)/len(rows),
            'mean_task_weighted_normalized_delay': math.fsum(task_norm)/len(task_norm),
            'mean_completion_delay_s': math.fsum(r['mean_completion_delay_s'] for r in rows)/len(rows),
            'mean_task_weighted_completion_delay_s': math.fsum(task_delays)/len(task_delays),
            'p95_static_task_delay_s': (quantiles(task_delays, n=100, method='inclusive')[94]
                                       if len(task_delays) > 1 else task_delays[0]),
            'mean_cache_update_cost': math.fsum(r['cache_update_cost'] for r in rows)/len(rows),
            'mean_uav_movement_cost': math.fsum(r['previous_actual_movement_cost'] for r in rows)/len(rows),
            'cache_events': sum(r['cache_event'] for r in rows),
            'cache_configuration_changes': sum(bool(r['cache_changed_nodes']) for r in rows),
            'uav_events': sum(r['uav_event'] for r in rows),
            'nonzero_motion_intervals': sum(any(math.hypot(*v)>0 for v in (r['interval_velocities'] or {}).values()) for r in rows),
            'uav_total_distance_m': math.fsum(math.hypot(*v) for r in rows
                                               for v in (r['interval_displacements'] or {}).values()),
            'mean_node_loads': {n: math.fsum(r['node_loads'][n] for r in rows)/len(rows) for n in rows[0]['node_loads']},
            'tasks_arrived': sum(r['task_count'] for r in rows),
            'tasks_evaluated': len(task_delays),
            'cloud_tasks': sum(r['cloud_task_count'] for r in rows),
            'task_semantics': 'Independent static per-slot completion delays; no queue/deadline or carried task',
            'ppo_metrics': None}
        motion_metrics = None
        if (components.monitor_episode is not None and getattr(log, 'training_monitoring', False)
                and all('training_monitoring' in r for r in rows)):
            try:
                summary['training_monitoring'], motion_metrics = components.monitor_episode(
                    rows, components.collector, record, components.controller.parameters)
            except (ArithmeticError, TypeError, ValueError, KeyError, AttributeError, RuntimeError) as error:
                log.write('monitoring_warnings', {'episode_id': episode_id, 'reason': str(error)})
        if all('resource_utilization' in row for row in rows):
            summary['mean_resource_utilization'] = {
                key: {node: math.fsum(row['resource_utilization'][key][node] for row in rows)/len(rows)
                      for node in rows[0]['resource_utilization'][key]}
                for key in ('cpu_by_node', 'edge_bandwidth_by_node')}
            summary['mean_resource_utilization']['cloud_upload'] = math.fsum(
                row['resource_utilization']['cloud_upload'] for row in rows)/len(rows)
        log.write('episodes', summary)
        return EpisodeOutcome(episode_id, 'completed', record, summary, motion_metrics)
    except (Exception, KeyboardInterrupt) as error:
        failure = error
        interrupted = trace.payloads.get('environment', {}).get('snapshot')
        summary = {**failure_details(log, error, trace.phase, episode_id=episode_id,
                                    current_slot=attempted_slot, worker_exit_status='task_failed'),
            'completed_logged_slots': len(rows),
            'declared_slots': env.num_slots, 'current_slot': env.current_slot,
            'attempted_slot': attempted_slot,
            'last_phase': trace.phase, 'completed_phases': list(trace.payloads),
            'error_type': type(error).__name__, 'reason': str(error),
            'attempted_task_ids': [task.task_id for task in interrupted.tasks] if interrupted is not None else None,
            'settled_reward_count': len(components.collector.record.rewards),
            'diagnostic_partial_utility': math.fsum(components.collector.record.rewards),
            'terminal_return_generated': components.collector.record.terminal, 'ppo_eligible': False}
        input_snapshot = trace.payloads.get('input_ready', {}).get('snapshot')
        write_failure(log, error, summary)
        try:
            trace.observe('failed', {'slot': attempted_slot, 'last_phase': summary['last_phase'], 'reason': str(error),
                                    'snapshot_content_hash': input_snapshot.snapshot_content_hash if input_snapshot else None})
            log.write('episodes', summary)
        except BaseException as log_error:
            error.add_note(f'Could not write interrupted episode details: {log_error!r}')
        if isinstance(error, KeyboardInterrupt) and getattr(log, 'propagate_interrupt', False):
            raise
        return EpisodeOutcome(episode_id, 'interrupted', None, summary)
    finally:
        try:
            env.close()
        except BaseException as close_error:
            if failure is None:
                raise
            failure.add_note(f'Could not close interrupted episode: {close_error!r}')
