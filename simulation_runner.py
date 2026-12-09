"""模型2三时间尺度系统入口；默认只验证配置，不自动运行或训练。"""
from dataclasses import asdict, dataclass, is_dataclass
from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
import argparse
import hashlib
import json
import math
import os
import random
from time import perf_counter
import uuid
from importlib import import_module

import torch
import numpy as np

from core.system_configuration import (validate_configuration, ConfigurationError, ValidationResult,
                                  load_policy, file_hash, episode_history_floor, episode_identity, episode_window,
                                  verify_configuration_fingerprints)
from core.project_configuration import ADAPTIVE_UAV_SOLVER, DEFAULT_PROJECT_CONFIG
from simulation.joint_slot import run_joint_slot
from simulation.simulation_environment import Model2Environment, CacheManager, calculate_vehicle_reachability
from training.cache_lstm_mappo import CacheNetworks, system_utility, CACHE_TRAINING_SEMANTICS
from training.cache_mappo_training import FrozenCollectionBatch, CachePPOTrainer
from training.batch_results import (ATOMIC_BATCH_LAYOUT, CHECKPOINT_NAME, COMMIT_NAME, batch_directory,
                                    committed_batches, publish_batch, selected_checkpoint)
from training.mappo_checkpoint import (TrainingProgress, restore_training_checkpoint, save_evaluation_policy,
                                       save_training_checkpoint, training_identity)
from training.mappo_monitoring import (development_summary, episode_monitoring, print_episode,
                                      print_ppo, print_progress, slot_monitoring, system_summary,
                                      failure_details, write_failure)
from informer.informer_predictor import extract_histories
from uav.uav_mobility_controller import UAVMobilityController
from uav.uav_target_optimizer import ForwardEvaluationParameters, UAVTargetOptimizer
from uav.uav_candidate_screening import AdaptiveGreedyUAVTargetOptimizer
from optimization.offloading_ga import (normalized_fitness_for_system, ga_snapshot_identity, solve_task_offloading_ga,
                           validate_current_tasks)
from optimization.solve_snapshot import build_solve_snapshot
from preparation.prepare_task_arrivals import task_record_rows


def json_value(value):
    """将不可变映射、数据类和张量转换为标准JSON值。"""
    if isinstance(value, Mapping):
        return {str(k): json_value(v) for k, v in value.items()}
    if is_dataclass(value):
        return {k: json_value(getattr(value, k)) for k in value.__dataclass_fields__}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


class ExperimentLog:
    """标准库JSONL日志；每条记录立即刷新，保留中断诊断。"""
    def __init__(self, directory, snapshot, *, diagnostic_log=None, run_id=None, batch_id=None):
        mode = snapshot.get('mode')
        self.training_monitoring = mode in ('train', 'train-batch', 'rollout-worker')
        default_profile = 'training' if self.training_monitoring else 'evaluation'
        self.log_profile = snapshot.get('log_profile', default_profile)
        if self.log_profile not in ('training', 'evaluation', 'diagnostic'):
            raise ValueError(f'Unknown experiment log profile: {self.log_profile}')
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.diagnostic_log = diagnostic_log
        self.run_id = run_id or self.directory.name
        self.batch_id = batch_id
        self.policy_fingerprint = snapshot.get('policy_fingerprint')
        self.propagate_interrupt = mode == 'train-batch'
        with (self.directory / 'configuration_snapshot.json').open('x', encoding='utf-8') as stream:
            json.dump(json_value(dict(snapshot, log_profile=self.log_profile)), stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        self.streams = {}
        self.snapshot_ids = set()
        self.task_digest = hashlib.sha256()
        self.task_count = 0

    def write(self, kind, record):
        if kind not in self.streams:
            self.streams[kind] = (self.directory / (kind+'.jsonl')).open('x', encoding='utf-8')
        stream = self.streams[kind]
        stream.write(json.dumps(json_value(record), ensure_ascii=False, allow_nan=False)+'\n')
        stream.flush()

    def close(self):
        for stream in self.streams.values():
            stream.close()

    def capture_snapshot(self, episode_id, snapshot):
        """保留任务规范摘要与快照身份，按需序列化完整求解输入。"""
        if not snapshot.ready_for_solve or snapshot.mode != 'dynamic_joint':
            raise ValueError('Actual input log requires a ready dynamic joint snapshot')
        slot = snapshot.environment
        record = {'episode_id': episode_id, 'slot': slot.slot, 'source_time_s': slot.source_time_s,
                  'snapshot_content_hash': snapshot.snapshot_content_hash,
                  'task_columns': ['task_id', 'vehicle_id', 'slot', 'service_type', 'data_bits', 'cpu_cycles'],
                  'tasks': task_record_rows(slot.slot, slot.tasks)}
        if self.log_profile == 'diagnostic':
            record['solve_snapshot'] = snapshot.to_record()
        self._write_snapshot_record(record)

    def _write_snapshot_record(self, record):
        key = (record['episode_id'], record['slot'])
        if key in self.snapshot_ids:
            raise ValueError(f'Duplicate snapshot: {key}')
        content = record['tasks']
        self.write('snapshots', record)
        for row in content:
            self.task_digest.update((json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n').encode('utf-8'))
        self.task_count += len(content)
        self.snapshot_ids.add(key)

    def merge_episode_logs(self, directory):
        """按冻结回合顺序追加工作进程日志与原始任务摘要。"""
        for path in sorted(directory.glob('*.jsonl')):
            if path.stem == 'diagnostics':
                continue  # EpisodeWorkers forwards these to the run diagnostic log.
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    if path.stem == 'snapshots':
                        self._write_snapshot_record(record)
                    else:
                        self.write(path.stem, record)

    def sync(self, kind=None):
        streams = self.streams.values() if kind is None else (self.streams[kind],)
        for stream in streams:
            stream.flush()
            os.fsync(stream.fileno())

    def write_manifest(self, status):
        """新运行目录只写一次清单，中断产物明确标记状态。"""
        path = self.directory/'manifest.json'
        if path.exists():
            raise FileExistsError(path)
        files = [file for file in self.directory.iterdir() if file.is_file()]
        formal = self.directory/'mappo_formal'
        if formal.is_dir():
            files.extend(formal/name for name in ('cache_policy_best.pt', 'metadata.json'))
        batches = committed_batches(self.directory)
        files.extend(directory / COMMIT_NAME for directory, _ in batches)
        strategies = self.directory / 'evaluation_strategies'
        if strategies.is_dir():
            files.extend(strategies.glob('selection-*.pt'))
        pending = self.directory/'manifest.pending'
        with pending.open('x', encoding='utf-8') as stream:
            json.dump({'schema_version': 1, 'run_id': self.directory.name, 'status': status,
                       'snapshot_count': (sum(entry['snapshot_count'] for _, entry in batches)
                                          if batches else len(self.snapshot_ids)),
                       'task_count': (sum(entry['task_count'] for _, entry in batches)
                                      if batches else self.task_count),
                       'canonical_task_order': 'capture order; vehicle_id ascending within snapshot',
                       'canonical_task_encoding': 'UTF-8 compact JSON arrays with LF',
                       'canonical_task_batch_sha256': None if batches else self.task_digest.hexdigest(),
                       'committed_task_digests': {directory.name: entry['task_sha256'] for directory, entry in batches},
                       'files_sha256': {file.relative_to(self.directory).as_posix(): file_hash(file)
                                        for file in sorted(files)}},
                      stream, ensure_ascii=False, indent=2, allow_nan=False)
        pending.rename(path)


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


def _validated_settings(validation):
    prepared = validation.require_ready()
    if prepared['root'] != Path(__file__).resolve().parent:
        raise ConfigurationError('Validated project root differs from the running simulation entry point')
    if prepared['mode'] != validation.mode:
        raise ConfigurationError('Validated mode differs from the requested execution mode')
    verify_configuration_fingerprints(prepared)
    return prepared


class IntegratedSystem:
    """统一网络与工厂；每个新回合重新创建环境、历史和控制状态。"""
    def __init__(self, validation, *, joint_trial=False, diagnostics=False):
        if not isinstance(validation, ValidationResult):
            raise ConfigurationError('Integrated system requires a ready ValidationResult')
        if validation.mode == 'ga':
            raise ConfigurationError('Use solve_ga_snapshot for standalone validation')
        self.settings = _validated_settings(validation)
        self.mode = 'joint-trial' if joint_trial else validation.mode
        if diagnostics or joint_trial:
            self.log_profile = 'diagnostic'
        else:
            self.log_profile = 'training' if self.mode == 'train' else 'evaluation'
        p = self.settings
        forward = p['documents']['uav']['forward_evaluation']
        self.uav_solver_mode = forward['solver_mode']
        if joint_trial:
            if (validation.mode != 'train' or p['episode_plan_path'] is None or not p['jobs']
                    or p['policy_path'] is not None):
                raise ConfigurationError('Joint trial requires the frozen training plan and original fresh policy')
            self.uav_solver_mode = forward.get('joint_trial_solver_mode')
            if self.uav_solver_mode != ADAPTIVE_UAV_SOLVER:
                raise ConfigurationError(f'Joint trial explicitly requires {ADAPTIVE_UAV_SOLVER} in the project configuration')
        if validation.mode in ('run', 'evaluate'):
            policy = p['policy_networks']
            if (policy is None or p['policy_metadata'] is None
                    or policy.fingerprint() != p['policy_metadata']['policy_fingerprint']):
                raise ConfigurationError('The validated formal policy is missing or has changed')
            self.networks = deepcopy(policy)
        else:
            with torch.random.fork_rng():
                torch.manual_seed(p['documents']['cache']['torch_random_seed'])
                self.networks = CacheNetworks(p['node_ids'], p['uav_ids'], p['network'], topology_id=p['topology_id'])

    def new_episode(self, batch, job):
        """加载给定完整数据窗口，首槽仍使用原基准c(0)。"""
        p = self.settings
        split = p['splits'][job['split_id']]
        archive = p.get('task_arrival_archive')
        provenance = snapshot_provenance(p)
        window = episode_window(job, split)
        if archive is not None:
            from preparation.prepare_task_arrivals import FrozenTaskSource
            manifest = archive['manifest']
            if (job['split_id'] != manifest['source_split']['id'] or job['task_seed'] != manifest['task_seed']
                or window[0] != manifest['source_split']['start_time_s']):
                raise ConfigurationError('Development episode does not match the registered frozen task source')
            task_source = FrozenTaskSource(archive)
        else:
            task_source = None
        urban = p['communication'].parameters.urban
        system = p['documents']['system']
        request_identity = (system['data']['dataset_id'],job['split_id'],job['task_seed'],episode_identity(job))
        synthetic_prewarm = system.get('synthetic_request_prewarm')
        prewarm_identity = request_identity if synthetic_prewarm and self.log_profile != 'training' else None
        history_split_start = (episode_history_floor(job, split)
                               if p['episode_plan_path'] is not None or synthetic_prewarm else None)
        env = Model2Environment.from_project(p['root'], seed=job['task_seed'],
            observation_window_time_s=window, frozen_task_source=task_source,
            history_split_start_time_s=history_split_start,
            urban_propagation=urban, request_prewarm_identity=prewarm_identity,
            **deepcopy(p['environment_kwargs']))
        try:
            cache, uav = p['documents']['cache'], p['documents']['uav']
            collector = batch.episode(env, p['sizes'], cache['training_feature_statistics_by_node'],
                p['trigger'], p['weights'], cache['cache_cost']['backhaul_rate_bps'],
                p['topology'].cache_reference_times_s_by_node, communication=p['communication'],
                service_references=p['reference_provider'].service_reference_times_s)
            forward = uav['forward_evaluation']
            dataset_id = archive['manifest']['dataset_id'] if archive else p['documents']['system']['data']['dataset_id']
            identity_context = {'dataset_id': dataset_id,
                'topology_id': p['topology_id'],
                'episode_id': episode_identity(job)}
            evaluation = ForwardEvaluationParameters(
                communication_model=p['communication'], ga_parameters=p['ga'],
                utility_weights=p['weights'], scenario_count=forward['scenario_count'],
                random_seed=forward['random_seed'], reference_provider=p['reference_provider'],
                reference_policy=p['ga_reference_policy'], ga_randomness=p['ga_randomness'],
                ga_identity_context=identity_context, snapshot_provenance=provenance)
            optimizer_type = (AdaptiveGreedyUAVTargetOptimizer if self.uav_solver_mode == ADAPTIVE_UAV_SOLVER
                              else UAVTargetOptimizer)
            from network.urban_adaptation import motion_for_scene
            motion = motion_for_scene(p['motion'], env.uavs, urban)
            optimizer = optimizer_type(motion, env.num_slots, evaluation, uav['control']['coordination_rounds'])
            if isinstance(optimizer, AdaptiveGreedyUAVTargetOptimizer):
                optimizer.record_diagnostics = self.log_profile == 'diagnostic'
            controller = UAVMobilityController(motion, uav['control']['load_imbalance_threshold'], env.num_slots)
            return EpisodeComponents(
                environment=env, collector=collector, controller=controller,
                predictor=RecordedPredictor(p['predictor']), optimizer=optimizer,
                communication=p['communication'], ga_parameters=p['ga'],
                reference_provider=p['reference_provider'], reference_policy=p['ga_reference_policy'],
                ga_randomness=p['ga_randomness'], ga_identity_context=identity_context,
                snapshot_provenance=provenance)
        except BaseException:
            env.close()
            raise

    def make_trainer(self):
        """仅train调度显式创建原PPO训练器。"""
        p = self.settings
        if self.mode != 'train' or p['ppo'] is None:
            raise ConfigurationError('PPO trainer requires validated train mode')
        return CachePPOTrainer(self.networks, p['ppo'], p['sizes'], p['capacities'])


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

    def complete(self, slot, motion, result, utility):
        profile = self.log.log_profile
        expected, actual = self.components.collector.settled_hit_rates(slot.slot)
        cache = self.payloads['cache']
        forecast = self.components.predictor.last_forecast
        current_forecast = forecast if forecast is not None and forecast.control_slot == slot.slot else None
        tasks = result.evaluation.task_delays
        if set(tasks) != {t.task_id for t in slot.tasks}:
            raise ValueError('Incomplete actual static task results')
        delay_s = math.fsum(d['completion_delay_s'] for d in tasks.values())/len(tasks)
        before = self.payloads['environment']['snapshot']
        changed = [n for n in slot.cache_state if before.cache_state[n].service_instances != slot.cache_state[n].service_instances]
        row = {'topology_id': self.components.environment.topology_id, 'episode_id': self.episode_id, 'slot': slot.slot, 'source_time_s': slot.source_time_s,
            'status': 'completed', 'active_vehicle_count': len(slot.active_vehicle_ids),
            'predicted_vehicle_count': len(current_forecast.positions_by_vehicle) if current_forecast else None,
            'prediction_status': motion.forecast_status, 'task_count': len(slot.tasks),
            'cache_event': cache['triggered'], 'cache_changed_nodes': changed,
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
            'cpu_by_task': result.evaluation.cpu_by_task, 'system_utility': utility,
            'anomalies': slot.coordinate_anomalies, 'completed_phases': list(self.payloads)}
        if getattr(self.log, 'training_monitoring', False):
            try:
                bandwidth = self.components.communication.parameters.edge_bandwidth_hz_by_node or {}
                row['training_monitoring'] = slot_monitoring(slot, result.evaluation, motion.lookahead, bandwidth)
            except (ArithmeticError, TypeError, ValueError, KeyError, AttributeError) as error:
                self.log.write('monitoring_warnings', {'episode_id': self.episode_id, 'slot': slot.slot,
                                                       'reason': str(error)})
        if profile == 'training':
            # 汇总仍使用完整的内存结算值；落盘供绘图和定位任务摘要。
            slot_fields = ('topology_id', 'episode_id', 'slot', 'source_time_s', 'status', 'task_count',
                           'system_utility', 'mean_completion_delay_s', 'normalized_mean_delay',
                           'expected_hit_rate', 'actual_hit_rate', 'cache_event', 'uav_event',
                           'cache_update_cost', 'previous_actual_movement_cost', 'interval_displacements',
                           'snapshot_content_hash')
            self.log.write('slots', {name: row[name] for name in slot_fields})
        else:
            row['history_eligible_vehicle_count'] = len(extract_histories(slot)[0])
            if profile == 'diagnostic':
                row['ga_objective_history'] = result.objective_history
            self.log.write('slots', row)
        if profile == 'diagnostic' and motion.lookahead and motion.lookahead.get('diagnostic') is not None:
            from uav.uav_mobility_controller import movement_cost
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
    """逐槽复用第四阶段入口；只有完整观察期才结算事件区间奖励。"""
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
            slot, motion, result, utility = run_joint_slot(env, components.collector,
                components.controller, components.predictor, components.optimizer,
                components.communication, components.ga_parameters,
                labels, observer=trace.observe, reference_policy=components.reference_policy,
                ga_randomness=components.ga_randomness,ga_identity_context=components.ga_identity_context,
                reference_provider=components.reference_provider, snapshot_provenance=components.snapshot_provenance)
            rows.append(trace.complete(slot, motion, result, utility))
            labels = dict(result.next_by_vehicle)
        record = components.collector.end_episode()
        if log.log_profile == 'diagnostic':
            for event in record.events:
                log.write('cache_events', {'episode_id': episode_id, 'event': event})
        total = math.fsum(r['system_utility'] for r in rows)
        if not math.isclose(total, math.fsum(record.rewards), abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError('Logged rewards differ from complete episode rewards')
        summary = {'episode_id': episode_id, 'status': 'completed', 'slots': len(rows),
            'episode_wall_seconds': perf_counter()-started,
            'seconds_by_stage': {name: math.fsum(r['seconds_by_stage'][name] for r in rows)
                                 for name in rows[0]['seconds_by_stage']},
            'lookahead_ga_calls': sum(r['lookahead_ga_calls'] for r in rows),
            **{scope: {name: sum((r[scope] or {}).get(name, 0) for r in rows)
                       for name in rows[0]['actual_solver_work']}
               for scope in ('actual_solver_work', 'lookahead_solver_work')},
            'declared_slots': env.num_slots, 'cumulative_utility': total,
            'mean_expected_hit_rate': math.fsum(r['expected_hit_rate'] for r in rows)/len(rows),
            'mean_actual_hit_rate': math.fsum(r['actual_hit_rate'] for r in rows)/len(rows),
            'mean_normalized_delay': math.fsum(r['normalized_mean_delay'] for r in rows)/len(rows),
            'mean_completion_delay_s': math.fsum(r['mean_completion_delay_s'] for r in rows)/len(rows),
            'mean_task_weighted_completion_delay_s': math.fsum(
                delay['completion_delay_s'] for r in rows for delay in r['task_results'].values()
            ) / sum(r['task_count'] for r in rows),
            'mean_cache_update_cost': math.fsum(r['cache_update_cost'] for r in rows)/len(rows),
            'mean_uav_movement_cost': math.fsum(r['previous_actual_movement_cost'] for r in rows)/len(rows),
            'cache_events': sum(r['cache_event'] for r in rows),
            'cache_configuration_changes': sum(bool(r['cache_changed_nodes']) for r in rows),
            'uav_events': sum(r['uav_event'] for r in rows),
            'nonzero_motion_intervals': sum(any(math.hypot(*v)>0 for v in (r['interval_velocities'] or {}).values()) for r in rows),
            'mean_node_loads': {n: math.fsum(r['node_loads'][n] for r in rows)/len(rows) for n in rows[0]['node_loads']},
            'tasks_evaluated': sum(r['task_count'] for r in rows),
            'task_semantics': 'Independent static per-slot completion delays; no queue/deadline or carried task',
            'ppo_metrics': None}
        motion_metrics = None
        if getattr(log, 'training_monitoring', False) and all('training_monitoring' in r for r in rows):
            try:
                summary['training_monitoring'], motion_metrics = episode_monitoring(
                    rows, components.collector, record, components.controller.parameters)
            except (ArithmeticError, TypeError, ValueError, KeyError, AttributeError, RuntimeError) as error:
                log.write('monitoring_warnings', {'episode_id': episode_id, 'reason': str(error)})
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


def collect_training_batch(system, jobs, log, batch_id, trainer, workers=None, *, episode_offset, episode_total):
    """同一旧策略完整采集后才调用原PPO；任一中断使本批不更新。"""
    fingerprint = system.networks.fingerprint()
    episode_ids = [f'{batch_id}-episode-{i+1}' for i in range(len(jobs))]
    def report(index, summary, _motion_metrics):
        print_episode(episode_offset+index+1, episode_total, summary)

    if workers is None:
        batch = FrozenCollectionBatch(system.networks)
        outcomes = []
        for index, (job, episode_id) in enumerate(zip(jobs, episode_ids, strict=True)):
            if system.networks.fingerprint() != fingerprint:
                raise ValueError('Policy changed during frozen collection')
            torch.manual_seed(job['torch_seed'])
            try:
                components = system.new_episode(batch, job)
            except (Exception, KeyboardInterrupt) as error:
                diagnostic = failure_details(log, error, 'initialization', episode_id=episode_id,
                                             ppo_eligible=False)
                write_failure(log, error, diagnostic)
                if isinstance(error, KeyboardInterrupt):
                    raise
                try:
                    log.write('episodes', diagnostic)
                except BaseException as log_error:
                    error.add_note(f'Could not write interrupted training episode: {log_error!r}')
                outcomes.append(EpisodeOutcome(episode_id, 'interrupted', None, diagnostic))
                report(index, diagnostic, None)
                return outcomes, None, None
            outcome = run_complete_episode(components, log, episode_id)
            report(index, outcome.summary, outcome.motion_metrics)
            outcomes.append(outcome)
            if outcome.status != 'completed':
                return outcomes, None, None
    else:
        outcomes = workers.collect(system, jobs, episode_ids, log, batch_id, keep_record=True, on_episode=report)
        if any(outcome.status != 'completed' for outcome in outcomes):
            return outcomes, None, None
    if system.networks.fingerprint() != fingerprint:
        raise ValueError('Policy changed before collection completed')
    if not outcomes or any(o.record is None or not o.record.terminal for o in outcomes):
        raise ValueError('Only nonempty complete-episode batches can reach PPO')
    batch_size = system.settings['documents']['cache']['complete_episodes_per_batch']
    started = perf_counter()
    metrics = (trainer.update([o.record for o in outcomes]) if len(outcomes) == batch_size
               else {'skipped': True, 'reason': 'training_budget_remainder'})
    ppo_seconds = perf_counter()-started
    updated_fingerprint = system.networks.fingerprint()
    log.write('training', {'batch_id': batch_id, 'episode_ids': [o.episode_id for o in outcomes],
                           'ppo_seconds': ppo_seconds, 'metrics': metrics,
                           'collection_policy_fingerprint': fingerprint,
                           'updated_policy_fingerprint': updated_fingerprint})
    return outcomes, metrics, updated_fingerprint


def evaluate_model_selection(system, log, training_episodes, workers=None, *, evaluation_policy=None):
    """用独立开发回合评价固定策略，隔离评估采样对训练随机状态的影响。"""
    jobs = system.settings['selection_jobs']
    schedule = system.settings['training_schedule']
    if len(jobs) != schedule.evaluation_episodes:
        raise ConfigurationError('Model selection requires the configured number of development episodes')
    episode_ids = [f'selection-{training_episodes}-episode-{i+1}' for i in range(len(jobs))]

    with torch.random.fork_rng():
        if workers is None:
            policy = FrozenCollectionBatch(system.networks)
            if evaluation_policy is not None:
                saved = torch.load(evaluation_policy, map_location='cpu', weights_only=True)
                policy.networks.load_state_dict(saved['state_dict'], strict=True)
                if (policy.networks.fingerprint() != policy.fingerprint
                        or saved['metadata']['policy_fingerprint'] != policy.fingerprint):
                    raise ValueError('Evaluation policy fingerprint mismatch')
            outcomes = []
            for job, episode_id in zip(jobs, episode_ids, strict=True):
                torch.manual_seed(job['torch_seed'])
                outcome = run_complete_episode(system.new_episode(policy, job), log, episode_id)
                if outcome.status != 'completed':
                    raise ConfigurationError(f'Model-selection episode interrupted: {episode_id}')
                outcomes.append(outcome)
        else:
            outcomes = workers.collect(system, jobs, episode_ids, log, f'selection-{training_episodes}',
                                       keep_record=False, evaluation_policy=evaluation_policy)
    interrupted = next((o.episode_id for o in outcomes if o.status != 'completed'), None)
    if interrupted is not None:
        raise ConfigurationError(f'Model-selection episode interrupted: {interrupted}')
    score = math.fsum(o.summary['cumulative_utility']/o.summary['slots'] for o in outcomes)/len(outcomes)
    return score, outcomes


def experiment_version(prepared):
    """记录实际代码、配置、冻结制品和 Conda 运行环境版本。"""
    root = prepared['root']
    def git_value(*arguments):
        try:
            result = subprocess.run(('git','-C',str(root),*arguments), capture_output=True,
                                    text=True,encoding='utf-8',errors='replace',check=False,timeout=15)
        except (OSError,subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = git_value('rev-parse','HEAD')
    branch = git_value('branch','--show-current')
    git_status = git_value('status','--porcelain')
    environment = prepared['runtime_environment']
    runtime = {}
    for name in ('numpy','torch','PyMuPDF'):
        try:
            runtime[name] = version(name)
        except PackageNotFoundError:
            runtime[name] = None
    inputs = prepared['input_fingerprints']
    archive = prepared.get('task_arrival_archive')
    frozen = archive['records'].with_name('dataset_manifest.json') if archive else None
    weights = prepared['informer_artifact_paths'].get('weights_path')
    return {
        'git': {'commit':commit,'branch':branch or None,
                'working_tree_clean':None if git_status is None else not git_status},
        'python_sha256': {Path(item['path']).relative_to(root).as_posix(): item['sha256']
                          for item in prepared['training_source_files'].values()},
        'configuration_sha256': inputs[prepared['paths']['project']],
        'model2_pdf_sha256': inputs[root/'模型2.pdf'],
        'frozen_task_manifest_sha256': inputs.get(frozen),
        'informer_weights_sha256': inputs.get(weights),
        'conda': {'environment':Path(sys.prefix).name, 'python_version':sys.version.split()[0],
                  'packages':environment['conda_packages'], 'pip_packages':environment['pip_packages'],
                  'identity_sha256':prepared['runtime_environment_sha256'], 'runtime_distributions':runtime},
    }


def configuration_snapshot(system):
    """保存配置内容、代码和制品标识，不扫描或泄漏未来车辆状态。"""
    p = system.settings
    paths = dict(p['paths'])
    paths.update(p['informer_artifact_paths'])
    paths.update({path.name: path for path in p['reference_artifacts']})
    paths.update(model=p['root']/'模型2.pdf', source_metadata=p['metadata_path'], split_manifest=p['manifest_path'])
    if p['policy_path'] is not None:
        paths['cache_policy'] = p['policy_path']
        paths['cache_policy_metadata'] = p['policy_path'].with_name('metadata.json')
    source_files = {key: {'path': str(path), 'sha256': p['input_fingerprints'][path]} for key, path in paths.items()}
    source_files.update(p['training_source_files'])
    archive = p.get('task_arrival_archive')
    return {'topology_id': p['topology_id'], 'experiment_version': experiment_version(p),
            'effective_configuration_sha256': p['effective_configuration_sha256'],
            'node_index_by_id': dict(p['topology'].node_index_by_id),
            'edge_index_by_id': dict(p['topology'].edge_index_by_id),
            'mode': system.mode, 'uav_solver_mode': system.uav_solver_mode,
            'configurations': p['documents'], 'data_manifest': p['manifest'],
            'rsu_service_popularity': p['rsu_popularity_metadata'],
            'registered_task_arrivals': archive['manifest']['dataset_id'] if archive else None,
            'execution_episodes': p['jobs'], 'model_selection_episodes': p['selection_jobs'],
            'source_metadata': p['metadata'], 'validated_input_sha256': {
                str(path): digest for path, digest in p['input_fingerprints'].items()}, 'source_files': source_files,
            'initial_policy_fingerprint': system.networks.fingerprint(),
            'policy_training_provenance': p['policy_metadata'],
            'randomness': 'Explicit episode task/torch seeds; versioned GA master/snapshot seeds and independent lookahead GA namespace; candidate task streams retain their existing protocol'}


def snapshot_provenance(prepared):
    """从已校验输入提取稳定的快照来源。"""
    root = prepared['root']
    source = prepared['input_fingerprints']
    project = prepared['paths']['project']
    archive = prepared.get('task_arrival_archive')
    manifest = archive['records'].with_name('dataset_manifest.json') if archive else prepared['manifest_path']
    return {
        'configuration_path': project.relative_to(root).as_posix() if project.is_relative_to(root) else project.as_posix(),
        'configuration_sha256': source[project],
        'dataset_manifest_path': manifest.relative_to(root).as_posix() if manifest.is_relative_to(root) else manifest.as_posix(),
        'dataset_sha256': source[manifest],
        'split_manifest_sha256': source[prepared['manifest_path']],
        'task_records_sha256': source[archive['records']] if archive else None,
        'trajectory_path': (f"data/sumo/{prepared['environment_kwargs']['scenario_name']}/traffic/"
                            f"{prepared['environment_kwargs']['traffic_name']}/trajectories/vehicle_trajectories_10h.csv"),
        'a1_source_sha256': prepared['manifest']['source_files_sha256'],
        'reference_configuration': prepared['documents']['uav']['forward_evaluation']['task_reference'],
    }


def solve_ga_snapshot(validation, slot, episode_id, previous_by_vehicle=None, *, snapshot_observer=None):
    """使用通过独立预检的配置求解用户提供的单个快照，不创建回合或启动训练。"""
    if validation.mode != 'ga':
        raise ConfigurationError('Standalone snapshot requires ga validation mode')
    return _solve_validated_ga_snapshot(_validated_settings(validation), slot, episode_id,
                                       previous_by_vehicle, snapshot_observer=snapshot_observer)


def _solve_validated_ga_snapshot(prepared, slot, episode_id, previous_by_vehicle=None, *, snapshot_observer=None):
    validate_current_tasks(slot)
    if slot.topology_id != prepared['topology_id']:
        raise ConfigurationError('Snapshot and validated topology identities differ')
    topology = prepared['topology']
    if (slot.rsus != topology.rsus or slot.cloud != topology.cloud or slot.region_bounds_xy_m != topology.bounds_xy_m
        or slot.uavs != topology.uavs or slot.uav_position_version_slot != 0):
        raise ConfigurationError('Static snapshot must use the validated topology and initial UAV positions')
    nodes = (*slot.rsus, *slot.uavs)
    if set(slot.cache_state) != {node.node_id for node in nodes}:
        raise ConfigurationError('Snapshot cache states must match the edge node IDs')
    cache_versions = {state.version_slot for state in slot.cache_state.values()}
    if (cache_versions - {0} or any(state.service_instances != topology.initial_cache_by_node[node]
                                   for node, state in slot.cache_state.items())):
        raise ConfigurationError('Static snapshot must use the validated initial cache configuration')
    checked_cache = CacheManager(nodes, service_sizes_bit=topology.service_sizes_bit,
        initial_cache_by_node={node: state.service_instances for node, state in slot.cache_state.items()}).snapshot(slot.slot)
    if any(state.capacity_feasible is not True
           or slot.cache_state[node].used_capacity_bit != state.used_capacity_bit
           or slot.cache_state[node].capacity_bit != state.capacity_bit for node, state in checked_cache.items()):
        raise ConfigurationError('Snapshot cache capacity or usage is inconsistent')
    urban = prepared['communication'].parameters.urban
    reachability = {vehicle: calculate_vehicle_reachability(state,nodes,
                    vehicle_antenna_height_m=urban.vehicle_antenna_m if urban else 0.) for vehicle,state in slot.vehicles.items()}
    if set(reachability) != set(slot.active_vehicle_ids) or reachability != slot.reachability_by_vehicle:
        raise ConfigurationError('Snapshot coverage differs from current vehicle and node coordinates')
    archive = prepared.get('task_arrival_archive')
    dataset_id = prepared['documents']['system']['data']['dataset_id']
    if archive is not None:
        from preparation.prepare_task_arrivals import require_registered_snapshot
        require_registered_snapshot(archive, slot, episode_id, previous_by_vehicle)
        dataset_id = archive['manifest']['dataset_id']
    context = {'dataset_id': dataset_id,
               'topology_id': prepared['topology_id'], 'episode_id': episode_id}
    identity = ga_snapshot_identity(slot, context)
    snapshot = build_solve_snapshot(
        slot, prepared['communication'], mode='static_initial', provenance=snapshot_provenance(prepared),
        reference_provider=prepared['reference_provider'], reference_policy=prepared['ga_reference_policy'],
        previous_by_vehicle=previous_by_vehicle, identity=identity, cache_update_cost=0.,
        ga_parameters=prepared['ga'], ga_randomness=prepared['ga_randomness'])
    if not snapshot.ready_for_solve:
        raise ConfigurationError('Static snapshot not ready: ' + ', '.join(snapshot.readiness_issues))
    if snapshot_observer is not None:
        snapshot_observer(snapshot)
    return solve_task_offloading_ga(snapshot)


def run_registered_ga_snapshot(validation, selected_slot, *, static_initial_cache=False):
    """只求解一个已登记稀疏快照；后续槽的静态初始缓存基准须显式选择。"""
    from preparation.prepare_task_arrivals import FrozenTaskSource

    if validation.mode != 'ga':
        raise ConfigurationError('Standalone snapshot requires ga validation mode')
    p = _validated_settings(validation)
    archive = p.get('task_arrival_archive')
    if archive is None:
        raise ConfigurationError('A validated frozen task arrival archive is required')
    manifest = archive['manifest']
    if not any(s['slot'] == selected_slot for s in manifest['ga_snapshot_slots']):
        raise ConfigurationError('Slot is outside the registered GA snapshot schedule')
    if selected_slot != 1 and not static_initial_cache:
        raise ConfigurationError('A later standalone slot requires --static-initial-cache for the fixed-cache experiment')
    split = manifest['source_split']
    with Model2Environment.from_project(p['root'], frozen_task_source=FrozenTaskSource(archive),
            observation_window_time_s=(split['start_time_s'], split['end_time_s']),
            urban_propagation=p['communication'].parameters.urban,
            **p['environment_kwargs']) as env:
        for _ in range(selected_slot):
            slot = env.step()
        snapshots = []
        result = _solve_validated_ga_snapshot(p, slot, manifest['episode_id'], snapshot_observer=snapshots.append)
    snapshot = snapshots[0]
    normalized_delay = normalized_fitness_for_system(result)
    weights = p['weights']
    # 静态初始基准无缓存更新或实际运动。
    utility, expected_hit, actual_hit = system_utility(
        snapshot.environment, normalized_delay, snapshot.cache_update_cost, 0., weights,
        communication=p['communication'], return_hit_rates=True)
    return {'status': result.status, 'dataset_id': manifest['dataset_id'], 'cache_basis': 'static_c0',
            'topology_id': slot.topology_id, 'slot': slot.slot, 'source_time_s': slot.source_time_s,
            'solve_snapshot': snapshot.to_record(), 'result': result,
            'experiment_version': experiment_version(p),
            'utility_inputs': {'expected_hit_rate': expected_hit, 'actual_hit_rate': actual_hit,
                               'normalized_mean_delay': normalized_delay, 'cache_update_cost': snapshot.cache_update_cost,
                               'previous_movement_cost': 0.,
                               'weights': vars(weights)},
            'system_utility': utility}


def save_policy(system, directory, batch_id, training_split_ids, trained, *, selection=None):
    """保存可校验的缓存策略权重；跳过更新不能把随机网络标为已训练。"""
    p = system.settings
    metadata = {'topology_id': p['topology_id'], 'model_family': 'model2_cache_lstm_mappo_gae_v2', 'trained': trained,
        'training_semantics': CACHE_TRAINING_SEMANTICS, 'lambda_gae': p['ppo'].lambda_gae,
        'node_ids': list(system.networks.node_ids), 'uav_ids': list(system.networks.uav_ids),
        'network': vars(system.networks.parameters_config),
        'feature_statistics_id': p['documents']['system']['data']['feature_statistics_id'],
        'training_split_ids': sorted(training_split_ids),
        'dataset_id': p['documents']['system']['data']['dataset_id'],
        'artifact_scope': 'selection_candidate' if selection is not None else 'training_checkpoint',
        'policy_fingerprint': system.networks.fingerprint()}
    if selection is not None:
        metadata['selection'] = selection
    path = Path(directory)/(batch_id+'_cache_policy.pt')
    torch.save({'metadata': metadata, 'state_dict': system.networks.state_dict()}, path)
    return path


def publish_selected_policy(system, directory, candidate, *, training_environment_sha256):
    """训练正常结束后，原子发布已通过开发集选择的真实策略。"""
    checkpoint = dict(candidate['policy'])
    metadata = checkpoint['metadata'] = dict(checkpoint['metadata'])
    if metadata.get('trained') is not True or metadata.get('artifact_scope') != 'selection_candidate':
        return None
    p = system.settings
    if training_environment_sha256 != p['policy_identity']['training_environment_sha256']:
        raise ConfigurationError('Policy publication environment differs from the locked training identity')
    metadata['artifact_scope'] = 'formal_selected'
    metadata['selection_source'] = candidate['source']
    metadata['training_configuration_sha256'] = p['input_fingerprints'][p['paths']['project']]
    metadata.update(p['policy_identity'])
    final = Path(directory)/'mappo_formal'
    if final.exists():
        raise FileExistsError(final)
    pending = final.with_suffix('.pending')
    pending.mkdir()
    path, sidecar = pending/'cache_policy_best.pt', pending/'metadata.json'
    try:
        torch.save(checkpoint, path)
        with sidecar.open('x',encoding='utf-8') as stream:
            json.dump({'checkpoint_sha256': file_hash(path), 'metadata': metadata}, stream,
                      ensure_ascii=False, indent=2, allow_nan=False)
        data = p['documents']['system']['data']
        load_policy(deepcopy(system.networks), path, data['feature_statistics_id'], p['splits'], data['dataset_id'],
                    require_formal=True, policy_identity=p['policy_identity'])
        pending.rename(final)
    except BaseException as error:
        for artifact in (path, sidecar, pending):
            try:
                if artifact == pending:
                    pending.rmdir()
                else:
                    artifact.unlink(missing_ok=True)
            except BaseException as cleanup_error:
                error.add_note(f'Could not remove failed policy publication artifact {artifact}: {cleanup_error!r}')
        raise
    return final/path.name


def train_complete_batches(system, log, identity, *, max_train_batches=None, resume_train_checkpoint=None,
                           on_committed_boundary=None, workers=None):
    """只有已完成采集、更新和应做评价的批次对正式读取器可见。"""
    p = system.settings
    size, jobs, schedule = identity['batch_size'], p['jobs'], p['training_schedule']
    if len(jobs) % size or schedule.evaluation_interval_episodes % size:
        raise ConfigurationError('Training and model selection must align with complete batch boundaries')
    trainer = system.make_trainer()
    checkpoint_path = resume_train_checkpoint
    if resume_train_checkpoint is None:
        initial = p['policy_metadata'] or {}
        progress = TrainingProgress(trained=bool(initial.get('trained')),
                                    training_split_ids=sorted(initial.get('training_split_ids', ())))
    else:
        progress = restore_training_checkpoint(resume_train_checkpoint, identity, trainer)
        if progress.stage != 'between_batches':
            raise ConfigurationError(f'Cannot resume a terminal training checkpoint ({progress.stage})')
    starting_episode = progress.completed_episodes
    end = len(jobs) if max_train_batches is None else min(len(jobs), starting_episode + size*max_train_batches)
    batch_total = end//size
    dev_total = end//schedule.evaluation_interval_episodes
    best_dev_return = final_dev_return = None
    print_progress(f'[RUN] MAPPO | Episodes {end} | Workers {identity["runtime"]["rollout_workers"]}'
                   f' | Batch {size} | Updates {batch_total}')
    log.write('training_boundaries', {'completed_episodes': starting_episode, 'ppo_updates': progress.ppo_updates,
                                     'stage': progress.stage, 'resumed_from': resume_train_checkpoint,
                                     'policy_fingerprint': system.networks.fingerprint()})
    log.sync('training_boundaries')
    if starting_episode and on_committed_boundary is not None:
        on_committed_boundary()

    if progress.stage == 'between_batches':
        for start in range(starting_episode, end, size):
            completed = start + size
            batch_number = start//size+1
            batch_id = f'batch-{batch_number}'
            destination = batch_directory(log.directory, completed)
            stage = destination.with_suffix('.pending')
            batch = ExperimentLog(stage, {'mode': 'train-batch', 'batch_id': batch_id,
                                          'log_profile': log.log_profile,
                                          'policy_fingerprint': system.networks.fingerprint()},
                                  diagnostic_log=log, run_id=log.run_id, batch_id=batch_id)
            operation, failure = 'training_rollout_or_ppo', None
            try:
                batch_jobs = jobs[start:completed]
                collected, metrics, updated_fingerprint = collect_training_batch(
                    system, batch_jobs, batch, batch_id, trainer, workers,
                    episode_offset=start, episode_total=end)
                if metrics is None or len(collected) != size:
                    raise ConfigurationError(f'{batch_id} interrupted before a complete rollout batch; see diagnostics')
                batch.policy_fingerprint = updated_fingerprint
                if not metrics['skipped']:
                    progress.ppo_updates += 1
                    progress.trained = True
                    progress.training_split_ids = sorted(
                        set(progress.training_split_ids).union(j['split_id'] for j in batch_jobs))
                print_ppo(batch_number, batch_total, metrics)

                boundary = {'result_layout': ATOMIC_BATCH_LAYOUT, 'run_id': log.directory.name, 'batch_id': batch_id,
                            'completed_episodes': completed}
                operation = 'candidate_checkpoint'
                candidate_path = stage / 'candidate_checkpoint.pt'
                save_training_checkpoint(candidate_path, identity, trainer, progress,
                                         log_boundary=boundary, candidate=True)

                selection = None
                development = []
                if completed % schedule.evaluation_interval_episodes == 0:
                    started = perf_counter()
                    operation = 'development_snapshot'
                    selection_id = f'selection-{completed}'
                    policy = log.directory / 'evaluation_strategies' / (selection_id + '.pt')
                    source = {'run_id': log.run_id, 'batch_id': batch_id,
                              'candidate_checkpoint': candidate_path.relative_to(log.directory).as_posix(),
                              'candidate_checkpoint_sha256': file_hash(candidate_path),
                              'previous_committed_checkpoint': str(checkpoint_path) if checkpoint_path else None,
                              'commit_manifest': (destination / COMMIT_NAME).relative_to(log.directory).as_posix()}
                    fingerprint = save_evaluation_policy(
                        policy, system.networks, selection_id=selection_id, ppo_updates=progress.ppo_updates,
                        source=source, jobs=p['selection_jobs'],
                        configuration_sha256=p['input_fingerprints'][p['paths']['project']],
                        code=identity['code'], inputs=identity['inputs'])
                    if fingerprint != updated_fingerprint:
                        raise ValueError('Development snapshot differs from the PPO candidate')
                    policy_sha256 = file_hash(policy)
                    operation = 'development_evaluation'
                    score, development = evaluate_model_selection(system, batch, completed, workers,
                                                                 evaluation_policy=policy)
                    if (not math.isfinite(score) or system.networks.fingerprint() != fingerprint
                            or file_hash(policy) != policy_sha256):
                        raise ConfigurationError('Model selection requires a finite score for the frozen policy')
                    progress.selection_count += 1
                    improved = progress.best_score is None or score > progress.best_score
                    progress.stale_evaluations = 0 if improved else progress.stale_evaluations+1
                    if improved:
                        progress.best_score = score
                    best = progress.best_candidate
                    improved_trained = progress.trained and (
                        best is None or score > best['policy']['metadata']['selection']['mean_utility_per_slot'])
                    if improved or improved_trained:
                        path = save_policy(system, stage, f'{selection_id}-best',
                            progress.training_split_ids, progress.trained,
                            selection={'training_episodes': completed, 'mean_utility_per_slot': score,
                                'evaluation_episodes': schedule.evaluation_episodes,
                                'split_ids': sorted({j['split_id'] for j in p['selection_jobs']})})
                        if improved_trained:
                            best_policy = torch.load(path, map_location='cpu', weights_only=True)
                            if best_policy['metadata']['policy_fingerprint'] != fingerprint:
                                raise ValueError('Selected policy differs from the evaluated policy')
                            progress.best_candidate = {'source': {'run_id': log.run_id,
                                'file': (destination.relative_to(log.directory) / path.name).as_posix()},
                                'policy': best_policy}
                    final_dev_return, dev_detail = development_summary(development)
                    best_dev_return = (final_dev_return if best_dev_return is None
                                       else max(best_dev_return, final_dev_return))
                    selection = {'selection_id': selection_id, 'training_episodes': completed,
                        'evaluation_episodes': schedule.evaluation_episodes, 'elapsed_seconds': perf_counter()-started,
                        'mean_utility_per_slot': score, 'mean_return': final_dev_return, 'improved': improved,
                        'policy_trained': progress.trained,
                        'early_stopped': progress.stale_evaluations >= schedule.early_stopping_patience,
                        'policy_fingerprint': fingerprint,
                        'evaluation_snapshot': policy.relative_to(log.directory).as_posix(),
                        'evaluation_snapshot_sha256': policy_sha256}
                    batch.write('model_selection', selection)
                    print_progress(f'[DEV {progress.selection_count:03d}/{dev_total:03d}] {dev_detail}')

                progress.completed_episodes = completed
                if progress.stale_evaluations >= schedule.early_stopping_patience:
                    progress.stage = 'early_stopped'
                elif completed == len(jobs):
                    progress.stage = 'completed'
                operation = 'batch_checkpoint_and_publication'
                batch.sync()
                save_training_checkpoint(stage/CHECKPOINT_NAME, identity, trainer, progress,
                    log_boundary={**boundary, 'snapshot_count': len(batch.snapshot_ids),
                                  'local_log_files': sorted(batch.streams)})
                check = torch.load(stage/CHECKPOINT_NAME, map_location='cpu', weights_only=True)
                if (check['policy_fingerprint'] != updated_fingerprint
                        or check['progress']['completed_episodes'] != completed):
                    raise ValueError('Settled checkpoint does not match the candidate batch')
                batch.close()
                candidate_path.unlink()
                publish_batch(stage, destination, progress, start=start, batch_id=batch_id,
                              fingerprint=updated_fingerprint, selection=selection,
                              episode_ids=[o.episode_id for o in (*collected, *development)],
                              snapshot_count=len(batch.snapshot_ids), task_count=batch.task_count,
                              task_sha256=batch.task_digest.hexdigest())
                checkpoint_path = destination/CHECKPOINT_NAME
            except BaseException as error:
                failure = error
                write_failure(log, error, failure_details(
                    batch, error, operation, batch_committed=destination.is_dir(),
                    worker_exit_status='not_applicable'))
                raise
            finally:
                try:
                    batch.close()
                except BaseException as close_error:
                    if failure is None:
                        raise
                    failure.add_note(f'Could not close training batch logs: {close_error!r}')

            # 根目录边界只是便于检查的镜像，提交和恢复以批次目录中的 commit.json 为准。
            log.write('training_boundaries', {'completed_episodes': completed, 'ppo_updates': progress.ppo_updates,
                'stage': progress.stage, 'selection_count': progress.selection_count,
                'policy_fingerprint': updated_fingerprint,
                'commit_manifest': (destination / COMMIT_NAME).relative_to(log.directory).as_posix()})
            log.sync('training_boundaries')
            print_progress(f'[SYSTEM {batch_number:03d}/{batch_total:03d}] {system_summary(collected)}')
            if on_committed_boundary is not None:
                on_committed_boundary()
            if progress.stage != 'between_batches':
                break

    status = 'paused' if progress.stage == 'between_batches' else 'completed'
    formal_policy = None
    if status == 'completed' and progress.best_candidate is not None:
        formal_policy = publish_selected_policy(system, log.directory, progress.best_candidate,
            training_environment_sha256=identity['runtime']['environment_sha256'])
    heading = 'PAUSED' if status == 'paused' else 'DONE'
    best_return_text = 'n/a' if best_dev_return is None else f'{best_dev_return:.4f}'
    final_return_text = 'n/a' if final_dev_return is None else f'{final_dev_return:.4f}'
    dev_scope = ' | DEV scope: this run' if starting_episode else ''
    print_progress(f'[{heading}] Episodes {progress.completed_episodes}/{end} | PPO Updates {progress.ppo_updates}'
                   f' | Best DEV Return {best_return_text} | Final DEV Return {final_return_text}{dev_scope}')
    return {'status': status, 'training_stage': progress.stage,
            'episode_count': progress.completed_episodes-starting_episode,
            'completed_training_episodes': progress.completed_episodes, 'planned_training_episodes': len(jobs),
            'ppo_updates': progress.ppo_updates, 'selection_count': progress.selection_count,
            'best_selection_score': progress.best_score, 'best_run_dev_return': best_dev_return,
            'final_run_dev_return': final_dev_return, 'training_checkpoint': checkpoint_path,
            'formal_policy': formal_policy}


def execute_system(validation, *, max_train_batches=None, resume_train_checkpoint=None, joint_trial=False,
                   auto_plot=False, diagnostics=False, rollout_workers=1, command_line_arguments=None):
    """显式run/train/evaluate调度；调用前必须通过同模式预检查。"""
    system = IntegratedSystem(validation, joint_trial=joint_trial, diagnostics=diagnostics)
    p = system.settings
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    snapshot = configuration_snapshot(system)
    snapshot['run_id'] = run_id
    snapshot['log_profile'] = system.log_profile
    environment_digest = p['runtime_environment_sha256']
    if command_line_arguments is not None:
        snapshot['command_line_arguments'] = command_line_arguments
    if resume_train_checkpoint is not None:
        resume_train_checkpoint = selected_checkpoint(resume_train_checkpoint)
    snapshot['resume_training_checkpoint'] = resume_train_checkpoint
    if system.mode == 'train':
        snapshot['training_result_layout'] = ATOMIC_BATCH_LAYOUT
        snapshot['rollout_workers'] = rollout_workers
        snapshot['auto_plot'] = auto_plot
        snapshot['train_episodes_override'] = p['train_episodes_override']
        if resume_train_checkpoint is None and p['policy_path'] is None:
            seed = p['documents']['cache']['torch_random_seed']
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            snapshot['fresh_training_seed'] = seed
    jobs = p['jobs'][:1] if joint_trial else p['jobs']
    if joint_trial:
        job = jobs[0]
        begin, end = episode_window(job, p['splits'][job['split_id']])
        if end-begin+1 != 60:
            raise ConfigurationError('Joint trial requires the first complete frozen 60-slot training episode')
        snapshot['joint_trial'] = {'selected_job': job, 'ppo_update': False}
    log = ExperimentLog(p['output_directory']/run_id, snapshot)
    outcomes = []
    status = 'interrupted'
    plotter = None
    workers = None
    execution_error = None
    try:
        if system.mode == 'train':
            identity = training_identity(p, snapshot['source_files'], rollout_workers)
            if identity['runtime']['environment_sha256'] != environment_digest:
                raise ConfigurationError('Python environment changed while starting the run')
            log.write('run', {'status': 'running', 'mode': 'train', 'output_directory': log.directory,
                              'planned_training_episodes': len(jobs), 'rollout_workers': rollout_workers,
                              'fresh_training_seed': snapshot.get('fresh_training_seed'),
                              'resume_training_checkpoint': resume_train_checkpoint,
                              'process_id': os.getpid()})
            if rollout_workers > 1:
                from training.training_rollout_workers import EpisodeWorkers
                workers = EpisodeWorkers(
                    p, rollout_workers, torch.get_num_threads(), identity['runtime']['environment_sha256'],
                    system_factory=IntegratedSystem, log_factory=ExperimentLog,
                    run_episode=run_complete_episode, outcome_factory=EpisodeOutcome,
                    diagnostics=system.log_profile == 'diagnostic')
            if auto_plot:
                try:
                    from tools.plot_training_results import TrainingPlotUpdates
                    plotter = TrainingPlotUpdates(log.directory)
                except Exception as error:
                    _plot_warning(log, f'Could not initialize training plotting: {error}')
            summary = train_complete_batches(system, log, identity, max_train_batches=max_train_batches,
                                             resume_train_checkpoint=resume_train_checkpoint,
                                             on_committed_boundary=plotter.request if plotter else None,
                                             workers=workers)
            summary.update(mode=system.mode, output_directory=str(log.directory))
        else:
            batch = FrozenCollectionBatch(system.networks)
            for index, job in enumerate(jobs):
                torch.manual_seed(job['torch_seed'])
                episode_id = 'joint-trial-episode-1' if joint_trial else f'episode-{index+1}'
                try:
                    components = system.new_episode(batch, job)
                except (Exception, KeyboardInterrupt) as error:
                    diagnostic = {'episode_id': episode_id, 'status': 'interrupted',
                                  'phase': 'initialization', 'reason': str(error), 'ppo_eligible': False}
                    log.write('diagnostics', diagnostic)
                    log.write('episodes', diagnostic)
                    return {'status': 'interrupted', 'output_directory': str(log.directory), 'reason': str(error)}
                outcome = run_complete_episode(components, log, episode_id)
                outcomes.append(outcome)
                if outcome.status != 'completed':
                    return {'status': 'interrupted', 'output_directory': str(log.directory)}
            summary = {'status': 'completed', 'mode': system.mode, 'episode_count': len(outcomes),
                       'output_directory': str(log.directory)}
            if joint_trial:
                summary.update(ppo_updates=0, training_batches=0, episode=outcomes[0].summary)
        log.write('run', summary)
        status = summary['status']
        return summary
    except (Exception, KeyboardInterrupt) as error:
        execution_error = error
        write_failure(log, error, failure_details(log, error, 'schedule', worker_exit_status='not_applicable'))
        checkpoint = resume_train_checkpoint
        try:
            batches = committed_batches(log.directory)
            if batches:
                checkpoint = batches[-1][0]/CHECKPOINT_NAME
        except Exception as checkpoint_error:
            error.add_note(f'Could not inspect committed batches: {checkpoint_error!r}')
        failure = {'status': 'interrupted', 'mode': system.mode, 'output_directory': str(log.directory),
                   'reason': str(error), 'training_checkpoint': checkpoint}
        try:
            log.write('run', failure)
        except BaseException as log_error:
            error.add_note(f'Could not record interrupted run: {log_error!r}')
        if isinstance(error, KeyboardInterrupt) and system.mode == 'train':
            raise
        return failure
    finally:
        try:
            if workers is not None:
                workers.close()
        except BaseException as error:
            if execution_error is None:
                execution_error = error
                raise
            execution_error.add_note(f'Could not close rollout workers: {error!r}')
        finally:
            try:
                if plotter is not None:
                    try:
                        for message in plotter.finish():
                            _plot_warning(log, message)
                    except Exception as error:
                        _plot_warning(log, f'Could not finish training plotting: {error}')
                log.close()
                log.write_manifest(status)
            except BaseException as error:
                if execution_error is None:
                    raise
                execution_error.add_note(f'Could not finalize run output: {error!r}')


def _plot_warning(log, message):
    try:
        print(message, file=sys.stderr)
    except OSError:
        pass
    try:
        log.write('plot_warnings', {'message': message})
    except OSError:
        pass


OFFLINE_COMMANDS = {
    'prepare-run-inputs': 'preparation.prepare_run_inputs',
    'prepare-task-arrivals': 'preparation.prepare_task_arrivals',
    'verify-a1': 'preparation.verify_a1',
    'prepare-informer-data': 'informer.prepare_informer_data',
    'train-informer': 'informer.informer_training',
    'plot-training-results': 'tools.plot_training_results',
    'generate-network': 'data.sumo.scenario_A_3x3.scripts.generate_network',
    'generate-a1-demand': 'data.sumo.scenario_A_3x3.traffic.A1_stable.scripts.generate_A1_demand',
    'generate-a1-10h': 'data.sumo.scenario_A_3x3.traffic.A1_10h.scripts.generate_A1_10h',
}
FROZEN_GENERATOR_SCRIPTS = {
    'generate-a1-demand': Path('data/sumo/scenario_A_3x3/traffic/A1_stable/scripts/generate_A1_demand.py'),
    'generate-a1-10h': Path('data/sumo/scenario_A_3x3/traffic/A1_10h/scripts/generate_A1_10h.py'),
}


def dispatch_offline_command(command, arguments):
    """分派离线工具；冻结来源生成器保留原脚本执行语义和字节身份。"""
    if command in FROZEN_GENERATOR_SCRIPTS:
        script = Path(__file__).resolve().parent / FROZEN_GENERATOR_SCRIPTS[command]
        previous_argv = sys.argv
        try:
            sys.argv = [str(script), *arguments]
            import_module(OFFLINE_COMMANDS[command]).main()
        except SystemExit as error:
            return error.code if isinstance(error.code, int) else (0 if error.code is None else 1)
        finally:
            sys.argv = previous_argv
        return 0
    return import_module(OFFLINE_COMMANDS[command]).main(arguments)


def main(argv=None):
    """唯一正式CLI；在线运行和离线准备工具均由此分派。"""
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in OFFLINE_COMMANDS:
        command, *tool_args = argv
        return dispatch_offline_command(command, tool_args)
    parser = argparse.ArgumentParser(
        description='Model 2 integrated system', formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Online experiments: train (TRAIN and DEV selection), run (development replay),\n'
            '  evaluate (independent final evaluation).\n'
            'Read-only admission: validate. Experiment diagnostics: ga-snapshot, joint-trial (no PPO).\n'
            'Offline preparation: prepare-run-inputs, prepare-task-arrivals, verify-a1,\n'
            '  prepare-informer-data, train-informer, generate-network, generate-a1-demand,\n'
            '  generate-a1-10h. Offline result analysis: plot-training-results.'))
    parser.add_argument('mode', nargs='?', choices=('validate', 'ga-snapshot', 'run', 'train', 'evaluate', 'joint-trial',
                                                     *OFFLINE_COMMANDS),
                        default='validate')
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--config', help=f'The unique formal configuration: {DEFAULT_PROJECT_CONFIG}')
    parser.add_argument('--for-mode', choices=('ga', 'run', 'train', 'evaluate'))
    parser.add_argument('--snapshot-slot', type=int)
    parser.add_argument('--static-initial-cache', action='store_true')
    parser.add_argument('--max-train-batches', type=int)
    parser.add_argument('--train-episodes', type=int, default=None, metavar='N',
                        help='Use the first N TRAIN episodes as the target, in complete PPO batches')
    parser.add_argument('--resume-train-checkpoint', type=Path)
    parser.add_argument('--auto-plot', action=argparse.BooleanOptionalAction,
                        help='Generate MAPPO training figures during train (off by default)')
    parser.add_argument('--diagnostics', action='store_true',
                        help='Save full diagnostics during train, run or evaluate (default for joint-trial)')
    parser.add_argument('--rollout-workers', type=int, default=1,
                        help='Independent CPU processes collecting frozen MAPPO episodes')
    args = parser.parse_args(argv)
    if args.mode in OFFLINE_COMMANDS:
        parser.error(f'Place {args.mode} before its options')
    if args.for_mode is not None and args.mode != 'validate':
        parser.error('--for-mode requires validate mode')
    if args.mode != 'train' and (args.max_train_batches is not None or args.resume_train_checkpoint is not None):
        parser.error('Batch limits and checkpoint resume require train mode')
    if args.mode != 'train' and args.auto_plot is not None:
        parser.error('--auto-plot and --no-auto-plot require train mode')
    if args.diagnostics and args.mode not in ('train', 'run', 'evaluate', 'joint-trial'):
        parser.error('--diagnostics requires train, run, evaluate or joint-trial')
    if args.rollout_workers < 1 or (args.mode != 'train' and args.rollout_workers != 1):
        parser.error('--rollout-workers must be positive and parallel rollout requires train mode')
    if args.max_train_batches is not None and args.max_train_batches < 1:
        parser.error('--max-train-batches must be positive')
    if args.train_episodes is not None:
        if args.train_episodes < 1:
            parser.error('--train-episodes must be a positive integer')
        if args.mode != 'train' and not (args.mode == 'validate' and args.for_mode == 'train'):
            parser.error('--train-episodes requires train or validate --for-mode train')
    if args.mode == 'ga-snapshot' and args.snapshot_slot is None:
        parser.error('ga-snapshot requires --snapshot-slot')
    if args.mode != 'ga-snapshot' and (args.snapshot_slot is not None or args.static_initial_cache):
        parser.error('Snapshot options require ga-snapshot mode')
    target_mode = {'validate': args.for_mode or 'run', 'ga-snapshot': 'ga', 'joint-trial': 'train'}.get(args.mode, args.mode)
    validation = validate_configuration(args.project_root, args.config,
                                        target_mode, train_episodes=args.train_episodes)
    if args.mode == 'validate' or not validation.ready:
        print(json.dumps(validation.as_dict(), ensure_ascii=False, indent=2))
        return 0 if validation.ready else 2
    if args.mode == 'ga-snapshot':
        try:
            result = run_registered_ga_snapshot(validation, args.snapshot_slot,
                                                static_initial_cache=args.static_initial_cache)
        except (OSError, ValueError, TypeError) as error:
            print(json.dumps({'status': 'blocked', 'reason': str(error)}, ensure_ascii=False, indent=2))
            return 2
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2, allow_nan=False))
        return 0 if result['result'].evaluation is not None else 1
    if args.rollout_workers > 1:
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[key] = '1'
        torch.set_num_threads(1)
    try:
        result = execute_system(validation, max_train_batches=args.max_train_batches,
                                resume_train_checkpoint=args.resume_train_checkpoint, joint_trial=args.mode == 'joint-trial',
                                auto_plot=bool(args.auto_plot), diagnostics=args.diagnostics, rollout_workers=args.rollout_workers,
                                command_line_arguments=argv)
    except (ConfigurationError, OSError) as error:
        print(json.dumps({'status': 'blocked', 'reason': str(error)}, ensure_ascii=False, indent=2))
        return 2
    if args.mode != 'train':
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2))
    elif result['status'] == 'interrupted':
        reason = ' '.join(result['reason'].splitlines()) or 'see diagnostics.jsonl'
        print_progress(f'[INTERRUPTED] {reason} | Run {result["output_directory"]}')
    return 0 if result['status'] in ('completed', 'paused') else 1


if __name__ == '__main__':
    raise SystemExit(main())
