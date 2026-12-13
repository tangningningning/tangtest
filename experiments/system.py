"""Assemble validated experiment settings and fresh episode components."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import torch

from core.parameter_initialization import build_baseline_environment_kwargs
from core.project_configuration import DEFAULT_PROJECT_CONFIG, read_project_config
from core.system_configuration import (
    ConfigurationError, ValidationResult, episode_history_floor, episode_identity, episode_window,
    verify_configuration_fingerprints, load_rsu_popularity_settings,
)
from experiments.episode import EpisodeComponents, RecordedPredictor
from network.communication_model import CommunicationModel, communication_parameters_for_topology
from network.urban_adaptation import motion_for_scene
from preparation.prepare_task_arrivals import grid3_inputs, grid3_task_count, open_task_source
from simulation.trajectory_replay import GRID3_SECONDS, Grid3TrajectoryReplay, ObservationWindowReplay
from simulation.simulation_environment import Model2Environment
from simulation.rsu_service_popularity import NEAREST_COVERED_RSU, request_events
from training.cache_lstm_mappo import CacheNetworks
from training.cache_mappo_training import CachePPOTrainer
from training.mappo_monitoring import episode_monitoring
from uav.uav_mobility_controller import UAVMobilityController
from uav.uav_target_optimizer import ForwardEvaluationParameters, UAVTargetOptimizer


@contextmanager
def open_grid3_simulation(project_root, config_path=DEFAULT_PROJECT_CONFIG, *,
                          start_time_s=1, end_time_s=GRID3_SECONDS, history_start_time_s=None):
    """按源秒回放 3×3；历史仅供位置观测，不读取历史任务或未来数据。"""
    root, project, _ = read_project_config(project_root, config_path)
    runtime = project['runtime']
    topology = build_baseline_environment_kwargs(
        root, baseline=project['model2_baseline'], network=project['network'])['topology'].require_complete()
    parameters = communication_parameters_for_topology(
        topology, runtime['communication'], project_root=root)
    settings = load_rsu_popularity_settings(runtime)
    with grid3_episode_environment(root, topology, settings, parameters.urban, grid3_inputs(root),
                                   (start_time_s, end_time_s), history_start_time_s) as environment:
        yield environment, CommunicationModel(parameters)


def grid3_episode_environment(root, topology, settings, urban, inputs, window, history_floor=None,
                              *, prewarm_requests=False):
    """正式回合唯一环境工厂：因果位置历史、冻结任务及可选的已观测请求历史。"""
    popularity = {key: settings[key] for key in ('popularity_window_slots', 'rsu_request_association_strategy')
                  if key in settings}
    request_history = []
    source = None
    lookback = popularity.get('popularity_window_slots')
    if (prewarm_requests and history_floor is not None and lookback
            and popularity.get('rsu_request_association_strategy') == NEAREST_COVERED_RSU):
        first = max(history_floor, window[0]-lookback)
        if first < window[0]:
            with grid3_episode_environment(root, topology, popularity, urban, inputs, (first, window[0]-1)) as past:
                for _ in range(past.num_slots):
                    slot = past.step()
                    requests = request_events(slot, strategy=NEAREST_COVERED_RSU)
                    request_history.append((slot.source_time_s, Counter(
                        (e.rsu_id, e.service_type) for e in requests if e.rsu_id is not None)))
            source = 'grid3_frozen_requests'
    reader = ObservationWindowReplay(Grid3TrajectoryReplay(root, topology), *window,
                                      history_split_start_time_s=history_floor)
    tasks = open_task_source(root, start_time_s=window[0], end_time_s=window[1], inputs=inputs)
    try:
        return Model2Environment.from_sources(reader=reader, topology=topology, task_generator=None,
            frozen_task_source=tasks, source_dataset_status='grid3_frozen_tasks', urban_propagation=urban,
            request_history=request_history, request_history_source=source, **popularity)
    except BaseException:
        tasks.close()
        reader.close()
        raise


def _validated_settings(validation):
    prepared = validation.require_ready()
    if prepared['root'] != Path(__file__).resolve().parents[1]:
        raise ConfigurationError('Validated project root differs from the running simulation entry point')
    if prepared['mode'] != validation.mode:
        raise ConfigurationError('Validated mode differs from the requested execution mode')
    verify_configuration_fingerprints(prepared)
    return prepared


class IntegratedSystem:
    """统一网络与工厂；每个新回合重新创建环境、历史和控制状态。"""
    def __init__(self, validation, *, joint_trial=False, diagnostics=False, critic_initialization=None):
        if not isinstance(validation, ValidationResult):
            raise ConfigurationError('Integrated system requires a ready ValidationResult')
        if validation.mode == 'ga':
            raise ConfigurationError('Use solve_ga_snapshot for standalone validation')
        self.settings = dict(_validated_settings(validation))
        self.settings['critic_initialization'] = critic_initialization or {}
        self.mode = 'joint-trial' if joint_trial else validation.mode
        if diagnostics or joint_trial:
            self.log_profile = 'diagnostic'
        else:
            self.log_profile = 'training' if self.mode == 'train' else 'evaluation'
        p = self.settings
        if critic_initialization:
            source = critic_initialization['critic_features']['source']
            if (source['dataset_id'] != p['documents']['system']['data']['dataset_id']
                    or source['topology_id'] != p['topology_id']
                    or source['actor_sha256'] != critic_initialization['source_actor_fingerprint']
                    or source['checkpoint_sha256'] != critic_initialization['source_checkpoint_sha256']
                    or source['plan_sha256'] != p['policy_identity']['episode_plan_sha256']
                    or not source['jobs']
                    or any(p['splits'][job['split_id']]['role'] != 'train' for job in source['jobs'])):
                raise ConfigurationError('Critic statistics do not match the frozen TRAIN source')
        # 唯一正式 UAV 求解算法：GA-B + KKT（与实际任务卸载完全一致）。
        self.uav_solver_mode = 'ga_b_kkt'
        if joint_trial:
            if (validation.mode != 'train' or p['episode_plan_path'] is None or not p['jobs']
                    or p['policy_path'] is not None):
                raise ConfigurationError('Joint trial requires the frozen training plan and original fresh policy')
        if validation.mode == 'evaluate':
            policy = p['policy_networks']
            if (policy is None or p['policy_metadata'] is None
                    or policy.fingerprint() != p['policy_metadata']['policy_fingerprint']):
                raise ConfigurationError('The validated formal policy is missing or has changed')
            self.networks = deepcopy(policy)
        else:
            with torch.random.fork_rng():
                torch.manual_seed(p['documents']['cache']['torch_random_seed'])
                self.networks = CacheNetworks(p['node_ids'], p['uav_ids'], p['network'], topology_id=p['topology_id'],
                    critic_features=p['critic_initialization'].get('critic_features'))

    def new_episode(self, batch, job):
        """加载给定完整数据窗口，首槽仍使用原基准c(0)。"""
        p = self.settings
        split = p['splits'][job['split_id']]
        provenance = snapshot_provenance(p)
        window = episode_window(job, split)
        urban = p['communication'].parameters.urban
        history_floor = episode_history_floor(job, split)
        env = grid3_episode_environment(p['root'], p['topology'], p['environment_kwargs'],
                                        urban, p['grid3_inputs'], window, history_floor,
                                        prewarm_requests=self.mode in ('evaluate', 'joint-trial'))
        try:
            cache, uav = p['documents']['cache'], p['documents']['uav']
            episode_total = grid3_task_count(p['grid3_inputs'], *window)
            collector = batch.episode(env, p['sizes'], cache['training_feature_statistics_by_node'],
                p['trigger'], episode_total, cache['cache_cost']['backhaul_rate_bps'],
                p['topology'].cache_reference_times_s_by_node, communication=p['communication'],
                service_references=p['reference_provider'].service_reference_times_s)
            forward = uav['forward_evaluation']
            dataset_id = p['documents']['system']['data']['dataset_id']
            identity_context = {'dataset_id': dataset_id,
                'topology_id': p['topology_id'],
                'episode_id': episode_identity(job)}
            evaluation = ForwardEvaluationParameters(
                communication_model=p['communication'], ga_parameters=p['ga'],
                scenario_count=forward['scenario_count'],
                random_seed=forward['random_seed'], reference_provider=p['reference_provider'],
                reference_policy=p['ga_reference_policy'], ga_randomness=p['ga_randomness'],
                ga_identity_context=identity_context, snapshot_provenance=provenance)
            motion = motion_for_scene(p['motion'], env.uavs, urban)
            optimizer = UAVTargetOptimizer(motion, env.num_slots, evaluation, uav['control']['coordination_rounds'],
                                           search_strategy=uav['control'].get('search_strategy', 'full'))
            optimizer.record_diagnostics = self.log_profile == 'diagnostic'
            controller = UAVMobilityController(motion, uav['control']['load_imbalance_threshold'], env.num_slots)
            return EpisodeComponents(
                environment=env, collector=collector, controller=controller,
                predictor=RecordedPredictor(p['predictor']), optimizer=optimizer,
                communication=p['communication'], ga_parameters=p['ga'],
                reference_provider=p['reference_provider'], reference_policy=p['ga_reference_policy'],
                ga_randomness=p['ga_randomness'], ga_identity_context=identity_context,
                snapshot_provenance=provenance, monitor_episode=episode_monitoring)
        except BaseException:
            env.close()
            raise

    def make_trainer(self):
        """仅train调度显式创建原PPO训练器。"""
        p = self.settings
        if self.mode != 'train' or p['ppo'] is None:
            raise ConfigurationError('PPO trainer requires validated train mode')
        return CachePPOTrainer(self.networks, p['ppo'], p['sizes'], p['capacities'])


def snapshot_provenance(prepared):
    """从已校验输入提取稳定的快照来源。"""
    root = prepared['root']
    source = prepared['input_fingerprints']
    project = prepared['paths']['project']
    data = prepared['grid3_inputs']
    manifest = data['task_manifest']
    return {
        'configuration_path': project.relative_to(root).as_posix() if project.is_relative_to(root) else project.as_posix(),
        'configuration_sha256': source[project],
        'dataset_manifest_path': manifest.relative_to(root).as_posix(),
        'dataset_sha256': source[manifest],
        'split_manifest_sha256': source.get(prepared['manifest_path']) if prepared['mode'] != 'ga' else None,
        'task_records_sha256': data['source_files_sha256']['task_records'],
        'trajectory_path': data['trajectory'].relative_to(root).as_posix(),
        'grid3_source_sha256': data['source_files_sha256'],
        'reference_configuration': prepared['documents']['uav']['forward_evaluation']['task_reference'],
    }
