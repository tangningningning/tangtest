"""Assemble validated experiment settings and fresh episode components."""

import csv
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
from preparation.prepare_task_arrivals import open_task_source
from simulation.trajectory_replay import GRID3_SECONDS, Grid3TrajectoryReplay, ObservationWindowReplay
from simulation.simulation_environment import Model2Environment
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
    reader = Grid3TrajectoryReplay(root, topology)
    if (start_time_s, end_time_s, history_start_time_s) != (1, GRID3_SECONDS, None):
        reader = ObservationWindowReplay(reader, start_time_s, end_time_s,
                                         history_split_start_time_s=history_start_time_s)
    tasks = open_task_source(root, start_time_s=start_time_s, end_time_s=end_time_s)
    with Model2Environment.from_sources(
        reader=reader, topology=topology, task_generator=None, frozen_task_source=tasks,
        source_dataset_status='grid3_frozen_tasks', urban_propagation=parameters.urban, **settings,
    ) as environment:
        yield environment, CommunicationModel(parameters)


def _validated_settings(validation):
    prepared = validation.require_ready()
    if prepared['root'] != Path(__file__).resolve().parents[1]:
        raise ConfigurationError('Validated project root differs from the running simulation entry point')
    if prepared['mode'] != validation.mode:
        raise ConfigurationError('Validated mode differs from the requested execution mode')
    verify_configuration_fingerprints(prepared)
    return prepared


def _episode_task_total(counts_path, window):
    """回合开始前固定的任务总数：冻结轨迹逐秒活动车辆数在窗口内求和。"""
    counts = {}
    with open(counts_path, encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            t = int(row['time'])
            if window[0] <= t <= window[1]:
                if t in counts:
                    raise ConfigurationError('Duplicate frozen vehicle-count slot')
                counts[t] = int(row['active_vehicle_count'])
    if set(counts) != set(range(window[0], window[1]+1)):
        raise ConfigurationError('Frozen vehicle counts do not cover the complete episode window')
    total = sum(counts.values())
    if total < 1:
        raise ConfigurationError('Episode task total from frozen vehicle counts must be positive')
    return total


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
        system = p['documents']['system']
        request_identity = (system['data']['dataset_id'],job['split_id'],job['task_seed'],episode_identity(job))
        synthetic_prewarm = system.get('synthetic_request_prewarm')
        prewarm_identity = request_identity if synthetic_prewarm and self.log_profile != 'training' else None
        history_split_start = (episode_history_floor(job, split)
                               if p['episode_plan_path'] is not None or synthetic_prewarm else None)
        env = Model2Environment.from_project(p['root'], seed=job['task_seed'],
            observation_window_time_s=window, frozen_task_source=None,
            history_split_start_time_s=history_split_start,
            urban_propagation=urban, request_prewarm_identity=prewarm_identity,
            **deepcopy(p['environment_kwargs']))
        try:
            cache, uav = p['documents']['cache'], p['documents']['uav']
            episode_total = _episode_task_total(p['vehicle_counts_path'], window)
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
