"""Assemble validated experiment settings and fresh episode components."""

from copy import deepcopy
from pathlib import Path

import torch

from core.project_configuration import ADAPTIVE_UAV_SOLVER
from core.system_configuration import (
    ConfigurationError, ValidationResult, episode_history_floor, episode_identity, episode_window,
    verify_configuration_fingerprints,
)
from experiments.episode import EpisodeComponents, RecordedPredictor
from network.urban_adaptation import motion_for_scene
from simulation.simulation_environment import Model2Environment
from training.cache_lstm_mappo import CacheNetworks
from training.cache_mappo_training import CachePPOTrainer
from training.mappo_monitoring import episode_monitoring
from uav.uav_candidate_screening import AdaptiveGreedyUAVTargetOptimizer
from uav.uav_mobility_controller import UAVMobilityController
from uav.uav_target_optimizer import ForwardEvaluationParameters, UAVTargetOptimizer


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

    def new_episode(self, batch, job, *, selection=False):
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
        prewarm_identity = request_identity if synthetic_prewarm and (selection or self.log_profile != 'training') else None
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
