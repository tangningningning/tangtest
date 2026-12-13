"""模型2系统配置、独立数据窗口及正式启动前检查。"""
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
import hashlib
import json
import math
import re
import sys

import torch

from core.parameter_initialization import build_baseline_environment_kwargs, TaskReferenceProvider
from core.project_configuration import (
    DEFAULT_PROJECT_CONFIG, ConfigurationError, calibration_basis_sha256,
    configuration_documents, file_hash, load_configuration, read_project_config, resolved_path, training_parameters_sha256,
)
from simulation.rsu_service_popularity import (VERIFIED_ASSOCIATION_ONLY, validate_popularity_window_slots,
                                    validate_rsu_request_association_strategy)
from simulation.simulation_environment import Model2Environment
from simulation.task_generation import TASK_TYPES
from network.communication_model import CommunicationModel, communication_parameters_for_topology
from optimization.offloading_inputs import GAParameters, GARandomness
from optimization.cpu_kkt import ReferenceTimePolicy
from training.cache_lstm_mappo import CacheNetworks, NetworkParameters, CACHE_TRAINING_SEMANTICS
from training.cache_mappo_training import TriggerParameters, PPOParameters, TrainingSchedule
from training.mappo_checkpoint import runtime_environment, runtime_environment_sha256, training_source_paths
from informer.informer_predictor import InformerParameters, InformerPredictor
from uav.uav_mobility_controller import MotionParameters, joint_trajectory
from preparation.prepare_task_arrivals import grid3_inputs, open_task_source
from simulation.trajectory_replay import GRID3_SECONDS, Grid3TrajectoryReplay


CALIBRATION_CANDIDATE_SCHEMA = 7


def _validate_environment_lock(path):
    """Return the verified runtime identity and the digest of the lock bytes read."""
    raw = path.read_bytes()
    lock = json.loads(raw.decode('utf-8-sig'))
    if (not isinstance(lock, dict) or type(lock.get('schema_version')) is not int
            or lock['schema_version'] != 1 or lock.get('environment') != 'adaptive_cache_mec'):
        raise ConfigurationError('Invalid adaptive_cache_mec environment lock schema')
    identity = lock.get('identity')
    if not isinstance(identity, dict):
        raise ConfigurationError('Environment lock must describe the configured environment')
    if Path(sys.prefix).name.casefold() != lock['environment']:
        raise ConfigurationError('Active Conda environment must be adaptive_cache_mec')
    environment = runtime_environment()
    return environment, runtime_environment_sha256(environment), hashlib.sha256(raw).hexdigest()


@dataclass
class ValidationResult:
    """汇总所有可识别缺项；prepared只供通过检查后的系统构造使用。"""
    mode: str
    issues: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    prepared: dict | None = None
    rsu_popularity_metadata: dict | None = None
    data_identity: dict | None = None

    @property
    def ready(self):
        return not self.issues and self.prepared is not None

    def as_dict(self):
        report = {'mode': self.mode, 'ready': self.ready,
                  'issues': self.issues, 'warnings': self.warnings,
                  'rsu_service_popularity': self.rsu_popularity_metadata, 'data_identity': self.data_identity}
        if self.mode == 'train' and self.ready:
            report['training_episodes'] = len(self.prepared['jobs'])
        return report

    def require_ready(self):
        if not self.ready:
            raise ConfigurationError('\n'.join(self.issues) or f'No validated {self.mode} configuration')
        return self.prepared


def load_policy(networks, path, statistics_id, splits, dataset_id, *, require_formal=False,
                policy_identity=None, expected_training_episodes=None):
    """严格核对策略制品的节点、网络、统计来源和训练样本标识。"""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    meta = checkpoint.get('metadata', {})
    features = networks.critic_features
    if meta.get('critic_features') != (features.metadata if features is not None else None):
        raise ConfigurationError('Policy Critic feature metadata mismatch')
    if not networks.topology_id:
        raise ConfigurationError('Policy loading requires an explicit topology identity')
    expected = {'topology_id': networks.topology_id, 'model_family': 'model2_cache_lstm_mappo_gae_v2', 'training_semantics': CACHE_TRAINING_SEMANTICS,
                'node_ids': list(networks.node_ids), 'uav_ids': list(networks.uav_ids),
                'network': vars(networks.parameters_config), 'feature_statistics_id': statistics_id,
                'trained': True, 'dataset_id': dataset_id}
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ConfigurationError('Policy checkpoint metadata mismatch')
    from training.cache_mappo_training import validate_lambda_gae
    validate_lambda_gae(meta.get('lambda_gae'))
    training = meta.get('training_split_ids')
    if not training or any(i not in splits or splits[i]['role'] != 'train' for i in training):
        raise ConfigurationError('Policy training split provenance is missing or incompatible')
    if require_formal:
        if meta.get('artifact_scope') != 'formal_final':
            raise ConfigurationError('Formal execution requires the final trained policy')
        sidecar = json.loads(path.with_name('metadata.json').read_text(encoding='utf-8-sig'))
        if (sidecar.get('checkpoint_sha256') != file_hash(path) or sidecar.get('metadata') != meta):
            raise ConfigurationError('Formal policy and its metadata sidecar do not match')
        configuration_digest = meta.get('training_configuration_sha256')
        if (not isinstance(configuration_digest, str)
                or re.fullmatch(r'[0-9a-f]{64}', configuration_digest) is None):
            raise ConfigurationError('Formal policy has no valid source configuration fingerprint')
        if not policy_identity:
            raise ConfigurationError('Formal policy checking requires the active training identity')
        environment_digest = policy_identity.get('training_environment_sha256')
        if (not isinstance(environment_digest, str)
                or re.fullmatch(r'[0-9a-f]{64}', environment_digest) is None):
            raise ConfigurationError('Formal policy checking requires a valid training environment identity')
        mismatches = [name for name, value in policy_identity.items() if name not in meta or meta[name] != value]
        if mismatches:
            raise ConfigurationError('Formal policy training identity mismatch: ' + ', '.join(mismatches))
        if (type(meta.get('completed_episodes')) is not int or meta['completed_episodes'] < 1
                or type(meta.get('ppo_updates')) is not int or meta['ppo_updates'] < 1
                or type(meta.get('batch_size')) is not int or meta['batch_size'] < 1
                or meta['ppo_updates'] > (meta['completed_episodes'] + meta['batch_size'] - 1) // meta['batch_size']):
            raise ConfigurationError('Final policy training progress is invalid')
        if (expected_training_episodes is not None
                and meta['completed_episodes'] != expected_training_episodes):
            raise ConfigurationError('Final policy does not cover the complete frozen TRAIN plan')
    networks.load_state_dict(checkpoint['state_dict'], strict=True)
    if meta.get('policy_fingerprint') != networks.fingerprint():
        raise ConfigurationError('Policy fingerprint does not match stored weights')
    return meta


def load_ga_reference_policy(forward):
    """读取显式模式字段，拒绝按T0是否缺失推断模式。"""
    values = forward.get('ga_reference_policy')
    if not isinstance(values, dict) or 'mode' not in values:
        raise ConfigurationError('uav.forward_evaluation.ga_reference_policy.mode: explicit value required')
    try:
        policy = ReferenceTimePolicy(**values)
    except TypeError as error:
        raise ConfigurationError(f'Invalid GA reference policy: {error}') from error
    if policy.issues():
        raise ConfigurationError('; '.join(policy.issues()))
    return policy


def load_ga_randomness(forward):
    """读取版本化GA随机协议，不从候选报告加载主种子。"""
    values = forward.get('ga_randomness')
    if not isinstance(values, dict) or set(values) != {'protocol', 'namespace'}:
        raise ConfigurationError('uav.forward_evaluation.ga_randomness: protocol and namespace required')
    try:
        randomness = GARandomness(**values)
    except TypeError as error:
        raise ConfigurationError(f'Invalid GA randomness: {error}') from error
    if randomness.issues():
        raise ConfigurationError('; '.join(randomness.issues()))
    return randomness


def episode_identity(job):
    """任务编号只在回合内唯一；复用现有实际快照身份规则。"""
    identity = f"{job['split_id']}:{job['task_seed']}:{job['torch_seed']}"
    window = job.get('window_time_s')
    if window is not None:
        identity = f'{identity}:{window[0]}-{window[1]}'
    floor = job.get('history_start_time_s')
    return identity if floor is None else f'{identity}:history-from-{floor}'


def episode_window(job, split):
    """完整回合可使用父分区或其中显式声明的闭区间，禁止运行中途截断。"""
    start, end = split['start_time_s'], split['end_time_s']
    values = job.get('window_time_s', [start, end])
    if (not isinstance(values, list) or len(values) != 2 or any(type(v) is not int for v in values)
        or not start <= values[0] < values[1] <= end):
        raise ConfigurationError('Episode must contain at least two complete slots inside its split')
    return tuple(values)


def episode_history_floor(job, split):
    """限制轨迹历史及合成请求预热的最早来源时刻。"""
    start, _ = episode_window(job, split)
    floor = job.get('history_start_time_s', split['start_time_s'])
    if type(floor) is not int or not split['start_time_s'] <= floor <= start:
        raise ConfigurationError('Episode history starts outside the declared split or after the episode start')
    return floor


def load_mappo_episode_plan(path, *, dataset_id, split_manifest_sha256, master_seed):
    """读入固定回合、时窗和种子清单，与封存数据划分绑定。"""
    raw = path.read_bytes()
    plan = json.loads(raw.decode('utf-8-sig'))
    if (plan.get('schema_version') != 1 or plan.get('dataset_id') != dataset_id
            or plan.get('split_manifest_sha256') != split_manifest_sha256
            or plan.get('master_seed') != master_seed):
        raise ConfigurationError('MAPPO episode plan differs from the declared dataset or training seed')
    episodes = plan.get('episodes_by_mode')
    if (not isinstance(episodes, dict) or not {'train', 'evaluate'} <= set(episodes)
            or any(not isinstance(episodes[key], list) or not episodes[key]
                   for key in ('train', 'evaluate'))):
        raise ConfigurationError('MAPPO episode plan requires train and evaluate lists')
    return {key: episodes[key] for key in ('train', 'evaluate')}, hashlib.sha256(raw).hexdigest()


def load_grid3_split_manifest(path, inputs, scene_id):
    """读取研究者声明的 MAPPO 窗口，不生成划分，不接受 DEV 或固定校准分区。"""
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (manifest.get('dataset_id') != inputs['dataset_id']
            or manifest.get('source_files_sha256') != inputs['source_files_sha256']
            or manifest.get('scene_id') != scene_id or manifest.get('sample_interval_s') != 1
            or manifest.get('coordinate_frame') != 'model2_xy_m'):
        raise ConfigurationError('MAPPO split manifest does not match frozen Grid3 inputs')
    splits = {}
    for split in manifest['splits']:
        name, role = split['id'], split['role']
        a, b = split['start_time_s'], split['end_time_s']
        if (not isinstance(name, str) or not name or name in splits or role not in ('train', 'evaluate')
                or type(a) is not int or type(b) is not int or not 1 <= a < b <= GRID3_SECONDS):
            raise ConfigurationError('Invalid Grid3 MAPPO split name, role or source seconds')
        splits[name] = split
    ordered = sorted(splits.values(), key=lambda split: split['start_time_s'])
    if any(a['end_time_s'] >= b['start_time_s'] for a, b in zip(ordered, ordered[1:])):
        raise ConfigurationError('Grid3 MAPPO split windows overlap')
    return manifest, splits, hashlib.sha256(raw).hexdigest()


def cache_statistics_windows(system, splits, protocol=None):
    """使用独立声明的训练统计窗口，兼容以训练回合为统计来源的配置。"""
    jobs = (protocol or {}).get('windows', system['execution']['episodes_by_mode'].get('train'))
    if not isinstance(jobs, list) or not jobs:
        raise ConfigurationError('MAPPO statistics require declared training windows and task seeds')
    windows = []
    for job in jobs:
        if not isinstance(job, dict) or not isinstance(job.get('split_id'), str) or job['split_id'] not in splits:
            raise ConfigurationError('MAPPO statistics may consume only the declared training splits')
        seed = job.get('task_seed')
        if type(seed) is not int or seed < 0:
            raise ConfigurationError('MAPPO statistics require an explicit nonnegative training task seed')
        start, end = episode_window(job, splits[job['split_id']])
        windows.append((job['split_id'], start, end, seed))
    if {item[0] for item in windows} != set(splits):
        raise ConfigurationError('MAPPO statistics require sampling windows spanning the declared training splits')
    # 相同窗口和任务种子的上报相同，不因 Actor 种子不同而重复计样。
    return list(dict.fromkeys(windows))


def load_task_reference_provider(forward, policy, *, require_lookahead=False):
    """正式配置必须显式选择参考策略；旧标量仅在声明统一模式时可复用。"""
    values = forward.get('task_reference')
    legacy = forward.get('reference_time_s')
    if isinstance(values, dict) and legacy is not None:
        if values != {'mode': 'uniform'}:
            raise ConfigurationError('task_reference and reference_time_s conflict')
        values = {'mode': 'uniform', 'uniform_s': legacy}
    provider = TaskReferenceProvider(values, require_lookahead=require_lookahead)
    if policy is not None and policy.raw and provider.mode != 'uniform':
        raise ConfigurationError('Raw GA mode requires the explicitly declared uniform task reference')
    return provider


def calibration_protocol(project):
    if project['runtime']['communication'].get('urban_scenario_path') is not None:
        return 'nearest_legal_static_urban_orthogonal_kkt_self_consistent_abc_v1'
    return 'nearest_legal_static_c0_orthogonal_kkt_self_consistent_abc_v2'


def calibration_communication_sha256(project):
    config = project['runtime']['communication']
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def calibration_candidate_paths(root, project_path, project, schema_version):
    """Current candidate identity is tied directly to Grid3 trajectories and tasks."""
    if schema_version != CALIBRATION_CANDIDATE_SCHEMA:
        raise ConfigurationError('Historical calibration schemas are not formal Grid3 inputs')
    inputs = grid3_inputs(root)
    paths = set(inputs['fingerprints'])
    communication = project['runtime']['communication']
    if communication.get('urban_scenario_path') is not None:
        paths.update(resolved_path(root, communication[key])
                     for key in ('urban_scenario_path', 'urban_buildings_path'))
    paths.update(root/name for name in (
        'core/project_configuration.py', 'core/system_configuration.py', 'core/parameter_initialization.py',
        'experiments/system.py', 'preparation/prepare_run_inputs.py', 'preparation/prepare_task_arrivals.py',
        'simulation/simulation_environment.py', 'simulation/trajectory_replay.py', 'simulation/cache_manager.py',
        'simulation/rsu_service_popularity.py', 'network/communication_model.py', 'network/network_topology.py',
        'network/uplink.py', 'network/urban_propagation.py', 'network/urban_adaptation.py',
        'optimization/offloading_inputs.py', 'optimization/cpu_kkt.py', 'optimization/cloud_kkt.py',
        'training/cache_lstm_mappo.py', 'uav/uav_mobility_controller.py'))
    return {path.relative_to(root).as_posix(): path for path in sorted(paths)}


def validate_calibration_candidate(root, project_path, project, topology_id, candidate):
    """Reject old calibration, mismatched physics, data, code or undeclared source windows."""
    settings = project['runtime']['reference_calibration']
    inputs = grid3_inputs(root)
    if (candidate.get('schema_version') != CALIBRATION_CANDIDATE_SCHEMA
            or candidate.get('dataset_id') != inputs['dataset_id']
            or candidate.get('dataset_id') != project['runtime']['data']['dataset_id']
            or candidate.get('topology_id') != topology_id or candidate.get('aggregation') != settings['aggregation']
            or candidate.get('protocol') != calibration_protocol(project)
            or candidate.get('calibration_basis_sha256') != calibration_basis_sha256(project)
            or candidate.get('grid3_source_sha256') != inputs['source_files_sha256']):
        raise ConfigurationError('Calibration is not a matching Grid3 candidate')
    windows = candidate['source_windows']
    if (not isinstance(windows, list) or not windows or windows != sorted(windows)
            or any(not isinstance(w, list) or len(w) != 2 or any(type(x) is not int for x in w)
                   or not 1 <= w[0] <= w[1] <= GRID3_SECONDS for w in windows)
            or any(a[1] >= b[0] for a,b in zip(windows, windows[1:]))):
        raise ConfigurationError('Calibration requires explicit disjoint source-second windows')
    split_path = resolved_path(root, project['runtime']['data']['split_manifest_path'])
    if split_path.exists():
        scene = project['network']['scenario_name']+'/'+project['model2_baseline']['traffic_name']
        _, splits, _ = load_grid3_split_manifest(split_path, inputs, scene)
        if any(max(s['start_time_s'], w[0]) <= min(s['end_time_s'], w[1])
               for s in splits.values() if s['role'] == 'evaluate' for w in windows):
            raise ConfigurationError('Calibration windows overlap independent MAPPO evaluation')
    if set(candidate['candidates']) != {'task_pooled_s', 'equal_nonempty_slot_s', 'system_vehicle_weighted_s'}:
        raise ConfigurationError('Three reference aggregations are required')
    for item in candidate['candidates'].values():
        values = item['seconds']
        if (set(values) != set(map(str, TASK_TYPES))
                or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in values.values())):
            raise ConfigurationError('All ten reference times must be finite positive seconds')
    sources = calibration_candidate_paths(root, project_path, project, CALIBRATION_CANDIDATE_SCHEMA)
    verified = {path: inputs['fingerprints'][path] if path in inputs['fingerprints'] else file_hash(path)
                for path in sources.values()}
    if candidate.get('input_fingerprints') != {key: verified[path] for key,path in sources.items()}:
        raise ConfigurationError('Calibration input bytes changed after preparation')
    return verified


def read_approved_calibration_candidate(root, project_path, project, topology_id, candidate_path, expected_sha256):
    raw = candidate_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ConfigurationError('Approved calibration candidate SHA256 does not match')
    candidate = json.loads(raw)
    verified = validate_calibration_candidate(root, project_path, project, topology_id, candidate)
    return candidate, verified


def verify_reference_artifacts(root, project_path, topology_id, *, project=None, fingerprints=None):
    if project is None:
        root, project, project_path = read_project_config(root, project_path)
    settings = project['runtime']['reference_calibration']
    if not settings.get('current_calibration_id') or not settings.get('approved_candidate_sha256'):
        raise ConfigurationError('No approved Grid3 reference calibration; legacy A1 values are invalid')
    path = resolved_path(root, settings['candidate_manifest_path'])
    candidate, verified = read_approved_calibration_candidate(
        root, project_path, project, topology_id, path, settings['approved_candidate_sha256'])
    forward = project['uav_control']['forward_evaluation']['task_reference']
    if (candidate['calibration_id'] != settings['current_calibration_id']
            or forward['mode'] != 'by_service'
            or forward['by_service_s'] != candidate['candidates'][settings['aggregation']]['seconds']):
        raise ConfigurationError('Configured service times do not match the approved Grid3 candidate')
    if fingerprints is not None:
        fingerprints.update(verified)
        fingerprints[path] = settings['approved_candidate_sha256']
    return (path,)


def _effective_configuration_sha256(prepared):
    effective = {key: prepared[key] for key in ('mode', 'documents', 'jobs')}
    return hashlib.sha256(json.dumps(effective, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def verify_configuration_fingerprints(prepared):
    """Protect the in-memory validated settings before execution."""
    if _effective_configuration_sha256(prepared) != prepared['effective_configuration_sha256']:
        raise ConfigurationError('Effective configuration or execution plan changed after validation')


def feature_statistics_provenance(statistics, *, topology_id, dataset_id, split_ids,
                                  source_hashes, collection=None):
    """构造线上校验和离线生成共用的训练统计指纹。"""
    identity = {'dataset_id': dataset_id, 'topology_id': topology_id,
                'training_split_ids': split_ids, 'source_files_sha256': source_hashes,
                'statistics_by_node': statistics}
    if collection is not None:
        identity['collection'] = collection
    encoded = json.dumps(identity, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                         allow_nan=False).encode('utf-8')
    result = {key: value for key, value in identity.items() if key != 'statistics_by_node'}
    result.update(format='cache_local_feature_statistics_v2' if collection is not None else 'cache_local_feature_statistics_v1',
                  sha256=hashlib.sha256(encoded).hexdigest())
    return result


def validate_feature_statistics(statistics, provenance, *, node_ids, topology_id,
                                dataset_id, split_ids, source_hashes, statistics_id, quality_basis=None):
    """锁定训练来源、节点集合、列形状及统计内容，训练和推理共用该映射。"""
    prefix = 'cache.training_feature_statistics_by_node'
    if not isinstance(statistics, dict) or set(statistics) != set(node_ids):
        return [f'{prefix}: exact node IDs required']
    issues = []
    for node, values in statistics.items():
        prefix_feature = 'upload' if quality_basis is not None else 'data'
        keys = (prefix_feature+'_mean',prefix_feature+'_scale','cycles_mean','cycles_scale')
        if not isinstance(values, dict) or set(values) != set(keys):
            issues.append(f'{prefix}.{node}: exact statistics keys required')
            continue
        for key in keys:
            data = values[key]
            if (not isinstance(data, list) or len(data) != 10
                or any(isinstance(x, bool) or not isinstance(x, (int, float))
                       or not math.isfinite(x) or x < 0 for x in data)):
                issues.append(f'{prefix}.{node}.{key}: invalid')
    if issues:
        return issues
    if not isinstance(provenance, dict):
        return ['MAPPO feature statistics provenance is missing']
    collection = provenance.get('collection')
    if (not isinstance(collection, dict) or collection.get('quality_basis') != quality_basis
            or provenance != feature_statistics_provenance(
                statistics, topology_id=topology_id, dataset_id=dataset_id, split_ids=split_ids,
                source_hashes=source_hashes, collection=collection)
            or provenance.get('sha256') != statistics_id):
        issues.append('MAPPO normalization statistics do not match the frozen Grid3 provenance')
    return issues


def quality_statistics_basis(communication, references):
    """记录直接决定通信代价统计的传播与归一化输入。"""
    channel = communication.parameters
    return dict(scenario=channel.urban.fingerprint,
                noise_density_w_per_hz=channel.noise_power_spectral_density_w_per_hz,
                spectral_efficiency_cap=channel.max_spectral_efficiency_bps_hz,
                reference_times_s={str(service): value for service, value in references.items()})


def load_rsu_popularity_settings(system):
    """读取正式统计配置，运行及只读验收共用。"""
    return {
        'popularity_window_slots': validate_popularity_window_slots(system.get('popularity_window_slots')),
        'rsu_request_association_strategy': validate_rsu_request_association_strategy(
            system.get('rsu_request_association_strategy', VERIFIED_ASSOCIATION_ONLY)),
    }


def required_model2_topology_issues(topology):
    """Check the network and initial cache used by the current experiment."""
    issues = []
    if len(topology.rsus) != 6:
        issues.append('topology.rsu.count: exactly 6 RSUs required')
    if len(topology.uavs) != 2:
        issues.append('topology.uav.count: exactly 2 UAVs required')
    for node in topology.rsus:
        if node.communication_radius_m != 300:
            issues.append(f'topology.{node.node_id}.coverage_radius_m: 300 m required')
        if topology.bandwidth_hz_by_node[node.node_id] != 10_000_000:
            issues.append(f'topology.{node.node_id}.bandwidth_hz: 10 MHz required')
        if {service for service, cached in topology.initial_cache_by_node[node.node_id].items() if cached} != set(range(1, 7)):
            issues.append(f'topology.{node.node_id}.initial_cache: services 1-6 required')
    for node in topology.uavs:
        if topology.bandwidth_hz_by_node[node.node_id] != 8_000_000:
            issues.append(f'topology.{node.node_id}.bandwidth_hz: 8 MHz required')
        if {service for service, cached in topology.initial_cache_by_node[node.node_id].items() if cached} != set(range(1, 6)):
            issues.append(f'topology.{node.node_id}.initial_cache: services 1-5 required')
    return issues


def validate_configuration(root, config_path=None, mode='train', *, train_episodes=None,
                           policy_checkpoint=None):
    """只检查文件、参数和几何，不推进环境，不执行GA或训练。"""
    if config_path is None:
        config_path = DEFAULT_PROJECT_CONFIG
    result = ValidationResult(mode)
    standalone = mode == 'ga'
    if mode not in ('ga', 'train', 'evaluate'):
        result.issues.append('Validation target must be ga, train or evaluate')
        return result
    if train_episodes is not None and (mode != 'train' or type(train_episodes) is not int or train_episodes < 1):
        result.issues.append('train_episodes requires train mode and a positive integer')
        return result
    if policy_checkpoint is not None and mode != 'evaluate':
        result.issues.append('policy_checkpoint requires evaluate mode')
        return result
    try:
        root = Path(root).resolve()
        if root != Path(__file__).resolve().parents[1]:
            raise ConfigurationError('Formal project root must match the checkout that supplies the running source')
        selected_path = (root / config_path).resolve()
        if selected_path != root / DEFAULT_PROJECT_CONFIG:
            raise ConfigurationError(f'Formal runtime modes only accept {DEFAULT_PROJECT_CONFIG}')
        config_hashes = {}
        root, project, project_path = read_project_config(root, config_path, fingerprints=config_hashes)
        if policy_checkpoint is not None:
            project['runtime']['policy']['checkpoint_path'] = str(policy_checkpoint)
        _, docs, paths = configuration_documents(root, project, project_path, fingerprints=config_hashes)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        result.issues.append(f'project_configuration: {error}')
        return result
    paths['environment_lock'] = root/'environment.lock.json'
    try:
        environment, environment_digest, environment_lock_sha256 = _validate_environment_lock(paths['environment_lock'])
    except (OSError, ValueError, KeyError, TypeError) as error:
        result.issues.append(f'environment.lock.json: {error}')
        return result
    config_hashes[paths['environment_lock']] = environment_lock_sha256
    training_sources = ({key: {'path': str(path), 'sha256': file_hash(path)}
                         for key, path in training_source_paths(root).items()}
                        if mode == 'train' else {})
    system, cache, uav = docs['system'], docs.get('cache', {}), docs['uav']
    experiment = docs.get('experiment')
    issues = result.issues
    popularity_settings = None
    try:
        popularity_settings = load_rsu_popularity_settings(system)
        if not standalone and popularity_settings['popularity_window_slots'] is None:
            result.warnings.append('system.popularity_window_slots: only current request counts are available')
    except ValueError as error:
        issues.append(f'system.rsu_service_popularity: {error}')

    def require(value, name):
        if value is None:
            issues.append(f'{name}: missing/null')
        return value

    def positive(value, name, zero=False):
        require(value, name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value) or (value < 0 if zero else value <= 0)):
            issues.append(f'{name}: invalid numeric value')

    def construct(cls, values, prefix, *, optional=()):
        values = values if isinstance(values, dict) else {}
        before = len(issues)
        for item in fields(cls):
            if item.name not in optional:
                require(values.get(item.name), f'{prefix}.{item.name}')
        if len(issues) != before:
            return None
        try:
            return cls(**values)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            issues.append(f'{prefix}: {error}')
            return None

    if system.get('schema_version') != 1 or system.get('default_mode') != 'validate':
        issues.append('system schema_version/default_mode must be 1/validate')
    forbidden = {'edge_compute_capacity_cycle_per_s_by_node', 'cloud'} & set(system)
    if forbidden:
        issues.append(f'system: obsolete duplicate node fields {sorted(forbidden)}; use the project network section')
    geometry_values = uav.get('geometry_and_motion', {})
    if set(geometry_values) - {'physical_source', 'flight_bounds_source', 'slot_duration_s_source'}:
        issues.append('uav.geometry_and_motion: node attributes belong only in the project network section')
    if not standalone and 'reference_times_s_by_node' in cache.get('cache_cost', {}):
        issues.append('cache.cache_cost.reference_times_s_by_node: use topology node.cache_update.reference_time_s')
    try:
        has_uavs = any(n.get('enabled') is True for n in docs['topology']['node_groups']['uav']['nodes'])
    except (KeyError, TypeError, AttributeError):
        issues.append('topology.node_groups.uav.nodes: expected an array of node objects')
        return result
    if not standalone and cache.get('training_semantics') != CACHE_TRAINING_SEMANTICS:
        issues.append('cache.training_semantics: event-GAE schema required')
    network = None if standalone else construct(NetworkParameters, cache.get('network'), 'cache.network')
    trigger = None if standalone else construct(TriggerParameters,cache.get('trigger'),'cache.trigger',
                                                optional=('supply_gap_threshold','rising_edge_only'))
    seed = cache.get('torch_random_seed')
    fresh_training = mode == 'train'
    if (fresh_training or (not standalone and seed is not None)) and (
            type(seed) is not int or not -(2**63) <= seed < 2**64):
        issues.append('cache.torch_random_seed: explicit valid Torch integer required for fresh training')
    ppo = construct(PPOParameters, cache.get('ppo'), 'cache.ppo') if mode == 'train' else None
    schedule = construct(TrainingSchedule, cache.get('training_schedule'), 'cache.training_schedule') if mode == 'train' else None
    if schedule is not None and train_episodes is not None:
        schedule = replace(schedule, max_episodes=train_episodes)
        cache['training_schedule'] = vars(schedule).copy()
    batch_size = cache.get('complete_episodes_per_batch')
    if mode == 'train' and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
        issues.append('cache.complete_episodes_per_batch: positive integer required')
    checkpoint_interval = cache.get('checkpoint_interval_episodes')
    if mode == 'train' and (type(checkpoint_interval) is not int or checkpoint_interval < 1
                            or type(batch_size) is not int or batch_size < 1
                            or checkpoint_interval % batch_size):
        issues.append('cache.checkpoint_interval_episodes: positive multiple of batch size required')
    forward = uav.get('forward_evaluation', {})
    try:
        ga_reference_policy = load_ga_reference_policy(forward)
    except (ConfigurationError, TypeError, ValueError) as error:
        ga_reference_policy = None
        issues.append(str(error))
    try:
        ga_randomness = load_ga_randomness(forward)
    except (ConfigurationError, TypeError, ValueError) as error:
        ga_randomness = None
        issues.append(str(error))
    ga = construct(GAParameters, experiment['ga_selection']['parameters'], 'experiment.ga_selection.parameters')
    if ga is not None:
        issues.extend('experiment.ga_selection.parameters: ' + issue for issue in ga.issues())
    reference_provider = None
    try:
        if experiment is not None and (forward.get('task_reference') or {}).get('mode') != 'by_service':
            raise ConfigurationError('The GA-B experiment requires the selected by_service reference mode')
        reference_provider = load_task_reference_provider(forward, ga_reference_policy,
            require_lookahead=has_uavs and not standalone)
    except (ValueError, TypeError) as error:
        issues.append(f'uav.forward_evaluation.task_reference: {error}')
    if has_uavs and not standalone:
        for name in ('scenario_count', 'random_seed'):
            v = forward.get(name)
            if isinstance(v, bool) or not isinstance(v, int) or (name == 'scenario_count' and v < 1):
                issues.append(f'uav.forward_evaluation.{name}: explicit valid integer required')
        positive(uav.get('control', {}).get('load_imbalance_threshold'), 'uav.control.load_imbalance_threshold', True)
        search_strategy = uav.get('control', {}).get('search_strategy', 'full')
        if search_strategy != 'full':
            issues.append('uav.control.search_strategy: only full is supported for formal Grid3')
        rounds = uav.get('control', {}).get('coordination_rounds')
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            issues.append('uav.control.coordination_rounds: positive integer required')
        if forward.get('scenario_count') != 3 or rounds != 2:
            issues.append('uav.forward_evaluation: formal GA-B lookahead requires the frozen three scenes and two coordination rounds')
        if mode == 'train':
            # Retained admission metadata, not a wall-clock stop rule.
            positive(forward.get('decision_compute_budget_s'),
                     'uav.forward_evaluation.decision_compute_budget_s: offline planning budget metadata')
    communication = None

    data = system.get('data', {})
    data_fields = ('dataset_id', 'usage_declaration') if standalone else ('dataset_id', 'usage_declaration', 'feature_statistics_id')
    for name in data_fields:
        if not isinstance(data.get(name), str) or not data[name].strip():
            issues.append(f'system.data.{name}: explicit nonempty string required')
    if not standalone:
        require(data.get('split_manifest_path'), 'system.data.split_manifest_path')
    if not standalone and data.get('feature_statistics_frozen') is not True:
        issues.append('system.data.feature_statistics_frozen: must be true')
    execution = system.get('execution', {})
    output_directory = None
    try:
        if not standalone:
            output_directory = resolved_path(root, execution.get('output_directory'))
        # 结果只能写入独立输出目录，不能成为输入配置或数据目录。
        protected = [root / p for p in ('data', 'config', 'cankao', 'reports')]
        if output_directory is not None and (output_directory.resolve() == root or any(output_directory.resolve().is_relative_to(p) for p in protected)):
            raise ConfigurationError('Output directory must be separate from project input directories')
    except (ValueError, TypeError) as error:
        output_directory = None
        issues.append(f'system.execution.output_directory: {error}')

    env = None
    plan_digest = None
    reference_fingerprints = {}
    prepared = {'root': root, 'mode': mode, 'documents': docs, 'paths': paths, 'network': network,
                'trigger': trigger, 'ppo': ppo, 'training_schedule': schedule, 'ga': ga,
                'reference_artifacts': (),
                'ga_reference_policy': ga_reference_policy,
                'reference_provider': reference_provider,
                'ga_randomness': ga_randomness,
                'communication': communication, 'output_directory': output_directory}
    try:
        kwargs = build_baseline_environment_kwargs(root, baseline=docs['baseline'], network=docs['topology'])
        if popularity_settings is not None:
            kwargs.update(popularity_settings)
        topology = kwargs['topology']
        issues.extend(required_model2_topology_issues(topology))
        if not standalone and network is not None:
            try:
                with torch.random.fork_rng():
                    CacheNetworks(tuple(topology.edge_index_by_id), tuple(n.node_id for n in topology.uavs),
                                  network, topology_id=topology.topology_id)
            except (ValueError, TypeError, KeyError) as error:
                issues.append(f'cache.network: {error}')
        joint_only = ('.minimum_horizontal_separation_m:', '.cache_update.reference_time_s:',
                      '.maximum_horizontal_speed_m_per_s:', '.energy.movement_j_per_meter:',
                      '.energy.reference_energy_j:')
        issues.extend('topology.' + item for item in topology.missing_parameters
                      if not standalone or not any(field in item for field in joint_only))
        node_ids = tuple(topology.edge_index_by_id)
        uav_ids = tuple(n.node_id for n in topology.uavs)
        try:
            communication = CommunicationModel(communication_parameters_for_topology(topology, system.get('communication', {}), project_root=root))
            for n in topology.edge_nodes:
                issues.extend(f'system.communication.{field}' for field in communication.parameters.missing_gain_parameters(n))
        except (ValueError, TypeError, KeyError) as error:
            issues.append(f'system.communication: {error}')
        prepared.update(topology=topology, topology_id=topology.topology_id,
                        communication=communication, node_ids=node_ids, uav_ids=uav_ids)
        try:
            prepared['reference_artifacts'] = verify_reference_artifacts(
                root, project_path, topology.topology_id, project=project, fingerprints=reference_fingerprints)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            issues.append(f'system.reference_calibration: {error}')
        inputs = grid3_inputs(root)
        result.data_identity = dict(dataset_id=inputs['dataset_id'],
                                    source_files_sha256=inputs['source_files_sha256'])
        if data['dataset_id'] != inputs['dataset_id']:
            raise ConfigurationError('Configured dataset ID does not match the frozen Grid3 inputs')
        prepared['grid3_inputs'] = inputs
        metadata_path, metadata = inputs['metadata_path'], inputs['metadata']
        trajectory_inputs = dict(inputs['fingerprints'])
        env = Model2Environment.from_sources(reader=Grid3TrajectoryReplay(root, topology),
            topology=topology, task_generator=None, frozen_task_source=open_task_source(root, inputs=inputs),
            source_dataset_status='grid3_frozen_tasks', **(popularity_settings or {}))
        if popularity_settings is not None:
            result.rsu_popularity_metadata = env.rsu_popularity_metadata
            prepared['rsu_popularity_metadata'] = result.rsu_popularity_metadata
        for n, c in env._cache_manager.snapshot(1).items():
            if c.capacity_feasible is not True or set(c.service_instances or {}) != set(range(1, 11)):
                issues.append(f'initial_cache[{n}]: binary/capacity validation failed')
        motion = MotionParameters(env.step_length_s, env.region_bounds_xy_m, topology.minimum_separation_m,
            {n.node_id: n.max_horizontal_speed_m_per_s for n in env.uavs},
            dict(topology.energy_j_per_meter_by_node), dict(topology.energy_reference_j_by_node))
        if not standalone and topology.minimum_separation_m is not None:
            try:
                pos = {n.node_id: n.position_xy_m for n in env.uavs}
                if all(motion.max_speed_by_node.values()) and not joint_trajectory(pos, pos, 2, 1, motion, None, 1)[0]:
                    issues.append('initial UAV joint geometry is infeasible')
            except (ValueError, TypeError) as error:
                issues.append(f'uav.motion: {error}')
        cost = cache.get('cache_cost', {})
        if not standalone:
            positive(cost.get('backhaul_rate_bps'), 'cache.cache_cost.backhaul_rate_bps')
        manifest_path = inputs['task_manifest']
        manifest_sha256 = trajectory_inputs[manifest_path]
        source_hashes = inputs['source_files_sha256']
        manifest = dict(dataset_id=inputs['dataset_id'], source_files_sha256=source_hashes)
        splits = {}
        if not standalone:
            manifest_path = resolved_path(root, data['split_manifest_path'])
            try:
                manifest, splits, manifest_sha256 = load_grid3_split_manifest(
                    manifest_path, inputs, uav['informer']['scene_id'])
                trajectory_inputs[manifest_path] = manifest_sha256
            except (OSError, ValueError, TypeError, KeyError) as error:
                manifest_sha256 = None
                issues.append(f'system.data.split_manifest_path: {error}')
            ids = data.get('feature_statistics_training_split_ids')
            if (not isinstance(ids, list) or not ids or len(set(ids)) != len(ids)
                    or any(i not in splits or splits[i]['role'] != 'train' for i in ids)):
                issues.append('system.data.feature_statistics_training_split_ids: explicit compatible TRAIN IDs required')
        episode_plan = None
        planned_training_episodes = None
        if not standalone:
            try:
                plan_path = resolved_path(root, execution['episode_plan_path'])
                if manifest_sha256 is None:
                    raise ConfigurationError('Cannot validate a plan without a 3×3 MAPPO split manifest')
                jobs_from_plan, plan_digest = load_mappo_episode_plan(
                    plan_path, dataset_id=data.get('dataset_id'), split_manifest_sha256=manifest_sha256,
                    master_seed=seed)
                planned_training_episodes = len(jobs_from_plan['train'])
                inline = execution.get('episodes_by_mode', {})
                if any(inline.get(key) is not None for key in ('train', 'evaluate')):
                    raise ConfigurationError('Frozen episode plan is the only source for train and evaluate jobs')
                if mode in ('train', 'evaluate'):
                    execution = dict(execution, episodes_by_mode={**inline, **jobs_from_plan})
                    episode_plan = plan_path
                trajectory_inputs[plan_path] = plan_digest
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append(f'execution.episode_plan_path: {error}')
        if not standalone:
            quality_basis = None
            if cache.get('state_feature_mode') == 'communication_quality_45':
                references = reference_provider.service_reference_times_s if reference_provider is not None else None
                if communication is None or communication.parameters.urban is None or references is None:
                    issues.append('cache.state_feature_mode: calibrated urban channel and by-service references required')
                else:
                    quality_basis = quality_statistics_basis(communication, references)
            statistics_file = cache.get('training_feature_statistics_path')
            if statistics_file is not None:
                try:
                    if any(cache.get(k) is not None for k in ('training_feature_statistics_by_node', 'training_feature_statistics_provenance')):
                        raise ConfigurationError('Choose exactly one MAPPO training statistics source')
                    statistics_path = resolved_path(root, statistics_file)
                    statistics_bytes = statistics_path.read_bytes()
                    artifact = json.loads(statistics_bytes.decode('utf-8-sig'))
                    if set(artifact) != {'statistics_by_node', 'provenance'}:
                        raise ConfigurationError('Invalid MAPPO training statistics artifact schema')
                    provenance = artifact['provenance']
                    if provenance.get('collection', {}).get('split_manifest_sha256') != manifest_sha256:
                        raise ConfigurationError('MAPPO feature statistics use a different split manifest')
                    if file_hash(statistics_path) != cache.get('training_feature_statistics_sha256'):
                        raise ConfigurationError('MAPPO feature statistics artifact digest differs from approved configuration')
                    cache['training_feature_statistics_by_node'] = artifact['statistics_by_node']
                    cache['training_feature_statistics_provenance'] = provenance
                    trajectory_inputs[statistics_path] = hashlib.sha256(statistics_bytes).hexdigest()
                except (OSError, ValueError, TypeError, KeyError) as error:
                    issues.append(f'cache.training_feature_statistics_path: {error}')
            issues.extend(validate_feature_statistics(cache.get('training_feature_statistics_by_node'),
                cache.get('training_feature_statistics_provenance'), node_ids=node_ids,
                topology_id=topology.topology_id, dataset_id=data.get('dataset_id'),
                split_ids=data.get('feature_statistics_training_split_ids'),
                source_hashes=source_hashes, statistics_id=data.get('feature_statistics_id'),
                quality_basis=quality_basis))
        jobs = execution.get('episodes_by_mode', {}).get(mode)
        if standalone:
            jobs = []
        elif not isinstance(jobs, list) or not jobs:
            issues.append(f'system.execution.episodes_by_mode.{mode}: nonempty episode list required')
            jobs = []
        else:
            if train_episodes is not None:
                if train_episodes > len(jobs):
                    issues.append(f'--train-episodes {train_episodes} exceeds the {len(jobs)} available TRAIN episodes')
                else:
                    jobs = jobs[:train_episodes]
            jobs = [dict(job) if isinstance(job, dict) else job for job in jobs]
        role = {'train': 'train', 'evaluate': 'evaluate'}.get(mode)
        identities = []
        for index, job in enumerate(jobs):
            prefix = f'execution.episodes_by_mode.{mode}[{index}]'
            split = splits.get(job.get('split_id')) if isinstance(job, dict) and isinstance(job.get('split_id'), str) else None
            if split is None or split['role'] != role:
                issues.append(f'{prefix}.split_id: incompatible role')
                continue
            try:
                window = episode_window(job, split)
                episode_history_floor(job, split)
            except ConfigurationError as error:
                issues.append(f'{prefix}.window_time_s: {error}')
                continue
            invalid_task_seed = type(job.get('task_seed')) is not int or job['task_seed'] < 0
            invalid_torch_seed = (type(job.get('torch_seed')) is not int
                                  or not -(2**63) <= job['torch_seed'] < 2**64)
            if invalid_task_seed:
                issues.append(f'{prefix}.task_seed: explicit nonnegative integer required')
            if invalid_torch_seed:
                issues.append(f'{prefix}.torch_seed: explicit valid Torch integer required')
            if invalid_task_seed or invalid_torch_seed:
                continue
            # 同一个完整区间的省略写法与显式写法使用同一身份。
            if list(window) == [split['start_time_s'], split['end_time_s']]:
                job.pop('window_time_s', None)
            identities.append(episode_identity(job))
        if len(set(identities)) != len(identities):
            issues.append('Duplicate episode split/task/torch seed combination')
        if reference_provider is not None:
            for identity in identities:
                try:
                    reference_provider.require_episode(identity)
                except ValueError as error:
                    issues.append(f'uav.forward_evaluation.task_reference: {error}')
        if mode == 'train' and schedule is not None:
            if len(jobs) > schedule.max_episodes:
                issues.append('train episode list exceeds the configured training budget')
        prepared.update(environment_kwargs=kwargs, motion=motion, metadata=metadata,
                        metadata_path=metadata_path, manifest=manifest, manifest_path=manifest_path,
                        splits=splits, jobs=jobs, episode_plan_path=episode_plan,
                        train_episodes_override=train_episodes,
                        node_ids=node_ids, uav_ids=uav_ids,
                        trajectory_inputs=trajectory_inputs,
                        sizes=dict(env.cache_service_sizes_bit), capacities={n.node_id: n.cache_capacity_bit for n in env.edge_nodes})
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        issues.append(f'environment/data: {error}')
    finally:
        if env is not None:
            env.close()

    artifact_paths, informer_hashes, predictor = {}, {}, None
    if has_uavs and not standalone:
        informer = uav.get('informer', {})
        fixed = {'history_length': 32, 'decoder_label_length': 16, 'prediction_length': 8,
                 'sample_interval_s': 1, 'variables': ['x', 'y'], 'coordinate_frame': 'model2_xy_m'}
        if any(informer.get(k) != v for k, v in fixed.items()):
            issues.append('informer fixed 32/16/8/1s/XY interface mismatch')
        architecture = construct(InformerParameters, informer.get('architecture'), 'uav.informer.architecture')
        for key in ('weights_path', 'training_statistics_path'):
            try:
                artifact_paths[key] = resolved_path(root, informer.get(key))
                if not artifact_paths[key].is_file():
                    issues.append(f'uav.informer.{key}: file not found relative to project or configured absolute path ({artifact_paths[key]})')
            except (ValueError, TypeError) as error:
                issues.append(f'uav.informer.{key}: {error}')
        if architecture is not None and len(artifact_paths) == 2 and all(p.is_file() for p in artifact_paths.values()):
            try:
                expected_scene = f'{docs["baseline"]["scenario_name"]}/{docs["baseline"]["traffic_name"]}'
                if informer.get('scene_id') != expected_scene:
                    raise ConfigurationError('Informer scene_id differs from current dataset')
                weights_path = artifact_paths['weights_path']
                artifact_paths['weights_checksum'] = weights_path.with_name(weights_path.name + '.sha256.json')
                informer_hashes = {name: file_hash(path) for name, path in artifact_paths.items()}
                predictor = InformerPredictor(architecture, artifact_paths['weights_path'], artifact_paths['training_statistics_path'], expected_scene)
                predictor.load()
                with artifact_paths['training_statistics_path'].open(encoding='utf-8-sig') as stream:
                    stats = json.load(stream)
                informer_manifest_path = resolved_path(root, informer['preparation_manifest_path'])
                raw = informer_manifest_path.read_bytes()
                preparation = json.loads(raw)
                prepared['trajectory_inputs'][informer_manifest_path] = hashlib.sha256(raw).hexdigest()
                windows = preparation['arrays']
                if ([w['role'] for w in windows] != ['train','validate','test']
                        or any(type(w[k]) is not int for w in windows for k in ('start_time_s','end_time_s'))
                        or any(not 1 <= w['start_time_s'] <= w['end_time_s'] <= GRID3_SECONDS for w in windows)
                        or any(a['end_time_s'] >= b['start_time_s'] for a,b in zip(windows,windows[1:]))):
                    raise ConfigurationError('Invalid or overlapping Informer source windows')
                arrays = {item['role']: item['sha256'] for item in windows}
                trained_arrays = predictor.metadata.get('dataset_artifacts', {})
                identity = prepared['grid3_inputs']
                if (stats.get('dataset_id') != identity['dataset_id']
                        or preparation.get('dataset_id') != identity['dataset_id']
                        or stats.get('source_files_sha256') != identity['source_files_sha256']
                        or preparation.get('source_files_sha256') != identity['source_files_sha256']
                        or stats.get('training_split_ids') != ['informer_train']
                        or stats.get('training_window') != [windows[0]['start_time_s'], windows[0]['end_time_s']]
                        or stats.get('training_array_sha256') != arrays['train']
                        or informer_hashes['training_statistics_path'] != preparation.get('statistics_sha256')
                        or set(arrays) != {'train', 'validate', 'test'}
                        or trained_arrays.get('train', {}).get('sha256') != arrays['train']
                        or predictor.metadata.get('dataset_id') != identity['dataset_id']):
                    raise ConfigurationError('Informer artifacts differ from frozen Grid3 data')
                # 独立 MAPPO 评价不能落入 Informer 的训练观测范围。
                if mode == 'evaluate':
                    train = next(item for item in preparation['arrays'] if item['role'] == 'train')
                    for job in prepared.get('jobs', ()):
                        split = prepared['splits'][job['split_id']]
                        a, b = episode_history_floor(job, split), episode_window(job, split)[1]
                        if max(a, train['start_time_s']) <= min(b, train['end_time_s']):
                            raise ConfigurationError('MAPPO evaluation overlaps Informer training source seconds')
            except Exception as error:
                issues.append(f'Informer artifacts: {error}')
    policy_identity = None
    if not standalone:
        policy_documents = dict(docs, cache={k:v for k,v in cache.items() if k != 'training_schedule'})
        policy_identity = {'grid3_source_sha256': (result.data_identity or {}).get('source_files_sha256'),
                           'policy_parameters_sha256': training_parameters_sha256(policy_documents),
                           'episode_plan_sha256': plan_digest,
                           'informer_artifact_sha256': informer_hashes,
                           'training_environment_sha256': environment_digest}
    policy_path = policy_meta = policy_networks = None
    policy_inputs = {}
    if mode == 'evaluate':
        try:
            policy_path = resolved_path(root, system.get('policy', {}).get('checkpoint_path'))
            if network is None or 'node_ids' not in prepared or 'splits' not in prepared:
                raise ConfigurationError('Policy checking requires valid network/node/split definitions')
            policy_metadata_path = policy_path.with_name('metadata.json')
            policy_inputs = {path: file_hash(path) for path in (policy_path, policy_metadata_path)}
            with torch.random.fork_rng():
                metadata = json.loads(policy_metadata_path.read_text(encoding='utf-8-sig'))['metadata']
                nets = CacheNetworks(prepared['node_ids'], prepared['uav_ids'], network, topology_id=prepared['topology_id'],
                                     critic_features=metadata.get('critic_features'))
                policy_meta = load_policy(nets, policy_path, data.get('feature_statistics_id'), prepared['splits'],
                                          data.get('dataset_id'), require_formal=True,
                                          policy_identity=policy_identity,
                                          expected_training_episodes=planned_training_episodes)
            policy_networks = nets
            selected = {j['split_id'] for j in prepared.get('jobs', []) if isinstance(j, dict) and 'split_id' in j}
            if selected & set(policy_meta['training_split_ids']):
                issues.append('Policy training and execution splits overlap')
        except Exception as error:
            issues.append(f'system.policy.checkpoint_path: {error}')
    prepared.update(predictor=predictor, policy_path=policy_path, policy_metadata=policy_meta,
                    policy_networks=policy_networks, policy_identity=policy_identity,
                    training_source_files=training_sources,
                    informer_artifact_paths=artifact_paths, runtime_environment=environment,
                    runtime_environment_sha256=environment_digest)
    result.issues = list(dict.fromkeys(issues))
    if not result.issues:
        prepared['input_fingerprints'] = {
            **config_hashes, **prepared['trajectory_inputs'], **policy_inputs,
            **{path: informer_hashes[name] for name, path in artifact_paths.items()},
            **reference_fingerprints}
        prepared['effective_configuration_sha256'] = _effective_configuration_sha256(prepared)
        result.prepared = prepared
    return result
