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
    ADAPTIVE_UAV_SOLVER, DEFAULT_PROJECT_CONFIG, ConfigurationError, calibration_basis_sha256,
    configuration_documents, file_hash, load_configuration, read_project_config, resolved_path,
)
from simulation.rsu_service_popularity import (VERIFIED_ASSOCIATION_ONLY, validate_popularity_window_slots,
                                    validate_rsu_request_association_strategy)
from simulation.simulation_environment import Model2Environment
from simulation.task_generation import TASK_TYPES
from network.communication_model import CommunicationModel, communication_parameters_for_topology
from optimization.offloading_inputs import GAParameters, GARandomness
from optimization.cpu_kkt import ReferenceTimePolicy
from training.cache_lstm_mappo import CacheNetworks, NetworkParameters, UtilityWeights, CACHE_TRAINING_SEMANTICS
from training.cache_mappo_training import TriggerParameters, PPOParameters, TrainingSchedule
from training.mappo_checkpoint import runtime_environment, runtime_environment_sha256
from informer.informer_predictor import InformerParameters, InformerPredictor
from uav.uav_mobility_controller import MotionParameters, joint_trajectory
from preparation.prepare_task_arrivals import validate_arrival_archive


CALIBRATION_CANDIDATE_SCHEMA = 6
CALIBRATION_PUBLICATION_SCHEMA = 1
CALIBRATION_PUBLICATION_CONFIG = 'publication_configuration.json'
CALIBRATION_CACHE_TRIGGER_POLICIES = ('node-service-unmet-demand',)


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

    @property
    def ready(self):
        return not self.issues and self.prepared is not None

    def as_dict(self):
        report = {'mode': self.mode, 'ready': self.ready,
                  'issues': self.issues, 'warnings': self.warnings,
                  'rsu_service_popularity': self.rsu_popularity_metadata}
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
        if meta.get('artifact_scope') not in ('formal_final', 'formal_best_dev'):
            raise ConfigurationError('Formal execution requires a final or fixed-DEV selected policy')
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
        if expected_training_episodes is not None:
            if (meta['completed_episodes'] != expected_training_episodes
                    if meta['artifact_scope'] == 'formal_final'
                    else meta['completed_episodes'] > expected_training_episodes):
                raise ConfigurationError('Policy training progress differs from the frozen TRAIN plan')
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
    if (not isinstance(episodes, dict) or not {'train', 'selection', 'evaluate'} <= set(episodes)
            or any(not isinstance(episodes[key], list) or not episodes[key]
                   for key in ('train', 'selection', 'evaluate'))):
        raise ConfigurationError('MAPPO episode plan requires train, fixed selection and evaluate lists')
    return {key: episodes[key] for key in ('train', 'selection', 'evaluate')}, hashlib.sha256(raw).hexdigest()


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


def read_calibration_threshold_source(root, settings):
    """验证历史阈值提取件及其不可变原始清单。"""
    path = resolved_path(root, settings['event_threshold_manifest_path'])
    source = json.loads(path.read_text(encoding='utf-8-sig'))
    history = resolved_path(root, source['source_manifest_path'])
    raw = history.read_bytes()
    if (source['status'] != 'historical_threshold_source'
            or hashlib.sha256(raw).hexdigest() != source['source_manifest_sha256']
            or source['event_thresholds'] != json.loads(raw)['event_thresholds']):
        raise ConfigurationError('Historical event thresholds differ from their recorded source manifest')
    return path, history, source


def calibration_protocol(project):
    if project['runtime']['communication'].get('urban_scenario_path') is not None:
        return 'nearest_legal_static_urban_orthogonal_kkt_self_consistent_abc_v1'
    return 'nearest_legal_static_c0_orthogonal_kkt_self_consistent_abc_v2'


def calibration_communication_sha256(project):
    config = project['runtime']['communication']
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def calibration_candidate_paths(root, project_path, project, schema_version):
    """返回校准计算需要的文件，保留历史制品使用的来源范围。"""
    runtime = project['runtime']
    calibration = runtime['reference_calibration']
    traffic = (root/'data/sumo'/project['network']['scenario_name']
               /'traffic'/project['model2_baseline']['traffic_name'])
    paths = {
        resolved_path(root, runtime['data']['split_manifest_path']),
        resolved_path(root, calibration['frozen_task_manifest_path']),
        traffic/'run_metadata.json', traffic/'trajectories/vehicle_trajectories_10h.csv',
        traffic/'statistics/vehicle_count_per_second.csv',
    }
    communication = runtime['communication']
    if communication.get('urban_scenario_path') is not None:
        paths.update(resolved_path(root, communication[key])
                     for key in ('urban_scenario_path', 'urban_buildings_path'))
    names = ['core/project_configuration.py', 'network/communication_model.py',
             'network/network_topology.py', 'optimization/cloud_kkt.py', 'optimization/cpu_kkt.py',
             'optimization/offloading_inputs.py',
             'preparation/prepare_run_inputs.py', 'simulation/simulation_environment.py',
             'simulation/task_generation.py', 'training/cache_lstm_mappo.py', 'uav/uav_mobility_controller.py']
    if schema_version in (1, 2):
        paths.update((project_path, resolved_path(root, project['experiment']['ga_selection']['source_path'])))
        names.extend(('模型2.pdf', 'optimization/offloading_ga.py', 'optimization/solve_snapshot.py'))
    if schema_version in (2, 3, 4, 5, CALIBRATION_CANDIDATE_SCHEMA):
        paths.add(resolved_path(root, calibration['frozen_task_records_path']))
        paths.add(traffic.parent.parent/'config/network_config.json')
        names.extend(('core/parameter_initialization.py', 'network/urban_propagation.py',
                      'network/urban_adaptation.py', 'simulation/rsu_service_popularity.py'))
    if schema_version in (4, 5, CALIBRATION_CANDIDATE_SCHEMA):
        names.extend(('simulation/trajectory_replay.py', 'simulation/cache_manager.py'))
    if schema_version == CALIBRATION_CANDIDATE_SCHEMA:
        names.append('training/cache_mappo_training.py')
    if schema_version == 2:
        names.extend(('core/system_configuration.py', 'simulation/request_prewarm.py'))
    paths.update(root/name for name in names)
    return {(p.relative_to(root) if p.is_relative_to(root) else p).as_posix(): p for p in sorted(paths)}


def validate_calibration_candidate(root, project_path, project, topology_id, candidate):
    """Check the selected calibration's actual values and research context."""
    version = candidate.get('schema_version')
    if (type(version) is not int or version not in (1, 2, 3, 4, 5, CALIBRATION_CANDIDATE_SCHEMA)
            or not isinstance(candidate.get('calibration_id'), str) or not candidate['calibration_id'].strip()):
        raise ConfigurationError('Invalid reference calibration candidate schema or ID')
    settings = project['runtime']['reference_calibration']
    if (candidate.get('dataset_id') != project['runtime']['data']['dataset_id']
            or candidate.get('topology_id') != topology_id
            or candidate.get('aggregation') != settings['aggregation']):
        raise ConfigurationError('Calibration dataset, topology or aggregation differs from the current configuration')
    candidates = candidate['candidates']
    if set(candidates) != {'task_pooled_s', 'equal_nonempty_slot_s', 'system_vehicle_weighted_s'}:
        raise ConfigurationError('Calibration candidate must contain all three reference aggregations')
    for result in candidates.values():
        values = result['seconds']
        if (set(values) != set(map(str, TASK_TYPES))
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in values.values())):
            raise ConfigurationError('Calibration requires positive reference times for all services')
    thresholds = candidate['event_thresholds']
    trigger = project['cache_mappo']['trigger']
    if trigger.get('granularity') == 'node_service':
        if (version != CALIBRATION_CANDIDATE_SCHEMA
                or thresholds.get('cache_trigger_strategy') != 'node_service_unmet_demand_ema_v1'
                or thresholds.get('unmet_demand_threshold') != 0.0
                or thresholds.get('rising_edge_only') is not False
                or trigger.get('strategy') != thresholds['cache_trigger_strategy']):
            raise ConfigurationError('Calibration has an unsupported node-service cache trigger')
    elif version == CALIBRATION_CANDIDATE_SCHEMA:
        raise ConfigurationError('Calibration trigger granularity differs from the active configuration')
    if thresholds.get('ema_delta') != trigger.get('ema_delta'):
        raise ConfigurationError('Calibration EMA differs from the active configuration')
    load = thresholds.get('load_imbalance_threshold', {}).get('value')
    if type(load) not in (int, float) or not math.isfinite(load) or load < 0:
        raise ConfigurationError('Calibration requires a finite UAV load threshold')
    return {resolved_path(root, name): digest
            for name, digest in candidate.get('input_fingerprints', {}).items()
            if isinstance(name, str) and isinstance(digest, str)}


def read_approved_calibration_candidate(root, project_path, project, topology_id, candidate_path, expected_sha256):
    """把审批摘要绑定到实际候选字节，并核对生成时的计算来源。"""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256):
        raise ConfigurationError('An approved candidate SHA256 is required')
    raw = candidate_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ConfigurationError('Approved calibration candidate SHA256 does not match its file')
    candidate = json.loads(raw.decode('utf-8-sig'))
    if candidate.get('schema_version') != CALIBRATION_CANDIDATE_SCHEMA:
        raise ConfigurationError('Urban publication requires a current scoped calibration candidate')
    hashes = validate_calibration_candidate(root, project_path, project, topology_id, candidate)
    return candidate, {**hashes, candidate_path: digest}


def calibration_service_hit_values(event, *, require_complete=False):
    entries = event.get('service_hit_thresholds')
    if (event.get('cache_trigger_granularity') != 'node_service'
            or not isinstance(entries, dict) or set(entries) != set(map(str, TASK_TYPES))):
        raise ConfigurationError('Calibration must report the node-service hit percentile for every service')
    values = {}
    for service, entry in entries.items():
        samples = entry.get('samples')
        value = entry.get('value')
        if type(samples) is not int or samples < 0 or entry.get('quantile') != .25 or entry.get('method') != 'linear':
            raise ConfigurationError(f'Service {service} has invalid threshold sample provenance')
        if (samples < 2 and value is None and entry.get('status') == 'insufficient_samples'
                and not require_complete):
            continue
        if (samples < 2 or entry.get('status') != 'calibrated'
                or any(type(x) not in (int, float) or not math.isfinite(x)
                       for x in (value, entry.get('minimum'), entry.get('maximum')))
                or not 0 <= entry['minimum'] <= value <= entry['maximum'] <= 1):
            raise ConfigurationError(f'Service {service} has no valid calibrated node-service threshold')
        values[service] = value
    return values


def approved_calibration_trigger(candidate, policy):
    """明确选择部署策略，候选中的超限统计仅作为审批依据。"""
    if policy not in CALIBRATION_CACHE_TRIGGER_POLICIES:
        raise ConfigurationError('An explicit approved cache trigger policy is required')
    event = candidate['event_thresholds']
    trigger = dict(ema_delta=event['ema_delta'], granularity='node_service',
                   strategy=event['cache_trigger_strategy'], supply_gap_threshold=None,
                   rising_edge_only=event['rising_edge_only'])
    TriggerParameters(**trigger)
    if event['load_imbalance_threshold']['value'] < 0:
        raise ConfigurationError('Approved UAV load imbalance threshold must be nonnegative')
    return trigger


def _verify_approved_publication(root, project_path, project, topology_id, manifest, task, published, artifact_hashes):
    approval = manifest['approval']
    candidate_path = resolved_path(root, approval['candidate_path'])
    candidate, verified = read_approved_calibration_candidate(
        root, project_path, project, topology_id, candidate_path, approval['candidate_sha256'])
    settings = project['runtime']['reference_calibration']
    task_source = resolved_path(root, settings['frozen_task_manifest_path'])
    records = resolved_path(root, settings['frozen_task_records_path'])
    split = resolved_path(root, project['runtime']['data']['split_manifest_path'])
    if (approval['candidate_id'] != candidate['calibration_id']
            or manifest['input_fingerprints'] != candidate['input_fingerprints']
            or manifest['aggregation_results'] != candidate['candidates']
            or manifest['event_thresholds'] != candidate['event_thresholds']
            or task['source_task_manifest_sha256'] != verified[task_source]
            or task['canonical_task_batch_sha256'] != verified[records]
            or task['split_manifest_sha256'] != verified[split]):
        raise ConfigurationError('Formal calibration differs from the approved candidate or frozen task identity')
    approved = approved_calibration_trigger(candidate, approval['cache_trigger_policy'])
    for configuration in (project, published):
        trigger = configuration['cache_mappo']['trigger']
        if (any(trigger.get(key) != value for key, value in approved.items())
                or trigger.get('rising_edge_only') is not approved['rising_edge_only']):
            raise ConfigurationError('Cache trigger configuration differs from the approved policy')
    published_uav = published['uav_control']
    if (published_uav['forward_evaluation']['task_reference']['by_service_s']
            != candidate['candidates'][candidate['aggregation']]['seconds']
            or published_uav['control']['load_imbalance_threshold'] != candidate['event_thresholds']['load_imbalance_threshold']['value']):
        raise ConfigurationError('Publication configuration differs from the approved reference or UAV threshold')
    artifact_hashes.update(verified)


def verify_reference_artifacts(root, project_path, topology_id, *, project=None, fingerprints=None):
    """Read the calibration selected directly by the formal configuration."""
    if project is None:
        root, project, project_path = read_project_config(root, project_path)
    settings = project['runtime']['reference_calibration']
    candidate_path = resolved_path(root, settings['candidate_manifest_path'])
    raw = candidate_path.read_bytes()
    candidate = json.loads(raw.decode('utf-8-sig'))
    if candidate.get('calibration_id') != settings.get('current_calibration_id'):
        raise ConfigurationError('Current calibration ID differs from the selected file')
    validate_calibration_candidate(root, project_path, project, topology_id, candidate)
    values = candidate['candidates'][settings['aggregation']]['seconds']
    forward = project['uav_control']['forward_evaluation']['task_reference']
    if forward.get('mode') != 'by_service' or forward.get('by_service_s') != values:
        raise ConfigurationError('Current service reference times differ from the selected calibration')
    trigger = project['cache_mappo']['trigger']
    event = candidate['event_thresholds']
    if (trigger.get('granularity') != 'node_service'
            or trigger.get('strategy') != 'node_service_unmet_demand_ema_v1'
            or trigger.get('ema_delta') != 0.8
            or trigger.get('rising_edge_only') is not False
            or trigger.get('supply_gap_threshold') is not None
            or project['uav_control']['control']['load_imbalance_threshold']
               != event['load_imbalance_threshold']['value']):
        raise ConfigurationError('Current trigger or UAV threshold differs from the selected calibration')
    if fingerprints is not None:
        fingerprints[candidate_path] = hashlib.sha256(raw).hexdigest()
    return (candidate_path,)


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
    synthetic = system.get('synthetic_request_prewarm', False)
    if type(synthetic) is not bool or (synthetic and (system.get('popularity_window_slots') != 120
            or system.get('rsu_request_association_strategy') != 'nearest_covered_rsu'
            or not system.get('execution', {}).get('episode_plan_path'))):
        raise ConfigurationError('合成预热要求120秒窗口、最近覆盖RSU归属及冻结回合清单')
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


def validate_configuration(root, config_path=None, mode='run', *, train_episodes=None,
                           policy_checkpoint=None):
    """只检查文件、参数和几何，不推进环境，不执行GA或训练。"""
    if config_path is None:
        config_path = DEFAULT_PROJECT_CONFIG
    result = ValidationResult(mode)
    standalone = mode == 'ga'
    if mode not in ('ga', 'run', 'train', 'evaluate'):
        result.issues.append('Validation target must be ga, run, train or evaluate')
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
        if (root / config_path).resolve() != root / DEFAULT_PROJECT_CONFIG:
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
    training_sources = {}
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
    weights = construct(UtilityWeights, cache.get('utility'), 'cache.utility')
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
    selection_interval = cache.get('selection_interval_episodes')
    if mode == 'train' and (type(selection_interval) is not int or selection_interval < 1
                            or type(checkpoint_interval) is not int or checkpoint_interval < 1
                            or selection_interval % checkpoint_interval):
        issues.append('cache.selection_interval_episodes: positive multiple of checkpoint interval required')
    forward = uav.get('forward_evaluation', {})
    for key in ('solver_mode', 'joint_trial_solver_mode'):
        value = forward.get(key)
        if value not in ('full_ga', ADAPTIVE_UAV_SOLVER):
            issues.append(f'uav.forward_evaluation.{key}: choose full_ga or {ADAPTIVE_UAV_SOLVER}')
    if mode == 'train' and has_uavs and forward.get('solver_mode') != ADAPTIVE_UAV_SOLVER:
        issues.append(f'Formal training with UAVs requires {ADAPTIVE_UAV_SOLVER}')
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
        rounds = uav.get('control', {}).get('coordination_rounds')
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
            issues.append('uav.control.coordination_rounds: positive integer required')
        if ADAPTIVE_UAV_SOLVER in (forward.get('solver_mode'), forward.get('joint_trial_solver_mode')):
            if forward.get('scenario_count') != 3 or rounds != 2:
                issues.append(f'{ADAPTIVE_UAV_SOLVER} requires the frozen three scenes and two coordination rounds')
    communication = None

    data = system.get('data', {})
    data_fields = ('dataset_id', 'usage_declaration') if standalone else ('dataset_id', 'usage_declaration', 'feature_statistics_id')
    for name in data_fields:
        if not isinstance(data.get(name), str) or not data[name].strip():
            issues.append(f'system.data.{name}: explicit nonempty string required')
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
                'trigger': trigger, 'weights': weights, 'ppo': ppo, 'training_schedule': schedule, 'ga': ga,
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
        scenario = root/'data'/'sumo'/kwargs['scenario_name']
        scenario_network = scenario/'config'/'network_config.json'
        traffic = scenario/'traffic'/kwargs['traffic_name']
        metadata_path = traffic/'run_metadata.json'
        metadata_bytes = metadata_path.read_bytes()
        metadata = json.loads(metadata_bytes)
        trajectory_inputs = {metadata_path: hashlib.sha256(metadata_bytes).hexdigest()}
        env = Model2Environment.from_project(root, seed=0, **kwargs)
        if popularity_settings is not None:
            result.rsu_popularity_metadata = env.rsu_popularity_metadata
            prepared['rsu_popularity_metadata'] = result.rsu_popularity_metadata
        if env.source_dataset_status != 'formal_ready':
            result.warnings.append(f'Source dataset remains {env.source_dataset_status}; usage declaration does not constitute formal traffic acceptance')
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
        manifest_path = resolved_path(root, data.get('split_manifest_path'))
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        trajectory_inputs[manifest_path] = manifest_sha256
        if manifest.get('dataset_id') != data.get('dataset_id'):
            issues.append('split manifest dataset ID mismatch')
        source_hashes = manifest.get('source_files_sha256', {})
        if not standalone or data.get('frozen_bundle_manifest_path') is not None:
            bundle_path = resolved_path(root, data['frozen_bundle_manifest_path'])
            bundle_bytes = bundle_path.read_bytes()
            bundle = json.loads(bundle_bytes)
            if bundle['dataset_id'] != data['dataset_id']:
                issues.append('data.frozen_bundle_manifest_path: dataset ID differs')
            trajectory_inputs[bundle_path] = hashlib.sha256(bundle_bytes).hexdigest()
        for name, relative in (('trajectory', 'trajectories/vehicle_trajectories_10h.csv'),
                               ('vehicle_count', 'statistics/vehicle_count_per_second.csv')):
            if not (traffic/relative).is_file():
                issues.append(f'data source file missing: {name}')
        splits = {}
        for split in manifest.get('splits', []):
            name = split['id']; a, b = split['start_time_s'], split['end_time_s']
            if (name in splits or split['role'] not in ('train', 'evaluate', 'calibration', 'initialization', 'development')
                or isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int)
                or not metadata['observation_time_start_s'] <= a < b <= metadata['observation_time_end_s']):
                issues.append(f'data.split_manifest.{name}: invalid bounds/role/ID')
            splits[name] = split
        for i, a in enumerate(splits.values()):
            for b in list(splits.values())[i+1:]:
                if max(a['start_time_s'], b['start_time_s']) <= min(a['end_time_s'], b['end_time_s']):
                    issues.append(f'data split overlap: {a["id"]}/{b["id"]}')
        split_requirements = () if standalone else (
            ('feature_statistics_training_split_ids', 'train'), ('informer_training_split_ids', 'train'),
            ('reference_time_calibration_split_ids', 'calibration'))
        for key, role in split_requirements:
            ids = data.get(key)
            if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or any(i not in splits or splits[i]['role'] != role for i in ids):
                issues.append(f'system.data.{key}: explicit compatible split IDs required')
        episode_plan = None
        planned_training_episodes = None
        if not standalone:
            try:
                plan_path = resolved_path(root, execution['episode_plan_path'])
                jobs_from_plan, plan_digest = load_mappo_episode_plan(
                    plan_path, dataset_id=data.get('dataset_id'), split_manifest_sha256=manifest_sha256,
                    master_seed=seed)
                planned_training_episodes = len(jobs_from_plan['train'])
                inline = execution.get('episodes_by_mode', {})
                if any(inline.get(key) is not None for key in ('train', 'selection', 'evaluate')):
                    raise ConfigurationError('Frozen episode plan is the only source for train, selection and evaluate jobs')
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
        role = {'train': 'train', 'evaluate': 'evaluate', 'run': 'development'}.get(mode)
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
            if mode == 'run' and experiment is not None:
                arrival = experiment['task_arrivals']
                if job['split_id'] != arrival['split_id'] or job['task_seed'] != arrival['task_seed']:
                    issues.append(f'{prefix}: development run must use the registered frozen split and task seed')
                elif window[0] != split['start_time_s']:
                    issues.append(f'{prefix}.window_time_s: frozen replay must start at the registered first slot')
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
        selection_jobs = jobs_from_plan['selection'] if mode == 'train' and episode_plan is not None else []
        if mode == 'train':
            for index, job in enumerate(selection_jobs):
                split = splits.get(job.get('split_id')) if isinstance(job, dict) else None
                if split is None or split['role'] != 'development':
                    issues.append(f'episode_plan.selection[{index}]: development split required')
                    continue
                try:
                    episode_window(job, split)
                    episode_history_floor(job, split)
                except ConfigurationError as error:
                    issues.append(f'episode_plan.selection[{index}]: {error}')
                if type(job.get('task_seed')) is not int or type(job.get('torch_seed')) is not int:
                    issues.append(f'episode_plan.selection[{index}]: fixed task and Torch seeds required')
            if {job.get('split_id') for job in selection_jobs if isinstance(job, dict)} & {
                    job.get('split_id') for job in jobs if isinstance(job, dict)}:
                issues.append('Fixed DEV selection and TRAIN splits overlap')
        prepared.update(environment_kwargs=kwargs, motion=motion, metadata=metadata,
                        metadata_path=metadata_path, manifest=manifest, manifest_path=manifest_path,
                        splits=splits, jobs=jobs, selection_jobs=selection_jobs, episode_plan_path=episode_plan,
                        train_episodes_override=train_episodes,
                        node_ids=node_ids, uav_ids=uav_ids,
                        trajectory_inputs=trajectory_inputs,
                        sizes=dict(env.cache_service_sizes_bit), capacities={n.node_id: n.cache_capacity_bit for n in env.edge_nodes})
        if experiment is not None and mode in ('ga', 'run'):
            try:
                archive, fingerprints = validate_arrival_archive(
                    root, experiment['task_arrivals'], manifest, manifest_path, docs['baseline'], topology)
                if archive['manifest']['ga_randomness'] != forward.get('ga_randomness'):
                    raise ConfigurationError('GA randomness protocol differs from the frozen arrival experiment')
                prepared['task_arrival_archive'] = archive
                prepared['trajectory_inputs'].update(fingerprints)
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append(f'experiment.task_arrivals: {error}')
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
                preparation = prepared.get('manifest', {}).get('informer_preparation', {})
                arrays = {item['role']: item['sha256'] for item in preparation.get('arrays', [])
                          if item['role'] in ('train', 'development')}
                trained_arrays = predictor.metadata.get('dataset_artifacts', {})
                review = informer.get('training', {}).get('sample_selection_review')
                if review is not None and predictor.metadata.get('sample_selection_review') != review:
                    issues.append('Informer checkpoint does not match the approved sample selection review')
                declared_development = [item['split_id'] for item in preparation.get('arrays', [])
                                        if item['role'] == 'development']
                if (stats.get('training_split_ids') != data.get('informer_training_split_ids')
                    or stats.get('dataset_id') != data.get('dataset_id')
                    or stats.get('source_files_sha256') != prepared['manifest']['source_files_sha256']
                    or informer_hashes['training_statistics_path'] != preparation.get('statistics_sha256')
                    or set(arrays) != {'train', 'development'}
                    or predictor.metadata.get('development_split_ids') != declared_development
                    or {role: item['sha256'] for role, item in trained_arrays.items()} != arrays):
                    issues.append('Informer artifacts differ from frozen data and split manifest')
                if mode == 'evaluate':
                    evaluated = {j['split_id'] for j in prepared.get('jobs', []) if isinstance(j, dict) and 'split_id' in j}
                    informer_used = set(stats['training_split_ids']) | set(declared_development)
                    if evaluated & informer_used:
                        issues.append('Informer fitting/model-selection and evaluation splits overlap')
            except Exception as error:
                issues.append(f'Informer artifacts: {error}')
    policy_identity = None
    if not standalone:
        policy_identity = {'episode_plan_sha256': plan_digest,
                           'informer_artifact_sha256': informer_hashes,
                           'training_environment_sha256': environment_digest}
    policy_path = policy_meta = policy_networks = None
    policy_inputs = {}
    if mode in ('run', 'evaluate'):
        try:
            policy_path = resolved_path(root, system.get('policy', {}).get('checkpoint_path'))
            if network is None or 'node_ids' not in prepared or 'splits' not in prepared:
                raise ConfigurationError('Policy checking requires valid network/node/split definitions')
            policy_metadata_path = policy_path.with_name('metadata.json')
            policy_inputs = {path: file_hash(path) for path in (policy_path, policy_metadata_path)}
            with torch.random.fork_rng():
                nets = CacheNetworks(prepared['node_ids'], prepared['uav_ids'], network, topology_id=prepared['topology_id'])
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
