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
    training_parameters_sha256,
)
from simulation.rsu_service_popularity import (VERIFIED_ASSOCIATION_ONLY, validate_popularity_window_slots,
                                    validate_rsu_request_association_strategy)
from simulation.simulation_environment import Model2Environment
from simulation.trajectory_replay import HISTORY_WINDOW_SAMPLES
from simulation.task_generation import TASK_TYPES
from network.communication_model import CommunicationModel, communication_parameters_for_topology
from optimization.offloading_inputs import GAParameters, GARandomness
from optimization.cpu_kkt import ReferenceTimePolicy
from training.cache_lstm_mappo import CacheNetworks, NetworkParameters, UtilityWeights, CACHE_TRAINING_SEMANTICS
from training.cache_mappo_training import TriggerParameters, PPOParameters, TrainingSchedule
from training.mappo_checkpoint import runtime_environment, runtime_environment_sha256, training_source_paths
from informer.informer_predictor import InformerParameters, InformerPredictor
from uav.uav_mobility_controller import MotionParameters, joint_trajectory
from preparation.prepare_task_arrivals import validate_arrival_archive


CALIBRATION_CANDIDATE_SCHEMA = 4
CALIBRATION_PUBLICATION_SCHEMA = 1
CALIBRATION_PUBLICATION_CONFIG = 'publication_configuration.json'
CALIBRATION_CACHE_TRIGGER_POLICIES = ('hit-level', 'hit-or-gap-rising-edge')


def _validate_environment_lock(path):
    """Return the verified runtime identity and the digest of the lock bytes read."""
    raw = path.read_bytes()
    lock = json.loads(raw.decode('utf-8-sig'))
    if (not isinstance(lock, dict) or type(lock.get('schema_version')) is not int
            or lock['schema_version'] != 1 or lock.get('environment') != 'adaptive_cache_mec'):
        raise ConfigurationError('Invalid adaptive_cache_mec environment lock schema')
    identity = lock.get('identity')
    digest = lock.get('identity_sha256')
    if not isinstance(identity, dict) or runtime_environment_sha256(identity) != digest:
        raise ConfigurationError('Environment lock identity SHA256 does not match its contents')
    if Path(sys.prefix).name.casefold() != lock['environment']:
        raise ConfigurationError('Active Conda environment must be adaptive_cache_mec')
    environment = runtime_environment()
    if runtime_environment_sha256(environment) != digest:
        raise ConfigurationError('Active Python/Conda packages differ from environment.lock.json')
    return environment, digest, hashlib.sha256(raw).hexdigest()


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
            report['selection_episodes'] = len(self.prepared['selection_jobs'])
        return report

    def require_ready(self):
        if not self.ready:
            raise ConfigurationError('\n'.join(self.issues) or f'No validated {self.mode} configuration')
        return self.prepared


def load_policy(networks, path, statistics_id, splits, dataset_id, *, require_formal=False, policy_identity=None):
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
        if meta.get('artifact_scope') != 'formal_selected':
            raise ConfigurationError('Formal execution requires a policy published after training and selection')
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
        selection = meta.get('selection', {}).get('split_ids')
        if not selection or any(i not in splits or splits[i]['role'] != 'development' for i in selection):
            raise ConfigurationError('Formal policy must be selected with development episodes only')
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


def verify_run_selection_isolation(run_jobs, selection_jobs, splits, system):
    """核对实际经验窗口以及选模可读的轨迹和合成需求历史。"""
    history = HISTORY_WINDOW_SAMPLES - 1
    if system.get('synthetic_request_prewarm'):
        history = max(history, system['popularity_window_slots'])
    for run in run_jobs or ():
        run_start, run_end = episode_window(run, splits[run['split_id']])
        run_start = max(episode_history_floor(run, splits[run['split_id']]), run_start - history)
        for selection in selection_jobs:
            split = splits[selection['split_id']]
            start, end = episode_window(selection, split)
            first_observed = max(episode_history_floor(selection, split), start - history)
            if max(run_start, first_observed) <= min(run_end, end):
                raise ConfigurationError('Development replay overlaps model-selection observations or history')


def load_mappo_episode_plan(path, *, dataset_id, split_manifest_sha256, master_seed):
    """读入固定回合、时窗和种子清单，与封存数据划分绑定。"""
    raw = path.read_bytes()
    plan = json.loads(raw.decode('utf-8-sig'))
    if (plan.get('schema_version') != 1 or plan.get('dataset_id') != dataset_id
            or plan.get('split_manifest_sha256') != split_manifest_sha256
            or plan.get('master_seed') != master_seed):
        raise ConfigurationError('MAPPO episode plan differs from the declared split manifest or training seed')
    episodes = plan.get('episodes_by_mode')
    if (not isinstance(episodes, dict) or set(episodes) != {'train', 'selection', 'evaluate'}
            or any(not isinstance(jobs, list) or not jobs for jobs in episodes.values())):
        raise ConfigurationError('MAPPO episode plan requires train, selection and evaluate lists')
    return episodes, hashlib.sha256(raw).hexdigest()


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
    if schema_version in (2, 3, CALIBRATION_CANDIDATE_SCHEMA):
        paths.add(resolved_path(root, calibration['frozen_task_records_path']))
        paths.add(traffic.parent.parent/'config/network_config.json')
        names.extend(('core/parameter_initialization.py', 'network/urban_propagation.py',
                      'network/urban_adaptation.py', 'simulation/rsu_service_popularity.py'))
    if schema_version == CALIBRATION_CANDIDATE_SCHEMA:
        names.extend(('simulation/trajectory_replay.py', 'simulation/cache_manager.py'))
    if schema_version == 2:
        names.extend(('core/system_configuration.py', 'simulation/request_prewarm.py'))
    paths.update(root/name for name in names)
    return {(p.relative_to(root) if p.is_relative_to(root) else p).as_posix(): p for p in sorted(paths)}


def validate_calibration_candidate(root, project_path, project, topology_id, candidate):
    """核对当前计算来源，同时保留旧候选的原始登记口径。"""
    version = candidate.get('schema_version')
    if (type(version) is not int or version not in (1, 2, 3, CALIBRATION_CANDIDATE_SCHEMA)
            or candidate.get('status') != 'candidate_only_approval_required'
            or candidate.get('formal_reference_frozen') is not False
            or not isinstance(candidate.get('calibration_id'), str) or not candidate['calibration_id'].strip()):
        raise ConfigurationError('Invalid reference calibration candidate schema or status')
    settings = project['runtime']['reference_calibration']
    expected_paths = calibration_candidate_paths(root, project_path, project, version)
    recorded = candidate['input_fingerprints']
    if not isinstance(recorded, dict):
        raise ConfigurationError('Calibration candidate input_fingerprints must be an object')
    differences = []
    checks = [(name, path, recorded.get(name, '<unrecorded>')) for name, path in expected_paths.items()]
    task_path = resolved_path(root, settings['frozen_task_manifest_path'])
    records_path = resolved_path(root, settings['frozen_task_records_path'])
    if version == 1:
        checks.append((settings['frozen_task_records_path'], records_path,
                       candidate.get('frozen_task_records_sha256', '<unrecorded>')))
    hashes = {}
    task_bytes = None
    for name, path, expected in checks:
        if path not in hashes:
            if not path.is_file():
                hashes[path] = '<missing>'
            elif path == task_path:
                task_bytes = path.read_bytes()
                hashes[path] = hashlib.sha256(task_bytes).hexdigest()
            else:
                hashes[path] = file_hash(path)
        actual = hashes[path]
        if expected != actual or actual == '<missing>':
            differences.append(f'{name} (expected SHA256 {expected}, actual {actual})')
    differences.extend(f'{name} (unexpected registered path, SHA256 {recorded[name]})'
                       for name in sorted(recorded.keys() - expected_paths.keys()))
    if differences:
        raise ConfigurationError('Calibration candidate input fingerprints differ: ' + ', '.join(differences))

    task = json.loads(task_bytes)
    identity = candidate['current_inputs']
    records_hash = hashes[records_path]
    calibration_task = candidate['calibration_task_manifest']
    if (candidate['dataset_id'] != project['runtime']['data']['dataset_id']
            or candidate['dataset_id'] != task['dataset_id'] or task['status'] != 'frozen'
            or candidate['topology_id'] != topology_id or candidate['protocol'] != calibration_protocol(project)
            or candidate['aggregation'] != settings['aggregation']
            or identity['calibration_basis_sha256'] != calibration_basis_sha256(project)
            or identity['frozen_task_manifest_sha256'] != hashes[task_path]
            or task['task_seed'] != settings['task_seed']
            or calibration_task['task_seed_candidate'] != settings['task_seed']
            or any(calibration_task.get(key) != task[key] for key in
                   ('windows', 'actual_task_count', 'tasks_by_service', 'service_slots'))
            or any(value != records_hash for value in
                   (candidate['frozen_task_records_sha256'], calibration_task['canonical_task_batch_sha256'],
                    task['canonical_task_batch_sha256']))):
        raise ConfigurationError('Calibration candidate differs from the active dataset, topology, protocol or task batch')
    if version in (2, 3, CALIBRATION_CANDIDATE_SCHEMA):
        git = candidate['git']
        configuration_digest = identity.get('configuration_sha256')
        if (not isinstance(git.get('commit'), str) or not re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', git['commit'])
                or type(git.get('working_tree_clean')) is not bool
                or not isinstance(configuration_digest, str) or not re.fullmatch(r'[0-9a-f]{64}', configuration_digest)
                or (version == 2 and configuration_digest != hashes[project_path])
                or identity['communication_sha256'] != calibration_communication_sha256(project)):
            raise ConfigurationError('Calibration candidate lacks valid Git, configuration or communication identity')
    candidates = candidate['candidates']
    if set(candidates) != {'task_pooled_s', 'equal_nonempty_slot_s', 'system_vehicle_weighted_s'}:
        raise ConfigurationError('Calibration candidate must contain all three reference aggregations')
    for result in candidates.values():
        values = result['seconds']
        if (set(values) != set(map(str, TASK_TYPES))
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in values.values())):
            raise ConfigurationError('Calibration candidate requires positive reference times for all services')
    thresholds = candidate['event_thresholds']
    names = ['hit_threshold', 'load_imbalance_threshold']
    if project['runtime']['communication'].get('urban_scenario_path') is not None:
        names.extend(('supply_gap_threshold', 'ground_quality_gap_diagnostic_threshold'))
    if (thresholds['ema_delta'] != project['cache_mappo']['trigger']['ema_delta']
            or any(type(thresholds[key]['value']) not in (int, float)
                   or not math.isfinite(thresholds[key]['value']) for key in names)):
        raise ConfigurationError('Calibration candidate requires finite thresholds and the configured EMA')
    return hashes


def read_approved_calibration_candidate(root, project_path, project, topology_id, candidate_path, expected_sha256):
    """把审批摘要绑定到实际候选字节，并核对生成时的计算来源。"""
    if not isinstance(expected_sha256, str) or not re.fullmatch(r'[0-9a-f]{64}', expected_sha256):
        raise ConfigurationError('An approved candidate SHA256 is required')
    raw = candidate_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ConfigurationError('Approved calibration candidate SHA256 does not match its file')
    candidate = json.loads(raw.decode('utf-8-sig'))
    if candidate.get('schema_version') not in (3, CALIBRATION_CANDIDATE_SCHEMA):
        raise ConfigurationError('Urban publication requires a current scoped calibration candidate')
    hashes = validate_calibration_candidate(root, project_path, project, topology_id, candidate)
    return candidate, {**hashes, candidate_path: digest}


def approved_calibration_trigger(candidate, policy):
    """明确选择部署策略，候选中的超限统计仅作为审批依据。"""
    if policy not in CALIBRATION_CACHE_TRIGGER_POLICIES:
        raise ConfigurationError('An explicit approved cache trigger policy is required')
    event = candidate['event_thresholds']
    use_gap = policy == 'hit-or-gap-rising-edge'
    trigger = dict(ema_delta=event['ema_delta'], hit_threshold=event['hit_threshold']['value'],
                   supply_gap_threshold=event['supply_gap_threshold']['value'] if use_gap else None,
                   rising_edge_only=use_gap)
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
    """校验正式参考表、事件阈值和独立校准清单的绑定。"""
    if project is None:
        root, project, project_path = read_project_config(root, project_path)
    settings = project['runtime']['reference_calibration']
    directory = resolved_path(root, settings['output_directory'])
    manifest_path = directory/'calibration_manifest.json'
    reference_path = directory/'service_reference_delays.json'
    task_path = directory/'calibration_task_manifest.json'
    if not manifest_path.exists() and settings.get('candidate_manifest_path'):
        candidate_path = resolved_path(root, settings['candidate_manifest_path'])
        candidate = json.loads(candidate_path.read_text(encoding='utf-8-sig'))
        validate_calibration_candidate(root, project_path, project, topology_id, candidate)
        raise ConfigurationError(f'Calibration {candidate["calibration_id"]} requires approval and formal publication')
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get('status') == 'candidate_only_approval_required':
        validate_calibration_candidate(root, project_path, project, topology_id, manifest)
        raise ConfigurationError(f'Calibration {manifest["calibration_id"]} requires approval and formal publication')
    approved_publication = 'publication_schema_version' in manifest
    if approved_publication and (type(manifest['publication_schema_version']) is not int
            or manifest['publication_schema_version'] != CALIBRATION_PUBLICATION_SCHEMA
            or project['runtime']['communication'].get('urban_scenario_path') is None):
        raise ConfigurationError('Unsupported approved calibration publication')
    if not approved_publication and task_path.name not in manifest['file_sha256']:
        task_path = resolved_path(root, settings['frozen_task_manifest_path'])
    task_bytes, reference_bytes = task_path.read_bytes(), reference_path.read_bytes()
    task, reference = json.loads(task_bytes), json.loads(reference_bytes)
    basis = calibration_basis_sha256(project)
    artifact_hashes = {path: hashlib.sha256(raw).hexdigest() for path, raw in
                       ((manifest_path, manifest_bytes), (reference_path, reference_bytes), (task_path, task_bytes))}
    referenced_files = {path.name: artifact_hashes[path] for path in (reference_path, task_path)}
    if approved_publication:
        publication_config = directory / CALIBRATION_PUBLICATION_CONFIG
        publication_bytes = publication_config.read_bytes()
        digest = hashlib.sha256(publication_bytes).hexdigest()
        published_project = json.loads(publication_bytes)
        if (manifest['configuration_sha256'] != digest
                or calibration_basis_sha256(published_project) != basis):
            raise ConfigurationError('Formal calibration publication configuration fingerprint changed')
        artifact_hashes[publication_config] = digest
        referenced_files[publication_config.name] = digest
    method = settings['aggregation']
    if (manifest['file_sha256'] != referenced_files or manifest['topology_id'] != topology_id
            or manifest['protocol'] != calibration_protocol(project)
            or any(doc['status'] != 'frozen' or doc['configuration_basis_sha256'] != basis
                   for doc in (task, reference, manifest))
            or task['dataset_id'] != project['runtime']['data']['dataset_id']
            or task['task_seed'] != settings['task_seed']
            or reference['task_manifest_sha256'] != referenced_files[task_path.name]
            or reference['mode'] != 'by_service' or reference['unit'] != 'second'
            or reference['aggregation'] != method or manifest['aggregation'] != method):
        raise ConfigurationError('Formal calibration artifacts differ from the active input or stored fingerprints')
    if approved_publication:
        _verify_approved_publication(root, project_path, project, topology_id, manifest, task, published_project, artifact_hashes)
    else:
        # 历史制品沿用其发布配置和文件登记范围。
        paths = calibration_candidate_paths(root, project_path, project, 1)
        paths = {name: path for name, path in paths.items() if path != project_path}
        records = resolved_path(root, settings['frozen_task_records_path'])
        records_name = records.relative_to(root).as_posix() if records.is_relative_to(root) else records.as_posix()
        paths[records_name] = records
        registered = manifest['input_fingerprints']
        publication_digest = manifest['configuration_sha256']
        if (not isinstance(publication_digest, str) or re.fullmatch(r'[0-9a-f]{64}', publication_digest) is None
                or not any(name.endswith('.json') and name not in paths and value == publication_digest
                           for name, value in registered.items())):
            raise ConfigurationError('Formal calibration has no registered publication configuration fingerprint')
        if task['canonical_task_batch_sha256'] != registered.get(records_name):
            raise ConfigurationError('Formal calibration task records differ from its frozen task manifest')
        split_path = resolved_path(root, project['runtime']['data']['split_manifest_path'])
        for name, path in paths.items():
            digest = artifact_hashes.get(path)
            if digest is None:
                digest = file_hash(path)
            if (registered.get(name) != digest
                    or (path == split_path and task['split_manifest_sha256'] != digest)):
                raise ConfigurationError(f'Formal calibration input fingerprint changed: {name}')
            artifact_hashes[path] = digest
    forward = project['uav_control']['forward_evaluation']['task_reference']
    event = manifest['event_thresholds']
    trigger = project['cache_mappo']['trigger']
    if (forward['by_service_s'] != reference['by_service_s']
            or reference['by_service_s'] != manifest['aggregation_results'][method]['seconds']
            or trigger['ema_delta'] != event['ema_delta']
            or trigger['hit_threshold'] != event['hit_threshold']['value']
            or project['uav_control']['control']['load_imbalance_threshold'] != event['load_imbalance_threshold']['value']):
        raise ConfigurationError('Formal reference seconds or event thresholds differ from the calibration artifacts')
    if not approved_publication and project['runtime']['communication'].get('urban_scenario_path') is not None:
        gap = event.get('supply_gap_threshold', {}).get('value')
        repeated = event.get('diagnostic_exceedance', {}).get('repeated_count')
        if (gap is None or trigger.get('supply_gap_threshold') != gap or type(repeated) is not int
                or repeated < 0 or trigger.get('rising_edge_only') is not (repeated > 0)):
            raise ConfigurationError('Supply-gap threshold or rising-edge setting differs from the urban calibration artifact')
    if fingerprints is not None:
        fingerprints.update(artifact_hashes)
    return (manifest_path, reference_path, task_path)


def _effective_configuration_sha256(prepared):
    effective = {key: prepared[key] for key in ('mode', 'documents', 'jobs', 'selection_jobs')}
    return hashlib.sha256(json.dumps(effective, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def _verify_input_fingerprints(prepared):
    hashes = {}
    for path, expected in prepared['input_fingerprints'].items():
        hashes[path] = file_hash(path)
        if hashes[path] != expected:
            raise ConfigurationError(f'Validated input fingerprint changed: {path}')
    for source in prepared.get('training_source_files', {}).values():
        path = source['path']
        if path not in hashes:
            hashes[path] = file_hash(path)
        if hashes[path] != source['sha256']:
            raise ConfigurationError(f'Validated runtime source fingerprint changed: {path}')


def verify_configuration_fingerprints(prepared):
    """执行入口拒绝使用自预检查后已变化的配置和制品。"""
    if _effective_configuration_sha256(prepared) != prepared['effective_configuration_sha256']:
        raise ConfigurationError('Effective configuration or execution plan changed after validation')
    if runtime_environment_sha256(runtime_environment()) != prepared['runtime_environment_sha256']:
        raise ConfigurationError('Python environment changed after validation of the locked identity')
    _verify_input_fingerprints(prepared)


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
    collection = provenance.get('collection') if isinstance(provenance, dict) else None
    if quality_basis is not None and (not isinstance(collection, dict)
            or collection.get('quality_basis') != quality_basis):
        issues.append('cache.training_feature_statistics_provenance: channel or reference times changed')
    expected = feature_statistics_provenance(statistics, topology_id=topology_id, dataset_id=dataset_id,
        split_ids=split_ids, source_hashes=source_hashes, collection=collection)
    if provenance != expected or statistics_id != expected['sha256']:
        issues.append('cache.training_feature_statistics_provenance: training identity/content fingerprint mismatch')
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


def validate_configuration(root, config_path=None, mode='run', *, train_episodes=None):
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
    try:
        root = Path(root).resolve()
        if root != Path(__file__).resolve().parents[1]:
            raise ConfigurationError('Formal project root must match the checkout that supplies the running source')
        if (root / config_path).resolve() != root / DEFAULT_PROJECT_CONFIG:
            raise ConfigurationError(f'Formal runtime modes only accept {DEFAULT_PROJECT_CONFIG}')
        config_hashes = {}
        root, project, project_path = read_project_config(root, config_path, fingerprints=config_hashes)
        _, docs, paths = configuration_documents(root, project, project_path, fingerprints=config_hashes)
        parameters_digest = None if standalone else training_parameters_sha256(docs)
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
    try:
        training_sources = {key: {'path': str(path), 'sha256': file_hash(path)}
                            for key, path in training_source_paths(root).items()}
    except OSError as error:
        result.issues.append(f'code_identity: {error}')
        return result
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
        trajectory_inputs = {scenario_network: file_hash(scenario_network),
                             metadata_path: hashlib.sha256(metadata_bytes).hexdigest()}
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
        if (manifest.get('dataset_id') != data.get('dataset_id')
                or manifest.get('source_metadata_sha256') != trajectory_inputs[metadata_path]):
            issues.append('split manifest dataset/metadata identity mismatch')
        source_hashes = manifest.get('source_files_sha256', {})
        if not standalone or data.get('frozen_bundle_manifest_path') is not None:
            bundle_path = resolved_path(root, data['frozen_bundle_manifest_path'])
            bundle_bytes = bundle_path.read_bytes()
            bundle = json.loads(bundle_bytes)
            if (bundle['dataset_id'] != data['dataset_id']
                    or bundle['trajectory_sha256'] != source_hashes.get('trajectory')):
                issues.append('data.frozen_bundle_manifest_path: dataset or trajectory identity differs')
            trajectory_inputs[bundle_path] = hashlib.sha256(bundle_bytes).hexdigest()
        for name, relative in (('trajectory', 'trajectories/vehicle_trajectories_10h.csv'),
                               ('vehicle_count', 'statistics/vehicle_count_per_second.csv')):
            expected_hash = source_hashes.get(name)
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                issues.append(f'data.split_manifest.source_files_sha256.{name}: required')
            elif file_hash(traffic/relative) != expected_hash:
                issues.append(f'data source fingerprint changed: {name}')
            else:
                trajectory_inputs[traffic/relative] = expected_hash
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
        if not standalone:
            try:
                plan_path = resolved_path(root, execution['episode_plan_path'])
                jobs_from_plan, plan_digest = load_mappo_episode_plan(
                    plan_path, dataset_id=data.get('dataset_id'), split_manifest_sha256=manifest_sha256,
                    master_seed=seed)
                inline = execution.get('episodes_by_mode', {})
                if any(inline.get(key) is not None for key in jobs_from_plan):
                    raise ConfigurationError('Frozen episode plan is the only source for train, selection and evaluate jobs')
                verify_run_selection_isolation(
                    inline.get('run'), jobs_from_plan['selection'], splits, system)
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
                    collection = provenance.get('collection') if isinstance(provenance, dict) else None
                    protocol = cache.get('training_feature_collection')
                    if (not isinstance(collection, dict) or not isinstance(protocol, dict)
                        or protocol.get('geometry') != 'fixed_initial_topology'
                        or not isinstance(protocol.get('approval_reference'), str) or not protocol['approval_reference'].strip()
                        or collection.get('protocol') != protocol):
                        raise ConfigurationError('MAPPO statistics do not match the declared collection protocol')
                    declared_splits = {i: splits[i] for i in data['feature_statistics_training_split_ids']}
                    windows = cache_statistics_windows(system, declared_splits, protocol)
                    if (any(split['role'] != 'train' for split in declared_splits.values())
                        or collection.get('split_manifest_sha256') != file_hash(manifest_path)
                        or collection.get('windows') != [list(w) for w in windows]
                        or collection.get('base_slots') != sum(end - start + 1 for _, start, end, _ in windows)):
                        raise ConfigurationError('MAPPO statistics differ from the declared training windows')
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
        selection_jobs = []
        if mode == 'train' and schedule is not None:
            if len(jobs) > schedule.max_episodes:
                issues.append('train episode list exceeds the configured training budget')
            if type(batch_size) is int and batch_size > 0:
                if len(jobs) % batch_size:
                    issues.append('train episode list must consist of complete checkpointable batches '
                                  f'({len(jobs)} episodes, {batch_size} episodes per PPO batch)')
                if schedule.evaluation_interval_episodes % batch_size:
                    issues.append('Model selection must align with a complete training batch boundary')
            # 显式短跑允许在耐心值耗尽前结束，仍按原调度进行开发集评价。
            if episode_plan is not None and jobs and train_episodes is None:
                earliest = (schedule.early_stopping_patience+1)*schedule.evaluation_interval_episodes
                if earliest >= len(jobs):
                    issues.append('cache.training_schedule: first possible early stop at '
                                  f'episode {earliest} cannot save any of the {len(jobs)} scheduled episodes')
            if len(jobs) >= schedule.evaluation_interval_episodes:
                selection = execution.get('episodes_by_mode', {}).get('selection')
                if not isinstance(selection, list) or len(selection) != schedule.evaluation_episodes:
                    issues.append('execution.episodes_by_mode.selection: explicit development-only evaluation episodes required')
                else:
                    for job in selection:
                        split = splits.get(job.get('split_id')) if isinstance(job, dict) and isinstance(job.get('split_id'), str) else None
                        try:
                            if split is None or split['role'] != 'development':
                                raise ConfigurationError('model selection uses only development splits')
                            start, end = episode_window(job, split)
                            episode_history_floor(job, split)
                            if (type(job.get('task_seed')) is not int or job['task_seed'] < 0
                                    or type(job.get('torch_seed')) is not int or not -(2**63) <= job['torch_seed'] < 2**64):
                                raise ConfigurationError('need explicit task and Torch seeds for model selection')
                            selection_jobs.append(dict(job, window_time_s=[start, end]))
                        except ConfigurationError as error:
                            issues.append(f'execution.episodes_by_mode.selection: {error}')
                    if len({episode_identity(job) for job in selection_jobs}) != len(selection_jobs):
                        issues.append('Duplicate model-selection episode')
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
        code_hashes = {key: entry['sha256'] for key, entry in training_sources.items()}
        code_digest = hashlib.sha256(json.dumps(code_hashes, sort_keys=True,
            separators=(',', ':')).encode('utf-8')).hexdigest()
        policy_identity = {'training_parameters_sha256': parameters_digest, 'episode_plan_sha256': plan_digest,
                           'training_code_fingerprint': code_digest, 'informer_artifact_sha256': informer_hashes,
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
                                          policy_identity=policy_identity)
            policy_networks = nets
            selected = {j['split_id'] for j in prepared.get('jobs', []) if isinstance(j, dict) and 'split_id' in j}
            if selected & set(policy_meta['training_split_ids']):
                issues.append('Policy training and execution splits overlap')
            if mode == 'evaluate' and selected & set(policy_meta.get('selection', {}).get('split_ids', ())):
                issues.append('Policy model selection and final evaluation splits overlap')
        except Exception as error:
            issues.append(f'system.policy.checkpoint_path: {error}')
    prepared.update(predictor=predictor, policy_path=policy_path, policy_metadata=policy_meta,
                    policy_networks=policy_networks, policy_identity=policy_identity,
                    training_source_files=training_sources,
                    informer_artifact_paths=artifact_paths, runtime_environment=environment,
                    runtime_environment_sha256=environment_digest)
    result.issues = list(dict.fromkeys(issues))
    if not result.issues:
        try:
            inputs = {**config_hashes, **prepared['trajectory_inputs'], **policy_inputs,
                      **{path: informer_hashes[name] for name, path in artifact_paths.items()}}
            for path, digest in reference_fingerprints.items():
                if inputs.get(path, digest) != digest:
                    raise ConfigurationError(f'Calibration and runtime input fingerprints differ: {path}')
                inputs[path] = digest
            if (model := root/'模型2.pdf') not in inputs:
                inputs[model] = file_hash(model)
            prepared['input_fingerprints'] = inputs
            prepared['effective_configuration_sha256'] = _effective_configuration_sha256(prepared)
            _verify_input_fingerprints(prepared)
            result.prepared = prepared
        except (OSError, ValueError, TypeError) as error:
            result.issues.append(f'input_fingerprints: {error}')
    return result
