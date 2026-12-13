"""统一项目参数文档及结构检查。"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path


DEFAULT_PROJECT_CONFIG = 'config/project_config.json'
REGIONAL_CONFIG = 'config/model2_region_shortlist_v1.json'
PROJECT_SECTIONS = ('experiment', 'model2_baseline', 'network', 'runtime', 'cache_mappo', 'uav_control')


class ConfigurationError(ValueError):
    """配置未通过检查时拒绝启动。"""


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate project configuration key: {key}')
        result[key] = value
    return result


def _read_document(path, fingerprints):
    raw = path.read_bytes()
    if fingerprints is not None:
        fingerprints[path] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique_object)


def _expand_scene(document):
    """将公共资源展开为独立节点，供拓扑校验、运行快照和诊断共用。"""
    baseline = document['model2_baseline']
    if 'service_size_bit' in baseline:
        if 'service_sizes_bit' in baseline:
            raise ConfigurationError('服务实例大小不能同时按统一值和逐服务表定义')
        size = baseline.pop('service_size_bit')
        baseline['service_sizes_bit'] = {str(f): size for f in baseline['service_ids']}

    groups = document['network']['node_groups']
    for kind in ('rsu', 'uav'):
        group = groups[kind]
        if 'shared' not in group:
            continue
        shared = group.pop('shared')
        fields = {'compute', 'storage', 'communication', 'initial_cache', 'cache_update'}
        if kind == 'uav':
            fields.update(('mobility', 'energy'))
        if not isinstance(shared, dict) or not shared.keys() <= fields:
            raise ConfigurationError(f'{kind}.shared 只能定义公共资源')
        for node in group['nodes']:
            if not isinstance(node, dict) or node.keys() & shared.keys():
                raise ConfigurationError(f'{kind} 节点重复定义公共资源或节点格式错误')
            node.update(deepcopy(shared))


def read_project_config(project_root, config_path=DEFAULT_PROJECT_CONFIG, *, fingerprints=None):
    """区域搜索配置只允许指定搜索策略和输出位置，物理场景始终来自主配置。"""
    root = Path(project_root).resolve()
    path = (root / Path(config_path)).resolve()
    document = _read_document(path, fingerprints)
    if path == root / REGIONAL_CONFIG:
        if document != {'search_strategy': 'region_shortlist_v1',
                        'output_directory': 'results/model2/A1_10h_region_shortlist_v1'}:
            raise ConfigurationError('区域搜索配置只允许已登记的策略和输出目录')
        variant = document
        document = _read_document(root / DEFAULT_PROJECT_CONFIG, fingerprints)
        document['uav_control']['control']['search_strategy'] = variant['search_strategy']
        document['runtime']['execution']['output_directory'] = variant['output_directory']
    if (not isinstance(document, dict) or set(document) != set(PROJECT_SECTIONS)
        or any(not isinstance(document[key], dict) for key in PROJECT_SECTIONS)):
        raise ValueError('Project configuration requires the six unified object sections')
    _expand_scene(document)
    return root, document, path


def file_hash(path):
    """以流式SHA256标识配置、源码或模型制品。"""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolved_path(root, value):
    """相对路径统一相对于项目根目录。"""
    if value is None or not isinstance(value, str) or not value.strip():
        raise ConfigurationError('Missing explicit file/directory path')
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_configuration(root, config_path=DEFAULT_PROJECT_CONFIG, *, include_cache=True):
    return configuration_documents(*read_project_config(root, config_path), include_cache=include_cache)


def configuration_documents(root, project, path, *, include_cache=True, fingerprints=None):
    """读取统一文档，保留各模块现有的内部配置分区。"""
    system, baseline, topology, uav = (project[k] for k in ('runtime', 'model2_baseline', 'network', 'uav_control'))
    experiment = project['experiment']
    if (set(experiment) != {'schema_version', 'experiment_type', 'ga_selection', 'task_arrivals'}
        or experiment['schema_version'] != 1 or experiment['experiment_type'] != 'ga_baseline'):
        raise ConfigurationError('Invalid GA baseline experiment schema')
    if {'configuration_files', 'ga_baseline_experiment_path'} & system.keys():
        raise ConfigurationError('Runtime cannot point to separate configuration files')
    if {'scenario_name', 'topology_file'} & baseline.keys() or 'scene_id' in uav['informer']:
        raise ConfigurationError('Scenario belongs to network; Informer scene is derived from the scenario and traffic')
    if {'ga_parameters', 'utility_weights', 'solver_mode', 'joint_trial_solver_mode'} & uav['forward_evaluation'].keys():
        raise ConfigurationError('Use experiment.ga_selection for GA-B parameters; obsolete UAV solver and utility overrides are not supported')
    selection = experiment['ga_selection']
    if (selection['scheme'] != 'B' or selection['status'] != 'user_selected_baseline'
        or selection.get('allowed_for_first_round') is not True):
        raise ConfigurationError('GA baseline selection is missing or unapproved')
    source = resolved_path(root, selection['source_path'])
    raw = source.read_bytes()
    source_digest = hashlib.sha256(raw).hexdigest()
    scheme = json.loads(raw.decode('utf-8-sig'))['schemes'][selection['scheme']]['ga_parameters']
    if selection['parameters'] != scheme:
        raise ConfigurationError('Selected GA parameters differ from the approved scheme')
    baseline = dict(baseline, scenario_name=topology['scenario_name'])
    scene = f"{baseline['scenario_name']}/{baseline['traffic_name']}"
    uav = dict(uav, informer=dict(uav['informer'], scene_id=scene))
    documents = dict(system=system, baseline=baseline, topology=topology, uav=uav, experiment=experiment)
    if include_cache:
        documents['cache'] = dict(project['cache_mappo'])
    paths = {'project': path, 'ga_candidate_source': source}
    if path == root / REGIONAL_CONFIG:
        paths['base_project'] = root / DEFAULT_PROJECT_CONFIG
    if fingerprints is not None:
        fingerprints[source] = source_digest
    communication = system.get('communication', {})
    if communication.get('urban_scenario_path') is not None:
        for name in ('urban_scenario', 'urban_buildings'):
            paths[name] = resolved_path(root, communication.get(name + '_path'))
            if fingerprints is not None:
                fingerprints[paths[name]] = communication[name + '_sha256']
    return root, documents, paths


def training_parameters_sha256(documents):
    """固定训练参数，另行绑定回合计划内容；执行设置可独立登记。"""
    system = dict(documents['system'])
    policy = dict(system.get('policy', {}))
    policy.pop('checkpoint_path', None)
    system['policy'] = policy
    execution = dict(system.get('execution', {}))
    execution.pop('output_directory', None)
    execution.pop('episode_plan_path', None)
    episodes = dict(execution.get('episodes_by_mode', {}))
    episodes.pop('run', None)
    execution['episodes_by_mode'] = episodes
    system['execution'] = execution
    parameters = dict(documents, system=system)
    return hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def calibration_basis_sha256(project):
    """发行校准制品时只固化影响参考时延或事件分位数的参数。"""
    runtime = project['runtime']
    communication = dict(runtime['communication'])
    if (communication.get('urban_scenario_path') ==
            'data/scenario_assets/A1_urban/A1_urban_candidate.json'
            and communication.get('urban_buildings_path') ==
            'data/scenario_assets/A1_urban/A1_urban_buildings.json'):
        # 冻结校准清单编码了原候选路径。仅规范化这对迁移路径，仍核对两份资产摘要。
        communication['urban_scenario_path'] = 'config/scenarios/A1_urban_candidate.json'
        del communication['urban_buildings_path']
    basis = dict(baseline=project['model2_baseline'], network=project['network'],
        communication=communication, calibration={
            key: runtime['reference_calibration'][key] for key in
            ('task_seed', 'aggregation', 'frozen_task_manifest_path', 'frozen_task_records_path')},
        data={key: runtime['data'][key] for key in
              ('dataset_id', 'split_manifest_path', 'reference_time_calibration_split_ids')},
        ema_delta=project['cache_mappo']['trigger']['ema_delta'],
        reference_mode=project['uav_control']['forward_evaluation']['task_reference']['mode'])
    if 'granularity' in project['cache_mappo']['trigger']:
        basis['cache_trigger_granularity'] = project['cache_mappo']['trigger']['granularity']
    if 'strategy' in project['cache_mappo']['trigger']:
        basis['cache_trigger_strategy'] = project['cache_mappo']['trigger']['strategy']
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
