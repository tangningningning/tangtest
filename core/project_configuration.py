"""统一项目参数文档及结构检查。"""
import hashlib
import json
from pathlib import Path


DEFAULT_PROJECT_CONFIG = 'config/project_config.json'
ADAPTIVE_UAV_SOLVER = 'adaptive_greedy_kkt'
PROJECT_SECTIONS = ('experiment', 'model2_baseline', 'network', 'runtime', 'cache_mappo', 'uav_control')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate project configuration key: {key}')
        result[key] = value
    return result


def read_project_config(project_root, config_path=DEFAULT_PROJECT_CONFIG, *, fingerprints=None):
    root = Path(project_root).resolve()
    path = (root / Path(config_path)).resolve()
    raw = path.read_bytes()
    document = json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique_object)
    if (not isinstance(document, dict) or set(document) != set(PROJECT_SECTIONS)
        or any(not isinstance(document[key], dict) for key in PROJECT_SECTIONS)):
        raise ValueError('Project configuration requires the six unified object sections')
    if fingerprints is not None:
        fingerprints[path] = hashlib.sha256(raw).hexdigest()
    return root, document, path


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
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
