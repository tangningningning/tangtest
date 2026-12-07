"""统一项目参数文档及结构检查。"""
import hashlib
import json
from pathlib import Path


DEFAULT_PROJECT_CONFIG = 'config/project_config.json'
TRAINING_PROJECT_CONFIG = 'config/project_config.final_candidate.json'
ADAPTIVE_UAV_SOLVER = 'adaptive_greedy_kkt'
PROJECT_SECTIONS = ('experiment', 'model2_baseline', 'network', 'runtime', 'cache_mappo', 'uav_control')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate project configuration key: {key}')
        result[key] = value
    return result


def read_project_config(project_root, config_path=DEFAULT_PROJECT_CONFIG):
    root = Path(project_root).resolve()
    path = (root / Path(config_path)).resolve()
    document = json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=unique_object)
    if (not isinstance(document, dict) or set(document) != set(PROJECT_SECTIONS)
        or any(not isinstance(document[key], dict) for key in PROJECT_SECTIONS)):
        raise ValueError('Project configuration requires the six unified object sections')
    return root, document, path


def calibration_basis_sha256(project):
    """发行校准制品时只固化影响参考时延或事件分位数的参数。"""
    runtime = project['runtime']
    basis = dict(baseline=project['model2_baseline'], network=project['network'],
        communication=runtime['communication'], calibration={
            key: runtime['reference_calibration'][key] for key in
            ('task_seed', 'aggregation', 'frozen_task_manifest_path', 'frozen_task_records_path')},
        data={key: runtime['data'][key] for key in
              ('dataset_id', 'split_manifest_path', 'reference_time_calibration_split_ids')},
        ema_delta=project['cache_mappo']['trigger']['ema_delta'],
        reference_mode=project['uav_control']['forward_evaluation']['task_reference']['mode'])
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
