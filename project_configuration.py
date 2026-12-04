"""统一项目参数文档及结构检查。"""
import json
from pathlib import Path


DEFAULT_PROJECT_CONFIG = 'config/project_config.json'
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
