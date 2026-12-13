"""模型2显式参数初始化，不填造场景数值。

T0仅在独立基准校准后提供，见2.4.1报告。缓存初值通过离线逐节点0-1背包生成，输出为场景c(0)，不是在线缓存更新动作。
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
import math
from numbers import Integral, Real
from pathlib import Path
from types import MappingProxyType

from core.project_configuration import DEFAULT_PROJECT_CONFIG, read_project_config
from network.network_topology import load_topology
from simulation.task_generation import TASK_TYPES, ZIPF_PROBABILITIES


class InitializationParameterError(ValueError):
    """显式初始化参数非法。"""


class MissingInitializationParametersError(InitializationParameterError):
    def __init__(self, missing_fields):
        self.missing_fields = tuple(missing_fields)
        super().__init__('Missing initialization parameters: ' + ', '.join(self.missing_fields))


def build_uniform_reference_times_s(task_ids: Iterable[str], T0: Real | None) -> dict[str, float]:
    """构造已有KKT/GA的task_id到秒映射，不设置默认值。
    
    同组实验的所有算法、随机种子和时隙使用固定T0；本函数不校准T0，也不从任务或时隙长度推导T0。
    """
    if T0 is None:
        raise MissingInitializationParametersError(('T0',))
    if isinstance(T0, bool) or not isinstance(T0, Real):
        raise InitializationParameterError('T0 must be a real number in seconds')
    try:
        value = float(T0)
    except (OverflowError, ValueError) as error:
        raise InitializationParameterError('T0 must be a finite real number in seconds') from error
    if not math.isfinite(value) or value <= 0:
        raise InitializationParameterError('T0 must be finite and strictly positive')
    ids = tuple(task_ids)
    if any(not isinstance(t, str) or not t for t in ids):
        raise InitializationParameterError('task_ids must contain nonempty strings')
    if len(set(ids)) != len(ids):
        raise InitializationParameterError('task_ids must be unique')
    return {task_id: value for task_id in ids}


def _service_map(values, field):
    """规范化JSON字符串服务ID，拒绝导致重复计数的别名。"""
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise InitializationParameterError(f'{field} must be a service-ID mapping')
    result = {}
    for key, value in values.items():
        if isinstance(key, bool) or not (
            isinstance(key, Integral) or (isinstance(key, str) and key.isascii() and key.isdigit())
        ):
            raise InitializationParameterError(f'{field} has an invalid service ID: {key!r}')
        service = int(key)
        if service not in TASK_TYPES or service in result:
            raise InitializationParameterError(f'{field} has an unknown or duplicate service ID: {key!r}')
        result[service] = value
    return result


class TaskReferenceProvider:
    """从同一实验配置给当前任务和预测场景任务提供正参考秒数。"""

    def __init__(self, configuration, *, require_lookahead=False):
        if not isinstance(configuration, Mapping):
            raise InitializationParameterError('task_reference: explicit mode and values required')
        mode = configuration.get('mode')
        keys = {
            'uniform': {'uniform_s'},
            'by_service': {'by_service_s'},
            'by_task': {'by_episode_task_s', 'lookahead_by_service_s'},
        }
        if mode not in keys or set(configuration) - keys[mode] - {'mode'}:
            raise InitializationParameterError('task_reference: invalid mode or conflicting fields')
        self.mode = mode
        self._uniform = self._services = self._lookahead = self._episodes = None
        if mode == 'uniform':
            self._uniform = self._seconds(configuration.get('uniform_s'), 'uniform_s')
        elif mode == 'by_service':
            self._services = self._service_seconds(configuration.get('by_service_s'), 'by_service_s')
        else:
            episodes = configuration.get('by_episode_task_s')
            if not isinstance(episodes, Mapping) or not episodes:
                raise InitializationParameterError('by_episode_task_s: nonempty episode/task mapping required')
            tables = {}
            for episode, table in episodes.items():
                if not isinstance(episode, str) or not episode or not isinstance(table, Mapping) or not table:
                    raise InitializationParameterError('by_episode_task_s: invalid episode or task table')
                if any(not isinstance(task, str) or not task for task in table):
                    raise InitializationParameterError('by_episode_task_s: task IDs must be nonempty strings')
                tables[episode] = MappingProxyType({
                    task: self._seconds(value, f'by_episode_task_s[{episode}][{task}]')
                    for task, value in table.items()})
            self._episodes = MappingProxyType(tables)
            future = configuration.get('lookahead_by_service_s')
            if require_lookahead or future is not None:
                self._lookahead = self._service_seconds(future, 'lookahead_by_service_s')

    @staticmethod
    def _seconds(value, field):
        try:
            return build_uniform_reference_times_s(('reference',), value)['reference']
        except InitializationParameterError as error:
            raise InitializationParameterError(f'{field}: explicit finite positive seconds required') from error

    @classmethod
    def _service_seconds(cls, values, field):
        mapped = _service_map(values, field)
        if set(mapped) != set(TASK_TYPES):
            raise InitializationParameterError(f'{field}: exact service IDs 1..10 required')
        missing = tuple(f'{field}[{f}]' for f in TASK_TYPES if mapped[f] is None)
        if missing:
            raise MissingInitializationParametersError(missing)
        return MappingProxyType({f: cls._seconds(v, f'{field}[{f}]') for f, v in mapped.items()})

    @property
    def service_reference_times_s(self):
        """返回已验证的逐服务参考表。"""
        return self._services

    def require_by_service(self):
        """正式联合执行和前瞻需要完整的逐服务正参考时延。"""
        if self.mode != 'by_service':
            raise InitializationParameterError('task_reference: explicit by_service provider required')
        self._service_seconds(self.service_reference_times_s, 'by_service_s')

    def require_episode(self, episode_id):
        """逐任务来源按回合限定，防止同名任务串用。"""
        if self.mode == 'by_task' and episode_id not in self._episodes:
            raise InitializationParameterError(f'by_episode_task_s[{episode_id}]: missing episode')

    def require_lookahead(self):
        if self.mode == 'by_task' and self._lookahead is None:
            raise InitializationParameterError('lookahead_by_service_s: explicit forecast reference rule required')

    def resolve(self, tasks, *, episode_id=None, lookahead=False):
        """预测任务只使用已声明的合成任务服务规则，不查真实任务表。"""
        tasks = tuple(tasks)
        ids = tuple(task.task_id for task in tasks)
        if len(set(ids)) != len(ids):
            raise InitializationParameterError('Duplicate task IDs in reference request')
        if self.mode == 'uniform':
            return build_uniform_reference_times_s(ids, self._uniform)
        if self.mode == 'by_service' or lookahead:
            if lookahead:
                self.require_lookahead()
            service = self._services if self.mode == 'by_service' else self._lookahead
            return {task.task_id: service[task.service_type] for task in tasks}
        self.require_episode(episode_id)
        table = self._episodes[episode_id]
        missing = tuple(f'reference_times_s[{task}]' for task in ids if task not in table)
        if missing:
            raise MissingInitializationParametersError(missing)
        return {task: table[task] for task in ids}


def _bit_count(value, field, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise InitializationParameterError(f'{field} must be integer bits')
    if value < (0 if allow_zero else 1):
        raise InitializationParameterError(f'{field} is outside its valid bit-count range')
    return int(value)


@dataclass(frozen=True)
class InitialCacheResult:
    initial_cache_by_node: dict[str, dict[int, int]]
    cached_service_ids_by_node: dict[str, tuple[int, ...]]
    used_capacity_bit_by_node: dict[str, int]
    remaining_capacity_bit_by_node: dict[str, int]
    capacity_feasible_by_node: dict[str, bool]
    objective_by_node: dict[str, float]
    tie_break_rule: str = 'highest probability sum; lowest used bits; lexicographically smallest selected service-ID tuple'


def generate_initial_cache(
    service_probabilities: Mapping | None,
    service_sizes_bit: Mapping | None,
    cache_capacity_bit_by_node: Mapping[str, int | None] | None,
    node_ids: Iterable[str],
) -> InitialCacheResult:
    """精确枚举1024个服务子集，随后对每个边缘节点独立求解。
    
    概率必须覆盖1—10且总和为1，绝对容差1e-12，不静默归一化；bit数量为明确整数。
    任一必要大小或容量缺失时，以missing_fields中止全部操作，不能将部分缓存表当作完整初始化。
    """
    from simulation.cache_manager import deployment_bits

    ids = tuple(node_ids)
    if any(not isinstance(n, str) or not n.partition(':')[2]
           or n.partition(':')[0] not in ('RSU', 'UAV') for n in ids):
        raise InitializationParameterError('node_ids must be namespaced RSU/UAV IDs')
    if len(set(ids)) != len(ids):
        raise InitializationParameterError('node_ids must be unique')
    probabilities = _service_map(service_probabilities, 'service_probabilities')
    sizes = _service_map(service_sizes_bit, 'service_sizes_bit')
    if cache_capacity_bit_by_node is not None and not isinstance(cache_capacity_bit_by_node, Mapping):
        raise InitializationParameterError('cache_capacity_bit_by_node must be a node-ID mapping')
    capacities = dict(cache_capacity_bit_by_node or {})
    if set(capacities) - set(ids):
        raise InitializationParameterError('cache capacities contain unknown node IDs')
    missing = [f'{name}[{f}]' for name, values in (
        ('service_probabilities', probabilities), ('service_sizes_bit', sizes)
    ) for f in TASK_TYPES if values.get(f) is None]
    missing += [f'cache_capacity_bit_by_node[{n}]' for n in ids if capacities.get(n) is None]
    if missing:
        raise MissingInitializationParametersError(missing)

    for f in TASK_TYPES:
        p = probabilities[f]
        if isinstance(p, bool) or not isinstance(p, Real) or not math.isfinite(float(p)) or not 0 <= p <= 1:
            raise InitializationParameterError(f'service_probabilities[{f}] must be finite and in [0,1]')
        probabilities[f] = float(p)
        sizes[f] = _bit_count(sizes[f], f'service_sizes_bit[{f}]')
    if not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=0, abs_tol=1e-12):
        raise InitializationParameterError('service_probabilities must sum to one')
    capacities = {n: _bit_count(capacities[n], f'cache_capacity_bit_by_node[{n}]', True) for n in ids}

    # 对传入的二进制浮点数作精确有理比较，
    # 避免基于epsilon的相等判断选中实际目标值更低的子集。
    scores = {f: Fraction.from_float(probabilities[f]) for f in TASK_TYPES}
    subsets = []
    for mask in range(1 << len(TASK_TYPES)):
        selected = tuple(f for i, f in enumerate(TASK_TYPES) if mask & (1 << i))
        used = sum(sizes[f] for f in selected)
        score = sum((scores[f] for f in selected), Fraction(0))
        subsets.append((selected, used, score))

    vectors, selected_by_node, used_by_node, remaining, feasible, objectives = {}, {}, {}, {}, {}, {}
    for node in ids:
        selected, used, score = min(
            (entry for entry in subsets if entry[1] <= capacities[node]),
            key=lambda entry: (-entry[2], entry[1], entry[0]),
        )
        vector = {f: int(f in selected) for f in TASK_TYPES}
        # 按CacheManager使用的表示形式独立复查输出。
        actual_used = deployment_bits(sizes, (vector[f] for f in TASK_TYPES))
        if actual_used != used or actual_used > capacities[node]:
            raise InitializationParameterError('Internal cache capacity inconsistency')
        vectors[node] = vector
        selected_by_node[node] = selected
        used_by_node[node] = used
        remaining[node] = capacities[node] - used
        feasible[node] = True
        objectives[node] = float(score)
    return InitialCacheResult(vectors, selected_by_node, used_by_node, remaining, feasible, objectives)


def build_baseline_environment_kwargs(project_root, config_path=DEFAULT_PROJECT_CONFIG, *, baseline=None, network=None):
    """服务目录由基准配置读取，节点和c(0)只由统一拓扑生成。"""
    root = Path(project_root).resolve()
    if baseline is None and network is None:
        _, document, _ = read_project_config(root, config_path)
        baseline, network = document['model2_baseline'], document['network']
    elif baseline is None or network is None:
        raise InitializationParameterError('Provide both baseline and network sections')
    config = baseline
    if config.get('schema_version') != 1 or config.get('parameter_nature') != 'baseline_assumption':
        raise InitializationParameterError('Unsupported baseline parameter schema or nature')
    if config.get('service_count') != len(TASK_TYPES) or config.get('service_ids') != list(TASK_TYPES):
        raise InitializationParameterError('Baseline service IDs must match task services 1..10')
    obsolete = {'rsu_count', 'uav_count', 'rsu_cache_capacity_bit_by_node', 'uav_cache_capacity_bit_by_node'}
    if obsolete.intersection(config):
        raise InitializationParameterError('Node parameters belong only in the project network section')
    sizes = _service_map(config['service_sizes_bit'], 'service_sizes_bit')
    topology = load_topology(root, service_sizes_bit=sizes, service_ids=TASK_TYPES, configuration=network)
    capacities = {node.node_id: node.cache_capacity_bit for node in topology.edge_nodes
                  if node.cache_capacity_bit is not None}
    if capacities:
        generated = generate_initial_cache(dict(zip(TASK_TYPES, ZIPF_PROBABILITIES)), sizes,
                                           capacities, tuple(capacities))
        initial = dict(topology.initial_cache_by_node)
        for node in topology.zipf_cache_nodes:
            if node in capacities:
                initial[node] = MappingProxyType(generated.initial_cache_by_node[node])
        topology = replace(topology, initial_cache_by_node=MappingProxyType(initial))
    scenario_name = topology.document['scenario_name']
    if config.get('scenario_name', scenario_name) != scenario_name:
        raise InitializationParameterError('Topology scenario differs from service/data baseline')
    return {'scenario_name': scenario_name, 'traffic_name': config['traffic_name'], 'topology': topology}
