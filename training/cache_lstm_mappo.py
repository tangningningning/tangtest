"""模型2式(33)、(36)、(39)—(75)：缓存观测与独立策略。

不填造正式超参数或缺失物理量。Actor仅接收自身4F+5维特征；共享Critic的集中式训练信息单独构造。
"""
from dataclasses import dataclass
import hashlib
from itertools import product
import math

import torch
from torch import nn
from torch.distributions import Categorical

from simulation.cache_manager import deployment_bits
from simulation.task_generation import TASK_TYPES, ZIPF_PROBABILITIES
from training.critic_features import CriticFeatures, expand_state


def positive(value, name):
    if isinstance(value, bool) or value is None:
        raise ValueError(f'{name} must be explicitly configured and positive')
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return number


@dataclass(frozen=True)
class NetworkParameters:
    lstm_hidden_size: int
    critic_hidden_size: int
    max_vehicles: int

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be an explicitly configured positive integer')


def feasible_cache_actions(sizes, capacity, current, triggered_services):
    """可保留原向量；发生替换的节点必须新增至少一个触发服务。"""
    if not triggered_services:
        return (current,)
    added_indices = tuple(i for i, service in enumerate(TASK_TYPES) if service in triggered_services)
    choices = [(0, 1) if bit or i in added_indices else (0,) for i, bit in enumerate(current)]
    return tuple(vector for vector in product(*choices)
                 if (vector == current or any(vector[i] for i in added_indices))
                 and deployment_bits(sizes, vector) <= capacity)


class NodeCacheActor(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.lstm = nn.LSTMCell(4 * len(TASK_TYPES) + 5, hidden_size)
        self.service_heads = nn.ModuleList(nn.Linear(hidden_size + f, 2) for f in range(len(TASK_TYPES)))

    def zero_state(self):
        parameter = next(self.parameters())
        return (parameter.new_zeros(self.hidden_size), parameter.new_zeros(self.hidden_size))

    def encode(self, local_input, state):
        parameter = next(self.parameters())
        x = torch.as_tensor(local_input, dtype=parameter.dtype, device=parameter.device)
        if x.shape != (4 * len(TASK_TYPES) + 5,) or not torch.isfinite(x).all():
            raise ValueError('Actor requires a finite own-node feature vector of shape (45,)')
        return self.lstm(x, state)

    def configuration(self, hidden, candidates, action=None):
        """按服务顺序进行条件二元采样，或对同一已记录动作重算概率。"""
        prefix, masks, terms = [], [], []
        if action is not None and action not in candidates:
            raise ValueError('Recorded cache action violates its joint replacement constraints')
        if len(candidates) == 1:
            return candidates[0], hidden.new_zeros(()), tuple((bit == 0, bit == 1) for bit in candidates[0])
        for index, head in enumerate(self.service_heads):
            choices = {vector[index] for vector in candidates}
            mask = (0 in choices, 1 in choices)
            logits = head(torch.cat((hidden, hidden.new_tensor(prefix))))
            if not torch.isfinite(logits).all():
                raise ValueError('Actor logits must be finite')
            logits = logits.masked_fill(~torch.tensor(mask, device=hidden.device), -torch.inf)
            distribution = Categorical(logits=logits)
            choice = int(distribution.sample().item()) if action is None else int(action[index])
            terms.append(distribution.log_prob(torch.tensor(choice, device=hidden.device)))
            prefix.append(choice)
            masks.append(mask)
            candidates = tuple(vector for vector in candidates if vector[index] == choice)
        return tuple(prefix), torch.stack(terms).sum(), tuple(masks)


@torch.no_grad()
def cache_action_distribution(actor, hidden, candidates):
    """使用与采样相同的可行向量构造条件概率及联合熵。"""
    vectors = torch.tensor(candidates, dtype=torch.long, device=hidden.device)
    scores = hidden.new_zeros(len(candidates))
    if len(candidates) == 1:
        return vectors, scores
    for index, head in enumerate(actor.service_heads):
        if index:
            prefixes, inverse = torch.unique(vectors[:, :index], dim=0, return_inverse=True)
        else:
            prefixes = vectors[:1, :0]
            inverse = vectors.new_zeros(len(vectors))
        bits = vectors[:, index]
        mask = torch.zeros((len(prefixes), 2), dtype=torch.bool, device=hidden.device)
        mask[inverse, bits] = True
        inputs = torch.cat((hidden.expand(len(prefixes), -1), prefixes.to(hidden.dtype)), dim=1)
        logits = head(inputs)
        if not torch.isfinite(logits).all():
            raise ValueError('Actor输出包含非有限值')
        scores += logits.masked_fill(~mask, -torch.inf).log_softmax(-1)[inverse, bits]
    return vectors, scores


class CentralCritic(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.input_size = input_size
        self.network = nn.Sequential(nn.Linear(input_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))

    def forward(self, global_state):
        parameter = next(self.parameters())
        state = torch.as_tensor(global_state, dtype=parameter.dtype, device=parameter.device)
        if state.shape != (self.input_size,) or not torch.isfinite(state).all():
            raise ValueError('Critic requires the complete fixed-width pre-action global state')
        return self.network(state).squeeze(-1)


CACHE_TRAINING_SEMANTICS = 'node_service_unmet_demand_event_gae_delay_reward_v1'


def policy_state_fingerprint(state, topology_id):
    digest = hashlib.sha256()
    digest.update(CACHE_TRAINING_SEMANTICS.encode())
    if topology_id is not None:
        digest.update(topology_id.encode())
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class CacheNetworks(nn.Module):
    def __init__(self, node_ids, uav_ids, parameters: NetworkParameters, *, topology_id=None, critic_features=None):
        super().__init__()
        self.node_ids, self.uav_ids = tuple(node_ids), tuple(uav_ids)
        if len(set(self.node_ids)) != len(self.node_ids) or not set(self.uav_ids) <= set(self.node_ids):
            raise ValueError('Invalid node IDs')
        self.parameters_config = parameters
        self.topology_id = topology_id
        self.actors = nn.ModuleDict({node: NodeCacheActor(parameters.lstm_hidden_size) for node in self.node_ids})
        # 每节点缓存和历史负载；车辆补齐表[mask,x,y,f,D,L]；UAV的q/v；上一EMA。
        dimension = len(self.node_ids) * 11 + parameters.max_vehicles * 6 + len(self.uav_ids) * 4 + 1
        self.critic_features = None
        if critic_features is not None:
            self.critic_features = CriticFeatures(self.node_ids, self.uav_ids, parameters.max_vehicles, critic_features)
            dimension = self.critic_features.dimension
        self.critic = CentralCritic(dimension, parameters.critic_hidden_size)

    def fingerprint(self):
        fingerprint = policy_state_fingerprint(self.state_dict(), self.topology_id)
        if self.critic_features is None:
            return fingerprint
        return hashlib.sha256((fingerprint + self.critic_features.metadata['sha256']).encode()).hexdigest()

    def actor_fingerprint(self):
        return policy_state_fingerprint(self.actors.state_dict(), self.topology_id)


def service_report_totals(reports):
    """按服务累加同一批可达上报的数量、bit 与 CPU cycle。"""
    counts, data, cycles = [0.] * 10, [0.] * 10, [0.] * 10
    for _, task in reports:
        index = task.service_type - 1
        counts[index] += 1
        data[index] += task.data_bits
        cycles[index] += task.cpu_cycles
    return counts, data, cycles


def local_features(node, own_cache, reports, total_vehicles, previous_load, bounds, statistics, *, upload_costs=None):
    """式(56)—(61)，仅使用自身缓存及车辆直接上报的任务。
    
    statistics含固定训练集的data_mean/data_scale/cycles_mean/cycles_scale，各10项；零方差尺度取1。
    total_vehicles是式(61)使用的公开V(t)，不属于节点私有状态。
    """
    if total_vehicles <= 0:
        raise ValueError('Model 2 observation requires V(t)>0')
    if own_cache.service_instances is None:
        raise ValueError('Own cache must be known')
    lx, ly = bounds[1][0] - bounds[0][0], bounds[1][1] - bounds[0][1]
    positive(lx, 'L_x'); positive(ly, 'L_y')
    counts, data, cycles = service_report_totals(reports)
    rho = [0., 0.]
    for vehicle, task in reports:
        xy = vehicle.position_xy_m
        if xy is None:
            raise ValueError('Reported current coordinates unavailable')
        rho[0] += (xy[0] - node.position_xy_m[0]) / lx
        rho[1] += (xy[1] - node.position_xy_m[1]) / ly
    if reports:
        rho = [value / len(reports) for value in rho]
    standardized = []
    first = (data, 'data') if upload_costs is None else (upload_costs, 'upload')
    for values, prefix in (first, (cycles, 'cycles')):
        means, scales = statistics[prefix + '_mean'], statistics[prefix + '_scale']
        if len(means) != 10 or len(scales) != 10:
            raise ValueError('Training feature statistics must each have 10 entries')
        for value, mean, scale in zip(values, means, scales):
            if not math.isfinite(float(mean)) or not math.isfinite(float(scale)) or scale < 0:
                raise ValueError('Invalid fixed training feature statistics')
            # 无此服务请求时均值填充，由同服务的零请求比例区分缺失。
            standardized.append(0. if value is None else (value - mean) / (scale if scale != 0 else 1))
    result = ([own_cache.service_instances[f] for f in TASK_TYPES]
              + [n / total_vehicles for n in counts] + standardized + rho
              + [node.position_xy_m[0] / lx, node.position_xy_m[1] / ly, float(previous_load)])
    if not all(math.isfinite(value) for value in result):
        raise ValueError('Local observation contains non-finite values')
    return tuple(result)


def slot_local_reports(slot, *, potential_rates=None):
    """复用式(48)的真实可达上报集合，供运行观测和训练集统计使用。"""
    reports = {node.node_id: [] for node in (*slot.rsus, *slot.uavs)}
    vehicle_ids = {t.vehicle_id for t in slot.tasks}
    if (len(slot.tasks) != len(vehicle_ids) or vehicle_ids != set(slot.active_vehicle_ids)
        or len({t.task_id for t in slot.tasks}) != len(slot.tasks)):
        raise ValueError('Need one current task per active vehicle')
    for task in slot.tasks:
        if task.slot != slot.slot or task.vehicle_id not in slot.vehicles:
            raise ValueError('Invalid current task descriptor')
        relation = slot.reachability_by_vehicle[task.vehicle_id]
        for node in reports:
            coverage = relation.within_coverage.get(node)
            if coverage is None:
                raise ValueError(f'Local reporting coverage unknown: {task.vehicle_id}->{node}')
            if coverage and (potential_rates is None or (task.vehicle_id,node) in potential_rates):
                reports[node].append((slot.vehicles[task.vehicle_id], task))
    return reports


def service_upload_costs(node, reports, potential_rates, references):
    totals, counts = [0.] * 10, [0] * 10
    for _, task in reports:
        i = task.service_type - 1
        totals[i] += task.data_bits / (potential_rates[task.vehicle_id,node] * references[task.service_type])
        counts[i] += 1
    return [total/n if n else None for total,n in zip(totals,counts)]


def slot_local_inputs(slot, previous_loads, statistics, *, potential_rates=None, references=None):
    """仅向每个可达节点传递当前上报的任务描述。"""
    reports = slot_local_reports(slot, potential_rates=potential_rates)
    if set(statistics) != set(reports) or set(previous_loads) != set(reports):
        raise ValueError('Need fixed statistics and historical load for every node')
    return {node.node_id: local_features(node, slot.cache_state[node.node_id], reports[node.node_id],
        len(slot.active_vehicle_ids), previous_loads[node.node_id], slot.region_bounds_xy_m, statistics[node.node_id],
        upload_costs=service_upload_costs(node.node_id,reports[node.node_id],potential_rates,references)
        if 'upload_mean' in statistics[node.node_id] else None)
        for node in (*slot.rsus, *slot.uavs)}


def global_features(slot, networks, previous_loads, previous_ema, previous_uav_velocities, *,
                    unmet_ema, triggered_services, total_slots):
    """式(47)，用显式车辆存在掩码补齐，不截断车辆。"""
    if len(slot.tasks) > networks.parameters_config.max_vehicles:
        raise ValueError('Critic vehicle capacity exceeded; no vehicles are silently discarded')
    values = []
    for node in networks.node_ids:
        cache = slot.cache_state[node].service_instances
        if cache is None:
            raise ValueError('Global cache state unavailable')
        values.extend(cache[f] for f in TASK_TYPES)
        values.append(previous_loads[node])
    for task in sorted(slot.tasks, key=lambda t: str(t.vehicle_id)):
        xy = slot.vehicles[task.vehicle_id].position_xy_m
        if xy is None:
            raise ValueError('Critic actual coordinates missing')
        values.extend((1., *xy, task.service_type, task.data_bits, task.cpu_cycles))
    values.extend([0.] * (6 * (networks.parameters_config.max_vehicles - len(slot.tasks))))
    uavs = {node.node_id: node for node in slot.uavs}
    if set(previous_uav_velocities) != set(networks.uav_ids):
        raise ValueError('Need previous actual control velocity for every UAV (not a prediction)')
    for node in networks.uav_ids:
        velocity = previous_uav_velocities[node]
        if len(velocity) != 2:
            raise ValueError('UAV horizontal velocity must have two components')
        values.extend((*uavs[node].position_xy_m, *velocity))
    values.append(previous_ema)
    if networks.critic_features is not None:
        row = expand_state(values, networks.node_ids, networks.parameters_config.max_vehicles,
                           unmet_ema, triggered_services, (total_slots - slot.slot + 1) / total_slots)
        return networks.critic_features.transform(row)
    return tuple(values)


def hit_rates(slot, *, communication=None, potential_rates=None):
    """分别计算式(33)预期命中率和式(39)动作后的实际采样命中率。"""
    if not slot.tasks:
        raise ValueError('Model 2 hit rates require V(t)>0')
    if potential_rates is None and communication is not None and communication.quality_gate:
        potential_rates = communication.potential_solo_rates(slot)
    expected, actual = 0., 0.
    for task in slot.tasks:
        relation = slot.reachability_by_vehicle[task.vehicle_id]
        covered = set()
        for node in (*slot.rsus, *slot.uavs):
            coverage = relation.within_coverage.get(node.node_id)
            if coverage is None:
                raise ValueError('Hit rate cannot be evaluated with unknown coverage')
            if coverage and (potential_rates is None or (task.vehicle_id,node.node_id) in potential_rates):
                cache = slot.cache_state[node.node_id].service_instances
                if cache is None:
                    raise ValueError('Hit rate cannot be evaluated with unknown cache')
                covered.update(f for f in TASK_TYPES if cache[f] == 1)
        expected += sum(float(ZIPF_PROBABILITIES[f-1]) for f in covered)
        actual += task.service_type in covered
    return expected / len(slot.tasks), actual / len(slot.tasks)


def cache_update_cost(added_bits, backhaul_rate_bps, reference_times_s):
    cost = 0.
    for node, bits in added_bits.items():
        if bits:
            cost += bits / positive(backhaul_rate_bps, 'R_back') / positive(reference_times_s.get(node), f'T_ca_ref[{node}]')
    return cost


def node_demand_loads(slot, assignments, slot_duration_s):
    """式(34)：当前需求/(W*delta_t)，不表示跨时隙持续占用CPU。"""
    duration = positive(slot_duration_s, 'base slot duration')
    if set(assignments) != {task.task_id for task in slot.tasks}:
        raise ValueError('Demand feedback requires the complete current task assignment')
    nodes = {node.node_id: node for node in (*slot.rsus, *slot.uavs)}
    cycles = {node: 0 for node in nodes}
    for task in slot.tasks:
        node = assignments[task.task_id]
        if node == slot.cloud.node_id:
            continue
        if node not in nodes:
            raise ValueError('Unknown assigned edge node')
        cycles[node] += task.cpu_cycles
    return {node: work / (positive(nodes[node].compute_capacity_cycle_per_s, f'W[{node}]')*duration)
            if work else 0. for node, work in cycles.items()}


def task_weighted_delay_reward(normalized_mean_delay, slot_task_count, episode_task_total):
    """全窗口任务等权目标下的单时隙奖励：r_t = -(N_t * mean_d) / N_ep。

    normalized_mean_delay 是当前时隙的逐任务平均归一化完成时延；
    slot_task_count 为当前时隙任务数；episode_task_total 为回合开始前固定的
    回合任务总数（与策略无关，由冻结轨迹逐秒车辆数统计得到）。逐时隙求和
    得到 -J_delay；不包含缓存命中、缓存更新或移动成本权重。
    """
    if (isinstance(normalized_mean_delay, bool)
            or not math.isfinite(float(normalized_mean_delay)) or float(normalized_mean_delay) < 0):
        raise ValueError('Reward requires a finite nonnegative per-slot mean normalized delay')
    if isinstance(slot_task_count, bool) or not isinstance(slot_task_count, int) or slot_task_count < 1:
        raise ValueError('Reward requires the positive current slot task count')
    if (isinstance(episode_task_total, bool) or not isinstance(episode_task_total, int)
            or episode_task_total < 1):
        raise ValueError('Reward requires a fixed positive episode task total')
    return -slot_task_count * float(normalized_mean_delay) / episode_task_total


def delay_utility(normalized_mean_delay):
    """缓存提案比较用：任务集合相同的两个快照按归一化平均时延比较，越小越好。"""
    if (isinstance(normalized_mean_delay, bool)
            or not math.isfinite(float(normalized_mean_delay)) or float(normalized_mean_delay) < 0):
        raise ValueError('Cache comparison requires a finite nonnegative per-slot mean normalized delay')
    return -float(normalized_mean_delay)
