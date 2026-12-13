"""模型2式(39)—(55)、(76)—(87)：因果采集和完整回合PPO。

采集前冻结旧联合策略与Critic；训练从零状态重放全部基础时隙，不重新采样动作或事件。
事件区间奖励无折扣累计，按事件序号计算团队GAE；仅对非退化策略事件优化Actor。
"""
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, field
import math

import torch

from training.cache_lstm_mappo import (cache_action_distribution, feasible_cache_actions, slot_local_inputs,
                              global_features, cache_update_cost, hit_rates, task_weighted_delay_reward, positive)
from training.cache_lstm_mappo import CACHE_TRAINING_SEMANTICS
from simulation.cache_manager import observe_local_unmet_demand
from simulation.task_generation import TASK_TYPES


@dataclass(frozen=True)
class TriggerParameters:
    ema_delta: float
    granularity: str
    strategy: str
    supply_gap_threshold: float | None = None
    rising_edge_only: bool = False

    def __post_init__(self):
        if type(self.ema_delta) not in (int, float) or not 0 <= self.ema_delta < 1:
            raise ValueError('EMA retention must be in [0,1)')
        if (self.granularity != 'node_service' or self.strategy != 'node_service_unmet_demand_ema_v1'
                or self.supply_gap_threshold is not None
                or self.rising_edge_only is not False):
            raise ValueError('Cache updates require the node-service unmet-demand EMA trigger')


@dataclass
class CacheEvent:
    slot: int
    global_state: tuple
    actions: dict
    old_log_probabilities: dict
    masks: dict
    old_value: float
    previous_cache: dict
    triggered_services: dict
    committed: bool
    interval_end_exclusive: int | None = None
    interval_reward: float | None = None
    done: bool | None = None


@dataclass
class CacheEpisode:
    policy_fingerprint: str
    local_inputs: dict
    hidden_states: dict
    events: list = field(default_factory=list)
    rewards: list = field(default_factory=list)
    initial_reward: float | None = None
    terminal: bool = False
    training_semantics: str = CACHE_TRAINING_SEMANTICS


def eligible_unmet_demand_services(slot, counts, unmet_ema, sizes, capacities):
    """返回当前缺口可由该节点新增服务改善且容量可行的服务集合。"""
    eligible = {node: [] for node in slot.cache_state}
    if slot.slot < 2:
        return {node: () for node in eligible}
    for (node, service), (requests, unmet_requests) in counts.items():
        cache = slot.cache_state[node]
        if (requests > 0 and unmet_requests > 0 and unmet_ema.get((node, service), 0.0) > 0
                and cache.service_instances is not None and not cache.service_instances[service]
                and service in sizes and sizes[service] <= capacities.get(node, -1)):
            eligible[node].append(service)
    return {node: tuple(sorted(services)) for node, services in eligible.items()}


class FrozenCollectionBatch:
    """每个同策略采集批次只创建一次，所有独立回合共享此快照。"""
    def __init__(self, networks, *, deterministic=False):
        self.networks = deepcopy(networks).eval()
        self.fingerprint = networks.fingerprint()
        self.deterministic = deterministic
        for parameter in self.networks.parameters():
            parameter.requires_grad_(False)

    def episode(self, environment, service_sizes_bit, statistics, trigger, episode_task_total,
                backhaul_rate_bps, cache_reference_times_s, *, communication=None, service_references=None):
        return CacheEpisodeRunner(self, environment, service_sizes_bit, statistics,
                                  trigger, episode_task_total, backhaul_rate_bps, cache_reference_times_s,
                                  communication=communication,service_references=service_references)


class CacheEpisodeRunner:
    def __init__(self, batch, environment, sizes, statistics, trigger, episode_task_total, rate, cost_references,
                 *, communication=None, service_references=None):
        self.batch, self.environment = batch, environment
        self.networks = batch.networks
        self.sizes = dict(sizes)
        if environment.cache_service_sizes_bit is None or dict(environment.cache_service_sizes_bit) != self.sizes:
            raise ValueError('Collector sizes must match the initialized CacheManager')
        self.statistics = deepcopy(statistics)
        if not isinstance(statistics, Mapping):
            raise ValueError('Fixed training-set feature statistics must be explicitly configured')
        self.trigger, self.episode_task_total, self.rate = trigger, episode_task_total, rate
        self.completed_task_count = 0
        if (isinstance(episode_task_total, bool) or not isinstance(episode_task_total, int)
                or episode_task_total < 1):
            raise ValueError('Episode reward requires a fixed positive task total known before the episode')
        self.cost_references = dict(cost_references or {})
        if set(sizes) != set(TASK_TYPES) or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in sizes.values()):
            raise ValueError('Need explicit positive integer service sizes for IDs 1..10')
        if tuple(n.node_id for n in environment.edge_nodes) != self.networks.node_ids:
            raise ValueError('Actor IDs must match actual environment nodes')
        if self.networks.topology_id is not None and self.networks.topology_id != environment.topology_id:
            raise ValueError('Collector topology differs from policy topology')
        self.capacities = {n.node_id: n.cache_capacity_bit for n in environment.edge_nodes}
        if any(v is None for v in self.capacities.values()):
            raise ValueError('Node cache capacities are missing')
        self.states = {n: actor.zero_state() for n, actor in self.networks.actors.items()}
        self.loads = {n: 0. for n in self.networks.node_ids}
        self.ema = None
        self.local_unmet_ema = {}
        self.cache_signal = None
        self.communication = communication
        self.service_references = service_references
        if communication is None or service_references is None:
            raise ValueError('Communication-aware observation requires the active channel and per-service references')
        self.pending = None
        self._settled_hit_rates = None
        self.record = CacheEpisode(batch.fingerprint,
            {n: [] for n in self.networks.node_ids}, {n: [] for n in self.networks.node_ids})

    def begin_slot(self, slot, previous_uav_velocities, score_cache):
        """触发判定和动作前编码当前描述，返回有效快照。
        
        两类事件同时发生时，调用方先用更新后的缓存处理UAV目标控制，再评价当前卸载与效用。
        此处不能提前推进当前UAV位置。
        """
        if self.record.terminal or self.pending is not None or slot.slot != len(self.record.rewards) + 1:
            raise ValueError('Slots must be sequential and each preceding slot must be finished')
        if slot.slot != self.environment.current_slot:
            raise ValueError('Need the current actual environment snapshot')
        self._settled_hit_rates = None
        potential = self.communication.potential_solo_rates(slot)
        ema_before_observation = dict(self.local_unmet_ema)
        counts = observe_local_unmet_demand(slot, potential, self.local_unmet_ema,
                                            self.trigger.ema_delta)
        observation_rates = potential
        inputs = slot_local_inputs(slot, self.loads, self.statistics,
                                   potential_rates=observation_rates,references=self.service_references)
        with torch.no_grad():
            for node, actor in self.networks.actors.items():
                self.states[node] = actor.encode(inputs[node], self.states[node])
                self.record.local_inputs[node].append(inputs[node])
                self.record.hidden_states[node].append(tuple(t.detach().cpu().clone() for t in self.states[node]))
        triggered_services = eligible_unmet_demand_services(
            slot, counts, self.local_unmet_ema, self.sizes, self.capacities)
        triggered = any(triggered_services.values())
        self.cache_signal = None
        cost = 0.
        if triggered:
            global_state = global_features(
                slot, self.networks, self.loads, self.ema, previous_uav_velocities,
                unmet_ema=self.local_unmet_ema, triggered_services=triggered_services,
                total_slots=self.environment.num_slots)
            actions, logps, masks = {}, {}, {}
            previous_cache = {node: tuple(slot.cache_state[node].service_instances[f] for f in TASK_TYPES)
                              for node in self.networks.node_ids}
            with torch.no_grad():
                old_value = float(self.networks.critic(global_state).item())
                for node, actor in self.networks.actors.items():
                    candidates = feasible_cache_actions(self.sizes, self.capacities[node], previous_cache[node],
                                                        triggered_services[node])
                    if self.batch.deterministic:
                        vectors, scores = cache_action_distribution(actor, self.states[node][0], candidates)
                        chosen = tuple(vectors[int(scores.argmax())].tolist())
                        action, logp, mask = actor.configuration(self.states[node][0], candidates, action=chosen)
                    else:
                        action, logp, mask = actor.configuration(self.states[node][0], candidates)
                    if action not in candidates:
                        raise ValueError(f'Actor proposed a deployment outside the recorded mask for {node}')
                    actions[node], logps[node], masks[node] = action, float(logp.item()), mask
            observations = {
                node: {f: dict(requests=counts[node, f][0], unmet_requests=counts[node, f][1],
                               unmet_ratio=counts[node, f][1] / counts[node, f][0],
                               unmet_ema=self.local_unmet_ema[node, f])
                       for f in services}
                for node, services in triggered_services.items() if services
            }
            self.cache_signal = dict(eligible=observations, applied=False, outcome='policy_kept_cache')
            if actions != previous_cache:
                vectors = {node: dict(zip(TASK_TYPES, action, strict=True)) for node, action in actions.items()}
                preview, added = self.environment.preview_cache_event(slot, vectors)
                proposed_cost = cache_update_cost(added, self.rate, self.cost_references)
                baseline_value = score_cache(slot, 0., observation_rates)
                proposed_value = score_cache(preview, proposed_cost, observation_rates)
                if not all(math.isfinite(v) for v in (baseline_value, proposed_value)):
                    raise ValueError('Cache comparison requires finite system utilities')
                accepted = proposed_value > baseline_value and not math.isclose(
                    proposed_value, baseline_value, rel_tol=1e-12, abs_tol=1e-12)
                self.cache_signal.update(outcome='rejected_utility', baseline_utility=baseline_value,
                                         proposed_utility=proposed_value, proposed_added_bits=dict(added))
                if accepted:
                    slot, actual_added = self.environment.apply_cache_event(slot, vectors)
                    if actual_added != added or slot.cache_state != preview.cache_state:
                        raise ValueError('Committed cache differs from the evaluated proposal')
                    # 对已接受的部署重算同一观测，不把同一时隙作为第二次 EMA 更新。
                    observe_local_unmet_demand(
                        slot, potential, self.local_unmet_ema, self.trigger.ema_delta,
                        baseline_ema=ema_before_observation, reset_satisfied=True)
                    cost = proposed_cost
                    self.cache_signal.update(outcome='committed', applied=True)
            self.record.events.append(CacheEvent(slot.slot, global_state, actions, logps, masks, old_value,
                                                previous_cache, triggered_services, self.cache_signal['applied']))
        self.pending = (slot, cost, observation_rates)
        return slot, triggered, cost

    def finish_slot(self, normalized_mean_delay, normalized_previous_movement_cost, node_loads):
        """实际奖励 r_t = -(N_t * mean_d) / N_ep；命中率仅作诊断，移动成本只记录。"""
        if self.pending is None or self.record.terminal:
            raise ValueError('No unfinished current slot')
        if set(node_loads) != set(self.loads) or any(v is None or not math.isfinite(float(v)) or v < 0 for v in node_loads.values()):
            raise ValueError('Need actual finite nonnegative demand loads for every node')
        slot, cost, potential = self.pending
        expected_hit, actual_hit = hit_rates(slot, communication=self.communication, potential_rates=potential)
        reward = task_weighted_delay_reward(normalized_mean_delay, len(slot.tasks), self.episode_task_total)
        self.completed_task_count += len(slot.tasks)
        self.record.rewards.append(float(reward))
        self.ema = actual_hit if self.ema is None else self.trigger.ema_delta * self.ema + (1-self.trigger.ema_delta)*actual_hit
        self.loads = dict(node_loads)
        self.pending = None
        self._settled_hit_rates = (slot.slot, expected_hit, actual_hit)
        return reward

    def settled_hit_rates(self, slot):
        if self._settled_hit_rates is None or self._settled_hit_rates[0] != slot:
            raise ValueError(f'No settled hit rates for slot {slot}')
        return self._settled_hit_rates[1:]

    def end_episode(self):
        if self.pending is not None or self.record.terminal or not self.record.rewards:
            raise ValueError('Finish each slot before terminating a nonempty episode')
        if len(self.record.rewards) != self.environment.num_slots:
            raise ValueError('PPO requires complete declared episodes, not truncated prefixes')
        if self.completed_task_count != self.episode_task_total:
            raise ValueError('Completed episode tasks differ from the frozen reward denominator')
        events, rewards = self.record.events, self.record.rewards
        first = events[0].slot if events else len(rewards)+1
        self.record.initial_reward = math.fsum(rewards[:first-1])
        for i, event in enumerate(events):
            stop = events[i+1].slot if i+1 < len(events) else len(rewards)+1
            event.interval_end_exclusive = stop
            event.interval_reward = math.fsum(rewards[event.slot-1:stop-1])
            event.done = i == len(events)-1
        self.record.terminal = True
        return self.record


@dataclass(frozen=True)
class EventGAETarget:
    """本批次固定的事件TD、团队优势及价值目标。"""
    done: bool
    next_old_value: float
    td_residual: float
    advantage: float
    value_target: float


def event_gae_targets(episode, lambda_gae):
    """式（81a）—（81c）、（87），独立回合内按事件倒序递推。"""
    validate_lambda_gae(lambda_gae)
    if not episode.terminal or vars(episode).get('training_semantics') != CACHE_TRAINING_SEMANTICS:
        raise ValueError('Need complete event-GAE episode; legacy Monte Carlo rollouts are incompatible')
    events = episode.events
    if any(event.slot < 2 or event.slot > len(episode.rewards) for event in events) or any(a.slot >= b.slot for a,b in zip(events,events[1:])):
        raise ValueError('Need strictly ordered actual cache events')
    targets = [None]*len(events)
    advantage = 0.
    for i in range(len(events)-1,-1,-1):
        event = events[i]
        stop = events[i+1].slot if i+1 < len(events) else len(episode.rewards)+1
        done = i == len(events)-1
        reward = math.fsum(episode.rewards[event.slot-1:stop-1])
        if event.done is not done or event.interval_end_exclusive != stop or event.interval_reward != reward:
            raise ValueError('Event interval reward/terminal metadata mismatch')
        if not math.isfinite(event.old_value) or not math.isfinite(reward):
            raise ValueError('Need finite old values and event rewards')
        next_value = 0. if done else events[i+1].old_value
        delta = reward + next_value - event.old_value
        advantage = delta + lambda_gae * (0. if done else advantage)
        target = event.old_value + advantage
        if not all(math.isfinite(x) for x in (delta,advantage,target)):
            raise ValueError('Non-finite event GAE target')
        targets[i] = EventGAETarget(done,next_value,delta,advantage,target)
    return tuple(targets)


def validate_lambda_gae(value):
    """GAE参数须显式配置，不提供经验默认值。"""
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('lambda_gae must be explicitly configured in [0,1]')


def replay_candidates(episode, nodes, sizes, capacities):
    """动作可行域由采集时记录的动作前部署与触发集合唯一确定。"""
    return {(event.slot, node): feasible_cache_actions(sizes, capacities[node], event.previous_cache[node],
                                                        event.triggered_services[node])
            for event in episode.events for node in nodes}


def replay_episode(networks, episode, sizes, capacities, verify_old_hidden=False, *, entropy_by_node=None, nodes=None, candidates_by_event=None):
    """从零状态重算完整循环计算图，保持已采样动作不变。"""
    if not episode.terminal:
        raise ValueError('Need a complete terminal episode')
    events = {event.slot: event for event in episode.events}
    result = {node: [] for node in networks.node_ids}
    for node, actor in networks.actors.items():
        if nodes is not None and node not in nodes:
            continue
        state = actor.zero_state()
        inputs = episode.local_inputs[node]
        if len(inputs) != len(episode.rewards):
            raise ValueError('Missing base-slot recurrent observations')
        for index, values in enumerate(inputs, 1):
            state = actor.encode(values, state)
            if verify_old_hidden:
                saved = episode.hidden_states[node][index-1]
                if any(not torch.allclose(x.detach().cpu(), y, atol=1e-6, rtol=1e-5) for x, y in zip(state, saved)):
                    raise ValueError('Stored hidden/memory state differs from old-policy replay')
            if index in events:
                event = events[index]
                candidates = (candidates_by_event[index, node] if candidates_by_event is not None else
                    feasible_cache_actions(sizes, capacities[node], event.previous_cache[node],
                                           event.triggered_services[node]))
                _, logp, masks = actor.configuration(state[0], candidates, event.actions[node])
                if masks != event.masks[node]:
                    raise ValueError('Recorded action-prefix masks cannot be restored')
                result[node].append(logp)
                if entropy_by_node is not None and len(candidates) > 1:
                    with torch.no_grad():
                        _, scores = cache_action_distribution(actor, state[0], candidates)
                        log_probabilities = scores.log_softmax(dim=0)
                        entropy_by_node[node].append(float(-(log_probabilities.exp()*log_probabilities).sum()))
    return result


@dataclass(frozen=True)
class PPOParameters:
    clip_epsilon: float
    actor_learning_rate: float
    critic_learning_rate: float
    epochs: int
    lambda_gae: float
    gradient_clip_norm: float
    target_kl: float

    def __post_init__(self):
        validate_lambda_gae(self.lambda_gae)
        if not 0 < positive(self.clip_epsilon, 'epsilon') < 1:
            raise ValueError('PPO epsilon must lie in (0,1)')
        positive(self.actor_learning_rate, 'actor learning rate')
        positive(self.critic_learning_rate, 'critic learning rate')
        positive(self.gradient_clip_norm, 'gradient clip norm')
        positive(self.target_kl, 'target KL')
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError('PPO epochs must be an explicit positive integer')


@dataclass(frozen=True)
class TrainingSchedule:
    max_episodes: int

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in vars(self).values()):
            raise ValueError('Training schedule requires explicit positive integer counts')


def value_statistics(values, targets):
    """每个事件有一对集中价值估计和目标；目标恒定时解释方差无定义。"""
    values, targets = values.detach().double(), targets.detach().double()
    if (values.ndim != 1 or values.shape != targets.shape or not values.numel()
            or not torch.isfinite(values).all() or not torch.isfinite(targets).all()):
        raise ValueError('Expected finite scalar value and target for each event')
    variance = targets.var(unbiased=False)
    residual = targets - values
    return {'mse': float(residual.square().mean()),
            'explained_variance': (float(1 - residual.var(unbiased=False) / variance)
                                   if float(variance) > 1e-12 else None),
            'prediction_mean': float(values.mean()), 'prediction_std': float(values.std(unbiased=False)),
            'target_mean': float(targets.mean()), 'target_std': float(targets.std(unbiased=False))}


class CachePPOTrainer:
    def __init__(self, networks, parameters, sizes, capacities):
        self.networks, self.parameters = networks, parameters
        self.sizes, self.capacities = dict(sizes), dict(capacities)
        self.actor_optimizers = {node: torch.optim.Adam(actor.parameters(), lr=parameters.actor_learning_rate)
                                 for node, actor in networks.actors.items()}
        self.critic_optimizer = torch.optim.Adam(networks.critic.parameters(), lr=parameters.critic_learning_rate)

    def update(self, episodes):
        """显式训练入口，环境采集不会自动调用。"""
        if not episodes or any(not e.terminal for e in episodes):
            raise ValueError('Need one or more independent complete episodes')
        if len({id(e) for e in episodes}) != len(episodes):
            raise ValueError('Do not count a duplicate episode as an independent rollout')
        fingerprint = self.networks.fingerprint()
        if any(e.policy_fingerprint != fingerprint for e in episodes):
            raise ValueError('On-policy batch must share current frozen actor/LSTM/critic version')
        if any(vars(e).get('training_semantics') != CACHE_TRAINING_SEMANTICS for e in episodes):
            raise ValueError('Legacy Monte Carlo rollouts cannot be used as event-GAE training data')
        count = sum(len(e.events) for e in episodes)
        domains = tuple(replay_candidates(episode, self.networks.node_ids, self.sizes, self.capacities)
                        for episode in episodes)
        valid_masks = tuple({node: tuple(
            len(domain[event.slot, node]) > 1
            and any(mask == (True, True) for mask in event.masks[node])
            and math.isfinite(event.old_log_probabilities[node])
            and event.old_log_probabilities[node] < 0.
            for event in episode.events)
            for node in self.networks.node_ids} for episode, domain in zip(episodes, domains, strict=True))
        actor_samples = {node: sum(sum(mask[node]) for mask in valid_masks)
                         for node in self.networks.node_ids}
        actor_episode_coverage = {node: sum(any(mask[node]) for mask in valid_masks)
                                  for node in self.networks.node_ids}
        sample_counts = {'actor_valid_samples_by_node': actor_samples,
                         'actor_valid_samples_total': sum(actor_samples.values()),
                         'actor_valid_episode_count_by_node': actor_episode_coverage,
                         'kl_estimate_single_sample_by_node': {node: value == 1 for node, value in actor_samples.items()},
                         'kl_estimate_single_episode_by_node': {node: actor_episode_coverage[node] == 1
                                                                for node in actor_samples},
                         'critic_valid_samples': count,
                         'actors_without_valid_samples': sum(value == 0 for value in actor_samples.values())}
        if count == 0:
            return {'skipped': True, 'event_count': 0, **sample_counts,
                    'actor_gradient_steps_by_node': dict.fromkeys(actor_samples, 0),
                    'critic_gradient_steps': 0}
        # 修改任何参数前先核对采集动作的概率。
        initial_kl = {node: [] for node in self.networks.node_ids}
        with torch.no_grad():
            for episode, valid, domain in zip(episodes, valid_masks, domains, strict=True):
                for event in episode.events:
                    value = float(self.networks.critic(event.global_state))
                    if not math.isclose(value,event.old_value,abs_tol=1e-5,rel_tol=1e-5):
                        raise ValueError('Old Critic value does not match frozen pre-action state')
                replayed = replay_episode(self.networks, episode, self.sizes, self.capacities, True,
                                          candidates_by_event=domain)
                for node in self.networks.node_ids:
                    for index, (logp, event) in enumerate(zip(replayed[node], episode.events)):
                        if not math.isclose(float(logp), event.old_log_probabilities[node], abs_tol=1e-5, rel_tol=1e-5):
                            raise ValueError('Old log probability differs from actual sampled action')
                        if valid[node][index]:
                            log_ratio = logp-event.old_log_probabilities[node]
                            initial_kl[node].append(float(log_ratio.exp()-1-log_ratio))
        # 优化前只构造一次不可变目标及旧概率副本，所有轮次共用。
        targets = tuple(event_gae_targets(e,self.parameters.lambda_gae) for e in episodes)
        raw_advantages = [target.advantage for episode_targets, masks in zip(targets, valid_masks)
                          for index, target in enumerate(episode_targets)
                          if any(masks[node][index] for node in self.networks.node_ids)]
        advantage_mean = math.fsum(raw_advantages) / len(raw_advantages) if raw_advantages else 0.
        advantage_std = (math.sqrt(math.fsum((value-advantage_mean)**2 for value in raw_advantages)
                                   / len(raw_advantages)) if raw_advantages else 0.)
        normalized_targets = tuple(tuple(
            ((target.advantage-advantage_mean)/(advantage_std+1e-8)
             if advantage_std > 1e-8 else 0.) for target in episode_targets)
            for episode_targets in targets)
        normalized_advantages = [value for values, masks in zip(normalized_targets, valid_masks)
                                 for index, value in enumerate(values)
                                 if any(masks[node][index] for node in self.networks.node_ids)]
        normalized_mean = math.fsum(normalized_advantages)/len(normalized_advantages) if normalized_advantages else 0.
        advantage_statistics = {
            'raw_mean': advantage_mean, 'raw_std': advantage_std,
            'normalized_mean': normalized_mean,
            'normalized_std': (math.sqrt(math.fsum((value-normalized_mean)**2
                                           for value in normalized_advantages)/len(normalized_advantages))
                               if normalized_advantages else 0.),
            'valid_event_count': len(raw_advantages), 'near_zero_variance': advantage_std <= 1e-8}
        old_logs = tuple({n:tuple(event.old_log_probabilities[n] for event in e.events)
                          for n in self.networks.node_ids} for e in episodes)
        active_nodes = {node for node, samples in actor_samples.items() if samples}
        self.last_targets = targets
        summaries = []
        stop_actors = []
        actor_steps = dict.fromkeys(actor_samples, 0)
        stopped_nodes = set()
        final_actor_stats = {}
        critic_before = self._critic_statistics(episodes, targets)
        td = [target.td_residual for row in targets for target in row]
        for _ in range(self.parameters.epochs):
            entropies = {node: [] for node in self.networks.node_ids}
            replayed = [
                replay_episode(self.networks, episode, self.sizes, self.capacities, entropy_by_node=entropies, nodes=active_nodes, candidates_by_event=domain)
                for episode, domain in zip(episodes, domains, strict=True)
            ]
            actor_losses = {}
            actor_gradient_norms = {}
            approximate_kl_by_node = {}
            clip_fraction_by_node = {}
            for node in self.networks.node_ids:
                if node not in active_nodes:
                    actor_gradient_norms[node] = None
                    approximate_kl_by_node[node] = 0.
                    clip_fraction_by_node[node] = 0.
                    continue
                terms = []
                for logs, advantages, old, masks in zip(replayed, normalized_targets, old_logs, valid_masks):
                    for logp, advantage_value, old_logp, valid in zip(logs[node], advantages, old[node], masks[node]):
                        if not valid:
                            continue
                        log_ratio = logp - old_logp
                        ratio = log_ratio.exp()
                        advantage = logp.new_tensor(advantage_value)
                        terms.append(torch.minimum(ratio*advantage,
                            ratio.clamp(1-self.parameters.clip_epsilon, 1+self.parameters.clip_epsilon)*advantage))
                loss = -torch.stack(terms).mean()
                if not bool(torch.isfinite(loss)):
                    raise ValueError(f'Non-finite Actor loss for {node}')
                optimizer = self.actor_optimizers[node]
                optimizer.zero_grad()
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(self.networks.actors[node].parameters(),
                                                           self.parameters.gradient_clip_norm))
                if not math.isfinite(norm):
                    raise ValueError(f'Non-finite Actor gradient for {node}')
                actor_gradient_norms[node] = norm
                optimizer.step()
                actor_steps[node] += 1
                actor_losses[node] = float(loss.detach())
            critic_loss, critic_norm = self.critic_step(episodes, targets)
            ratio_max_by_node, ratio_p95_by_node, episode_kl_by_node = {}, {}, {}
            with torch.no_grad():
                post_replayed = [replay_episode(self.networks, episode, self.sizes, self.capacities, nodes=active_nodes,
                                                candidates_by_event=domain)
                                 for episode, domain in zip(episodes, domains, strict=True)]
                for node in self.networks.node_ids:
                    if node not in active_nodes:
                        cached = final_actor_stats.get(node, {})
                        approximate_kl_by_node[node] = cached.get('kl', 0.)
                        clip_fraction_by_node[node] = cached.get('clip', 0.)
                        ratio_max_by_node[node] = cached.get('max')
                        ratio_p95_by_node[node] = cached.get('p95')
                        episode_kl_by_node[node] = cached.get('episode_kl', [])
                        continue
                    per_episode_log_ratios = [
                        [logp-old_logp for logp, old_logp, valid in zip(logs[node], old[node], masks[node]) if valid]
                        for logs, old, masks in zip(post_replayed, old_logs, valid_masks)]
                    log_ratios = torch.stack([value for values in per_episode_log_ratios for value in values])
                    ratios = log_ratios.exp()
                    if not bool(torch.isfinite(ratios).all()):
                        raise ValueError(f'Non-finite post-update policy ratio for {node}')
                    kl_terms = ratios-1-log_ratios
                    approximate_kl_by_node[node] = float(kl_terms.mean())
                    stacked = (torch.stack(values) for values in per_episode_log_ratios if values)
                    episode_kl_by_node[node] = [float((row.exp()-1-row).mean()) for row in stacked]
                    clip_fraction_by_node[node] = float(((ratios-1).abs() > self.parameters.clip_epsilon).float().mean())
                    ratio_max_by_node[node] = float(ratios.max())
                    ratio_p95_by_node[node] = float(torch.quantile(ratios, .95))
                    final_actor_stats.setdefault(node, {})['kl_standard_error'] = (
                        float(kl_terms.std(unbiased=True)/math.sqrt(len(ratios)))
                        if len(ratios) > 1 else None)
                critic_after = self._critic_statistics(episodes, targets)
                explained_variance = critic_after['explained_variance']
            entropy_by_node = {node: (math.fsum(values)/len(values) if values else
                                     final_actor_stats.get(node, {}).get('entropy', 0.))
                               for node, values in entropies.items()}
            sampled_nodes = {node for node, samples in actor_samples.items() if samples}
            actor_count = len(sampled_nodes)
            summaries.append({
                'actor_losses': {**{node: row['loss'] for node, row in final_actor_stats.items()
                                   if 'loss' in row}, **actor_losses},
                'actor_optimized_nodes': sorted(active_nodes),
                'critic_loss': float(critic_loss.detach()),
                'entropy': math.fsum(entropy_by_node[node] for node in sampled_nodes)/actor_count if actor_count else 0.,
                'entropy_by_node': entropy_by_node,
                'approximate_kl': math.fsum(approximate_kl_by_node[node] for node in sampled_nodes)/actor_count if actor_count else 0.,
                'approximate_kl_by_node': approximate_kl_by_node,
                'approximate_kl_by_episode_by_node': episode_kl_by_node,
                'clip_fraction': math.fsum(clip_fraction_by_node[node] for node in sampled_nodes)/actor_count if actor_count else 0.,
                'clip_fraction_by_node': clip_fraction_by_node,
                'ratio_max_by_node': ratio_max_by_node, 'ratio_p95_by_node': ratio_p95_by_node,
                'explained_variance': explained_variance,
                'actor_gradient_norms': actor_gradient_norms,
                'critic_gradient_norm': critic_norm if math.isfinite(critic_norm) else None,
                'actor_learning_rates': {node: opt.param_groups[0]['lr']
                                         for node, opt in self.actor_optimizers.items()},
                'critic_learning_rate': self.critic_optimizer.param_groups[0]['lr'],
            })
            stop_actors = [node for node in active_nodes
                           if approximate_kl_by_node[node] > self.parameters.target_kl]
            summaries[-1]['kl_stop_triggering_actors'] = sorted(stop_actors)
            for node in active_nodes:
                final_actor_stats[node] = {
                    'kl_standard_error': final_actor_stats[node]['kl_standard_error'],
                    'kl': approximate_kl_by_node[node], 'clip': clip_fraction_by_node[node],
                    'max': ratio_max_by_node[node], 'p95': ratio_p95_by_node[node],
                    'episode_kl': episode_kl_by_node[node],
                    'entropy': entropy_by_node[node], 'loss': actor_losses[node],
                    'gradient_norm': actor_gradient_norms[node],
                }
            stopped_nodes.update(stop_actors)
            active_nodes.difference_update(stop_actors)
        return {'skipped': False, 'event_count': count, **sample_counts,
                'advantage_statistics': advantage_statistics,
                'critic_before': critic_before, 'critic_after': critic_after,
                'td_residual_mean': math.fsum(td)/len(td),
                'td_residual_std': float(torch.tensor(td, dtype=torch.float64).std(unbiased=False)),
                'actual_ppo_epochs': len(summaries), 'target_kl': self.parameters.target_kl,
                'stopped_for_kl': bool(stopped_nodes),
                'kl_stop_triggering_actors': sorted(stopped_nodes),
                'kl_stop_reason_by_node': {node: ('target_kl_exceeded' if node in stopped_nodes else
                    'no_valid_samples' if not actor_samples[node] else 'epoch_budget_completed')
                    for node in actor_samples},
                'actor_final_statistics': final_actor_stats,
                'actor_kl_before_by_node': {node: math.fsum(values)/len(values) if values else None
                                          for node, values in initial_kl.items()},
                'actor_actual_epochs_by_node': actor_steps,
                'actor_gradient_steps_by_node': actor_steps,
                'critic_gradient_steps': len(summaries), 'epochs': summaries}

    def critic_step(self, episodes, targets):
        """One original half-MSE update on the fixed event targets, without touching Actors."""
        errors = []
        for episode, row in zip(episodes, targets, strict=True):
            for event, target in zip(episode.events, row, strict=True):
                value = self.networks.critic(event.global_state)
                errors.append((value - value.new_tensor(target.value_target)).square())
        loss = torch.stack(errors).sum() / (2 * len(errors))
        if not bool(torch.isfinite(loss)):
            raise ValueError('Non-finite Critic loss')
        self.critic_optimizer.zero_grad()
        loss.backward()
        norm = float(torch.nn.utils.clip_grad_norm_(self.networks.critic.parameters(),
                                                   self.parameters.gradient_clip_norm))
        if not math.isfinite(norm):
            raise ValueError('Non-finite Critic gradient')
        self.critic_optimizer.step()
        return loss, norm

    def _critic_statistics(self, episodes, targets):
        with torch.no_grad():
            pairs = [(self.networks.critic(event.global_state), target.value_target)
                     for episode, row in zip(episodes, targets, strict=True)
                     for event, target in zip(episode.events, row, strict=True)]
            values, expected = zip(*pairs)
            return value_statistics(torch.stack(values), torch.tensor(expected, dtype=torch.float64))
