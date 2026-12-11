"""模型2式(39)—(55)、(76)—(87)：因果采集和完整回合PPO。

采集前冻结旧联合策略与Critic；训练从零状态重放全部基础时隙，不重新采样动作或事件。
事件区间奖励无折扣累计，按事件序号计算团队GAE；不引入熵项或按事件数归一化Actor。
"""
from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, field
import math

import torch

from training.cache_lstm_mappo import (cache_action_distribution, slot_local_inputs, global_features, cache_update_cost,
                              system_utility, positive)
from training.cache_lstm_mappo import CACHE_TRAINING_SEMANTICS
from simulation.cache_manager import supply_gap_value
from simulation.task_generation import TASK_TYPES


@dataclass(frozen=True)
class TriggerParameters:
    ema_delta: float
    hit_threshold: float
    supply_gap_threshold: float | None = None
    rising_edge_only: bool = False

    def __post_init__(self):
        if (any(not isinstance(v, (int, float)) or isinstance(v, bool)
                for v in (self.ema_delta, self.hit_threshold))
            or not math.isfinite(self.ema_delta) or not math.isfinite(self.hit_threshold)
            or not 0 <= self.ema_delta < 1 or not 0 <= self.hit_threshold <= 1):
            raise ValueError('Need delta in [0,1) and H_th in [0,1]')
        gap = self.supply_gap_threshold
        if gap is not None and (isinstance(gap,bool) or not isinstance(gap,(int,float)) or not math.isfinite(gap) or gap < 0):
            raise ValueError('Supply gap threshold must be finite and nonnegative')
        if type(self.rising_edge_only) is not bool:
            raise ValueError('缓存事件边沿开关必须为布尔值')

    def conditions(self, hit_ema, gap_ema):
        hit = hit_ema is not None and hit_ema < self.hit_threshold
        gap = (self.supply_gap_threshold is not None and gap_ema is not None
               and gap_ema > self.supply_gap_threshold)
        return hit, gap


@dataclass
class CacheEvent:
    slot: int
    global_state: tuple
    actions: dict
    old_log_probabilities: dict
    masks: dict
    old_value: float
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


class FrozenCollectionBatch:
    """每个同策略采集批次只创建一次，所有独立回合共享此快照。"""
    def __init__(self, networks):
        self.networks = deepcopy(networks).eval()
        self.fingerprint = networks.fingerprint()
        for parameter in self.networks.parameters():
            parameter.requires_grad_(False)

    def episode(self, environment, service_sizes_bit, statistics, trigger, weights,
                backhaul_rate_bps, cache_reference_times_s, *, communication=None, service_references=None):
        return CacheEpisodeRunner(self, environment, service_sizes_bit, statistics,
                                  trigger, weights, backhaul_rate_bps, cache_reference_times_s,
                                  communication=communication,service_references=service_references)


class CacheEpisodeRunner:
    def __init__(self, batch, environment, sizes, statistics, trigger, weights, rate, cost_references,
                 *, communication=None, service_references=None):
        self.batch, self.environment = batch, environment
        self.networks = batch.networks
        self.sizes = dict(sizes)
        if environment.cache_service_sizes_bit is None or dict(environment.cache_service_sizes_bit) != self.sizes:
            raise ValueError('Collector sizes must match the initialized CacheManager')
        self.statistics = deepcopy(statistics)
        if not isinstance(statistics, Mapping):
            raise ValueError('Fixed training-set feature statistics must be explicitly configured')
        self.trigger, self.weights, self.rate = trigger, weights, rate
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
        self.gap_ema = None
        self.cache_condition = False
        self.cache_signal = None
        self.communication = communication
        self.service_references = service_references
        self.channel_observation = (trigger.supply_gap_threshold is not None
            or any('upload_mean' in stat for stat in self.statistics.values())
            or (communication is not None and communication.quality_gate))
        if self.channel_observation and (communication is None or service_references is None):
            raise ValueError('Communication-aware observation requires the active channel and per-service references')
        self.pending = None
        self._settled_hit_rates = None
        self.record = CacheEpisode(batch.fingerprint,
            {n: [] for n in self.networks.node_ids}, {n: [] for n in self.networks.node_ids})

    def begin_slot(self, slot, previous_uav_velocities):
        """触发判定和动作前编码当前描述，返回有效快照。
        
        两类事件同时发生时，调用方先用更新后的缓存处理UAV目标控制，再评价当前卸载与效用。
        此处不能提前推进当前UAV位置。
        """
        if self.record.terminal or self.pending is not None or slot.slot != len(self.record.rewards) + 1:
            raise ValueError('Slots must be sequential and each preceding slot must be finished')
        if slot.slot != self.environment.current_slot:
            raise ValueError('Need the current actual environment snapshot')
        self._settled_hit_rates = None
        potential = self.communication.potential_solo_rates(slot) if self.channel_observation else None
        inputs = slot_local_inputs(slot, self.loads, self.statistics,
                                   potential_rates=potential,references=self.service_references)
        with torch.no_grad():
            for node, actor in self.networks.actors.items():
                self.states[node] = actor.encode(inputs[node], self.states[node])
                self.record.local_inputs[node].append(inputs[node])
                self.record.hidden_states[node].append(tuple(t.detach().cpu().clone() for t in self.states[node]))
        hit_low, gap_high = self.trigger.conditions(self.ema, self.gap_ema)
        condition = slot.slot >= 2 and (hit_low or gap_high)
        triggered = condition and (not self.trigger.rising_edge_only or not self.cache_condition)
        self.cache_condition = condition
        if self.trigger.supply_gap_threshold is not None:
            self.cache_signal = dict(previous_hit_ema=self.ema, previous_supply_gap_ema=self.gap_ema,
                                     hit_low=hit_low, gap_high=gap_high, condition=condition)
        cost = 0.
        if triggered:
            global_state = global_features(slot, self.networks, self.loads, self.ema, previous_uav_velocities)
            actions, logps, masks = {}, {}, {}
            with torch.no_grad():
                old_value = float(self.networks.critic(global_state).item())
                for node, actor in self.networks.actors.items():
                    action, logp, mask = actor.configuration(self.states[node][0], self.sizes, self.capacities[node])
                    actions[node], logps[node], masks[node] = action, float(logp.item()), mask
            vectors = {node: dict(zip(TASK_TYPES, action)) for node, action in actions.items()}
            added = {node: sum(self.sizes[f] * max(vectors[node][f] - slot.cache_state[node].service_instances[f], 0)
                               for f in TASK_TYPES) for node in actions}
            # 修改CacheManager前检查所需成本参数。
            cost = cache_update_cost(added, self.rate, self.cost_references)
            slot, actual_added = self.environment.apply_cache_event(slot, vectors)
            if dict(actual_added) != added:
                raise ValueError('Collector service sizes differ from CacheManager sizes')
            self.record.events.append(CacheEvent(slot.slot, global_state, actions, logps, masks, old_value))
        self.pending = (slot, cost, potential)
        return slot, triggered, cost

    def finish_slot(self, normalized_mean_delay, normalized_previous_movement_cost, node_loads):
        """实际G(t)仅记录一次，再更新实际命中率EMA及历史负载。"""
        if self.pending is None or self.record.terminal:
            raise ValueError('No unfinished current slot')
        if set(node_loads) != set(self.loads) or any(v is None or not math.isfinite(float(v)) or v < 0 for v in node_loads.values()):
            raise ValueError('Need actual finite nonnegative demand loads for every node')
        slot, cost, potential = self.pending
        utility, expected_hit, actual_hit = system_utility(
            slot, normalized_mean_delay, cost, normalized_previous_movement_cost,
            self.weights, potential_rates=potential, return_hit_rates=True)
        self.record.rewards.append(float(utility))
        self.ema = actual_hit if self.ema is None else self.trigger.ema_delta * self.ema + (1-self.trigger.ema_delta)*actual_hit
        if self.trigger.supply_gap_threshold is not None:
            gap = supply_gap_value(slot,potential,self.service_references)
            self.gap_ema = gap if self.gap_ema is None else self.trigger.ema_delta*self.gap_ema + (1-self.trigger.ema_delta)*gap
        self.loads = dict(node_loads)
        self.pending = None
        self._settled_hit_rates = (slot.slot, expected_hit, actual_hit)
        return utility

    def settled_hit_rates(self, slot):
        if self._settled_hit_rates is None or self._settled_hit_rates[0] != slot:
            raise ValueError(f'No settled hit rates for slot {slot}')
        return self._settled_hit_rates[1:]

    def end_episode(self):
        if self.pending is not None or self.record.terminal or not self.record.rewards:
            raise ValueError('Finish each slot before terminating a nonempty episode')
        if len(self.record.rewards) != self.environment.num_slots:
            raise ValueError('PPO requires complete declared episodes, not truncated prefixes')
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


def replay_episode(networks, episode, sizes, capacities, verify_old_hidden=False, *, entropy_by_node=None):
    """从零状态重算完整循环计算图，保持已采样动作不变。"""
    if not episode.terminal:
        raise ValueError('Need a complete terminal episode')
    events = {event.slot: event for event in episode.events}
    result = {node: [] for node in networks.node_ids}
    for node, actor in networks.actors.items():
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
                _, logp, masks = actor.configuration(state[0], sizes, capacities[node], event.actions[node])
                if masks != event.masks[node]:
                    raise ValueError('Recorded action-prefix masks cannot be restored')
                result[node].append(logp)
                if entropy_by_node is not None:
                    with torch.no_grad():
                        _, scores = cache_action_distribution(actor, state[0], sizes, capacities[node])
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

    def __post_init__(self):
        validate_lambda_gae(self.lambda_gae)
        if not 0 < positive(self.clip_epsilon, 'epsilon') < 1:
            raise ValueError('PPO epsilon must lie in (0,1)')
        positive(self.actor_learning_rate, 'actor learning rate')
        positive(self.critic_learning_rate, 'critic learning rate')
        positive(self.gradient_clip_norm, 'gradient clip norm')
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError('PPO epochs must be an explicit positive integer')


@dataclass(frozen=True)
class TrainingSchedule:
    max_episodes: int
    evaluation_interval_episodes: int
    evaluation_episodes: int
    early_stopping_patience: int

    def __post_init__(self):
        if any(type(value) is not int or value < 1 for value in vars(self).values()):
            raise ValueError('Training schedule requires explicit positive integer counts')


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
        if count == 0:
            return {'skipped': True, 'event_count': 0}
        # 修改任何参数前先核对采集动作的概率。
        with torch.no_grad():
            for episode in episodes:
                for event in episode.events:
                    value = float(self.networks.critic(event.global_state))
                    if not math.isclose(value,event.old_value,abs_tol=1e-5,rel_tol=1e-5):
                        raise ValueError('Old Critic value does not match frozen pre-action state')
                replayed = replay_episode(self.networks, episode, self.sizes, self.capacities, True)
                for node in self.networks.node_ids:
                    for logp, event in zip(replayed[node], episode.events):
                        if not math.isclose(float(logp), event.old_log_probabilities[node], abs_tol=1e-5, rel_tol=1e-5):
                            raise ValueError('Old log probability differs from actual sampled action')
        # 优化前只构造一次不可变目标及旧概率副本，所有轮次共用。
        targets = tuple(event_gae_targets(e,self.parameters.lambda_gae) for e in episodes)
        old_logs = tuple({n:tuple(event.old_log_probabilities[n] for event in e.events)
                          for n in self.networks.node_ids} for e in episodes)
        self.last_targets = targets
        summaries = []
        for _ in range(self.parameters.epochs):
            entropies = {node: [] for node in self.networks.node_ids}
            replayed = [
                replay_episode(self.networks, episode, self.sizes, self.capacities, entropy_by_node=entropies)
                for episode in episodes
            ]
            actor_losses = {}
            actor_gradient_norms = {}
            approximate_kl_by_node = {}
            clip_fraction_by_node = {}
            for node in self.networks.node_ids:
                terms = []
                log_ratios = []
                for logs, episode_targets, old in zip(replayed, targets, old_logs):
                    for logp, target, old_logp in zip(logs[node], episode_targets, old[node]):
                        log_ratio = logp - old_logp
                        ratio = log_ratio.exp()
                        log_ratios.append(log_ratio.detach())
                        advantage = logp.new_tensor(target.advantage)
                        terms.append(torch.minimum(ratio*advantage,
                            ratio.clamp(1-self.parameters.clip_epsilon, 1+self.parameters.clip_epsilon)*advantage))
                loss = -torch.stack(terms).sum() / len(episodes)
                optimizer = self.actor_optimizers[node]
                optimizer.zero_grad()
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(self.networks.actors[node].parameters(),
                                                           self.parameters.gradient_clip_norm))
                actor_gradient_norms[node] = norm if math.isfinite(norm) else None
                log_ratios = torch.stack(log_ratios)
                approximate_kl_by_node[node] = float((log_ratios.expm1() - log_ratios).mean())
                clipped = (log_ratios.expm1().abs() > self.parameters.clip_epsilon)
                clip_fraction_by_node[node] = float(clipped.float().mean())
                optimizer.step()
                actor_losses[node] = float(loss.detach())
            errors = []
            for episode, episode_targets in zip(episodes,targets):
                for event, target in zip(episode.events,episode_targets):
                    value = self.networks.critic(event.global_state)
                    errors.append((value - value.new_tensor(target.value_target)).square())
            critic_loss = torch.stack(errors).sum() / (2 * count)
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_norm = float(torch.nn.utils.clip_grad_norm_(self.networks.critic.parameters(),
                                                              self.parameters.gradient_clip_norm))
            self.critic_optimizer.step()
            entropy_by_node = {node: math.fsum(values)/len(values) for node, values in entropies.items()}
            actor_count = len(self.networks.node_ids)
            summaries.append({
                'actor_losses': actor_losses, 'critic_loss': float(critic_loss.detach()),
                'entropy': math.fsum(entropy_by_node.values())/actor_count,
                'entropy_by_node': entropy_by_node,
                'approximate_kl': math.fsum(approximate_kl_by_node.values())/actor_count,
                'approximate_kl_by_node': approximate_kl_by_node,
                'clip_fraction': math.fsum(clip_fraction_by_node.values())/actor_count,
                'clip_fraction_by_node': clip_fraction_by_node,
                'actor_gradient_norms': actor_gradient_norms,
                'critic_gradient_norm': critic_norm if math.isfinite(critic_norm) else None,
                'actor_learning_rates': {node: opt.param_groups[0]['lr']
                                         for node, opt in self.actor_optimizers.items()},
                'critic_learning_rate': self.critic_optimizer.param_groups[0]['lr'],
            })
        return {'skipped': False, 'event_count': count, 'epochs': summaries}
