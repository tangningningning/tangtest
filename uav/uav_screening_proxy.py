"""在一次 UAV 控制内复用独占链路，并批量汇总候选代理效用。"""

from dataclasses import dataclass, replace
import math

import numpy as np

from simulation.simulation_environment import VehicleState, calculate_vehicle_reachability
from simulation.task_generation import TASK_TYPES, ZIPF_PROBABILITIES
from uav.uav_mobility_controller import movement_cost
from uav.uav_target_optimizer import EvaluationUnavailable


_HIT_PROBABILITY = tuple(sum(float(ZIPF_PROBABILITIES[f-1]) for f in TASK_TYPES if mask & (1 << (f-1)))
                         for mask in range(1 << len(TASK_TYPES)))


@dataclass(frozen=True)
class UtilityBound:
    steps: tuple
    expected_hit: float
    delay_lower_bound: float
    movement_cost: float

    @property
    def score(self):
        return math.fsum(self.steps)


class _ProxyStep:
    def __init__(self, evaluator, step, cache, baseline=None):
        self.model = evaluator.parameters.communication_model
        self.cache = cache
        self.geometry_cache = evaluator.geometry_cache
        self.gain_cache = evaluator.gain_cache
        self.cloud = evaluator.slot.cloud
        points = evaluator.demand.inside_by_step[step-1]
        self.vehicles = tuple(sorted(points))
        slot = evaluator.slot
        self.vehicles_at_step = tuple(VehicleState(v, slot.slot+step, slot.source_time_s+step, *points[v], None, None)
                                      for v in self.vehicles)
        tasks = tuple(evaluator.tasks[(scenario, step)] for scenario in range(evaluator.parameters.scenario_count))
        if any(tuple(t.vehicle_id for t in group) != self.vehicles for group in tasks):
            raise EvaluationUnavailable(('proxy_scenario_vehicle_order_mismatch',))
        self.services = np.array([[t.service_type - 1 for t in g] for g in tasks], dtype=np.intp)
        self.bits = np.array([[t.data_bits for t in g] for g in tasks], dtype=np.float64)
        self.cycles = np.array([[t.cpu_cycles for t in g] for g in tasks], dtype=np.float64)
        self.references = np.array([[evaluator.references_by_step[(s, step)][t.task_id] for t in g]
                                    for s, g in enumerate(tasks)], dtype=np.float64)

        if baseline is not None and (not self.vehicles or any(
                not np.isfinite(values).all() or (values <= 0).any()
                for values in (self.bits, self.cycles, self.references))):
            raise EvaluationUnavailable(('proxy_requires_positive_finite_task_inputs',))
        self.normalized_bits = self.bits / self.references
        self.normalized_cycles = self.cycles / self.references
        self.cpu_terms = {}
        self.cloud_roots = None
        self.combined_bounds = {}
        if baseline is not None:
            capacities = (self.cloud.shared_upload_capacity_bit_per_s, self.cloud.shared_cpu_capacity_cycle_per_s,
                          *(node.compute_capacity_cycle_per_s for node in (*slot.rsus, *slot.uavs)))
            if any(value is None or not math.isfinite(value) or value <= 0 for value in capacities):
                raise EvaluationUnavailable(('proxy_requires_positive_finite_resource_capacities',))
            for node in (*slot.rsus, *slot.uavs):
                cpu = self.normalized_cycles / node.compute_capacity_cycle_per_s
                self.cpu_terms[node.node_id] = cpu, np.sqrt(cpu)
            self.cloud_roots = (np.sqrt(self.normalized_bits / capacities[0]),
                                np.sqrt(self.normalized_cycles / capacities[1]))
        self.link_counts = np.arange(1, len(self.vehicles)+1, dtype=np.float64)

        self.fixed_cost = np.full(self.bits.shape, np.inf)
        self.fixed_dual = np.full(self.bits.shape, np.inf)
        self.fixed_hits = np.zeros(len(self.vehicles), dtype=np.intp)
        self.fixed_nodes = []
        self.uav_links = {}
        self.cloud_delay = None
        self.prices = {}
        self.penalty = np.zeros(len(tasks))
        self.shared_bound = baseline is not None
        node_links = {}
        if baseline is not None and self.model.parameters.urban is not None:
            assignment = np.asarray(baseline)
            # 非负价格只影响上界松紧。原地卸载的拥塞程度用来选价。
            for node in (*slot.rsus, *slot.uavs):
                links = self.node(node)
                node_links[node.node_id] = links
                if links[2] is None:
                    continue
                members = assignment == node.node_id
                counts = np.maximum(1, members.sum(axis=1, keepdims=True))
                increase = 1/self._rate(links[2], links[3], counts+1) - 1/self._rate(links[2], links[3], counts)
                bandwidth_price = np.sum(np.where(members, self.normalized_bits*increase, 0.),
                                         axis=1, keepdims=True)*counts
                cpu_price = np.sum(np.where(members, self.cpu_terms[node.node_id][1], 0.),
                                   axis=1, keepdims=True)**2
                self.prices[node.node_id] = np.maximum(0., bandwidth_price), cpu_price
                self.penalty += (self.prices[node.node_id][0]+cpu_price)[:, 0]
        for rsu in evaluator.slot.rsus:
            links = node_links.get(rsu.node_id) or self.node(rsu)
            cost, hits, dual = self._node_terms(rsu, links)
            np.minimum(self.fixed_cost, cost, out=self.fixed_cost)
            np.minimum(self.fixed_dual, dual, out=self.fixed_dual)
            self.fixed_hits |= hits
            self.fixed_nodes.append((rsu, cost, links[2], links[3]))

    def node(self, node):
        services, service_mask = self.cache[node.node_id]
        urban = self.model.parameters.urban
        relations = [calculate_vehicle_reachability(v, (node,), link_geometry_cache=self.geometry_cache,
                     vehicle_antenna_height_m=urban.vehicle_antenna_m if urban else 0.)
                     for v in self.vehicles_at_step]
        distances = np.array([r.distances_m[node.node_id] for r in relations], dtype=np.float64)
        known_coverage = [r.within_coverage[node.node_id] for r in relations]
        if any(value is None for value in known_coverage):
            raise EvaluationUnavailable(('proxy_coverage_unavailable',))
        covered = np.array(known_coverage, dtype=np.bool_)
        gains = {}
        if urban:
            covered_ids = np.flatnonzero(covered)
            observations = self.model.urban_measurements(node,
                [self.vehicles_at_step[i].position_xy_m for i in covered_ids], self.gain_cache)
            gains = {i: row[0] for i, row in zip(covered_ids, observations)}
        admitted = covered.copy()
        if self.model.quality_gate:
            for i, gain in gains.items():
                admitted[i] = self.model.qualifies(self.vehicles[i], node.node_id, gain)
        legal = admitted & services[self.services]
        cost = np.full(self.bits.shape, np.inf)
        indices = np.flatnonzero(legal.any(axis=0))
        if len(indices):
            rates = np.array([self.model.solo_edge_rate_bps(node, self.vehicles[i], distances[i],
                              gain_cache=self.gain_cache, channel_gain=gains.get(i))
                              for i in indices], dtype=np.float64)
            values = self.bits[:, indices] / rates + self.cycles[:, indices] / node.compute_capacity_cycle_per_s
            if self.shared_bound and not np.isfinite(values[legal[:, indices]]).all():
                # 数值溢出不等于节点不合法，不能把该任务判为强制 Cloud。
                raise EvaluationUnavailable(('proxy_unrepresentable_legal_edge_cost',))
            cost[:, indices] = np.where(legal[:, indices], values, np.inf)
        bandwidths = self.model.parameters.edge_bandwidth_hz_by_node or {}
        bandwidth = bandwidths.get(node.node_id)
        snr = None
        if self.shared_bound and urban is not None and bandwidth is not None:
            snr = np.ones(len(self.vehicles))
            for i in indices:
                snr[i] = self.model.full_band_snr(self.vehicles[i], node.node_id, gains[i])
        return cost, np.where(admitted, service_mask, 0), snr, bandwidth

    def _rate(self, snr, bandwidth, counts):
        eta = np.log1p(snr*counts) / math.log(2.)
        cap = self.model.parameters.max_spectral_efficiency_bps_hz
        return bandwidth/counts*(np.minimum(eta, cap) if cap is not None else eta)

    def _node_terms(self, node, links):
        cost, hits, snr, bandwidth = links
        if snr is None or node.node_id not in self.prices or not np.isfinite(cost).any():
            return cost, hits, cost/self.references
        # 对每个任务放松整数分组。带宽份额为 1/k，CPU 份额为 f/F，两种份额各自不超过 1。
        bandwidth_price, cpu_price = self.prices[node.node_id]
        rates = self._rate(snr[:, None], bandwidth, self.link_counts)
        upload = self.normalized_bits[..., None]/rates
        dual = np.min(upload+bandwidth_price[..., None]/self.link_counts, axis=-1)
        dual += 2.*np.sqrt(self.cpu_terms[node.node_id][0]*cpu_price)
        return cost, hits, np.where(np.isfinite(cost), dual, np.inf)

    def _combined(self, uavs, positions):
        cost = self.fixed_cost.copy()
        hits = self.fixed_hits.copy()
        dual = self.fixed_dual.copy()
        nodes = list(self.fixed_nodes)
        for node in uavs:
            xy = positions[node.node_id]
            key = node.node_id, xy
            if key not in self.uav_links:
                moved = replace(node, position_xy_m=xy, fixed_position=False)
                links = self.node(moved)
                self.uav_links[key] = (*self._node_terms(moved, links), links[2], links[3])
            node_cost, node_hits, node_dual, snr, bandwidth = self.uav_links[key]
            np.minimum(cost, node_cost, out=cost)
            np.minimum(dual, node_dual, out=dual)
            hits |= node_hits
            nodes.append((node, node_cost, snr, bandwidth))
        return cost, dual, sum(_HIT_PROBABILITY[mask] for mask in hits)/len(hits), nodes

    def aggregate(self, uavs, positions):
        cost, _, expected, _ = self._combined(uavs, positions)
        cloud = np.isinf(cost)
        if cloud.any():
            if self.cloud_delay is None:
                self.cloud_delay = (self.bits / self.cloud.shared_upload_capacity_bit_per_s
                                    + self.cycles / self.cloud.shared_cpu_capacity_cycle_per_s)
            np.copyto(cost, self.cloud_delay, where=cloud)
        delay = math.fsum(math.fsum(row) / len(row) for row in cost / self.references) / len(cost)
        return expected, delay

    def bound(self, uavs, positions):
        geometry = tuple((node.node_id, positions[node.node_id]) for node in uavs)
        if geometry not in self.combined_bounds:
            self.combined_bounds[geometry] = self._bound_at_positions(uavs, positions)
        return self.combined_bounds[geometry]

    def _bound_at_positions(self, uavs, positions):
        cost, dual, expected, nodes = self._combined(uavs, positions)
        cloud = np.isinf(cost)
        # Cloud C0 强制成员与有合法边缘节点的任务互斥。先分别比较三个边缘下界，再加云成本。
        edge_solo = np.sum(cost/self.references, where=~cloud, axis=1)
        edge_dual = np.sum(dual, where=~cloud, axis=1)-self.penalty
        # 唯一合法边节点的任务必在该节点，先计其人数和 CPU 根和；可选任务加入时至少再占一份。
        eligibility = [np.isfinite(values) for _, values, _, _ in nodes]
        unique = np.sum(eligibility, axis=0) == 1
        forced_lower = np.full(self.bits.shape, np.inf)
        for (node, values, snr, bandwidth), legal in zip(nodes, eligibility, strict=True):
            if not legal.any():
                continue
            forced = unique & legal
            cpu, roots = self.cpu_terms[node.node_id]
            root_sum = np.sum(np.where(forced, roots, 0.), axis=1, keepdims=True)
            compute = np.where(forced, roots*root_sum, cpu+2*roots*root_sum)
            if snr is None:
                upload = values/self.references-cpu
            else:
                counts = np.maximum(1, forced.sum(axis=1, keepdims=True)+~forced)
                upload = self.normalized_bits/self._rate(snr, bandwidth, counts)
            np.minimum(forced_lower, np.where(legal, upload+compute, np.inf), out=forced_lower)
        edge_forced = np.sum(forced_lower, where=~cloud, axis=1)
        # C0 规则确定强制上云集合，对该集合直接使用共享上传/CPU 的最小总成本。
        cloud_up, cloud_cpu = (np.where(cloud, roots, 0.) for roots in self.cloud_roots)
        cloud_cost = cloud_up.sum(axis=1)**2 + cloud_cpu.sum(axis=1)**2
        edge_cost = np.maximum(np.maximum(edge_solo, edge_dual), edge_forced)
        return expected, float((edge_cost+cloud_cost).mean()/len(self.vehicles))


class PreparedProxy:
    def __init__(self, evaluator, baseline_assignments=None):
        self.evaluator = evaluator
        if baseline_assignments is not None:
            weights = evaluator.parameters.utility_weights
            policy = evaluator.parameters.reference_policy
            if (getattr(policy, 'raw', False) or any(not math.isfinite(value) or value < 0 for value in
                    (weights.alpha_hit, weights.alpha_delay, weights.beta_movement))):
                raise EvaluationUnavailable(('proxy_requires_normalized_nonnegative_utility_weights',))
        cache = {}
        for node, state in evaluator.slot.cache_state.items():
            if baseline_assignments is not None and (state.service_instances is None or any(
                    state.service_instances.get(f) not in (0, 1) for f in TASK_TYPES)):
                raise EvaluationUnavailable(('proxy_requires_verified_binary_cache',))
            flags = tuple(state.service_instances[f] for f in TASK_TYPES)
            cache[node] = (np.array(flags, dtype=np.bool_), sum(flag << i for i, flag in enumerate(flags)))
        self.steps = tuple(_ProxyStep(evaluator, step, cache, None if baseline_assignments is None else
                            [baseline_assignments[step, scenario]
                             for scenario in range(evaluator.parameters.scenario_count)])
                           for step in range(1, evaluator.demand.horizon+1))
        self.scores = {}
        self.bounds = {}

    def bound(self, key, path, velocities):
        if key not in self.bounds:
            e = self.evaluator
            weights = e.parameters.utility_weights
            hits, delays, costs, steps = [], [], [], []
            for step, inputs in enumerate(self.steps, 1):
                hit, delay = inputs.bound(e.slot.uavs, path[step])
                cost = movement_cost(velocities[step-1], e.motion)
                hits.append(hit)
                delays.append(delay)
                costs.append(cost)
                steps.append(weights.alpha_hit*hit - weights.alpha_delay*delay - weights.beta_movement*cost)
            if not all(math.isfinite(score) for score in steps):
                raise EvaluationUnavailable(('nonfinite_screening_bound',))
            self.bounds[key] = UtilityBound(tuple(steps), math.fsum(hits)/len(hits),
                                            math.fsum(delays)/len(delays), math.fsum(costs))
        return self.bounds[key]

    def score(self, key, path, velocities):
        if key not in self.scores:
            e = self.evaluator
            weights = e.parameters.utility_weights
            score = 0.
            for step, inputs in enumerate(self.steps, 1):
                hit, delay = inputs.aggregate(e.slot.uavs, path[step])
                score += (weights.alpha_hit * hit - weights.alpha_delay * delay
                          - weights.beta_movement * movement_cost(velocities[step-1], e.motion))
            if not math.isfinite(score):
                raise EvaluationUnavailable(('nonfinite_screening_utility',))
            self.scores[key] = score
        return self.scores[key]
