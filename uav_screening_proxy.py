"""在一次 UAV 控制内复用独占链路，并批量汇总候选代理效用。"""

from dataclasses import replace
import math

import numpy as np

from simulation_environment import VehicleState, calculate_vehicle_reachability
from task_generation import TASK_TYPES, ZIPF_PROBABILITIES
from uav_mobility_controller import movement_cost
from uav_target_optimizer import EvaluationUnavailable


_HIT_PROBABILITY = tuple(sum(float(ZIPF_PROBABILITIES[f-1]) for f in TASK_TYPES if mask & (1 << (f-1)))
                         for mask in range(1 << len(TASK_TYPES)))


class _ProxyStep:
    def __init__(self, evaluator, step, cache):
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

        self.fixed_cost = np.full(self.bits.shape, np.inf)
        self.fixed_hits = np.zeros(len(self.vehicles), dtype=np.intp)
        self.uav_links = {}
        self.cloud_delay = None
        for rsu in evaluator.slot.rsus:
            cost, hits = self.node(rsu)
            np.minimum(self.fixed_cost, cost, out=self.fixed_cost)
            self.fixed_hits |= hits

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
            cost[:, indices] = np.where(legal[:, indices], values, np.inf)
        return cost, np.where(admitted, service_mask, 0)

    def aggregate(self, uavs, positions):
        cost = self.fixed_cost.copy()
        hits = self.fixed_hits.copy()
        for node in uavs:
            xy = positions[node.node_id]
            key = node.node_id, xy
            if key not in self.uav_links:
                self.uav_links[key] = self.node(replace(node, position_xy_m=xy, fixed_position=False))
            node_cost, node_hits = self.uav_links[key]
            np.minimum(cost, node_cost, out=cost)
            hits |= node_hits
        cloud = np.isinf(cost)
        if cloud.any():
            if self.cloud_delay is None:
                self.cloud_delay = (self.bits / self.cloud.shared_upload_capacity_bit_per_s
                                    + self.cycles / self.cloud.shared_cpu_capacity_cycle_per_s)
            np.copyto(cost, self.cloud_delay, where=cloud)
        expected = sum(_HIT_PROBABILITY[mask] for mask in hits) / len(hits)
        delay = math.fsum(math.fsum(row) / len(row) for row in cost / self.references) / len(cost)
        return expected, delay


class PreparedProxy:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        cache = {}
        for node, state in evaluator.slot.cache_state.items():
            flags = tuple(state.service_instances[f] for f in TASK_TYPES)
            cache[node] = (np.array(flags, dtype=np.bool_), sum(flag << i for i, flag in enumerate(flags)))
        self.steps = tuple(_ProxyStep(evaluator, step, cache) for step in range(1, evaluator.demand.horizon+1))
        self.scores = {}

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
