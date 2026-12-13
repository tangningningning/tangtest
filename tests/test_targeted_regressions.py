"""上界认证、三机回退、输入预检和卸载计数的定向回归。"""

from contextlib import redirect_stdout
from dataclasses import replace
import importlib
import io
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import torch

from core.parameter_initialization import TaskReferenceProvider
from network.communication_model import CommunicationModel, CommunicationParameters
from optimization.offloading_ga import SolverWork, solve_task_offloading_ga
from optimization.offloading_inputs import GAParameters, GARandomness, build_legal_node_sets, ga_snapshot_identity
from optimization.solve_snapshot import build_solve_snapshot
from experiments.joint_slot import run_joint_slot
from simulation.simulation_environment import (
    CacheSnapshot, CloudState, EnvironmentConfigurationError, EnvironmentSlot, Model2Environment, RSUState,
    UAVState, VehicleReachability, VehicleState,
)
from simulation.cache_manager import CacheManager, observe_local_unmet_demand
from simulation.task_generation import TASK_TYPES, Task
from training.cache_lstm_mappo import feasible_cache_actions, task_weighted_delay_reward
from training.cache_mappo_training import CacheEpisodeRunner, TriggerParameters, eligible_unmet_demand_services
from uav.uav_mobility_controller import MotionParameters, MotionUnavailable, joint_trajectory, movement_cost
from uav.uav_target_optimizer import EvaluationUnavailable, ForwardEvaluationParameters, ForwardEvaluator, PredictedDemand


def fixture():
    positions = {'UAV:U0': (0., 0.), 'UAV:U1': (10., 0.), 'UAV:U2': (20., 0.)}
    bounds = ((-30., -30.), (40., 40.))
    uavs = tuple(UAVState(n, n, xy, 10., 20., 15., 3., 10, 6e9) for n, xy in positions.items())
    rsus = tuple(RSUState(n, n, xy, 300., 10, 12e9)
                 for n, xy in (('RSU:R0', (-20., 10.)), ('RSU:R1', (-10., 10.))))
    cache = {n.node_id: CacheSnapshot(n.node_id, {f: int(f == 1) for f in TASK_TYPES}, 10, 1, True, 1, 1,
                                     'initialized', ()) for n in (*rsus, *uavs)}
    points = {'v1': (1., 1.), 'v2': (2., 1.), 'v3': (3., 1.)}
    slots = EnvironmentSlot(1, 1., tuple(points), {}, (), (), (), rsus, uavs, CloudState('Cloud:C0', TASK_TYPES, 2e7, 2e10),
                            cache, {}, {}, (), (), bounds, 'test-topology')
    motion = MotionParameters(1., bounds, 3., dict.fromkeys(positions, 15.), dict.fromkeys(positions, 2.),
                              dict.fromkeys(positions, 100.))
    regions = {'RSU:R0': {'count': 3, 'center_xy_m': (2., 1.)}}
    return slots, motion, positions, PredictedDemand(2, (points, points), (regions, regions), True)


def evaluation_case(reference_s=2.):
    slot, motion, positions, demand = fixture()
    model = CommunicationModel(CommunicationParameters(beta_g=1., alpha_g=2., beta_L=1., alpha_L=2.,
        beta_N=.01, alpha_N=2., eta_1=9.61, eta_2=.16, edge_bandwidth_hz=2e7,
        vehicle_transmit_power_w=.2, noise_power_spectral_density_w_per_hz=5e-21))
    params = ForwardEvaluationParameters(
        communication_model=model, ga_parameters=GAParameters(4, 2, .8, .02, 0., 1, 1, 1, 10, 42),
        scenario_count=1, random_seed=42,
        ga_randomness=GARandomness(),
        reference_provider=TaskReferenceProvider({'mode': 'by_service',
            'by_service_s': dict.fromkeys(TASK_TYPES, reference_s)}),
        ga_identity_context={'dataset_id': 'fixture', 'topology_id': slot.topology_id, 'episode_id': 'fixture-1'},
        snapshot_provenance={'configuration_sha256': 'fixture', 'dataset_sha256': 'fixture'})
    def prepare(evaluator):
        evaluator.reference_provider = params.reference_provider
        evaluator.tasks = {(0, tau): tuple(Task(f't{tau}-{v}', v, f, 100000, 1000000, tau+1)
            for v, f in zip(points, (1, 1, 10), strict=True))
            for tau, points in enumerate(demand.inside_by_step, 1)}
    evaluator = ForwardEvaluator(slot, demand, motion, 3, params, {}, None)
    prepare(evaluator)
    return evaluator, positions


class SolverRegression(unittest.TestCase):
    def test_reference_provider_checked_before_joint_step_and_lookahead_tasks(self):
        base, _ = evaluation_case()
        environment = Mock()
        args = (environment, None, None, None, None, None, None, None)
        with self.assertRaises(TypeError):
            run_joint_slot(*args)
        uniform = TaskReferenceProvider({'mode': 'uniform', 'uniform_s': 2.})
        for service_table in ({1: 2.}, dict.fromkeys(TASK_TYPES, 0.), dict.fromkeys(TASK_TYPES, float('inf'))):
            invalid = TaskReferenceProvider({'mode': 'by_service', 'by_service_s': dict.fromkeys(TASK_TYPES, 2.)})
            invalid._services = service_table
            with self.assertRaisesRegex(MotionUnavailable, 'by_service_s'):
                run_joint_slot(*args, reference_provider=invalid)
        for provider in (None, uniform):
            with self.assertRaisesRegex(MotionUnavailable, 'by_service'):
                run_joint_slot(*args, reference_provider=provider)
            params = replace(base.parameters, reference_provider=provider)
            evaluator = ForwardEvaluator(base.slot, base.demand, base.motion, base.total_slots, params, {}, None)
            with self.assertRaisesRegex(EvaluationUnavailable, 'by_service'):
                evaluator.prepare()
            self.assertEqual(evaluator.tasks, {})
        environment.step.assert_not_called()
        evaluator = ForwardEvaluator(base.slot, base.demand, base.motion, base.total_slots, base.parameters, {}, None)
        evaluator.prepare()
        self.assertIs(evaluator.reference_provider, base.parameters.reference_provider)
        self.assertTrue(evaluator.tasks)

    def test_slot_trace_reuses_settled_hit_rates(self):
        from experiments.episode import SlotTrace

        slot, _, _, _ = fixture()
        slot = replace(slot, tasks=(Task('actual-task', 'v1', 1, 100000, 1000000, 1),))
        collector = object.__new__(CacheEpisodeRunner)
        collector.pending = (slot, 0., None)
        collector.record = SimpleNamespace(terminal=False, rewards=[])
        collector.loads = {'RSU:R0': 0.}
        collector.episode_task_total = 1
        collector.completed_task_count = 0
        collector.communication = None
        collector.ema = None
        collector.trigger = SimpleNamespace(ema_delta=.8, supply_gap_threshold=None)
        collector._settled_hit_rates = None
        with self.assertRaisesRegex(ValueError, 'No settled hit rates for slot 1'):
            collector.settled_hit_rates(1)

        result = Mock(work=SolverWork(), best_fitness=.4, effective_random_seed=None)
        result.best_assignments = {}
        result.evaluation.task_delays = {'actual-task': {'completion_delay_s': .8, 'normalized_completion_delay': .4}}
        log = Mock(training_monitoring=False)
        components = SimpleNamespace(collector=collector, environment=Mock(),
                                     predictor=SimpleNamespace(last_forecast=None, last_slot=None))
        trace = SlotTrace(components, log, 'test-episode')
        trace.payloads = {'environment': {'snapshot': slot},
                          'cache': {'triggered': False, 'cost': 0., 'previous_loads': {}, 'previous_velocities': {}},
                          'ga_completed': {'loads': {}}, 'committed': {'seconds_by_stage': {}}}
        with patch('training.cache_mappo_training.hit_rates', return_value=(.7, .5)) as hit_rates:
            default = task_weighted_delay_reward(.4, 1, 1)
            self.assertEqual(default, -.4)
            hit_rates.reset_mock()
            reward = collector.finish_slot(.4, 0., {'RSU:R0': .3})
            motion = Mock(lookahead=None, interval_displacements={}, interval_velocities={},
                          next_positions={}, remaining_distance_by_node={}, targets={},
                          current_positions={}, velocities={}, trigger_diagnostic={})
            with patch('experiments.episode.extract_histories', return_value=((), {})):
                row = trace.complete(slot, motion, result, reward)
            hit_rates.assert_called_once()
        self.assertEqual((row['expected_hit_rate'], row['actual_hit_rate']), (.7, .5))
        self.assertEqual((row['delay_reward'], collector.ema, collector.record.rewards), (default, .5, [reward]))
        log.write.assert_called_once_with('slots', row)
        with self.assertRaisesRegex(ValueError, 'No settled hit rates for slot 2'):
            collector.settled_hit_rates(2)

    def test_unsupported_training_checkpoint_stage_is_rejected(self):
        from core.system_configuration import ConfigurationError
        from experiments.training import train_complete_batches

        system = SimpleNamespace(settings={'jobs': [{}]},
                                 make_trainer=Mock())
        log = Mock()
        with patch('experiments.training.restore_training_checkpoint', return_value=SimpleNamespace(stage='early_stopped')):
            with self.assertRaisesRegex(ConfigurationError, 'terminal training checkpoint'):
                train_complete_batches(system, log,
                    {'batch_size': 1, 'checkpoint_interval_episodes': 1},
                    resume_train_checkpoint=Path('unused.pt'))
        log.write.assert_not_called()

    def test_ga_population_unique_cloud_and_exact_lookahead(self):
        evaluator, positions = evaluation_case()
        future = evaluator.state((positions, positions), 1, evaluator.tasks[(0, 1)])
        params = evaluator.parameters
        def solve(slot, mode='lookahead', *, reuse=True):
            snapshot = build_solve_snapshot(slot, params.communication_model, mode=mode,
                reference_provider=params.reference_provider, provenance=params.snapshot_provenance,
                identity=ga_snapshot_identity(slot, params.ga_identity_context),
                ga_parameters=params.ga_parameters, ga_randomness=params.ga_randomness,
                cache_before=slot.cache_state, cache_update_cost=0.,
                uav_motion={'previous_velocities_m_per_s': dict.fromkeys(positions, (0., 0.))})
            self.assertTrue(snapshot.ready_for_solve, snapshot.readiness_issues)
            return solve_task_offloading_ga(snapshot, reuse_actual_evaluations=reuse)
        ga = solve(future)
        baseline = solve(future, reuse=False)
        self.assertEqual((ga.effective_random_seed, ga.best_assignments, ga.evaluation.task_delays,
                          ga.next_by_vehicle, ga.objective_history, ga.iterations),
                         (baseline.effective_random_seed, baseline.best_assignments, baseline.evaluation.task_delays,
                          baseline.next_by_vehicle, baseline.objective_history, baseline.iterations))
        self.assertEqual(len(ga.legal_sets.variable_task_ids), 2)
        self.assertEqual(ga.legal_sets.nodes_by_task['t1-v3'], (future.cloud.node_id,))
        self.assertNotIn(future.cloud.node_id, ga.legal_sets.nodes_by_task['t1-v1'])
        self.assertEqual(ga.iterations, 2)
        self.assertEqual(baseline.work, SolverWork(1, 1, 10, 10, 0))
        self.assertEqual(ga.work.ga_population_evaluations + ga.work.ga_population_cache_hits, 10)
        self.assertGreater(ga.work.ga_population_cache_hits, 0)
        self.assertEqual(ga.work.kkt_evaluations, 1)
        actual = solve(future, 'dynamic_joint')
        self.assertEqual(actual.best_assignments, ga.best_assignments)
        self.assertEqual(actual.work.ga_population_evaluations + actual.work.ga_population_cache_hits, 10)
        self.assertGreater(actual.work.ga_population_cache_hits, 0)
        self.assertEqual(actual.work.kkt_evaluations, 1)
        self.assertGreater(actual.work.kkt_node_evaluations, 0)
        unique = solve(replace(future, cache_state={
            n: replace(c, service_instances={f: 0 for f in TASK_TYPES}) for n, c in future.cache_state.items()}))
        self.assertEqual(len(unique.legal_sets.fixed_cloud_tasks), 3)
        self.assertEqual(unique.work, SolverWork(1, 0, 0, 1, 1))
        self.assertTrue(math.isfinite(evaluator.evaluate(positions)))
        self.assertEqual(evaluator.work.ga_solver_entry_calls, 2)
        kkt_after_first = evaluator.work.kkt_evaluations
        self.assertGreater(kkt_after_first, 0)
        evaluator.evaluate(positions)
        self.assertEqual(evaluator.work.kkt_evaluations, kkt_after_first)

    def test_ga_uses_one_normalized_snapshot_domain(self):
        from optimization.cpu_kkt import ReferenceTimePolicy
        from optimization.offloading_ga import normalized_fitness_for_system
        from optimization.offloading_inputs import OffloadingInputError

        evaluator, positions = evaluation_case()
        slot = evaluator.state((positions, positions), 1, evaluator.tasks[0, 1])
        params = evaluator.parameters
        values = {f: 1. + .15 * f for f in TASK_TYPES}
        provider = TaskReferenceProvider({'mode': 'by_service', 'by_service_s': values})

        def snapshot(state, reference_provider, policy=None):
            return build_solve_snapshot(state, params.communication_model, mode='lookahead',
                reference_provider=reference_provider, reference_policy=policy,
                provenance=params.snapshot_provenance,
                identity=ga_snapshot_identity(state, params.ga_identity_context),
                ga_parameters=replace(params.ga_parameters, directed_mutation_probability=1.),
                ga_randomness=params.ga_randomness)

        with self.assertRaisesRegex(OffloadingInputError, 'SolveSnapshot'):
            solve_task_offloading_ga(slot)
        for blocked in (snapshot(slot, None), snapshot(slot,
                TaskReferenceProvider({'mode': 'by_service', 'by_service_s': dict.fromkeys(TASK_TYPES, 2.)}),
                ReferenceTimePolicy(mode='uniform_raw_delay',
                                    uniform_reference_confirmed=True, uniform_reference_evidence='test only'))):
            result = solve_task_offloading_ga(blocked)
            self.assertEqual(result.status, 'snapshot_not_ready')
            self.assertEqual(result.work.kkt_evaluations, 0)

        # 纯 Cloud 与混合卸载均检查逐任务归一化及资源容量。
        no_services = replace(slot, cache_state={key: replace(cache,
            service_instances=dict.fromkeys(TASK_TYPES, 0)) for key, cache in slot.cache_state.items()})
        for state in (slot, no_services):
            current = snapshot(state, provider)
            cached = solve_task_offloading_ga(current)
            baseline = solve_task_offloading_ga(current, reuse_actual_evaluations=False)
            self.assertEqual(cached.objective_history, baseline.objective_history)
            self.assertEqual(cached.best_assignments, baseline.best_assignments)
            self.assertEqual(cached.evaluation.task_delays, baseline.evaluation.task_delays)
            self.assertEqual(cached.best_link_records, baseline.best_link_records)
            cpu_by_node, cloud_uplink = {}, []
            normalized = []
            for task in state.tasks:
                tid = task.task_id
                node = cached.best_assignments[tid]
                self.assertIn(node, current.legal.nodes_by_task[tid])
                cpu = cached.evaluation.cpu_by_task[tid]
                delay = cached.evaluation.task_delays[tid]
                self.assertEqual(cpu.reference_time_s, values[task.service_type])
                self.assertGreater(cpu.allocated_cpu_frequency_hz, 0)
                self.assertAlmostEqual(task.cpu_cycles / cpu.allocated_cpu_frequency_hz, cpu.compute_delay_s)
                self.assertAlmostEqual(delay['upload_delay_s'] + delay['compute_delay_s'],
                                       delay['completion_delay_s'])
                self.assertAlmostEqual(delay['completion_delay_s'] / values[task.service_type],
                                       delay['normalized_completion_delay'])
                cpu_by_node.setdefault(node, []).append(cpu.allocated_cpu_frequency_hz)
                if node == state.cloud.node_id:
                    cloud_uplink.append(cached.best_link_records[tid]['link'].rate_bps)
                normalized.append(delay['normalized_completion_delay'])
            for node, shares in cpu_by_node.items():
                limit = (state.cloud.shared_cpu_capacity_cycle_per_s if node == state.cloud.node_id
                         else current.edge_cpu_cycle_per_s[node])
                self.assertLessEqual(math.fsum(shares), limit)
            self.assertLessEqual(math.fsum(cloud_uplink), state.cloud.shared_upload_capacity_bit_per_s)
            self.assertAlmostEqual(normalized_fitness_for_system(cached), math.fsum(normalized)/len(normalized))

    def test_cloud_subset_with_optional_member(self):
        # 假设模型允许边缘可达任务改走云，固定成员的独占池最低成本仍是云成本下界。
        lower = sum(root**2 for root in (1., 2.))
        with_optional = (1.+2.)**2 + (2.+3.)**2
        self.assertLessEqual(lower, with_optional)
        self.assertGreater(lower+100., with_optional)

    def test_control_holds_target_without_predictions_and_settles_terminal_interval(self):
        from uav.uav_mobility_controller import UAVMobilityController
        from uav.uav_target_optimizer import TargetSelection

        slot, motion, positions, _ = fixture()
        controller = UAVMobilityController(motion, 1., 3)
        loads = dict.fromkeys((*positions, *(r.node_id for r in slot.rsus)), 0.)
        predictor, optimizer = Mock(), Mock()
        predictor.predict.return_value = SimpleNamespace(status='predicted', history_vehicle_ids=('v1',))
        targets = {node: (x, y+25.) for node, (x,y) in positions.items()}
        optimizer.select.return_value = TargetSelection(targets, 'selected', None, 0, 0)
        first = controller.decide(slot, loads, predictor, optimizer)
        self.assertEqual(first.current_positions, positions)
        self.assertTrue(all(math.hypot(*velocity) <= 15. for velocity in first.velocities.values()))
        self.assertEqual(first.previous_interval_cost, 0.)
        def observed(index, points):
            return replace(slot, slot=index, source_time_s=float(index),
                           uavs=tuple(replace(u, position_xy_m=points[u.node_id]) for u in slot.uavs))
        second = controller.decide(observed(2, first.next_positions), loads, predictor, optimizer)
        self.assertEqual(second.targets, targets)
        self.assertEqual(second.status, 'target_held')
        self.assertFalse(second.triggered)
        terminal = controller.decide(observed(3, second.next_positions), loads, predictor, optimizer)
        self.assertEqual(terminal.status, 'terminal_no_control')
        self.assertIsNone(terminal.velocities)
        self.assertAlmostEqual(terminal.previous_interval_cost, movement_cost(second.velocities, motion))
        self.assertEqual(terminal.current_positions, targets)
        predictor.predict.assert_called_once()
        optimizer.select.assert_called_once()

    def test_joint_phase_keeps_actual_geometry_and_settles_before_commit(self):
        from uav.uav_mobility_controller import MotionDecision
        from optimization.offloading_ga import normalized_fitness_for_system

        forecast, positions = evaluation_case()
        params = forecast.parameters
        raw = forecast.state((positions, positions), 1, forecast.tasks[0, 1])
        node = 'RSU:R0'
        cache = raw.cache_state[node]
        effective = replace(raw, cache_state={**raw.cache_state, node: replace(cache, version_slot=raw.slot,
            service_instances={**cache.service_instances, 10: 1})})
        env = Mock(num_slots=3, step_length_s=1.)
        env.step.return_value = raw
        controller = Mock(total_slots=3, parameters=forecast.motion, previous_velocities={})
        optimizer = Mock(total_slots=3, motion=forecast.motion, forward_parameters=params)
        next_positions = {node: (x, y+1.) for node,(x,y) in positions.items()}
        decision = MotionDecision(raw.slot, next_positions, dict.fromkeys(positions, (0.,1.)),
                                  next_positions, .005, {}, 'test_control', True, 'test', positions, {})
        actions = []
        def control(seen, previous, predictor, target_optimizer):
            self.assertIs(seen, effective)
            self.assertEqual({v.node_id: v.position_xy_m for v in seen.uavs}, positions)
            actions.append('control')
            return decision
        controller.decide.side_effect = control
        collector = Mock(environment=env, loads=dict.fromkeys(raw.cache_state, .1))
        def begin(current, previous_velocity, score_cache):
            self.assertIs(current, raw)
            score_cache(raw, 0., None)
            score_cache(effective, .01, None)
            actions.append('cache')
            return effective, True, .01
        collector.begin_slot.side_effect = begin
        solved = []
        def solve(snapshot):
            result = solve_task_offloading_ga(snapshot)
            solved.append((snapshot, result))
            actions.append('solve')
            return result
        def finish(delay, cost, loads):
            self.assertAlmostEqual(delay, normalized_fitness_for_system(solved[-1][1]))
            self.assertEqual(cost, .005)
            actions.append('settle')
            return -delay
        collector.finish_slot.side_effect = finish
        env.commit_uav_motion.side_effect = lambda *args: actions.append('commit')
        with patch('experiments.joint_slot.solve_task_offloading_ga', side_effect=solve):
            _, _, result, reward = run_joint_slot(env, collector, controller, Mock(), optimizer,
                params.communication_model, params.ga_parameters, {}, reference_provider=params.reference_provider,
                ga_randomness=params.ga_randomness, ga_identity_context=params.ga_identity_context,
                snapshot_provenance=params.snapshot_provenance)
        self.assertEqual(actions, ['solve','solve','cache','control','solve','settle','commit'])
        self.assertEqual(solved[-1][0].environment.tasks, raw.tasks)
        self.assertEqual(solved[-1][0].environment.cache_state, effective.cache_state)
        self.assertEqual(solved[-1][0].environment.uavs, raw.uavs)
        self.assertNotEqual(solved[1][0].snapshot_content_hash, solved[-1][0].snapshot_content_hash)
        self.assertEqual(solved[1][1].effective_random_seed, result.effective_random_seed)
        self.assertEqual(reward, -normalized_fitness_for_system(result))
        env.commit_uav_motion.assert_called_once_with(effective, next_positions)

    def test_three_uav_continuous_geometry_and_commit(self):
        slot, motion, positions, _ = fixture()
        crossed = {**positions, 'UAV:U0': positions['UAV:U1'], 'UAV:U1': positions['UAV:U0']}
        self.assertEqual(joint_trajectory(positions, crossed, 2, 1, motion, None, 1)[1],
                         'unsafe_continuous_separation')
        too_far = {**positions, 'UAV:U0': (-16., 0.)}
        self.assertEqual(joint_trajectory(positions, too_far, 2, 1, motion, None, 1)[1],
                         'new_target_outside_prediction_reach')
        env = object.__new__(Model2Environment)
        env._closed, env.current_slot, env.num_slots, env._last_motion_slot = False, 1, 2, 0
        env.rsus, env.uavs, env.step_length_s = slot.rsus, slot.uavs, 1.
        env.region_bounds_xy_m, env.urban_propagation = slot.region_bounds_xy_m, None
        for invalid in (crossed, too_far):
            with self.assertRaises(EnvironmentConfigurationError):
                env.commit_uav_motion(slot, invalid)
        target = {n: (x, y+1.) for n, (x, y) in positions.items()}
        ok, _, path, velocities = joint_trajectory(positions, target, 2, 1, motion, None, 1)
        self.assertTrue(ok)
        self.assertAlmostEqual(movement_cost(velocities[0], motion), .06)
        env.commit_uav_motion(slot, path[1])
        self.assertEqual({u.node_id: u.position_xy_m for u in env.uavs}, target)


class CacheTriggerRegression(unittest.TestCase):
    @staticmethod
    def slot_with_tasks(tasks, coverage_by_vehicle, deployed=None):
        slot, _, _, _ = fixture()
        nodes = tuple(n.node_id for n in (*slot.rsus, *slot.uavs))
        caches = {}
        deployed = deployed or {}
        for node, cache in slot.cache_state.items():
            services = dict(cache.service_instances)
            for service in deployed.get(node, ()):
                services[service] = 1
            caches[node] = replace(cache, service_instances=services, applies_to_slot=2)
        vehicles = {vehicle: VehicleState(vehicle, 2, 2., 1., 1., 0., None)
                    for vehicle in coverage_by_vehicle}
        reachability = {}
        for vehicle, reachable in coverage_by_vehicle.items():
            reachable = tuple(reachable)
            reachability[vehicle] = VehicleReachability(
                vehicle, reachable, (),
                {node: (1. if node in reachable else None) for node in nodes},
                {node: (node in reachable) for node in nodes})
        return replace(slot, slot=2, source_time_s=2., active_vehicle_ids=tuple(vehicles),
                       vehicles=vehicles, tasks=tuple(tasks), cache_state=caches,
                       reachability_by_vehicle=reachability)

    def test_deployment_is_atomic_charged_once_and_visible_to_candidate_domain(self):
        from training.cache_lstm_mappo import cache_update_cost

        node = 'RSU:R0'
        task = Task('2:0', 'v1', 7, 100, 100, 2)
        slot = self.slot_with_tasks((task,), {'v1': (node,)})
        sizes = dict.fromkeys(TASK_TYPES, 8)
        env = object.__new__(Model2Environment)
        env._closed = False
        env.current_slot = 2
        env._cache_manager = CacheManager((*slot.rsus, *slot.uavs), service_sizes_bit=sizes,
            initial_cache_by_node={n: state.service_instances for n, state in slot.cache_state.items()})
        slot = replace(slot, cache_state=env._cache_manager.snapshot(2))
        self.assertEqual(build_legal_node_sets(slot).nodes_by_task[task.task_id], (slot.cloud.node_id,))
        proposed = {n: dict(cache.service_instances) for n, cache in slot.cache_state.items()}
        proposed[node][1], proposed[node][7] = 0, 1
        invalid = {**proposed, 'RSU:R1': {**proposed['RSU:R1'], 2: 1}}
        with self.assertRaises(EnvironmentConfigurationError):
            env.apply_cache_event(slot, invalid)
        self.assertEqual(env._cache_manager.snapshot(2), slot.cache_state)
        preview, added = env.preview_cache_event(slot, proposed)
        self.assertEqual(env._cache_manager.snapshot(2), slot.cache_state)
        self.assertEqual(dict(added), {n: 8 if n == node else 0 for n in proposed})
        self.assertEqual(cache_update_cost(added, 4., {node: 2.}), 1.)
        actual, charged = env.apply_cache_event(slot, proposed)
        self.assertEqual(preview.cache_state, actual.cache_state)
        self.assertEqual(charged, added)
        self.assertEqual(build_legal_node_sets(actual).nodes_by_task[task.task_id], (node,))
        self.assertEqual(actual.cache_state[node].used_capacity_bit, 8)
        with self.assertRaises(EnvironmentConfigurationError):
            env.apply_cache_event(actual, proposed)
        self.assertEqual(env._cache_manager.snapshot(3)[node].version_slot, 2)
        self.assertEqual(env._cache_manager.snapshot(3)[node].service_instances, proposed[node])

    def test_causal_prewarm_preserves_unresolved_requests_until_window_eviction(self):
        from contextlib import nullcontext
        from simulation.request_prewarm import GRID3_FROZEN_REQUESTS, collect_grid3_request_history
        from simulation.rsu_service_popularity import NEAREST_COVERED_RSU, RSUServicePopularity, RequestEvent

        topo, *_ = fixture()
        node = topo.rsus[0].node_id
        history = RSUServicePopularity(120, 1., strategy=NEAREST_COVERED_RSU)
        # 历史窗口唯一源秒的请求归属未决，不能当成已确认的零请求。
        undecided = RequestEvent('1:1', 'v1', 3, 1, 500., None, 'coverage_unknown', (node,))
        def slot(local, second):
            return replace(topo, slot=local, source_time_s=float(second))

        with patch('simulation.rsu_service_popularity.request_events', return_value=(undecided,)) as association:
            observed = slot(1, 500)
            observed = replace(observed, rsu_popularity=history.advance(observed))
            open_window = Mock(return_value=nullcontext(SimpleNamespace(step=lambda: observed)))
            timed = collect_grid3_request_history(open_window, episode_start_s=501, history_floor=500,
                                                 window_slots=120)
        association.assert_called_once()
        open_window.assert_called_once_with(500, 500)
        live = RSUServicePopularity(120, 1., strategy=NEAREST_COVERED_RSU)
        live.seed_history(timed, 501, topo.rsus, source=GRID3_FROZEN_REQUESTS)
        with patch('simulation.rsu_service_popularity.request_events', return_value=()):
            for local in range(1, 120):
                current = live.advance(slot(local, 500+local))
            self.assertEqual(current.observed_slots, 120)
            self.assertEqual(current.by_rsu[node].unresolved_window_requests, 1)
            self.assertIsNone(current.by_rsu[node].requests_per_second)
            current = live.advance(slot(120, 620))
        self.assertEqual(current.window_start_slot, 1)
        self.assertEqual(current.by_rsu[node].unresolved_window_requests, 0)
        self.assertEqual(current.by_rsu[node].window_total, 0)

    def test_unmet_demand_triggers_for_missing_supply_and_full_cache_can_replace(self):
        node = 'RSU:R0'
        slot = self.slot_with_tasks((Task('t1', 'v1', 7, 100, 100, 2),), {'v1': (node,)})
        potential = {('v1', node): 1.}
        ema = {}
        counts = observe_local_unmet_demand(slot, potential, ema, .8)
        eligible = eligible_unmet_demand_services(
            slot, counts, ema, dict.fromkeys(TASK_TYPES, 1), dict.fromkeys(slot.cache_state, 1))
        self.assertEqual(counts[node, 7], (1, 1))
        self.assertEqual(ema[node, 7], 1.)
        self.assertEqual(eligible[node], (7,))

        current = tuple(slot.cache_state[node].service_instances[f] for f in TASK_TYPES)
        actions = feasible_cache_actions(dict.fromkeys(TASK_TYPES, 1), 1, current, eligible[node])
        self.assertIn(tuple(int(f == 7) for f in TASK_TYPES), actions)

    def test_partial_network_coverage_keeps_other_local_gap_triggerable(self):
        r0, r1 = 'RSU:R0', 'RSU:R1'
        tasks = (Task('covered', 'v1', 7, 100, 100, 2), Task('unmet', 'v2', 7, 100, 100, 2))
        coverage = {'v1': (r0, r1), 'v2': (r1,)}
        slot_before = self.slot_with_tasks(tasks, coverage)
        potential = {('v1', r0): 1., ('v1', r1): 1., ('v2', r1): 1.}
        ema = {}
        observe_local_unmet_demand(slot_before, potential, ema, .8)
        baseline = dict(ema)
        slot = self.slot_with_tasks(tasks, coverage, {r0: (7,)})
        counts = observe_local_unmet_demand(
            slot, potential, ema, .8, baseline_ema=baseline, reset_satisfied=True)
        eligible = eligible_unmet_demand_services(
            slot, counts, ema, dict.fromkeys(TASK_TYPES, 1), dict.fromkeys(slot.cache_state, 1))
        self.assertEqual(counts[r0, 7], (1, 0))
        self.assertEqual(counts[r1, 7], (2, 1))
        self.assertEqual(ema[r0, 7], 0.)
        self.assertEqual(ema[r1, 7], .9)
        self.assertNotIn(7, eligible[r0])
        self.assertIn(7, eligible[r1])

    def test_fully_served_requests_do_not_trigger_and_clear_reconciled_gap(self):
        r0, r1 = 'RSU:R0', 'RSU:R1'
        task = Task('covered', 'v1', 7, 100, 100, 2)
        slot = self.slot_with_tasks((task,), {'v1': (r0, r1)}, {r0: (7,)})
        potential = {('v1', r0): 1., ('v1', r1): 1.}
        ema = {(r0, 7): .8, (r1, 7): .8}
        baseline = dict(ema)
        counts = observe_local_unmet_demand(
            slot, potential, ema, .8, baseline_ema=baseline, reset_satisfied=True)
        eligible = eligible_unmet_demand_services(
            slot, counts, ema, dict.fromkeys(TASK_TYPES, 1), dict.fromkeys(slot.cache_state, 1))
        self.assertEqual(counts[r0, 7], (1, 0))
        self.assertEqual(counts[r1, 7], (1, 0))
        self.assertEqual((ema[r0, 7], ema[r1, 7]), (0., 0.))
        self.assertFalse(any(eligible.values()))

        no_request_state = {(r0, 7): .37}
        observe_local_unmet_demand(replace(slot, tasks=()), potential, no_request_state, .8)
        self.assertEqual(no_request_state[r0, 7], .37)

    def test_uneconomic_cache_proposal_preserves_cache_and_legal_offload_sets(self):
        node = 'RSU:R0'
        task = Task('unmet', 'v1', 7, 100, 100, 2)
        slot = self.slot_with_tasks((task,), {'v1': (node,)})
        potential = {('v1', node): 1.}
        sizes = dict.fromkeys(TASK_TYPES, 1)

        manager = CacheManager((*slot.rsus, *slot.uavs), service_sizes_bit=sizes,
                               initial_cache_by_node={k: c.service_instances for k, c in slot.cache_state.items()})
        slot = replace(slot, cache_state=manager.snapshot(slot.slot))

        class PreviewEnvironment:
            current_slot = 2
            num_slots = 3

            def __init__(self):
                self.preview_calls = 0
                self.apply_calls = 0

            def preview_cache_event(self, current, configurations):
                self.preview_calls += 1
                caches, added = manager.preview_event(current.slot, configurations)
                return replace(current, cache_state=caches), added

            def apply_cache_event(self, current, configurations):
                self.apply_calls += 1
                raise AssertionError('An uneconomic proposal must not be committed')

        class Actor:
            def __init__(self, edge):
                self.edge = edge

            def encode(self, inputs, state):
                return torch.zeros(2), torch.zeros(2)

            def configuration(self, hidden, candidates):
                action = next((c for c in candidates if c[6]), candidates[0]) if self.edge == node else candidates[0]
                return action, torch.zeros(()), ()

        nodes = tuple(slot.cache_state)
        actors = {edge: Actor(edge) for edge in nodes}
        networks = SimpleNamespace(node_ids=nodes, actors=actors, critic=lambda _state: torch.zeros(()))
        environment = PreviewEnvironment()
        runner = object.__new__(CacheEpisodeRunner)
        runner.batch = SimpleNamespace(fingerprint='fixture', deterministic=False)
        runner.environment = environment
        runner.networks = networks
        runner.sizes = sizes
        runner.capacities = dict.fromkeys(nodes, 1)
        runner.states = {edge: (torch.zeros(2), torch.zeros(2)) for edge in nodes}
        runner.loads = dict.fromkeys(nodes, 0.)
        runner.statistics = {edge: {} for edge in nodes}
        runner.trigger = TriggerParameters(.8, 'node_service', 'node_service_unmet_demand_ema_v1')
        runner.episode_task_total = 1
        runner.rate = 1e9
        runner.cost_references = {node: 1.}
        runner.local_unmet_ema = {}
        runner.cache_signal = None
        runner.communication = SimpleNamespace(potential_solo_rates=lambda _slot: potential)
        runner.service_references = None
        runner.channel_observation = False
        runner.pending = None
        runner.ema = None
        runner._settled_hit_rates = None
        runner.record = SimpleNamespace(
            terminal=False, rewards=[0.], events=[],
            local_inputs={edge: [] for edge in nodes}, hidden_states={edge: [] for edge in nodes})

        before_legal = build_legal_node_sets(slot).nodes_by_task
        with (patch('training.cache_mappo_training.slot_local_inputs',
                    return_value={edge: (0.,) * 45 for edge in nodes}),
              patch('training.cache_mappo_training.global_features', return_value=(0.,))):
            effective, triggered, _ = runner.begin_slot(
                slot, {}, lambda candidate, _cost, _rates: 1. if candidate is slot else 0.)

        self.assertTrue(triggered)
        self.assertEqual(runner.cache_signal['outcome'], 'rejected_utility')
        self.assertEqual(environment.preview_calls, 1)
        self.assertEqual(environment.apply_calls, 0)
        self.assertEqual(effective.cache_state, slot.cache_state)
        self.assertEqual(build_legal_node_sets(effective).nodes_by_task, before_legal)


class TrainingArtifactRegression(unittest.TestCase):
    def test_resume_requires_exact_committed_identity_and_accepts_complete_tail(self):
        from copy import deepcopy
        from training import mappo_checkpoint as ck
        from training.batch_results import ATOMIC_BATCH_LAYOUT
        from training.cache_lstm_mappo import CacheNetworks, NetworkParameters
        from training.cache_mappo_training import CachePPOTrainer, PPOParameters

        with torch.random.fork_rng(devices=[]):
            net = CacheNetworks(('R',), (), NetworkParameters(4,4,1), topology_id='fixture')
            trainer = CachePPOTrainer(net, PPOParameters(.2,.0002,.0003,1,1.,.5,.02),
                                      dict.fromkeys(TASK_TYPES,1), {'R':2})
            identity = {'grid3_dataset_id':'grid3_fixture', 'grid3_source_sha256':{'trajectory':'abc'},
                        'code':{'module.py':'original'}, 'inputs':{}, 'jobs':[1,2,3,4,5], 'batch_size':4}
            progress = dict(completed_episodes=5, ppo_updates=2, trained=True,
                            training_split_ids=['fixture'], stage='completed')
            payload = dict(kind='model2_mappo_training_boundary', schema_version=2,
                           identity=deepcopy(identity), progress=progress, policy_fingerprint=net.fingerprint(),
                           networks=net.state_dict(), actor_optimizers={'R':trainer.actor_optimizers['R'].state_dict()},
                           critic_optimizer=trainer.critic_optimizer.state_dict(), random_state=ck._random_state(),
                           log_boundary={'result_layout':ATOMIC_BATCH_LAYOUT,'run_id':'run','batch_id':'batch-2'})
            commit = dict(run_id='run',batch_id='batch-2',policy_fingerprint=net.fingerprint(),
                          **{k:progress[k] for k in ('completed_episodes','ppo_updates','stage')})
            with (patch.object(ck,'selected_checkpoint',return_value=Path('unused.pt')),
                  patch.object(ck.torch,'load',return_value=payload),
                  patch.object(ck,'checkpoint_commit',return_value=commit) as check):
                changed = {**identity,'code':{'module.py':'differs'}}
                with self.assertRaisesRegex(ValueError,'identity mismatch'):
                    ck.restore_training_checkpoint(Path('unused.pt'),changed,trainer)
                check.assert_not_called()
                restored = ck.restore_training_checkpoint(Path('unused.pt'),identity,trainer)
                self.assertEqual(restored.completed_episodes,5)
                self.assertEqual(restored.stage,'completed')
                payload['log_boundary'] = {}
                with self.assertRaisesRegex(ValueError,'atomic committed'):
                    ck.restore_training_checkpoint(Path('unused.pt'),identity,trainer)

    def test_committed_log_reader_rejects_same_length_modified_record(self):
        from training.batch_results import (
            ATOMIC_BATCH_LAYOUT, CHECKPOINT_NAME, COMMIT_NAME, batch_directory,
            sha256_file, training_result_records,
        )

        with TemporaryDirectory() as directory:
            run = Path(directory)
            (run / 'configuration_snapshot.json').write_text(
                json.dumps({'training_result_layout': ATOMIC_BATCH_LAYOUT}), encoding='utf-8')
            batch = batch_directory(run, 8)
            batch.mkdir(parents=True)
            files = {}
            for name, raw in (('episodes.jsonl', b'{}\n'), ('training.jsonl', b'{"score":1}\n'),
                              (CHECKPOINT_NAME, b'fixture')):
                path = batch / name
                path.write_bytes(raw)
                files[name] = {'size_bytes': len(raw), 'sha256': sha256_file(path)}
            commit = {'layout': ATOMIC_BATCH_LAYOUT, 'run_id': run.name, 'start_episode': 0,
                      'completed_episodes': 8, 'files': files}
            (batch / COMMIT_NAME).write_text(json.dumps(commit), encoding='utf-8')
            self.assertEqual(list(training_result_records(run, 'training.jsonl', 8)), [{'score': 1}])
            (batch / 'training.jsonl').write_bytes(b'{"score":2}\n')
            with self.assertRaisesRegex(ValueError, 'Committed training result digest mismatch'):
                list(training_result_records(run, 'training.jsonl', 8))


class CalibrationFingerprintRegression(unittest.TestCase):
    def test_grid3_calibration_binds_source_windows_and_approval(self):
        from core import system_configuration as cfg
        from core.project_configuration import calibration_basis_sha256, file_hash

        project = json.loads((Path(__file__).resolve().parents[1] / cfg.DEFAULT_PROJECT_CONFIG).read_bytes())
        dataset = project['runtime']['data']['dataset_id']
        refs = {str(i): float(i) for i in TASK_TYPES}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'trajectory.csv'
            source.write_text('fixture', encoding='utf-8')
            source_hash = file_hash(source)
            inputs = dict(dataset_id=dataset, source_files_sha256={'trajectory': source_hash},
                          fingerprints={source: source_hash})
            candidate = dict(schema_version=cfg.CALIBRATION_CANDIDATE_SCHEMA, dataset_id=dataset,
                topology_id='fixture-topology', aggregation='system_vehicle_weighted_s',
                protocol=cfg.calibration_protocol(project), calibration_id='grid3-reference-fixture',
                calibration_basis_sha256=calibration_basis_sha256(project), grid3_source_sha256=inputs['source_files_sha256'],
                source_windows=[[100,102]], input_fingerprints={'trajectory.csv':source_hash},
                candidates={key:{'seconds':refs} for key in
                            ('task_pooled_s','equal_nonempty_slot_s','system_vehicle_weighted_s')})
            published = root/'candidate.json'
            published.write_text(json.dumps(candidate), encoding='utf-8')
            project_path = root/cfg.DEFAULT_PROJECT_CONFIG
            settings = project['runtime']['reference_calibration']
            settings.update(candidate_manifest_path=published.name, current_calibration_id=candidate['calibration_id'],
                            approved_candidate_sha256=file_hash(published))
            project['uav_control']['forward_evaluation']['task_reference']['by_service_s'] = refs

            def verify():
                return cfg.verify_reference_artifacts(root, project_path, 'fixture-topology', project=project)

            with (patch.object(cfg, 'grid3_inputs', return_value=inputs),
                  patch.object(cfg, 'calibration_candidate_paths', return_value={'trajectory.csv': source})):
                self.assertEqual(verify(), (published,))
                settings['approved_candidate_sha256'] = '0'*64
                with self.assertRaisesRegex(cfg.ConfigurationError, 'SHA256'):
                    verify()
                candidate['dataset_id'] = 'A1_10h_legacy'
                published.write_text(json.dumps(candidate), encoding='utf-8')
                settings['approved_candidate_sha256'] = file_hash(published)
                with self.assertRaisesRegex(cfg.ConfigurationError, 'matching Grid3'):
                    verify()

    def test_checkpoint_requires_exact_grid3_data_identity(self):
        from training.mappo_checkpoint import require_grid3_checkpoint_identity

        current = {'grid3_dataset_id':'grid3_fixture', 'grid3_source_sha256':{'task_records':'new'}}
        require_grid3_checkpoint_identity(current, current)
        for old in ({}, {**current, 'grid3_source_sha256':{'task_records':'old'}}):
            with self.assertRaisesRegex(ValueError, 'Grid3 data identity mismatch'):
                require_grid3_checkpoint_identity(old, current)


class ReadOnlyA1Regression(unittest.TestCase):
    def test_check_inputs_accepts_different_generator_without_executing_it(self):
        try:
            generator = importlib.import_module(
                'data.sumo.scenario_A_3x3.traffic.A1_10h.scripts.generate_A1_10h')
        except ModuleNotFoundError:
            self.skipTest('A1 generation archived in the historical checkout')
        try:
            original = generator.required_inputs(generator.STABLE)
        except FileNotFoundError as error:
            self.skipTest(str(error))
        with TemporaryDirectory(prefix='a1-check-', dir=generator.STABLE.parent) as directory:
            bundle = Path(directory)
            for source in original.values():
                if source.is_relative_to(generator.STABLE):
                    destination = bundle / source.relative_to(generator.STABLE)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
            marker = bundle / 'executed.txt'
            (bundle / 'scripts/generate_A1_demand.py').write_text(
                'from pathlib import Path\n'
                f'Path({str(marker)!r}).write_text("executed")\n'
                'DIAGNOSTIC_RATE_TOTAL = 0.309093164492791\nDIAGNOSTIC_SUMO_SEED = 23423\n',
                encoding='utf-8')
            output = io.StringIO()
            with (patch.object(sys, 'argv', ['generate_A1_10h.py', '--check-inputs', '--a1-stable-dir', directory]),
                  patch.object(generator, 'inspect_sumo_tools', return_value=(
                      'Eclipse SUMO sumo 1.27.1', 'Eclipse SUMO duarouter 1.27.1')),
                  redirect_stdout(output)):
                generator.main()
            self.assertFalse(marker.exists())
            checked = json.loads(output.getvalue())
            self.assertEqual(checked['od_pairs'], 132)
            self.assertEqual(checked['status'], 'passed')
            self.assertEqual(checked['source_generator']['syntax'], 'parsed')
            self.assertFalse(checked['source_generator']['executed'])
            self.assertNotIn('source_generator', checked['input_sha256_status'])
            self.assertNotEqual(checked['input_sha256']['source_generator'],
                                generator.sha256_file(original['source_generator']))

            route = bundle / original['stable_route_preview'].relative_to(generator.STABLE)
            with route.open('ab') as stream:
                stream.write(b'\n<!-- different preview route bytes -->\n')
            output = io.StringIO()
            with (patch.object(sys, 'argv', ['generate_A1_10h.py', '--check-inputs', '--a1-stable-dir', directory]),
                  patch.object(generator, 'inspect_sumo_tools', return_value=(
                      'Eclipse SUMO sumo 1.27.1', 'Eclipse SUMO duarouter 1.27.1')),
                  redirect_stdout(output), self.assertRaises(SystemExit) as exit_context):
                generator.main()
            self.assertEqual(exit_context.exception.code, 1)
            checked = json.loads(output.getvalue())
            self.assertEqual(checked['status'], 'inconsistent')
            self.assertEqual(checked['input_sha256_status']['stable_route_preview'], 'mismatch')
            self.assertFalse(marker.exists())
