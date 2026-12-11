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
from network.communication_model import CommunicationModel, CommunicationParameters, LinkCalculationError
from optimization.offloading_ga import SolverWork, solve_task_offloading_ga
from optimization.offloading_inputs import GAParameters, GARandomness, build_legal_node_sets, ga_snapshot_identity
from optimization.solve_snapshot import build_solve_snapshot
from experiments.joint_slot import run_joint_slot
from simulation.simulation_environment import (
    CacheSnapshot, CloudState, EnvironmentConfigurationError, EnvironmentSlot, Model2Environment, RSUState,
    UAVState, VehicleReachability, VehicleState,
)
from simulation.cache_manager import observe_local_unmet_demand
from simulation.task_generation import TASK_TYPES, Task
from training.cache_lstm_mappo import UtilityWeights, feasible_cache_actions, system_utility
from training.cache_mappo_training import CacheEpisodeRunner, TriggerParameters, eligible_unmet_demand_services
from uav import uav_candidate_screening as screening
from uav.uav_mobility_controller import MotionParameters, MotionUnavailable, joint_trajectory, movement_cost
from uav.uav_predictive_greedy import GreedyForwardEvaluator, GreedyWork
from uav.uav_screening_proxy import CertifiedUtilityBound, UtilityBound, _ProxyStep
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
        utility_weights=UtilityWeights(.5, .5, .005, .1), scenario_count=1, random_seed=42,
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
    evaluator = GreedyForwardEvaluator(slot, demand, motion, 3, params, {}, None)
    with patch.object(ForwardEvaluator, 'prepare', prepare):
        evaluator.prepare()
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
            for evaluator_type in (ForwardEvaluator, GreedyForwardEvaluator):
                params = replace(base.parameters, reference_provider=provider)
                evaluator = evaluator_type(base.slot, base.demand, base.motion, base.total_slots, params, {}, None)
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
        weights = UtilityWeights(.5, .5, .005, .1)
        collector = object.__new__(CacheEpisodeRunner)
        collector.pending = (slot, 0., None)
        collector.record = SimpleNamespace(terminal=False, rewards=[])
        collector.loads = {'RSU:R0': 0.}
        collector.weights = weights
        collector.ema = None
        collector.trigger = SimpleNamespace(ema_delta=.8, supply_gap_threshold=None)
        collector._settled_hit_rates = None
        with self.assertRaisesRegex(ValueError, 'No settled hit rates for slot 1'):
            collector.settled_hit_rates(1)

        result = Mock(work=SolverWork(), best_fitness=.4, effective_random_seed=None)
        result.evaluation.task_delays = {'actual-task': {'completion_delay_s': .8}}
        log = Mock(training_monitoring=False)
        components = SimpleNamespace(collector=collector, environment=Mock(),
                                     predictor=SimpleNamespace(last_forecast=None, last_slot=None))
        trace = SlotTrace(components, log, 'test-episode')
        trace.payloads = {'environment': {'snapshot': slot},
                          'cache': {'triggered': False, 'cost': 0., 'previous_loads': {}, 'previous_velocities': {}},
                          'ga_completed': {'loads': {}}, 'committed': {'seconds_by_stage': {}}}
        with patch('training.cache_lstm_mappo.hit_rates', return_value=(.7, .5)) as hit_rates:
            default = system_utility(slot, .4, 0., 0., weights)
            self.assertEqual(default, (.5 * .7 - .5 * .4, .5))
            hit_rates.reset_mock()
            utility = collector.finish_slot(.4, 0., {'RSU:R0': .3})
            with patch('experiments.episode.extract_histories', return_value=((), {})):
                row = trace.complete(slot, Mock(lookahead=None), result, utility)
            hit_rates.assert_called_once()
        self.assertEqual((row['expected_hit_rate'], row['actual_hit_rate']), (.7, .5))
        self.assertEqual((row['system_utility'], collector.ema, collector.record.rewards), (default[0], .5, [utility]))
        log.write.assert_called_once_with('slots', row)
        with self.assertRaisesRegex(ValueError, 'No settled hit rates for slot 2'):
            collector.settled_hit_rates(2)

    def test_terminal_training_checkpoint_cannot_republish_formal_policy(self):
        from core.system_configuration import ConfigurationError
        from experiments.training import train_complete_batches

        system = SimpleNamespace(settings={'jobs': [{}], 'training_schedule': SimpleNamespace(evaluation_interval_episodes=1)},
                                 make_trainer=Mock())
        log = Mock()
        for stage in ('completed', 'early_stopped'):
            with patch('experiments.training.restore_training_checkpoint', return_value=SimpleNamespace(stage=stage)), \
                    patch('experiments.training.publish_selected_policy') as publish:
                with self.assertRaisesRegex(ConfigurationError, 'terminal training checkpoint'):
                    train_complete_batches(system, log, {'batch_size': 1}, resume_train_checkpoint=Path('unused.pt'))
                publish.assert_not_called()
        log.write.assert_not_called()

    def test_ga_population_unique_cloud_and_greedy(self):
        evaluator, positions = evaluation_case()
        future = evaluator.state((positions, positions), 1, evaluator.tasks[(0, 1)])
        params = evaluator.parameters
        def solve(slot, mode='lookahead'):
            snapshot = build_solve_snapshot(slot, params.communication_model, mode=mode,
                reference_provider=params.reference_provider, provenance=params.snapshot_provenance,
                identity=ga_snapshot_identity(slot, params.ga_identity_context),
                ga_parameters=params.ga_parameters, ga_randomness=params.ga_randomness,
                cache_before=slot.cache_state, cache_update_cost=0.,
                uav_motion={'previous_velocities_m_per_s': dict.fromkeys(positions, (0., 0.))})
            self.assertTrue(snapshot.ready_for_solve, snapshot.readiness_issues)
            return solve_task_offloading_ga(snapshot)
        ga = solve(future)
        self.assertEqual(len(ga.legal_sets.variable_task_ids), 2)
        self.assertEqual(ga.legal_sets.nodes_by_task['t1-v3'], (future.cloud.node_id,))
        self.assertNotIn(future.cloud.node_id, ga.legal_sets.nodes_by_task['t1-v1'])
        self.assertEqual(ga.iterations, 2)
        self.assertEqual(ga.work, SolverWork(1, 1, 10, 10, 0))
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
        self.assertEqual(evaluator.work, SolverWork(kkt_evaluations=2))
        evaluator.evaluate(positions)
        self.assertEqual(evaluator.work.kkt_evaluations, 2)

    def test_cloud_subset_with_optional_member(self):
        # 假设模型允许边缘可达任务改走云，固定成员的独占池最低成本仍是云成本下界。
        lower = sum(root**2 for root in (1., 2.))
        with_optional = (1.+2.)**2 + (2.+3.)**2
        self.assertLessEqual(lower, with_optional)
        self.assertGreater(lower+100., with_optional)

    def test_certificate_against_complete_candidate(self):
        for reference in (2., 1e-140, 1e140):
            with self.subTest(reference=reference):
                evaluator, positions = evaluation_case(reference)
                target = {n: (x, y+1.) for n, (x, y) in positions.items()}
                ok, reason, path, velocities = evaluator.trajectory(target)
                self.assertTrue(ok, reason)
                certificate = evaluator.certified_bound(path, velocities)
                prefixes = []
                value = evaluator.evaluate(target, observe_step=lambda step, score: prefixes.append(score))
                self.assertLessEqual(value, certificate.score)
                for step, score in enumerate(prefixes, 1):
                    self.assertLessEqual(value, certificate.remaining_from(step, score))
                self.assertAlmostEqual(movement_cost(velocities[0], evaluator.motion), .06)
        critical = CertifiedUtilityBound((1., math.ulp(1.)/2, math.ulp(1.)/2))
        self.assertEqual(critical.score, 1.)
        self.assertLess(critical.score, math.nextafter(1., math.inf))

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

        class PreviewEnvironment:
            current_slot = 2

            def __init__(self):
                self.preview_calls = 0
                self.apply_calls = 0

            def preview_cache_event(self, current, configurations):
                self.preview_calls += 1
                caches, added = {}, {}
                for edge, vector in configurations.items():
                    before = current.cache_state[edge].service_instances
                    caches[edge] = replace(current.cache_state[edge], service_instances=dict(vector))
                    added[edge] = sum(sizes[f] * max(vector[f] - before[f], 0) for f in TASK_TYPES)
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
        runner.batch = SimpleNamespace(fingerprint='fixture')
        runner.environment = environment
        runner.networks = networks
        runner.sizes = sizes
        runner.capacities = dict.fromkeys(nodes, 1)
        runner.states = {edge: (torch.zeros(2), torch.zeros(2)) for edge in nodes}
        runner.loads = dict.fromkeys(nodes, 0.)
        runner.statistics = {edge: {} for edge in nodes}
        runner.trigger = TriggerParameters(.8, 'node_service', 'node_service_unmet_demand_ema_v1')
        runner.weights = UtilityWeights(.5, .5, .005, .1)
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


class ScreeningRegression(unittest.TestCase):
    def test_spectral_cap_cannot_hide_nonfinite_snr(self):
        step = object.__new__(_ProxyStep)
        step.model = SimpleNamespace(parameters=SimpleNamespace(max_spectral_efficiency_bps_hz=10.))
        for invalid in (math.inf, math.nan, -1., 1e308):
            with self.subTest(snr=invalid), self.assertRaises(EvaluationUnavailable):
                step._rate(invalid, 2e7, 10)

    def test_invalid_proxy_falls_back_and_triples_are_unique(self):
        slot, motion, positions, demand = fixture()
        candidates = {n: ((x, y+1.), (x, y+2.)) for n, (x, y) in positions.items()}
        state = SimpleNamespace(slot=slot, motion=motion, demand=demand,
            trajectory=lambda targets, diagnostic=None: joint_trajectory(positions, targets, 3, 1, motion, None, 2,
                                                                            diagnostic=diagnostic))
        for invalid in (math.nan, math.inf, 'snr', 'dual'):
            with self.subTest(invalid=invalid):
                if invalid == 'snr':
                    proxy = lambda *args: (_ for _ in ()).throw(LinkCalculationError('invalid SNR'))
                elif invalid == 'dual':
                    proxy = lambda *args: (_ for _ in ()).throw(OverflowError('dual price overflow'))
                else:
                    proxy = lambda *args: UtilityBound((1., invalid), 1., 1., 1.)
                state.screening_proxy = SimpleNamespace(bound=proxy)
                stats = screening._round_stats(candidates)
                rows = list(screening._screen_round(state, positions, candidates, stats, certify=True))
                keys = [screening._joint_target_key(row.targets) for row in rows]
                self.assertEqual(len(keys), len(set(keys)))
                self.assertGreater(stats['feasible_by_order']['triple'], 0)
                self.assertEqual(stats['generated_by_order']['triple'], stats['feasible_by_order']['triple'])
                self.assertTrue(all(row.bound is None for row in rows))
                self.assertEqual(stats['uncertified_bounds'], len(rows))

    def test_contradiction_restores_whole_and_prefix_prunes(self):
        slot, motion, positions, demand = fixture()
        node = next(iter(positions))
        whole, prefix, contradiction = (positions | {node: (0., y)} for y in (1., 2., 3.))
        bad = CertifiedUtilityBound((-.5, 1.))
        low = CertifiedUtilityBound((-9., 0.))
        cut = CertifiedUtilityBound((0., 0.))
        order = ((whole, low), (prefix, cut), (contradiction, bad))
        truth = {screening._joint_target_key(t): (first, final) for t, first, final in
                 ((positions, 0., 0.), (whole, .1, 1.), (prefix, -1., .6), (contradiction, 0., .7))}
        evaluations = []

        class Evaluator:
            def __init__(self, *args):
                self.tasks, self.cache, self.work = {}, {}, SolverWork()
                self.greedy_work, self.ga_seconds, self.screening_proxy = GreedyWork(), 0., None

            def prepare(self):
                pass

            def trajectory(self, targets):
                return True, None, (), ()

            def evaluate(self, targets, *, observe_step=None, **kwargs):
                key = screening._joint_target_key(targets)
                if key in self.cache:
                    return self.cache[key]
                first, final = truth[key]
                if observe_step:
                    observe_step(1, first)
                    observe_step(2, final)
                evaluations.append(key)
                self.cache[key] = final
                return final

        def stream(evaluator, current, candidates, stats, *, certify):
            for targets, bound in order:
                stats['feasible_by_order']['single'] += 1
                stats['generated_by_order']['single'] += 1
                yield screening.ScreenedTarget(targets, bound if certify else None)

        optimizer = screening.AdaptiveGreedyUAVTargetOptimizer(motion, 3, None, 1)
        with (patch.object(screening, 'predicted_demand', return_value=demand),
              patch.object(screening, 'GreedyForwardEvaluator', Evaluator),
              patch.object(screening, 'candidate_targets', return_value={node: tuple(t[node] for t, _ in order)}),
              patch.object(screening, 'PreparedProxy', return_value=SimpleNamespace(bound_cache_hits=0)),
              patch.object(screening, '_screen_round', stream)):
            result = optimizer.select(slot, None, None)
        self.assertEqual(result.targets, whole)
        self.assertEqual(result.search_summary['rollback_count'], 1)
        self.assertEqual(result.search_summary['restored_pruned_targets'], 2)
        self.assertEqual(result.search_summary['unrestored_pruned_targets'], 0)
        self.assertTrue(result.search_summary['representative_candidates_processed'])
        self.assertTrue(all(screening._joint_target_key(t) in evaluations for t, _ in order))


class CalibrationFingerprintRegression(unittest.TestCase):
    def candidate_fixture(self):
        from core.project_configuration import DEFAULT_PROJECT_CONFIG, file_hash
        from core.system_configuration import (
            CALIBRATION_CANDIDATE_SCHEMA, calibration_candidate_paths, calibration_protocol,
        )
        from preparation.prepare_run_inputs import prepare_reference_candidate

        project = json.loads((Path(__file__).resolve().parents[1] / DEFAULT_PROJECT_CONFIG).read_bytes())
        runtime = project['runtime']
        settings = runtime['reference_calibration']
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        project_path = root / DEFAULT_PROJECT_CONFIG
        project_path.parent.mkdir()
        project_path.write_text(json.dumps(project), encoding='utf-8')
        paths = calibration_candidate_paths(root, project_path, project, CALIBRATION_CANDIDATE_SCHEMA)
        for name, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name, encoding='utf-8')
        task_path = root / settings['frozen_task_manifest_path']
        records = root / settings['frozen_task_records_path']
        frozen = {'status': 'frozen', 'dataset_id': runtime['data']['dataset_id'],
                  'task_seed': settings['task_seed'], 'windows': [], 'actual_task_count': 10,
                  'tasks_by_service': {}, 'service_slots': {}, 'canonical_task_batch_sha256': file_hash(records),
                  'split_manifest_sha256': file_hash(root / runtime['data']['split_manifest_path'])}
        task_path.write_text(json.dumps(frozen), encoding='utf-8')
        topology_id = 'fixture-topology'
        result = {
            'status': 'candidate_only_approval_required', 'formal_reference_frozen': False,
            'topology_id': topology_id, 'protocol': calibration_protocol(project),
            'calibration_task_manifest': dict(frozen, task_seed_candidate=settings['task_seed']),
            'candidates': {method: {'seconds': dict.fromkeys(map(str, TASK_TYPES), 1.)}
                           for method in ('task_pooled_s', 'equal_nonempty_slot_s', 'system_vehicle_weighted_s')},
            'event_thresholds': dict(
                {name: {'value': .5} for name in ('load_imbalance_threshold',
                 'supply_gap_threshold', 'ground_quality_gap_diagnostic_threshold')},
                ema_delta=project['cache_mappo']['trigger']['ema_delta'],
                cache_trigger_granularity='node_service',
                cache_trigger_strategy='node_service_unmet_demand_ema_v1',
                unmet_demand_threshold=0.0, rising_edge_only=False),
        }
        original_config_digest = file_hash(project_path)
        inputs = {'root': root, 'manifest': {'dataset_id': frozen['dataset_id']},
                  'fingerprints': {project_path: original_config_digest},
                  'kwargs': {'topology': SimpleNamespace(topology_id=topology_id)}}
        with (patch('preparation.prepare_run_inputs.calibration_candidates', return_value=result),
              patch('preparation.prepare_run_inputs.subprocess.run', side_effect=[
                  SimpleNamespace(stdout='a' * 40), SimpleNamespace(stdout='')])):
            candidate = prepare_reference_candidate(inputs, project_path, settings['task_seed'])
        return root, project_path, project, inputs, candidate

    def test_candidate_tracks_calibration_inputs_and_preserves_configuration_provenance(self):
        from core.project_configuration import DEFAULT_PROJECT_CONFIG, file_hash
        from core.system_configuration import CALIBRATION_CANDIDATE_SCHEMA, ConfigurationError, validate_calibration_candidate

        root, project_path, project, inputs, candidate = self.candidate_fixture()
        original_config_digest = inputs['fingerprints'][project_path]
        runtime = project['runtime']
        settings = runtime['reference_calibration']
        topology_id = candidate['topology_id']
        task_path = root / settings['frozen_task_manifest_path']
        records = root / settings['frozen_task_records_path']
        self.assertEqual(candidate['schema_version'], CALIBRATION_CANDIDATE_SCHEMA)
        self.assertEqual(candidate['current_inputs']['configuration_sha256'], original_config_digest)
        for name in (DEFAULT_PROJECT_CONFIG, project['experiment']['ga_selection']['source_path'],
                     '模型2.pdf', 'optimization/offloading_ga.py'):
            self.assertNotIn(name, candidate['input_fingerprints'])

        runtime['policy']['checkpoint_path'] = 'results/fixture.pt'
        runtime['execution']['output_directory'] = 'results/another_run'
        project_path.write_text(json.dumps(project, indent=2), encoding='utf-8')
        self.assertNotEqual(file_hash(project_path), original_config_digest)
        with patch('core.system_configuration.file_hash', wraps=file_hash) as digest:
            validate_calibration_candidate(root, project_path, project, topology_id, candidate)
        files_read = [call.args[0] for call in digest.call_args_list]
        self.assertNotIn(project_path, files_read)
        self.assertEqual(files_read.count(records), 1)

        for path in (records, task_path, root / 'network/communication_model.py'):
            with self.subTest(path=path):
                content = path.read_bytes()
                path.write_bytes(content + b'\n')
                with self.assertRaisesRegex(ConfigurationError, 'input fingerprints differ'):
                    validate_calibration_candidate(root, project_path, project, topology_id, candidate)
                path.write_bytes(content)
        runtime['communication']['max_spectral_efficiency_bps_hz'] -= .25
        with self.assertRaisesRegex(ConfigurationError, 'differs from the active dataset'):
            validate_calibration_candidate(root, project_path, project, topology_id, candidate)

    def test_runtime_checks_shared_input_once_and_rechecks_at_next_boundary(self):
        from core.system_configuration import ConfigurationError, _verify_input_fingerprints

        path = Path('shared.py')
        prepared = {'input_fingerprints': {path: 'original'},
                    'training_source_files': {'code:shared.py': {'path': path, 'sha256': 'original'}}}
        with patch('core.system_configuration.file_hash', side_effect=['original', 'changed']) as digest:
            _verify_input_fingerprints(prepared)
            digest.assert_called_once_with(path)
            with self.assertRaisesRegex(ConfigurationError, 'input fingerprint changed'):
                _verify_input_fingerprints(prepared)
        prepared['training_source_files']['code:shared.py']['sha256'] = 'different'
        with patch('core.system_configuration.file_hash', return_value='original') as digest:
            with self.assertRaisesRegex(ConfigurationError, 'runtime source fingerprint changed'):
                _verify_input_fingerprints(prepared)
            digest.assert_called_once_with(path)

    def test_urban_publication_uses_only_approved_candidate_and_explicit_trigger_rule(self):
        from core.project_configuration import file_hash
        from core.system_configuration import (
            CALIBRATION_PUBLICATION_CONFIG, ConfigurationError, verify_reference_artifacts,
        )
        from preparation.prepare_run_inputs import publish_reference_calibration

        policy = "node-service-unmet-demand"
        root, project_path, project, inputs, candidate = self.candidate_fixture()
        settings = project['runtime']['reference_calibration']
        directory = root / settings['output_directory']
        candidate_path = root / settings['candidate_manifest_path']
        candidate_path.write_text(json.dumps(candidate), encoding='utf-8')
        digest = file_hash(candidate_path)
        original = project_path.read_bytes()
        task_source = root / settings['frozen_task_manifest_path']
        original_tasks = task_source.read_bytes()
        parameters = dict(publish_urban=True, approved_candidate_sha256=digest, cache_trigger_policy=policy)

        with patch('preparation.prepare_run_inputs.calibration_candidates', side_effect=AssertionError):
            with self.assertRaisesRegex(ConfigurationError, 'approved candidate SHA256 and cache trigger policy'):
                publish_reference_calibration(inputs, project_path, publish_urban=True)
            with self.assertRaisesRegex(ConfigurationError, 'approved candidate SHA256 and cache trigger policy'):
                publish_reference_calibration(inputs, project_path,
                    **dict(parameters, cache_trigger_policy='hit-or-gap-rising-edge'))
            with self.assertRaisesRegex(ConfigurationError, 'candidate SHA256 does not match'):
                publish_reference_calibration(inputs, project_path, **dict(parameters, approved_candidate_sha256='0'*64))
            self.assertEqual(project_path.read_bytes(), original)
            self.assertFalse((directory / 'calibration_manifest.json').exists())

            with patch.object(Path, 'replace', side_effect=PermissionError('fixture interrupted registration')):
                with self.assertRaisesRegex(PermissionError, 'interrupted registration'):
                    publish_reference_calibration(inputs, project_path, **parameters)
            self.assertEqual(project_path.read_bytes(), original)
            self.assertFalse(project_path.with_suffix('.json.pending').exists())
            with self.assertRaisesRegex(ConfigurationError, '(approved policy|calibration artifacts)'):
                verify_reference_artifacts(root, project_path, candidate['topology_id'])
            publication = publish_reference_calibration(inputs, project_path, **parameters)
            self.assertEqual(publication['configuration_sha256'], file_hash(project_path))

        updated = json.loads(project_path.read_bytes())
        trigger = updated['cache_mappo']['trigger']
        self.assertIs(trigger['rising_edge_only'], False)
        self.assertIsNone(trigger['supply_gap_threshold'])
        self.assertEqual(trigger['granularity'], 'node_service')
        self.assertEqual(trigger['strategy'], 'node_service_unmet_demand_ema_v1')
        self.assertNotIn('service_hit_thresholds', trigger)
        self.assertEqual(task_source.read_bytes(), original_tasks)
        self.assertEqual(file_hash(candidate_path), digest)
        self.assertEqual((directory / CALIBRATION_PUBLICATION_CONFIG).read_bytes(), project_path.read_bytes())
        fingerprints = {}
        verify_reference_artifacts(root, project_path, candidate['topology_id'], fingerprints=fingerprints)
        self.assertEqual(fingerprints[candidate_path], digest)
        self.assertIn(directory / CALIBRATION_PUBLICATION_CONFIG, fingerprints)
        self.assertNotIn(project_path, fingerprints)

        updated['runtime']['policy']['checkpoint_path'] = 'results/fixture.pt'
        verify_reference_artifacts(root, project_path, candidate['topology_id'], project=updated)
        updated['cache_mappo']['trigger']['rising_edge_only'] = True
        with self.assertRaisesRegex(ConfigurationError, 'differs from the approved policy'):
            verify_reference_artifacts(root, project_path, candidate['topology_id'], project=updated)
        candidate_path.write_bytes(candidate_path.read_bytes() + b' ')
        with self.assertRaisesRegex(ConfigurationError, 'candidate SHA256 does not match'):
            verify_reference_artifacts(root, project_path, candidate['topology_id'])


class ReadOnlyA1Regression(unittest.TestCase):
    def test_check_inputs_accepts_different_generator_without_executing_it(self):
        generator = importlib.import_module(
            'data.sumo.scenario_A_3x3.traffic.A1_10h.scripts.generate_A1_10h')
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
