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
from unittest.mock import patch

from core.parameter_initialization import TaskReferenceProvider
from network.communication_model import CommunicationModel, CommunicationParameters, LinkCalculationError
from optimization.offloading_ga import GAParameters, GARandomness, SolverWork, ga_snapshot_identity, solve_task_offloading_ga
from optimization.solve_snapshot import build_solve_snapshot
from simulation.simulation_environment import (
    CacheSnapshot, CloudState, EnvironmentConfigurationError, EnvironmentSlot, Model2Environment, RSUState, UAVState,
)
from simulation.task_generation import TASK_TYPES, Task
from training.cache_lstm_mappo import UtilityWeights
from uav import uav_candidate_screening as screening
from uav.uav_mobility_controller import MotionParameters, joint_trajectory, movement_cost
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
    params = ForwardEvaluationParameters(model, GAParameters(4, 2, .8, .02, 0., 1, 1, 1, 10, 42),
        None, UtilityWeights(.5, .5, .005, .1), 1, 42, ga_randomness=GARandomness(),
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
