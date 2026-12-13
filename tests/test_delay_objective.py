"""Targeted checks for the task-weighted objective and exact UAV search."""
from dataclasses import replace
from types import SimpleNamespace
import math
import unittest
from unittest.mock import patch

from preparation.prepare_task_arrivals import grid3_task_count
from simulation.trajectory_replay import GRID3_SECONDS
from optimization.offloading_ga import SolverWork
from tests.test_targeted_regressions import fixture
from training.cache_lstm_mappo import task_weighted_delay_reward, CACHE_TRAINING_SEMANTICS
from training.cache_mappo_training import CacheEpisode, CacheEvent, event_gae_targets
from uav.uav_target_optimizer import expected_scenario_delay, EvaluationUnavailable, UAVTargetOptimizer


class DelayObjectiveRegression(unittest.TestCase):
    def test_episode_task_weighting_and_event_gae(self):
        # Slot means 1 and 3 with 1 and 3 tasks: task mean 2.5, slot mean 2.
        means, counts = [1., 3.], [1, 3]
        rewards = [task_weighted_delay_reward(m, n, 4) for m, n in zip(means, counts)]
        self.assertEqual(math.fsum(rewards), -2.5)
        self.assertNotEqual(-math.fsum(rewards), sum(means)/len(means))
        event = CacheEvent(2, (), {}, {}, {}, .7, {}, {}, False, 3, rewards[1], True)
        episode = CacheEpisode('test', {}, {}, events=[event], rewards=rewards,
                               initial_reward=rewards[0], terminal=True)
        self.assertEqual(episode.training_semantics, CACHE_TRAINING_SEMANTICS)
        target, = event_gae_targets(episode, 1.)
        self.assertAlmostEqual(target.value_target, rewards[1])
        self.assertEqual(episode.initial_reward + event.interval_reward, -2.5)

    def test_equal_scenario_probabilities_with_unequal_counts(self):
        self.assertEqual(expected_scenario_delay([1., 9.], [1, 3]), 2.)
        self.assertNotEqual(expected_scenario_delay([1., 9.], [1, 3]), 10/4)
        self.assertEqual(expected_scenario_delay([2., 6.], [2, 2]), 2.)
        for sums, counts in [([], []), ([1.], [0]), ([math.inf], [1]), ([1.], [1, 2])]:
            with self.assertRaises(EvaluationUnavailable):
                expected_scenario_delay(sums, counts)

    def test_frozen_episode_count_uses_source_window_prefix(self):
        inputs = {'task_index': {0: (0, 0), 1: (100, 1), 2: (200, 4),
                                 GRID3_SECONDS-1: (900, 99)},
                  'archive': {'manifest': {'task_count': 103}}}
        self.assertEqual(grid3_task_count(inputs, 1, 2), 4)
        self.assertEqual(grid3_task_count(inputs, 2, 2), 3)
        self.assertEqual(grid3_task_count(inputs, GRID3_SECONDS, GRID3_SECONDS), 4)
        with self.assertRaises(ValueError):
            grid3_task_count(inputs, 0, 2)
        with self.assertRaises(ValueError):
            grid3_task_count(inputs, 2, GRID3_SECONDS+1)

    def _search(self, improve):
        slot, motion, positions, demand = fixture()
        candidates = {n: [xy, (xy[0], xy[1]+1.), xy] for n, xy in positions.items()}
        evaluated = []

        class ExactEvaluator:
            def __init__(self, *args):
                self.cache, self.delay_by_key, self.movement_by_key = {}, {}, {}
                self.work, self.ga_seconds = SolverWork(), 0.
                self.snapshot_cache_hits = 0
                self.target_cache_hits = 0

            def prepare(self):
                pass

            def evaluate(self, targets, *, _checked_trajectory=None):
                key = tuple(sorted(targets.items()))
                if key not in self.cache:
                    evaluated.append(key)
                    benefit = sum((i+1)*(targets[n] != xy) for i, (n, xy) in enumerate(positions.items()))
                    score = -10. + benefit if improve else -10.
                    self.cache[key] = score
                    self.delay_by_key[key] = -score
                    self.movement_by_key[key] = 0.
                else:
                    self.target_cache_hits += 1
                return self.cache[key]

        optimizer = UAVTargetOptimizer(motion, 3, None, 2)
        with (patch('uav.uav_target_optimizer.predicted_demand', return_value=demand),
              patch('uav.uav_target_optimizer.candidate_targets', return_value=candidates),
              patch('uav.uav_target_optimizer.ForwardEvaluator', ExactEvaluator)):
            selected = optimizer.select(slot, None, None)
        self.assertEqual(len(evaluated), len(set(evaluated)))
        return positions, selected

    def test_second_round_rebuilds_joint_state_and_deduplicates(self):
        positions, result = self._search(True)
        self.assertEqual(sum(result.targets[n] != xy for n, xy in positions.items()), 2)
        self.assertEqual(result.predicted_utility, -5.)
        self.assertEqual(result.search_summary['search_iterations'], 2)
        self.assertTrue(result.search_summary['stopped_by_budget'])

    def test_no_delay_improvement_keeps_stationary_baseline(self):
        positions, result = self._search(False)
        self.assertEqual(result.targets, positions)
        self.assertEqual(result.search_summary['termination_reason'], 'no_improving_target')

    def test_prepared_forward_inputs_preserve_production_snapshot_and_solver(self):
        from optimization.offloading_inputs import GARandomness
        from optimization.solve_snapshot import build_solve_snapshot
        from tests.test_targeted_regressions import evaluation_case
        import uav.uav_target_optimizer as optimizer

        now, positions = evaluation_case()
        now.parameters = replace(now.parameters, scenario_count=3,
            ga_randomness=GARandomness('snapshot_sha256_v2', 'model2.ga.equivalence_test'))
        now.tasks = {(scenario, tau): tuple(replace(task, task_id=f'{scenario}:{task.task_id}')
            for task in now.tasks[0, tau]) for scenario in range(3) for tau in (1, 2)}
        records = []
        def compare(slot, model, **kw):
            prepared = kw.pop('lookahead_geometry')
            tasks = kw.pop('lookahead_scenario_tasks')
            fingerprints = kw.pop('lookahead_fingerprint_cache')
            baseline = build_solve_snapshot(replace(prepared.source, tasks=tasks.tasks), model, **kw)
            optimized = build_solve_snapshot(slot, model, **kw, lookahead_geometry=prepared,
                lookahead_scenario_tasks=tasks, lookahead_fingerprint_cache=fingerprints)
            self.assertEqual(optimized.snapshot_content_hash, baseline.snapshot_content_hash)
            old = optimizer.solve_task_offloading_ga(baseline)
            new = optimizer.solve_task_offloading_ga(optimized)
            self.assertEqual((new.effective_random_seed, new.best_assignments, new.evaluation.task_delays,
                              new.next_by_vehicle, new.work),
                             (old.effective_random_seed, old.best_assignments, old.evaluation.task_delays,
                              old.next_by_vehicle, old.work))
            records.append(optimized.snapshot_content_hash)
            return optimized

        with (patch.object(optimizer, 'build_solve_snapshot', side_effect=compare),
              patch.object(optimizer, 'prepare_lookahead_geometry', wraps=optimizer.prepare_lookahead_geometry) as geometry,
              patch.object(optimizer, 'prepare_lookahead_tasks', wraps=optimizer.prepare_lookahead_tasks) as tasks):
            score = now.evaluate(positions)
            shifted = dict(positions)
            vehicle = next(iter(shifted))
            x, y = shifted[vehicle]
            shifted[vehicle] = (x, y + 1.)
            now.evaluate(shifted)
            self.assertEqual(now.evaluate(positions), score)
        self.assertEqual(len(records), 12)
        self.assertEqual(geometry.call_count, 4)
        self.assertEqual(tasks.call_count, 6)



if __name__ == '__main__':
    unittest.main()
