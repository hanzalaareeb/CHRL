import unittest

import numpy as np

from config import Config
from env import ContinuousHomeostaticEnv
from replay_buffer import ReplayBuffer
from training.core import build_episode_summary, episode_success
from training.metrics import EpisodeMetrics, EvaluationAccumulator


RESOURCE_TYPE = np.array([0, 1], dtype=np.int64)


def metrics(initial=(1.0, 1.0), max_steps=3):
    return EpisodeMetrics(
        action_dim=2,
        n_internal=2,
        n_resources=2,
        max_steps=max_steps,
        initial_internal_state=np.asarray(initial, dtype=np.float64),
    )


def info(internal, delivered=(0.0, 0.0), drive=2.0):
    return {
        "agent_pos": np.zeros(2),
        "delivered": np.asarray(delivered, dtype=np.float64),
        "within_radius": np.asarray(delivered, dtype=np.float64) > 0.0,
        "dists": np.array([1.0, 2.0], dtype=np.float64),
        "resource_pos": np.array([[1.0, 0.0], [2.0, 0.0]], dtype=np.float64),
        "internal_state": np.asarray(internal, dtype=np.float64),
        "drive": drive,
    }


class EpisodeMetricTests(unittest.TestCase):
    def step(self, metric, internal, delivered=(0.0, 0.0), drive=2.0, dt=0.5):
        metric.update_from_step(0.0, info(internal, delivered, drive), np.zeros(2), RESOURCE_TYPE, action=np.ones(2), dt=dt)

    def test_healthy_band_occupancy_tracks_all_variables(self):
        metric = metrics()
        self.step(metric, (1.0, 1.1))
        self.assertEqual(metric.healthy_band_occupancy, 1.0)

        metric = metrics()
        self.step(metric, (1.0, 1.3))
        self.assertEqual(metric.healthy_band_occupancy, 0.0)
        np.testing.assert_allclose(metric.healthy_band_occupancy_by_variable, [1.0, 0.0])

    def test_integrated_drive_multiplies_by_dt(self):
        metric = metrics()
        self.step(metric, (1.0, 1.0), drive=3.0, dt=0.25)
        self.step(metric, (1.0, 1.0), drive=5.0, dt=0.25)
        self.assertAlmostEqual(metric.integrated_drive, 2.0)

    def test_worst_deficit_uses_worst_variable_not_sum(self):
        metric = metrics()
        self.step(metric, (0.7, 0.4), dt=0.5)
        self.assertAlmostEqual(metric.integrated_worst_deficit, 0.3)
        self.assertAlmostEqual(metric.maximum_worst_deficit, 0.6)

    def test_overshoot_ignores_values_below_setpoint(self):
        metric = metrics()
        self.step(metric, (0.4, 1.3), dt=0.5)
        self.assertAlmostEqual(metric.integrated_overshoot, 0.15)
        self.assertAlmostEqual(metric.maximum_overshoot, 0.3)

    def test_full_horizon_survival_requires_truncation(self):
        survived = metrics(max_steps=1)
        self.step(survived, (1.0, 1.0))
        survived.finalize(terminated=False, truncated=True)
        self.assertEqual(survived.survived_full_horizon, 1)

        died = metrics(max_steps=1)
        self.step(died, (0.0, 1.0))
        died.finalize(terminated=True, truncated=False)
        self.assertEqual(died.survived_full_horizon, 0)

    def test_dominant_need_matching_validity(self):
        correct = metrics(initial=(0.2, 0.8))
        self.step(correct, (0.3, 0.8), delivered=(0.1, 0.0))
        self.assertTrue(correct.dominant_need_match_valid)
        self.assertTrue(correct.first_consumed_matches_dominant_need)

        incorrect = metrics(initial=(0.8, 0.2))
        self.step(incorrect, (0.8, 0.3), delivered=(0.1, 0.0))
        self.assertTrue(incorrect.dominant_need_match_valid)
        self.assertFalse(incorrect.first_consumed_matches_dominant_need)

        no_consumption = metrics(initial=(0.2, 0.8))
        self.step(no_consumption, (0.3, 0.8))
        self.assertFalse(no_consumption.dominant_need_match_valid)

    def test_consumption_bouts_ignore_consecutive_consumption_steps(self):
        metric = metrics(max_steps=4)
        self.step(metric, (1.0, 1.0), delivered=(0.1, 0.0))
        self.step(metric, (1.0, 1.0), delivered=(0.1, 0.0))
        self.step(metric, (1.0, 1.0))
        self.step(metric, (1.0, 1.0), delivered=(0.0, 0.1))
        self.assertEqual(metric.consumption_events, 3)
        self.assertEqual(metric.consumption_bouts, 2)

    def test_overlap_preserves_consumption_without_inventing_a_choice(self):
        metric = metrics(initial=(0.2, 0.8), max_steps=5)
        for _ in range(5):
            self.step(metric, (0.8, 0.9), delivered=(0.1, 0.2))
        self.assertEqual(metric.alternating_visit_count, 0)
        self.assertFalse(metric.food_to_water_success)
        self.assertFalse(metric.water_to_food_success)
        self.assertFalse(metric.dominant_need_match_valid)
        self.assertEqual((metric.first_food_step, metric.first_water_step), (1, 1))
        self.assertTrue(metric.both_resources_consumed)
        self.assertEqual(metric.consumption_steps, 5)
        self.assertEqual(metric.consumption_bouts, 1)
        np.testing.assert_allclose(metric.total_consumption_by_type, [0.5, 1.0])

    def test_depletion_inside_overlap_cannot_create_switches(self):
        metric = metrics()
        for delivery in [(0.1, 0.0), (0.0, 0.1), (0.1, 0.0)]:
            observation = info((0.9, 0.9), delivery)
            observation["within_radius"][:] = True
            metric.update_from_step(0.0, observation, np.zeros(2), RESOURCE_TYPE)
        self.assertEqual(metric.alternating_visit_count, 0)

    def test_only_changes_between_exclusive_visits_count(self):
        metric = metrics(max_steps=8)
        food, water, both = (0.1, 0.0), (0.0, 0.1), (0.1, 0.1)
        for delivery in [both, water, both, water, (0.0, 0.0), food, food]:
            self.step(metric, (0.9, 0.9), delivery)
        self.assertEqual(metric.alternating_visit_count, 1)
        self.assertTrue(metric.water_to_food_success)
        self.assertFalse(metric.food_to_water_success)
        self.assertFalse(metric.dominant_need_match_valid)
        self.step(metric, (0.9, 0.9), water)
        self.assertEqual(metric.alternating_visit_count, 2)
        self.assertTrue(metric.food_to_water_success)

    def test_curriculum_requires_a_switch_even_when_both_resources_arrive_early(self):
        env = ContinuousHomeostaticEnv(Config)
        tracker = {"replay_buffer": ReplayBuffer(1, 2, max_size=1)}
        metric = metrics()
        for delivery, expected in [((0.1, 0.0), False), ((0.1, 0.1), False), ((0.0, 0.1), True)]:
            self.step(metric, (0.9, 0.9), delivery)
            summary = build_episode_summary(metric, env, {}, tracker, metric.episode_steps, Config)
            for stage in Config.STAGES[1:]:
                self.assertEqual(episode_success(stage["name"], summary, Config), expected)

    def test_accumulator_reports_homeostatic_survival_rate(self):
        accumulator = EvaluationAccumulator()
        metric = metrics(max_steps=1)
        self.step(metric, (1.0, 1.0), delivered=(0.1, 0.0))
        accumulator.add_episode(metric, terminated=False, truncated=True, nearest_resource_distance=1.0)
        summary = accumulator.summary()
        self.assertEqual(summary["full_horizon_survival_rate"], 1.0)
        self.assertEqual(summary["avg_consumption_steps"], 1.0)
        self.assertEqual(summary["avg_consumption_bouts"], 1.0)


if __name__ == "__main__":
    unittest.main()
