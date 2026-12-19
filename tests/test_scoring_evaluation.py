import tempfile
import unittest
from pathlib import Path

import numpy as np

from config import Config
from env import ContinuousHomeostaticEnv
from evaluation.core import available_checkpoints, evaluate_checkpoint
from training.checkpoints import stage_checkpoint_paths
from training.evaluation import evaluate
from training.scoring import homeostatic_checkpoint_score


def eval_result(**overrides):
    result = {
        "full_horizon_survival_rate": 0.0,
        "avg_healthy_band_occupancy": 0.0,
        "avg_integrated_worst_deficit": 10.0,
        "avg_integrated_drive": 10.0,
        "avg_minimum_internal_state": 0.0,
        "dominant_need_coverage_rate": 0.0,
        "dominant_need_match_rate": 0.0,
        "avg_integrated_action_effort": 10.0,
        "avg_consumption": 100.0,
    }
    result.update(overrides)
    return result


class ScriptedAgent:
    action_dim = 2

    def __init__(self, action=(0.0, 0.0)):
        self.action = np.asarray(action, dtype=np.float32)
        self.loaded = False

    def select_action(self, state, add_noise=False, use_target=False):
        return self.action.copy()

    def load(self, actor_path, critic_path):
        self.loaded = True


class TinyConfig(Config):
    MAX_STEPS = 5
    START_STEPS = 0
    EVAL_EPISODES = 2
    RESOURCES = [
        (1.2, 0.0, "food", 0.60, 1000.0, 1.0),
        (1.9, 0.0, "water", 0.60, 1000.0, 1.0),
    ]
    MAX_RESOURCES = 2


class ScoreAndEvaluationTests(unittest.TestCase):
    def test_evaluator_discovers_every_curriculum_checkpoint_pair(self):
        with tempfile.TemporaryDirectory() as run_dir:
            checkpoint_dir = Path(run_dir) / "checkpoints"
            checkpoint_dir.mkdir()

            class RunConfig(Config):
                ACTOR_PATH = str(checkpoint_dir / "homeostatic_actor.pth")

            for stage in RunConfig.STAGES:
                for path in stage_checkpoint_paths(RunConfig, stage["name"]):
                    Path(path).touch()
            self.assertEqual(
                set(available_checkpoints(run_dir)),
                {f"stage{i}_best" for i in range(1, len(RunConfig.STAGES) + 1)},
            )

    def test_traversing_overlap_counts_only_visits_with_delivery(self):
        class WalkConfig(Config):
            MAX_STEPS = 60

        class Walker(ScriptedAgent):
            steps = 0

            def select_action(self, state, add_noise=False, use_target=False):
                self.steps += 1
                return np.array([1.0 if self.steps <= 35 else -1.0, 0.0])

        # On the return trip the finite food site is still empty.
        for resources, expected in [(Config.RESOURCES, 1), (Config._BIG_6, 2)]:
            env = ContinuousHomeostaticEnv(WalkConfig, resources=resources)
            result = evaluate(Walker(), env, seeds=[42])
            self.assertEqual(result["alternating_visit_count"], expected)
            self.assertEqual(result["food_to_water_success"], 1)
            self.assertEqual(result["water_to_food_success"], expected - 1)

    def test_stationary_overlap_does_not_score_switches_in_either_evaluator(self):
        class OverlapConfig(TinyConfig):
            RESOURCES = [
                (-0.4, 0.0, "water", 0.6, 1.0, 0.0),
                (0.4, 0.0, "food", 0.6, 1.0, 0.0),
            ]

        agent = ScriptedAgent()
        env = ContinuousHomeostaticEnv(OverlapConfig)
        for result in (
            evaluate(agent, env, seeds=[42]),
            evaluate_checkpoint(agent, "actor.pth", "critic.pth", [42], config=OverlapConfig),
        ):
            self.assertEqual(result["avg_consumption_steps"], 5)
            self.assertEqual(result["avg_consumption_bouts"], 1)
            self.assertEqual(result["alternating_visit_count"], 0)
            self.assertEqual(result["food_to_water_success"], 0)
            self.assertEqual(result["water_to_food_success"], 0)
            self.assertEqual(result["dominant_need_coverage_rate"], 0)

    def test_homeostatic_score_outranks_high_consumption_dying_policy(self):
        high_consumption_dying = eval_result(avg_consumption=500.0)
        lower_consumption_surviving = eval_result(
            full_horizon_survival_rate=1.0,
            avg_healthy_band_occupancy=0.9,
            avg_integrated_worst_deficit=0.2,
            avg_integrated_drive=0.3,
            avg_minimum_internal_state=0.85,
            avg_consumption=1.0,
        )
        self.assertGreater(
            homeostatic_checkpoint_score(lower_consumption_surviving),
            homeostatic_checkpoint_score(high_consumption_dying),
        )

    def test_actor_and_actor_target_use_same_checkpoint_score_shape(self):
        actor = eval_result(full_horizon_survival_rate=1.0, avg_healthy_band_occupancy=0.7)
        actor_target = dict(actor)
        self.assertEqual(homeostatic_checkpoint_score(actor), homeostatic_checkpoint_score(actor_target))
        self.assertEqual(len(homeostatic_checkpoint_score(actor)), 8)

    def test_checkpoint_and_training_evaluation_share_rollout_metrics(self):
        seeds = [Config.SEED, Config.SEED + 3]
        agent = ScriptedAgent()
        env = ContinuousHomeostaticEnv(TinyConfig, resources=TinyConfig.RESOURCES, regen_delay=0, survival_bonus=0.0)

        training_result = evaluate(agent, env, seeds=seeds)
        checkpoint_result = evaluate_checkpoint(agent, "actor.pth", "critic.pth", seeds, config=TinyConfig)

        for key in (
            "avg_episode_steps",
            "full_horizon_survival_rate",
            "avg_integrated_drive",
            "avg_integrated_worst_deficit",
            "avg_healthy_band_occupancy",
            "avg_minimum_internal_state",
            "avg_consumption_steps",
            "avg_consumption_bouts",
            "alternating_visit_count",
        ):
            self.assertAlmostEqual(training_result[key], checkpoint_result[key])
        self.assertTrue(agent.loaded)


if __name__ == "__main__":
    unittest.main()
