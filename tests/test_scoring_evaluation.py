import unittest

import numpy as np

from config import Config
from env import ContinuousHomeostaticEnv
from evaluation.core import evaluate_checkpoint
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
