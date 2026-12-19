import os

from config import Config
from env import ContinuousHomeostaticEnv
from training.evaluation import evaluate


def evaluate_checkpoint(agent, actor_path, critic_path, seeds, config=Config, use_target=False):
    env = ContinuousHomeostaticEnv(config, resources=config.RESOURCES, regen_delay=config.REGEN_DELAY, survival_bonus=0.0)
    agent.load(actor_path, critic_path)
    result = evaluate(agent, env, use_target=use_target, seeds=seeds)
    result.update({
        "checkpoint": actor_path,
        "avg_survival": result["avg_episode_steps"],  # Compatibility alias; this is average steps, not probability.
        "consumed_any": result["consumed_any_rate"],
        "time_to_first_consumption": result["first_consumption"],
        "episodes": [],
    })
    return result


def checkpoint_path_map(run_dir):
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    return {
        "latest": (os.path.join(checkpoint_dir, "homeostatic_actor.pth"), os.path.join(checkpoint_dir, "homeostatic_critic.pth")),
        "best": (os.path.join(checkpoint_dir, "best_actor.pth"), os.path.join(checkpoint_dir, "best_critic.pth")),
        **{
            f"stage{i}_best": (
                os.path.join(checkpoint_dir, f"stage{i}_best_actor.pth"),
                os.path.join(checkpoint_dir, f"stage{i}_best_critic.pth"),
            )
            for i in range(1, len(Config.STAGES) + 1)
        },
    }


def available_checkpoints(run_dir):
    available = {}
    for name, (actor_path, critic_path) in checkpoint_path_map(run_dir).items():
        if os.path.exists(actor_path) and os.path.exists(critic_path):
            available[name] = (actor_path, critic_path)
    return available
