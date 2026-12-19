from config import Config
from training.metrics import EpisodeMetrics, EvaluationAccumulator


def evaluate(agent, env, use_target=False, n_episodes=1, seed_base=Config.SEED, seeds=None):
    accumulator = EvaluationAccumulator()
    resource_type = env.resource_type
    eval_seeds = list(seeds) if seeds is not None else [seed_base + ep for ep in range(n_episodes)]

    for seed in eval_seeds:
        state, _ = env.reset(seed=seed)
        metrics = EpisodeMetrics(
            action_dim=agent.action_dim,
            n_internal=env.n_internal,
            n_resources=env.n_resources,
            max_steps=env.max_steps,
            initial_internal_state=env.internal_state.copy(),
            healthy_state_low=env.config.HEALTHY_STATE_LOW,
            healthy_state_high=env.config.HEALTHY_STATE_HIGH,
            warning_state_low=env.config.WARNING_STATE_LOW,
        )
        terminated = False
        done = False
        nearest_resource_distance = float("inf")
        prev_pos = env.agent_pos.copy()

        while not done:
            action = agent.select_action(state, add_noise=False, use_target=use_target)
            state, reward, terminated, truncated, info = env.step(action)
            prev_pos = metrics.update_from_step(reward, info, prev_pos, resource_type, action=action, dt=env.dt, h_star=env.H_star)
            nearest_resource_distance = min(nearest_resource_distance, metrics.minimum_distance_reached)
            done = terminated or truncated

        accumulator.add_episode(metrics, terminated, truncated, nearest_resource_distance)

    return accumulator.summary()
