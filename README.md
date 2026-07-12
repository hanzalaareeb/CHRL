# CHRL

Continuous homeostatic reinforcement learning in a 2D world with food and water regulation.

Phase 1 stabilizes the existing TD3 single-agent baseline. The scientific objective is:

> The agent should survive the complete episode while keeping every essential internal variable in a healthy range and selecting resources according to its dominant physiological need.

TD3 is the active baseline algorithm. HJB, SAC, and PPO remain future benchmark algorithms, not Phase 1 implementations.

## Run

```bash
uv run python main.py
uv run python main.py --no-curriculum
uv run python main.py --agent ddpg
uv run python main.py --no-train
uv run python evaluate_all_checkpoints.py
uv run python -m unittest discover -s tests
```

## Phase 1 Evaluation Metrics

The evaluation layer reports homeostasis-first metrics in addition to legacy consumption diagnostics:

- `episode_steps`: number of environment steps in an episode.
- `full_horizon_survival_rate`: fraction of evaluation episodes that ended by max-step truncation rather than physiological termination.
- `avg_integrated_drive`: time integral of `info["drive"]`, using `env.dt`.
- `avg_integrated_worst_deficit`: time integral of the most endangered internal variable deficit, `max(H_star - internal_state, 0)`.
- `avg_healthy_band_occupancy`: fraction of timesteps where every internal variable is inside `[HEALTHY_STATE_LOW, HEALTHY_STATE_HIGH]`; per-variable occupancy is also reported.
- `avg_minimum_internal_state`: average minimum internal reserve reached during evaluation, including per-variable minima.
- `avg_integrated_overshoot` and `avg_maximum_overshoot`: excess internal state above `H_star`.
- `avg_integrated_action_effort`: unweighted `sum(action ** 2) * dt`, separate from the reward's effort penalty.
- `dominant_need_coverage_rate`: fraction of episodes where any first consumption happened.
- `dominant_need_match_rate`: among episodes with a first consumption, the fraction where the consumed resource matched the largest initial deficit.
- `avg_consumption_steps`: compatibility alias for historical `avg_consumption`; it counts timesteps with any delivered resource.
- `avg_consumption_bouts`: resource consumption onsets, so consecutive consuming steps count as one bout.
- `avg_total_consumption`: delivered resource quantity summed over the episode.

`HEALTHY_STATE_LOW`, `HEALTHY_STATE_HIGH`, and `WARNING_STATE_LOW` live in `config.py` so the healthy band and warning-recovery diagnostics remain configurable.

## Checkpoint Selection

Global, stage-best, actor, and actor-target checkpoint comparisons use a shared lexicographic score:

1. higher `full_horizon_survival_rate`
2. higher `avg_healthy_band_occupancy`
3. lower `avg_integrated_worst_deficit`
4. lower `avg_integrated_drive`
5. higher `avg_minimum_internal_state`
6. higher `dominant_need_coverage_rate`
7. higher `dominant_need_match_rate`
8. lower `avg_integrated_action_effort`

Consumption remains available for diagnostics and backwards-compatible output, but it no longer outranks survival or homeostatic regulation.

## Files

- `config.py`: experiment and curriculum settings
- `env.py`: environment
- `agents/`: DDPG and TD3 agents
- `train.py`: training loop and curriculum logic
- `diagnostics.py`: reward / critic diagnostics
- `visualize.py`: trajectory and resource plots
- `evaluate_all_checkpoints.py`: fixed-seed checkpoint comparison
- `analysis/`: numbered training and test outputs

## Outputs

Each run auto-saves into `analysis/training_XXX/` or `analysis/test_XXX/`:

- `training_result.txt` or `test_result.txt`
- `tensorboard_scalars.txt`
- `plots/`
- `checkpoints/`

## Logs

- Training comparisons: [TRAINING_LOG.md](/Users/khanhanzalaareeb/Documents/project/CHRL/TRAINING_LOG.md)
