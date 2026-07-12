from dataclasses import dataclass, field

import numpy as np

from config import Config


INTERNAL_LABELS = ["Food", "Water"]


@dataclass
class EpisodeMetrics:
    action_dim: int
    n_internal: int
    n_resources: int
    max_steps: int
    initial_internal_state: np.ndarray
    healthy_state_low: float = Config.HEALTHY_STATE_LOW
    healthy_state_high: float = Config.HEALTHY_STATE_HIGH
    warning_state_low: float = Config.WARNING_STATE_LOW
    episode_reward: float = 0.0
    episode_steps: int = 0
    consumption_events: int = 0
    consumption_bouts: int = 0
    distance_travelled: float = 0.0
    minimum_distance_reached: float = float("inf")
    food_visits: int = 0
    water_visits: int = 0
    total_consumption: float = 0.0
    total_consumption_by_type: np.ndarray = field(default_factory=lambda: np.zeros(0))
    first_food_step: int = -1
    first_water_step: int = -1
    first_consumption_step: int = -1
    time_inside_resource_radius: int = 0
    best_drive: float = float("inf")
    first_consumed_type: int = -1
    action_abs_sum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    states_sum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    nearest_food_sum: float = 0.0
    nearest_water_sum: float = 0.0
    action_sq_sum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    action_heading_hist: np.ndarray = field(default_factory=lambda: np.zeros(8))
    final_food: float = float("nan")
    final_water: float = float("nan")
    final_drive: float = float("nan")
    unique_resources_mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    prev_within: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    consumed_sequence: list[int] = field(default_factory=list)
    consumed_resource_indices: list[int] = field(default_factory=list)
    first_consumed_resource_idx: int = -1
    first_opposite_resource_distance: float = float("inf")
    second_resource_nearby_ignored: bool = False
    cluster_visit_counts: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=int))
    integrated_drive: float = 0.0
    integrated_worst_deficit: float = 0.0
    maximum_worst_deficit: float = 0.0
    healthy_steps: int = 0
    healthy_steps_by_variable: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))
    minimum_internal_state_by_variable: np.ndarray = field(default_factory=lambda: np.zeros(0))
    integrated_overshoot: float = 0.0
    maximum_overshoot: float = 0.0
    integrated_action_effort: float = 0.0
    dominant_need: int = -1
    recovery_active_since: np.ndarray = field(default_factory=lambda: np.zeros(0))
    recovery_completed_durations: list[float] = field(default_factory=list)
    recovery_completed_count: int = 0
    prev_consuming: bool = False
    ended_by_truncation: bool = False
    ended_by_termination: bool = False

    def __post_init__(self):
        self.action_abs_sum = np.zeros(self.action_dim)
        self.action_sq_sum = np.zeros(self.action_dim)
        self.states_sum = np.zeros(self.n_internal)
        self.unique_resources_mask = np.zeros(self.n_resources, dtype=bool)
        self.prev_within = np.zeros(self.n_resources, dtype=bool)
        self.action_heading_hist = np.zeros(8, dtype=np.int64)
        self.cluster_visit_counts = np.zeros(2, dtype=np.int64)
        self.total_consumption_by_type = np.zeros(self.n_internal, dtype=np.float64)
        self.healthy_steps_by_variable = np.zeros(self.n_internal, dtype=np.int64)
        self.minimum_internal_state_by_variable = np.full(self.n_internal, float("inf"), dtype=np.float64)
        self.recovery_active_since = np.full(self.n_internal, np.nan, dtype=np.float64)
        initial_deficits = np.asarray(Config.H_STAR - self.initial_internal_state, dtype=np.float64)
        self.dominant_need = int(np.argmax(initial_deficits)) if initial_deficits.size else -1

    def update_from_step(self, reward, info, prev_pos, resource_type, action=None, dt=Config.DT, h_star=None):
        current_pos = np.asarray(info["agent_pos"], dtype=np.float64)
        delivered = np.asarray(info["delivered"], dtype=np.float64)
        within = np.asarray(info["within_radius"], dtype=bool)
        dists = np.asarray(info["dists"], dtype=np.float64)
        internal_state = np.asarray(info["internal_state"], dtype=np.float64)
        h_star = np.full(self.n_internal, Config.H_STAR, dtype=np.float64) if h_star is None else np.asarray(h_star, dtype=np.float64)
        rising = within & ~self.prev_within
        resource_pos = np.asarray(info.get("resource_pos")) if info.get("resource_pos") is not None else None

        food_mask = resource_type == 0
        water_mask = resource_type == 1

        self.episode_reward += float(reward)
        self.episode_steps += 1
        self.distance_travelled += float(np.linalg.norm(current_pos - prev_pos))
        self.minimum_distance_reached = min(self.minimum_distance_reached, float(np.min(dists)))
        self.food_visits += int(np.sum(rising[food_mask]))
        self.water_visits += int(np.sum(rising[water_mask]))
        self.consumption_events += int(np.any(delivered > 0.0))
        consuming = bool(np.any(delivered > 0.0))
        self.consumption_bouts += int(consuming and not self.prev_consuming)
        self.total_consumption += float(np.sum(delivered))
        np.add.at(self.total_consumption_by_type, resource_type, delivered)
        self.time_inside_resource_radius += int(np.any(within))
        self.unique_resources_mask |= within
        self.best_drive = min(self.best_drive, float(info["drive"]))
        self.states_sum += internal_state
        self.final_food = float(internal_state[0])
        self.final_water = float(internal_state[1])
        self.final_drive = float(info["drive"])
        self._update_homeostatic_metrics(internal_state, h_star, action, dt)

        self.nearest_food_sum += float(dists[food_mask].min())
        self.nearest_water_sum += float(dists[water_mask].min())
        if action is not None:
            action = np.asarray(action, dtype=np.float64)
            self.action_sq_sum += action ** 2
            if np.linalg.norm(action) > 1e-8:
                angle = np.arctan2(action[1], action[0])
                bin_idx = int(np.floor(((angle + np.pi) / (2 * np.pi)) * len(self.action_heading_hist))) % len(self.action_heading_hist)
                self.action_heading_hist[bin_idx] += 1

        if resource_pos is not None and np.any(rising):
            rising_indices = np.where(rising)[0]
            for idx in rising_indices:
                cluster_idx = 1 if resource_pos[idx, 0] >= 0.0 else 0
                self.cluster_visit_counts[cluster_idx] += 1

        if self.first_food_step < 0 and np.any(delivered[food_mask] > 0.0):
            self.first_food_step = self.episode_steps
        if self.first_water_step < 0 and np.any(delivered[water_mask] > 0.0):
            self.first_water_step = self.episode_steps
        if self.first_consumption_step < 0 and np.any(delivered > 0.0):
            self.first_consumption_step = self.episode_steps

        consumed_mask = delivered > 0.0
        if np.any(consumed_mask):
            consumed_indices = np.where(consumed_mask)[0]
            consumed_types = sorted(set(resource_type[consumed_mask].tolist()))
            if self.first_consumed_resource_idx < 0:
                self.first_consumed_resource_idx = int(consumed_indices[0])
                first_type = int(resource_type[self.first_consumed_resource_idx])
                opposite_mask = resource_type != first_type
                self.first_opposite_resource_distance = float(np.min(dists[opposite_mask])) if np.any(opposite_mask) else float("inf")
            if self.first_consumed_type < 0 and consumed_types:
                self.first_consumed_type = int(consumed_types[0])
            for consumed_type in consumed_types:
                if not self.consumed_sequence or self.consumed_sequence[-1] != consumed_type:
                    self.consumed_sequence.append(int(consumed_type))
        if self.first_consumed_type >= 0 and self.first_opposite_resource_distance < float("inf"):
            opposite_consumed = (
                (self.first_consumed_type == 0 and self.first_water_step >= 0)
                or (self.first_consumed_type == 1 and self.first_food_step >= 0)
            )
            self.second_resource_nearby_ignored = (self.first_opposite_resource_distance <= 2.0) and (not opposite_consumed)

        self.prev_within = within
        self.prev_consuming = consuming
        return current_pos

    def finalize(self, terminated, truncated):
        self.ended_by_termination = bool(terminated)
        self.ended_by_truncation = bool(truncated)

    def _update_homeostatic_metrics(self, internal_state, h_star, action, dt):
        self.integrated_drive += float(self.final_drive) * dt

        deficits = np.maximum(h_star - internal_state, 0.0)
        worst_deficit = float(np.max(deficits)) if deficits.size else 0.0
        self.integrated_worst_deficit += worst_deficit * dt
        self.maximum_worst_deficit = max(self.maximum_worst_deficit, worst_deficit)

        healthy_by_variable = (
            (internal_state >= self.healthy_state_low)
            & (internal_state <= self.healthy_state_high)
        )
        self.healthy_steps += int(np.all(healthy_by_variable))
        self.healthy_steps_by_variable += healthy_by_variable.astype(np.int64)
        self.minimum_internal_state_by_variable = np.minimum(self.minimum_internal_state_by_variable, internal_state)

        overshoot = np.maximum(internal_state - h_star, 0.0)
        self.integrated_overshoot += float(np.sum(overshoot)) * dt
        self.maximum_overshoot = max(self.maximum_overshoot, float(np.max(overshoot)) if overshoot.size else 0.0)
        if action is not None:
            action = np.asarray(action, dtype=np.float64)
            self.integrated_action_effort += float(np.sum(action ** 2)) * dt

        current_time = self.episode_steps * dt
        for idx, value in enumerate(internal_state):
            if np.isnan(self.recovery_active_since[idx]) and value < self.warning_state_low:
                self.recovery_active_since[idx] = current_time
            elif not np.isnan(self.recovery_active_since[idx]) and value >= self.healthy_state_low:
                self.recovery_completed_durations.append(float(current_time - self.recovery_active_since[idx]))
                self.recovery_completed_count += 1
                self.recovery_active_since[idx] = np.nan

    @property
    def consumed_any(self):
        return self.consumption_events > 0

    @property
    def consumption_steps(self):
        return self.consumption_events

    @property
    def entered_resource(self):
        return self.time_inside_resource_radius > 0

    def consumed_before(self, threshold):
        return 0 <= self.first_consumption_step < threshold

    def consumed_food_before(self, threshold):
        return 0 <= self.first_food_step < threshold

    def consumed_water_before(self, threshold):
        return 0 <= self.first_water_step < threshold

    @property
    def both_resources_consumed(self):
        return self.first_food_step >= 0 and self.first_water_step >= 0

    @property
    def food_to_water_success(self):
        return any(
            self.consumed_sequence[i] == 0 and self.consumed_sequence[i + 1] == 1
            for i in range(len(self.consumed_sequence) - 1)
        )

    @property
    def water_to_food_success(self):
        return any(
            self.consumed_sequence[i] == 1 and self.consumed_sequence[i + 1] == 0
            for i in range(len(self.consumed_sequence) - 1)
        )

    @property
    def alternating_visit_count(self):
        return max(0, len(self.consumed_sequence) - 1)

    @property
    def survived_full_horizon(self):
        return int(self.ended_by_truncation and not self.ended_by_termination)

    @property
    def healthy_band_occupancy(self):
        return self.healthy_steps / max(self.episode_steps, 1)

    @property
    def healthy_band_occupancy_by_variable(self):
        return self.healthy_steps_by_variable / max(self.episode_steps, 1)

    @property
    def minimum_internal_state(self):
        if self.minimum_internal_state_by_variable.size == 0:
            return float("nan")
        return float(np.min(self.minimum_internal_state_by_variable))

    @property
    def dominant_need_match_valid(self):
        return self.first_consumed_type >= 0

    @property
    def first_consumed_matches_dominant_need(self):
        return self.dominant_need_match_valid and self.first_consumed_type == self.dominant_need

    @property
    def mean_completed_recovery_time(self):
        if not self.recovery_completed_durations:
            return float("nan")
        return float(np.mean(self.recovery_completed_durations))

    @property
    def unresolved_warning_count(self):
        return int(np.sum(~np.isnan(self.recovery_active_since)))

    @property
    def unique_resources_visited(self):
        return int(np.sum(self.unique_resources_mask))

    @property
    def avg_consumption_per_visit(self):
        total_visits = self.food_visits + self.water_visits
        return self.total_consumption / total_visits if total_visits else 0.0

    @property
    def action_variance(self):
        mean_sq = self.action_sq_sum / max(self.episode_steps, 1)
        mean = self.action_abs_sum / max(self.episode_steps, 1)
        return float(np.mean(np.maximum(mean_sq - mean ** 2, 0.0)))

    @property
    def heading_entropy(self):
        total = float(np.sum(self.action_heading_hist))
        if total <= 0:
            return 0.0
        p = self.action_heading_hist / total
        p = p[p > 0]
        return float(-np.sum(p * np.log(p + 1e-12)))

    @property
    def same_cluster_dual_resource(self):
        return self.both_resources_consumed and self.first_opposite_resource_distance <= 2.0


@dataclass
class EvaluationAccumulator:
    rewards: list[float] = field(default_factory=list)
    steps: list[float] = field(default_factory=list)
    final_drives: list[float] = field(default_factory=list)
    survivals: list[float] = field(default_factory=list)
    consumptions: list[float] = field(default_factory=list)
    first_consumptions: list[float] = field(default_factory=list)
    entered: list[float] = field(default_factory=list)
    consumed_any: list[float] = field(default_factory=list)
    before_threshold: list[float] = field(default_factory=list)
    nearest: list[float] = field(default_factory=list)
    minimum: list[float] = field(default_factory=list)
    first_food: list[float] = field(default_factory=list)
    first_water: list[float] = field(default_factory=list)
    food_to_water: list[float] = field(default_factory=list)
    water_to_food: list[float] = field(default_factory=list)
    alternating: list[float] = field(default_factory=list)
    integrated_drives: list[float] = field(default_factory=list)
    integrated_worst_deficits: list[float] = field(default_factory=list)
    maximum_worst_deficits: list[float] = field(default_factory=list)
    healthy_band_occupancies: list[float] = field(default_factory=list)
    healthy_band_occupancies_by_variable: list[np.ndarray] = field(default_factory=list)
    minimum_internal_states: list[float] = field(default_factory=list)
    minimum_internal_states_by_variable: list[np.ndarray] = field(default_factory=list)
    integrated_overshoots: list[float] = field(default_factory=list)
    maximum_overshoots: list[float] = field(default_factory=list)
    integrated_action_efforts: list[float] = field(default_factory=list)
    dominant_need_matches: list[float] = field(default_factory=list)
    dominant_need_valid: list[float] = field(default_factory=list)
    consumption_bouts: list[float] = field(default_factory=list)
    total_consumptions: list[float] = field(default_factory=list)
    total_consumptions_by_type: list[np.ndarray] = field(default_factory=list)
    recovery_times: list[float] = field(default_factory=list)
    recovery_completed_counts: list[float] = field(default_factory=list)
    unresolved_warning_counts: list[float] = field(default_factory=list)

    def add_episode(self, episode_metrics, terminated, truncated, nearest_resource_distance):
        threshold = Config.MEANINGFUL_CONSUMPTION_STEP
        episode_metrics.finalize(terminated, truncated)
        self.rewards.append(float(episode_metrics.episode_reward))
        self.steps.append(float(episode_metrics.episode_steps))
        self.final_drives.append(float(episode_metrics.final_drive))
        self.survivals.append(float(episode_metrics.survived_full_horizon))
        self.consumptions.append(float(episode_metrics.consumption_events))
        self.first_consumptions.append(
            float(episode_metrics.first_consumption_step if episode_metrics.first_consumption_step >= 0 else episode_metrics.max_steps)
        )
        self.entered.append(float(episode_metrics.entered_resource))
        self.consumed_any.append(float(episode_metrics.consumed_any))
        self.before_threshold.append(float(episode_metrics.consumed_before(threshold)))
        self.nearest.append(float(nearest_resource_distance))
        self.minimum.append(float(episode_metrics.minimum_distance_reached))
        self.first_food.append(float(episode_metrics.first_food_step if episode_metrics.first_food_step >= 0 else episode_metrics.max_steps))
        self.first_water.append(float(episode_metrics.first_water_step if episode_metrics.first_water_step >= 0 else episode_metrics.max_steps))
        self.food_to_water.append(float(episode_metrics.food_to_water_success))
        self.water_to_food.append(float(episode_metrics.water_to_food_success))
        self.alternating.append(float(episode_metrics.alternating_visit_count))
        self.integrated_drives.append(float(episode_metrics.integrated_drive))
        self.integrated_worst_deficits.append(float(episode_metrics.integrated_worst_deficit))
        self.maximum_worst_deficits.append(float(episode_metrics.maximum_worst_deficit))
        self.healthy_band_occupancies.append(float(episode_metrics.healthy_band_occupancy))
        self.healthy_band_occupancies_by_variable.append(episode_metrics.healthy_band_occupancy_by_variable.copy())
        self.minimum_internal_states.append(float(episode_metrics.minimum_internal_state))
        self.minimum_internal_states_by_variable.append(episode_metrics.minimum_internal_state_by_variable.copy())
        self.integrated_overshoots.append(float(episode_metrics.integrated_overshoot))
        self.maximum_overshoots.append(float(episode_metrics.maximum_overshoot))
        self.integrated_action_efforts.append(float(episode_metrics.integrated_action_effort))
        self.dominant_need_matches.append(float(episode_metrics.first_consumed_matches_dominant_need))
        self.dominant_need_valid.append(float(episode_metrics.dominant_need_match_valid))
        self.consumption_bouts.append(float(episode_metrics.consumption_bouts))
        self.total_consumptions.append(float(episode_metrics.total_consumption))
        self.total_consumptions_by_type.append(episode_metrics.total_consumption_by_type.copy())
        if not np.isnan(episode_metrics.mean_completed_recovery_time):
            self.recovery_times.append(float(episode_metrics.mean_completed_recovery_time))
        self.recovery_completed_counts.append(float(episode_metrics.recovery_completed_count))
        self.unresolved_warning_counts.append(float(episode_metrics.unresolved_warning_count))

    def summary(self):
        healthy_by_var = self._mean_array(self.healthy_band_occupancies_by_variable)
        min_state_by_var = self._mean_array(self.minimum_internal_states_by_variable)
        consumption_by_type = self._mean_array(self.total_consumptions_by_type)
        dominant_valid = float(np.sum(self.dominant_need_valid))
        summary = {
            "reward": float(np.mean(self.rewards)),
            "steps": float(np.mean(self.steps)),
            "avg_episode_steps": float(np.mean(self.steps)),
            "final_drive": float(np.mean(self.final_drives)),
            "avg_final_drive": float(np.mean(self.final_drives)),
            "survived": float(np.mean(self.survivals)),
            "full_horizon_survival_rate": float(np.mean(self.survivals)),
            # Compatibility alias: historical avg_consumption counted consuming timesteps.
            "avg_consumption": float(np.mean(self.consumptions)),
            "avg_consumption_steps": float(np.mean(self.consumptions)),
            "avg_consumption_bouts": float(np.mean(self.consumption_bouts)),
            "avg_total_consumption": float(np.mean(self.total_consumptions)),
            "avg_integrated_drive": float(np.mean(self.integrated_drives)),
            "avg_integrated_worst_deficit": float(np.mean(self.integrated_worst_deficits)),
            "avg_maximum_worst_deficit": float(np.mean(self.maximum_worst_deficits)),
            "avg_healthy_band_occupancy": float(np.mean(self.healthy_band_occupancies)),
            "avg_minimum_internal_state": float(np.mean(self.minimum_internal_states)),
            "avg_integrated_overshoot": float(np.mean(self.integrated_overshoots)),
            "avg_maximum_overshoot": float(np.mean(self.maximum_overshoots)),
            "avg_integrated_action_effort": float(np.mean(self.integrated_action_efforts)),
            "dominant_need_match_rate": float(np.sum(self.dominant_need_matches) / dominant_valid) if dominant_valid else 0.0,
            "dominant_need_coverage_rate": float(np.mean(self.dominant_need_valid)),
            "mean_completed_recovery_time": float(np.mean(self.recovery_times)) if self.recovery_times else float("nan"),
            "completed_recovery_count": float(np.mean(self.recovery_completed_counts)),
            "unresolved_warning_count": float(np.mean(self.unresolved_warning_counts)),
            "avg_healthy_band_occupancy_by_variable": healthy_by_var.tolist(),
            "avg_minimum_internal_state_by_variable": min_state_by_var.tolist(),
            "avg_total_consumption_by_type": consumption_by_type.tolist(),
        }
        for idx, label in enumerate(INTERNAL_LABELS[: len(healthy_by_var)]):
            key = label.lower()
            summary[f"avg_healthy_band_occupancy_{key}"] = float(healthy_by_var[idx])
            summary[f"avg_minimum_internal_state_{key}"] = float(min_state_by_var[idx])
            summary[f"avg_total_consumption_{key}"] = float(consumption_by_type[idx])
        summary.update({
            "first_consumption": float(np.mean(self.first_consumptions)),
            "resource_entered": float(np.mean(self.entered)),
            "consumed_any_rate": float(np.mean(self.consumed_any)),
            "consumed_before_200_rate": float(np.mean(self.before_threshold)),
            "nearest_resource_distance": float(np.mean(self.nearest)),
            "minimum_distance_reached": float(np.mean(self.minimum)),
            "first_food_step": float(np.mean(self.first_food)),
            "first_water_step": float(np.mean(self.first_water)),
            "food_to_water_success": float(np.mean(self.food_to_water)),
            "water_to_food_success": float(np.mean(self.water_to_food)),
            "alternating_visit_count": float(np.mean(self.alternating)),
        })
        return summary

    @staticmethod
    def _mean_array(values):
        if not values:
            return np.zeros(0, dtype=np.float64)
        return np.mean(np.stack(values, axis=0), axis=0)
