def homeostatic_checkpoint_score(eval_result):
    """Lexicographic score for homeostasis-first checkpoint ranking.

    Higher tuple values are better. Consumption remains a diagnostic elsewhere;
    it intentionally does not outrank survival or physiological regulation.
    """

    return (
        float(eval_result.get("full_horizon_survival_rate", eval_result.get("survived", 0.0))),
        float(eval_result.get("avg_healthy_band_occupancy", 0.0)),
        -float(eval_result.get("avg_integrated_worst_deficit", float("inf"))),
        -float(eval_result.get("avg_integrated_drive", eval_result.get("final_drive", float("inf")))),
        float(eval_result.get("avg_minimum_internal_state", 0.0)),
        float(eval_result.get("dominant_need_coverage_rate", 0.0)),
        float(eval_result.get("dominant_need_match_rate", 0.0)),
        -float(eval_result.get("avg_integrated_action_effort", 0.0)),
    )


HOMEOSTATIC_SCORE_FLOOR = (
    -1.0,
    -1.0,
    -float("inf"),
    -float("inf"),
    -float("inf"),
    -1.0,
    -1.0,
    -float("inf"),
)
