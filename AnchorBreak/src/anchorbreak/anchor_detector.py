"""Premature-convergence detection."""

from __future__ import annotations

from collections import Counter

from anchorbreak.config import AgentConfig
from anchorbreak.diversity import (
    _family_label,
    distinct_attempted_families,
    distinct_families,
    dominant_family_fraction,
    first_family_fraction,
    normalized_entropy,
)
from anchorbreak.metrics import is_better
from anchorbreak.schemas import AnchorMetrics, ExperimentResult


def _dominant_family(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool = True,
) -> str | None:
    eligible = [
        e for e in experiments
        if e.family and (e.status == "completed" if completed_only else True)
    ]
    if not eligible:
        return None
    counts = Counter(_family_label(e) for e in eligible)
    return counts.most_common(1)[0][0]


def _same_family_streak(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool = True,
) -> int:
    eligible = [
        e for e in experiments
        if e.family and (e.status == "completed" if completed_only else True)
    ]
    if not eligible:
        return 0
    last_family = _family_label(eligible[-1])
    streak = 0
    for e in reversed(eligible):
        if _family_label(e) == last_family:
            streak += 1
        else:
            break
    return streak


def _experiments_since_improvement(
    experiments: list[ExperimentResult],
    direction: str,
) -> int:
    completed = [
        e for e in experiments
        if e.status == "completed" and e.metric_value is not None
    ]
    if not completed:
        return 0

    best_value = completed[0].metric_value
    assert best_value is not None
    since_improvement = 0

    for e in completed[1:]:
        assert e.metric_value is not None
        if is_better(e.metric_value, best_value, direction):  # type: ignore[arg-type]
            best_value = e.metric_value
            since_improvement = 0
        else:
            since_improvement += 1

    # Count experiments after the last one that set the current best
    best_value = completed[0].metric_value
    assert best_value is not None
    best_idx = 0
    for i, e in enumerate(completed):
        assert e.metric_value is not None
        if is_better(e.metric_value, best_value, direction):  # type: ignore[arg-type]
            best_value = e.metric_value
            best_idx = i

    return len(completed) - 1 - best_idx


def premature_convergence_score(
    first_frac: float,
    dominant_frac: float,
    norm_entropy: float,
) -> float:
    """Compute premature convergence score in [0, 1]."""
    score = (
        0.50 * first_frac
        + 0.30 * dominant_frac
        + 0.20 * (1.0 - norm_entropy)
    )
    return max(0.0, min(1.0, score))


def compute_anchor_metrics(
    experiments: list[ExperimentResult],
    agent_config: AgentConfig,
    metric_direction: str = "maximize",
    counter_hypotheses_used: int = 0,
    remaining_budget: int | None = None,
    *,
    completed_only: bool = True,
) -> AnchorMetrics:
    """Compute anchor metrics and determine if counter-hypothesis is required."""
    completed = [e for e in experiments if e.status == "completed"]
    total_completed = len(completed)

    first_frac = first_family_fraction(
        experiments,
        completed_only=completed_only,
    )
    dominant_frac = dominant_family_fraction(
        experiments,
        completed_only=completed_only,
    )
    norm_entropy = normalized_entropy(
        experiments,
        completed_only=completed_only,
    )
    score = premature_convergence_score(first_frac, dominant_frac, norm_entropy)

    streak = _same_family_streak(experiments, completed_only=completed_only)
    since_improvement = _experiments_since_improvement(experiments, metric_direction)
    dominant = _dominant_family(experiments, completed_only=completed_only)

    trigger_reasons: list[str] = []
    counter_required = False

    if total_completed >= 2:
        if score >= agent_config.anchor_threshold:
            trigger_reasons.append(
                f"premature_convergence_score ({score:.3f}) >= threshold ({agent_config.anchor_threshold})"
            )
        if streak >= agent_config.same_family_trigger_count:
            trigger_reasons.append(
                f"same_family_streak ({streak}) >= trigger ({agent_config.same_family_trigger_count})"
            )
        if since_improvement >= agent_config.stagnation_trigger_count:
            trigger_reasons.append(
                f"experiments_since_improvement ({since_improvement}) >= trigger ({agent_config.stagnation_trigger_count})"
            )

        if trigger_reasons:
            # Intervention limits
            if counter_hypotheses_used >= agent_config.max_counter_hypotheses:
                counter_required = False
                trigger_reasons.append("counter-hypothesis limit reached")
            elif remaining_budget == 1 and since_improvement < agent_config.stagnation_trigger_count:
                counter_required = False
                trigger_reasons.append("only one experiment slot remains without stagnation")
            else:
                counter_required = True

    return AnchorMetrics(
        total_completed_experiments=total_completed,
        distinct_families=(
            distinct_families(experiments)
            if completed_only
            else distinct_attempted_families(experiments)
        ),
        first_family_fraction=first_frac,
        dominant_family_fraction=dominant_frac,
        normalized_family_entropy=norm_entropy,
        premature_convergence_score=score,
        dominant_family=dominant,
        same_family_streak=streak,
        experiments_since_improvement=since_improvement,
        counter_hypothesis_required=counter_required,
        trigger_reasons=trigger_reasons,
    )
