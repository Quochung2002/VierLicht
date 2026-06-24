"""Experiment selection scoring for AnchorBreak."""

from __future__ import annotations

from anchorbreak.family import normalize_family
from anchorbreak.schemas import Hypothesis, ScoredHypothesis


def diversity_bonus(
    family: str,
    family_counts: dict[str, int],
    total_completed: int,
) -> float:
    """Compute diversity bonus in [0, 1] for a hypothesis family."""
    canonical = normalize_family(family)
    if total_completed == 0 or family_counts.get(canonical, 0) == 0:
        return 1.0
    frequency = family_counts[canonical] / total_completed
    return max(0.0, min(1.0, 1.0 - frequency))


def selection_score(
    hypothesis: Hypothesis,
    family_counts: dict[str, int],
    total_completed: int,
) -> float:
    """Compute weighted selection score for a candidate hypothesis."""
    bonus = diversity_bonus(hypothesis.family, family_counts, total_completed)
    score = (
        0.35 * hypothesis.estimated_gain
        + 0.25 * hypothesis.uncertainty_value
        + 0.25 * bonus
        - 0.10 * hypothesis.estimated_cost
        - 0.05 * hypothesis.implementation_risk
    )
    return max(0.0, min(1.0, score))


def score_hypotheses(
    hypotheses: list[Hypothesis],
    family_counts: dict[str, int],
    total_completed: int,
) -> list[ScoredHypothesis]:
    """Score and rank candidate hypotheses."""
    scored = [
        ScoredHypothesis(
            hypothesis=h,
            selection_score=selection_score(h, family_counts, total_completed),
            diversity_bonus=diversity_bonus(h.family, family_counts, total_completed),
        )
        for h in hypotheses
    ]
    return sorted(scored, key=lambda item: item.selection_score, reverse=True)


def select_next_hypothesis(
    candidates: list[Hypothesis],
    family_counts: dict[str, int],
    total_completed: int,
) -> Hypothesis | None:
    """Select the highest-scoring hypothesis from candidates."""
    if not candidates:
        return None
    scored = score_hypotheses(candidates, family_counts, total_completed)
    return scored[0].hypothesis


def choose_parent_experiment_id(
    hypothesis: Hypothesis,
    best_experiment_id: str,
    tested_families: set[str],
) -> str:
    """Choose parent experiment for workspace creation."""
    family = normalize_family(hypothesis.family)
    if hypothesis.is_counter_hypothesis:
        return "baseline"
    if family not in tested_families:
        return "baseline"
    return best_experiment_id
