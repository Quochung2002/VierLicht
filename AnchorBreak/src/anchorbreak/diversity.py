"""Hypothesis-family diversity metrics."""

from __future__ import annotations

import math
from collections import Counter

from anchorbreak.family import normalize_family
from anchorbreak.schemas import ExperimentResult


def _family_label(experiment: ExperimentResult) -> str:
    """Return the canonical family label for an experiment."""
    return normalize_family(experiment.family)


def get_completed_with_family(experiments: list[ExperimentResult]) -> list[ExperimentResult]:
    """Filter to completed experiments with a family label."""
    return [
        e for e in experiments
        if e.status == "completed" and e.family
    ]


def get_attempts_with_family(experiments: list[ExperimentResult]) -> list[ExperimentResult]:
    """Filter to policy attempts that recorded a family label."""
    return [e for e in experiments if e.family]


def distinct_families(experiments: list[ExperimentResult]) -> int:
    """Count distinct hypothesis families among completed experiments."""
    completed = get_completed_with_family(experiments)
    return len({_family_label(e) for e in completed})


def distinct_attempted_families(experiments: list[ExperimentResult]) -> int:
    """Count distinct hypothesis families among all policy attempts."""
    attempts = get_attempts_with_family(experiments)
    return len({_family_label(e) for e in attempts})


def _eligible_with_family(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool,
) -> list[ExperimentResult]:
    if completed_only:
        return get_completed_with_family(experiments)
    return get_attempts_with_family(experiments)


def first_family_fraction(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool = True,
) -> float:
    """Fraction of experiments in the first selected family."""
    eligible = _eligible_with_family(
        experiments,
        completed_only=completed_only,
    )
    if not eligible:
        return 0.0
    first_family = _family_label(eligible[0])
    count = sum(1 for e in eligible if _family_label(e) == first_family)
    return count / len(eligible)


def dominant_family_fraction(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool = True,
) -> float:
    """Fraction of experiments in the most common family."""
    eligible = _eligible_with_family(
        experiments,
        completed_only=completed_only,
    )
    if not eligible:
        return 0.0
    counts = Counter(_family_label(e) for e in eligible)
    max_count = max(counts.values())
    return max_count / len(eligible)


def family_entropy(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool = True,
) -> float:
    """Shannon entropy of family distribution (natural log)."""
    eligible = _eligible_with_family(
        experiments,
        completed_only=completed_only,
    )
    if not eligible:
        return 0.0
    counts = Counter(_family_label(e) for e in eligible)
    total = len(eligible)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


def normalized_entropy(
    experiments: list[ExperimentResult],
    *,
    completed_only: bool = True,
) -> float:
    """Normalized family entropy in [0, 1]."""
    eligible = _eligible_with_family(
        experiments,
        completed_only=completed_only,
    )
    if not eligible:
        return 0.0
    k = len({_family_label(e) for e in eligible})
    if k <= 1:
        return 0.0
    h = family_entropy(experiments, completed_only=completed_only)
    h_max = math.log(k)
    if h_max == 0:
        return 0.0
    return max(0.0, min(1.0, h / h_max))


def family_distribution(experiments: list[ExperimentResult]) -> dict[str, int]:
    """Return counts per family for completed experiments."""
    completed = get_completed_with_family(experiments)
    counts: Counter[str] = Counter()
    for e in completed:
        counts[_family_label(e)] += 1
    return dict(counts)
