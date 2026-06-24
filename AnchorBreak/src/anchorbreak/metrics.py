"""Metric comparison utilities."""

from __future__ import annotations

from typing import Literal


def absolute_improvement(
    candidate: float,
    baseline: float,
    direction: Literal["maximize", "minimize"],
) -> float:
    """Compute absolute improvement over baseline."""
    if direction == "maximize":
        return candidate - baseline
    return baseline - candidate


def relative_improvement(
    candidate: float,
    baseline: float,
    direction: Literal["maximize", "minimize"],
) -> float | None:
    """Compute relative improvement over baseline."""
    if baseline == 0:
        return None
    abs_imp = absolute_improvement(candidate, baseline, direction)
    return abs_imp / abs(baseline)


def is_better(
    metric_a: float,
    metric_b: float,
    direction: Literal["maximize", "minimize"],
) -> bool:
    """Return True if metric_a is better than metric_b."""
    if direction == "maximize":
        return metric_a > metric_b
    return metric_a < metric_b
