"""Tests for diversity metrics."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from anchorbreak.diversity import (
    distinct_families,
    dominant_family_fraction,
    family_entropy,
    first_family_fraction,
    normalized_entropy,
)
from anchorbreak.schemas import ExperimentResult


def _exp(family: str, metric: float = 0.5) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=f"exp_{family}",
        condition="anchorbreak",
        hypothesis_id="hyp",
        family=family,
        status="completed",
        metric_name="score",
        metric_value=metric,
        created_at=datetime.now(timezone.utc),
    )


def test_no_experiments():
    assert distinct_families([]) == 0
    assert first_family_fraction([]) == 0.0
    assert dominant_family_fraction([]) == 0.0
    assert family_entropy([]) == 0.0
    assert normalized_entropy([]) == 0.0


def test_one_family():
    exps = [_exp("loss"), _exp("loss"), _exp("loss")]
    assert distinct_families(exps) == 1
    assert first_family_fraction(exps) == 1.0
    assert dominant_family_fraction(exps) == 1.0
    assert normalized_entropy(exps) == 0.0


def test_two_equal_families():
    exps = [_exp("loss"), _exp("arch"), _exp("loss"), _exp("arch")]
    assert distinct_families(exps) == 2
    assert first_family_fraction(exps) == 0.5
    assert dominant_family_fraction(exps) == 0.5
    ne = normalized_entropy(exps)
    assert 0.0 < ne <= 1.0


def test_dominant_family():
    exps = [_exp("loss"), _exp("loss"), _exp("loss"), _exp("arch")]
    assert dominant_family_fraction(exps) == 0.75
    assert first_family_fraction(exps) == 0.75


def test_normalized_entropy_range():
    exps = [_exp("a"), _exp("b"), _exp("c")]
    ne = normalized_entropy(exps)
    assert 0.0 <= ne <= 1.0
