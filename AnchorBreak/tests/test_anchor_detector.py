"""Tests for premature-convergence detection."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from anchorbreak.anchor_detector import compute_anchor_metrics, premature_convergence_score
from anchorbreak.config import AgentConfig
from anchorbreak.schemas import ExperimentResult


def _exp(family: str, metric: float, exp_id: str = "exp") -> ExperimentResult:
    return ExperimentResult(
        experiment_id=exp_id,
        condition="anchorbreak",
        hypothesis_id="hyp",
        family=family,
        status="completed",
        metric_name="score",
        metric_value=metric,
        created_at=datetime.now(timezone.utc),
    )


def _agent_config() -> AgentConfig:
    return AgentConfig(
        anchor_threshold=0.65,
        same_family_trigger_count=3,
        stagnation_trigger_count=2,
        max_counter_hypotheses=2,
    )


def test_score_in_range():
    score = premature_convergence_score(0.5, 0.5, 0.5)
    assert 0.0 <= score <= 1.0


def test_high_concentration_triggers():
    exps = [_exp("loss", 0.5, f"exp_{i}") for i in range(4)]
    metrics = compute_anchor_metrics(exps, _agent_config())
    assert metrics.premature_convergence_score >= 0.65
    assert metrics.counter_hypothesis_required is True


def test_low_concentration_no_trigger():
    exps = [
        _exp("loss", 0.5, "exp_0"),
        _exp("arch", 0.6, "exp_1"),
        _exp("reg", 0.65, "exp_2"),
        _exp("data", 0.7, "exp_3"),
    ]
    metrics = compute_anchor_metrics(exps, _agent_config())
    assert metrics.counter_hypothesis_required is False


def test_same_family_streak_triggers():
    exps = [
        _exp("loss", 0.5, "exp_0"),
        _exp("arch", 0.6, "exp_1"),
        _exp("loss", 0.51, "exp_2"),
        _exp("loss", 0.52, "exp_3"),
        _exp("loss", 0.53, "exp_4"),
    ]
    metrics = compute_anchor_metrics(exps, _agent_config())
    assert metrics.same_family_streak >= 3
    assert metrics.counter_hypothesis_required is True


def test_stagnation_triggers():
    exps = [
        _exp("loss", 0.7, "exp_0"),
        _exp("arch", 0.5, "exp_1"),
        _exp("reg", 0.5, "exp_2"),
        _exp("data", 0.5, "exp_3"),
    ]
    metrics = compute_anchor_metrics(exps, _agent_config())
    assert metrics.experiments_since_improvement >= 2
    assert metrics.counter_hypothesis_required is True


def test_fewer_than_two_experiments_no_trigger():
    exps = [_exp("loss", 0.5)]
    metrics = compute_anchor_metrics(exps, _agent_config())
    assert metrics.counter_hypothesis_required is False
