"""Tests for hypothesis family label normalization."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from anchorbreak.diversity import distinct_families, family_distribution
from anchorbreak.family import normalize_family
from anchorbreak.schemas import ExperimentResult, Hypothesis


def test_normalize_case_and_whitespace():
    assert normalize_family("Optimization") == "optimization"
    assert normalize_family("  OPTIMIZATION  ") == "optimization"
    assert normalize_family("hyperparameter optimization") == "optimization"


def test_normalize_synonyms():
    assert normalize_family("hyperparameter_optimization") == "optimization"
    assert normalize_family("hyperparameter-tuning") == "optimization"
    assert normalize_family("regularisation") == "regularization"


def test_normalize_idempotent():
    assert normalize_family("optimization") == "optimization"
    assert normalize_family(normalize_family("Optimization")) == "optimization"


def test_hypothesis_validator_normalizes_family():
    hyp = Hypothesis(
        hypothesis_id="hyp_001",
        title="Test",
        family="Hyperparameter Optimization",
        rationale="r",
        proposed_change="c",
        expected_effect="e",
    )
    assert hyp.family == "optimization"


def test_experiment_result_validator_normalizes_family():
    result = ExperimentResult(
        experiment_id="exp_001",
        condition="baseline",
        hypothesis_id="hyp_001",
        family="Optimization",
        status="completed",
        metric_name="score",
        created_at=datetime.now(timezone.utc),
    )
    assert result.family == "optimization"


def test_diversity_counts_normalized_families():
    exps = [
        ExperimentResult(
            experiment_id="exp_001",
            condition="baseline",
            hypothesis_id="hyp_001",
            family="optimization",
            status="completed",
            metric_name="score",
            metric_value=0.5,
            created_at=datetime.now(timezone.utc),
        ),
        ExperimentResult(
            experiment_id="exp_002",
            condition="baseline",
            hypothesis_id="hyp_002",
            family="Optimization",
            status="completed",
            metric_name="score",
            metric_value=0.6,
            created_at=datetime.now(timezone.utc),
        ),
        ExperimentResult(
            experiment_id="exp_003",
            condition="baseline",
            hypothesis_id="hyp_003",
            family="hyperparameter_optimization",
            status="completed",
            metric_name="score",
            metric_value=0.7,
            created_at=datetime.now(timezone.utc),
        ),
    ]
    assert distinct_families(exps) == 1
    assert family_distribution(exps) == {"optimization": 3}
