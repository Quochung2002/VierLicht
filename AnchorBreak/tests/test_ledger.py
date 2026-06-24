"""Tests for the evidence ledger."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.schemas import ExperimentPlan, ExperimentResult, Hypothesis


def _make_hypothesis(hyp_id: str = "hyp_001") -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hyp_id,
        title="Test hypothesis",
        family="regularization",
        rationale="Test rationale",
        proposed_change="Change regularization",
        expected_effect="Better score",
    )


def _make_plan(exp_id: str = "exp_001") -> ExperimentPlan:
    return ExperimentPlan(
        experiment_id=exp_id,
        hypothesis_id="hyp_001",
        family="regularization",
        objective="Test experiment",
        files_to_modify=["method.py"],
        expected_changes=["Increase regularization"],
        command=["python", "evaluate.py"],
        timeout_seconds=60,
    )


def _make_result(
    exp_id: str = "exp_001",
    metric: float | None = 0.6,
    status: str = "completed",
    family: str = "regularization",
) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=exp_id,
        condition="anchorbreak",
        hypothesis_id="hyp_001",
        family=family,
        status=status,  # type: ignore[arg-type]
        metric_name="score",
        metric_value=metric,
        baseline_metric=0.5,
        created_at=datetime.now(timezone.utc),
    )


def test_add_hypothesis(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    ledger.add_hypothesis(_make_hypothesis())
    hypotheses = ledger.get_all_hypotheses()
    assert len(hypotheses) == 1
    assert hypotheses[0].hypothesis_id == "hyp_001"


def test_start_and_complete_experiment(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    plan = _make_plan()
    running = ledger.start_experiment(plan, "anchorbreak", "score")
    assert running.status == "running"

    completed = running.model_copy(update={"status": "completed", "metric_value": 0.55})
    ledger.complete_experiment(completed)

    experiments = ledger.get_all_experiments()
    assert len(experiments) == 1
    assert experiments[0].status == "completed"
    assert experiments[0].metric_value == 0.55


def test_latest_record_wins(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    plan = _make_plan()
    running = ledger.start_experiment(plan, "anchorbreak", "score")
    ledger.complete_experiment(running.model_copy(update={"status": "completed", "metric_value": 0.5}))
    ledger.fail_experiment(running.model_copy(update={"status": "failed", "metric_value": None}))

    experiments = ledger.get_all_experiments()
    assert len(experiments) == 1
    assert experiments[0].status == "failed"


def test_get_best_maximize(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    ledger.record_experiment(_make_result("exp_001", 0.55))
    ledger.record_experiment(_make_result("exp_002", 0.72))
    ledger.record_experiment(_make_result("exp_003", 0.60))

    best = ledger.get_best_experiment("maximize")
    assert best is not None
    assert best.experiment_id == "exp_002"


def test_get_best_minimize(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    ledger.record_experiment(_make_result("exp_001", 0.3))
    ledger.record_experiment(_make_result("exp_002", 0.1))
    ledger.record_experiment(_make_result("exp_003", 0.2))

    best = ledger.get_best_experiment("minimize")
    assert best is not None
    assert best.experiment_id == "exp_002"


def test_family_distribution(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    ledger.record_experiment(_make_result("exp_001", family="loss"))
    ledger.record_experiment(_make_result("exp_002", family="arch"))
    ledger.record_experiment(_make_result("exp_003", family="loss"))

    dist = ledger.get_family_distribution()
    assert dist == {"loss": 2, "architecture": 1}


def test_export_csv(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    ledger.record_experiment(_make_result())
    output = tmp_run_dir / "experiments.csv"
    ledger.export_csv(output)
    assert output.exists()
    content = output.read_text()
    assert "exp_001" in content
    assert "score" in content
