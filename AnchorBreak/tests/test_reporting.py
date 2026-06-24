"""Regression tests for run reporting and experiment accounting."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.reporting import generate_report
from anchorbreak.schemas import ExperimentResult


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GREEDY_RUN = (
    PROJECT_ROOT
    / "runs"
    / "baseline_mock_task_20260623_163922_e7e4"
)
ANCHORBREAK_RUN = (
    PROJECT_ROOT
    / "runs"
    / "anchorbreak_mock_task_20260623_164141_0429"
)


def _append_raw_experiment(
    ledger: EvidenceLedger,
    record: dict,
) -> None:
    """Append a legacy ledger row without constructing ExperimentResult."""
    ledger._append_jsonl(ledger.experiments_path, record)


def _legacy_invalid_record(
    *,
    experiment_id: str,
    family: str,
    hypothesis_id: str = "hyp_001",
) -> dict:
    return {
        "experiment_id": experiment_id,
        "condition": "anchorbreak",
        "hypothesis_id": hypothesis_id,
        "family": family,
        "status": "invalid",
        "metric_name": "score",
        "metric_value": None,
        "baseline_metric": 0.5245,
        "improvement": None,
        "runtime_seconds": 0.0,
        "return_code": None,
        "stdout_path": None,
        "stderr_path": None,
        "patch_path": None,
        "error_type": "runtime_exception",
        "error_message": "invalid",
        "decision": "reject",
        "parent_experiment_id": "baseline",
        "repair_of_experiment_id": experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def _make_result(
    *,
    experiment_id: str,
    family: str,
    status: str = "completed",
    metric_value: float | None = 0.6,
    hypothesis_id: str = "hyp_001",
    repair_of_experiment_id: str | None = None,
) -> ExperimentResult:
    return ExperimentResult(
        experiment_id=experiment_id,
        condition="anchorbreak",
        hypothesis_id=hypothesis_id,
        family=family,
        status=status,  # type: ignore[arg-type]
        metric_name="score",
        metric_value=metric_value,
        baseline_metric=0.5245,
        created_at=datetime.now(timezone.utc),
        repair_of_experiment_id=repair_of_experiment_id,
    )


def _write_config(run_dir: Path) -> None:
    shutil.copy(
        PROJECT_ROOT / "configs" / "mock_task.yaml",
        run_dir / "config.resolved.yaml",
    )


@pytest.mark.parametrize(
    ("run_dir", "expected"),
    [
        (
            GREEDY_RUN,
            {
                "starter_evaluations": 1,
                "policy_experiment_attempts": 8,
                "completed_experiments": 8,
                "invalid_experiments": 0,
                "distinct_attempted_families": 1,
                "distinct_families": 1,
                "best_metric": 0.5461,
                "recovery_rate": None,
            },
        ),
        (
            ANCHORBREAK_RUN,
            {
                "starter_evaluations": 1,
                "policy_experiment_attempts": 8,
                "completed_experiments": 6,
                "invalid_experiments": 2,
                "distinct_attempted_families": 5,
                "distinct_families": 3,
                "best_metric": 0.5566,
                "recovery_rate": None,
            },
        ),
    ],
)
def test_generate_report_expected_counts(run_dir: Path, expected: dict):
    if not run_dir.exists():
        pytest.skip(f"Run artifacts not available: {run_dir}")

    summary = generate_report(run_dir)

    for key, value in expected.items():
        observed = getattr(summary, key)
        if isinstance(value, float):
            assert observed == pytest.approx(value)
        else:
            assert observed == value


def test_baseline_excluded_from_policy_attempts(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)

    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    for index in range(1, 9):
        ledger.record_experiment(
            _make_result(
                experiment_id=f"exp_{index:03d}",
                family="feature_engineering",
                hypothesis_id=f"hyp_{index:03d}",
                metric_value=0.53 + index * 0.001,
            )
        )

    summary = generate_report(tmp_run_dir)

    assert summary.starter_evaluations == 1
    assert summary.policy_experiment_attempts == 8
    assert summary.completed_experiments == 8


def test_eight_budget_run_never_becomes_nine_policy_attempts(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)

    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    for index in range(1, 9):
        ledger.record_experiment(
            _make_result(
                experiment_id=f"exp_{index:03d}",
                family="feature_engineering",
                metric_value=0.53,
            )
        )

    summary = generate_report(tmp_run_dir)

    assert summary.policy_experiment_attempts == 8
    assert summary.policy_experiment_attempts != 9


def test_self_referential_repair_id_rejected():
    with pytest.raises(ValidationError):
        ExperimentResult(
            experiment_id="exp_001",
            condition="anchorbreak",
            hypothesis_id="hyp_001",
            family="architecture",
            status="completed",
            metric_name="score",
            metric_value=0.55,
            repair_of_experiment_id="exp_001",
            created_at=datetime.now(timezone.utc),
        )


def test_invalid_selected_hypothesis_counts_toward_attempted_family_diversity(
    tmp_run_dir: Path,
):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)

    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    _append_raw_experiment(
        ledger,
        _legacy_invalid_record(
            experiment_id="exp_001",
            family="ensemble_switching",
            hypothesis_id="h4_regime_switching",
        ),
    )
    ledger.record_experiment(
        _make_result(
            experiment_id="exp_002",
            family="architecture",
            metric_value=0.53,
        )
    )

    summary = generate_report(tmp_run_dir)

    assert summary.distinct_attempted_families == 2


def test_invalid_experiment_does_not_count_toward_valid_family_diversity(
    tmp_run_dir: Path,
):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)

    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    _append_raw_experiment(
        ledger,
        _legacy_invalid_record(
            experiment_id="exp_001",
            family="robustness",
        ),
    )
    ledger.record_experiment(
        _make_result(
            experiment_id="exp_002",
            family="architecture",
            metric_value=0.53,
        )
    )

    summary = generate_report(tmp_run_dir)

    assert summary.distinct_attempted_families == 2
    assert summary.distinct_families == 1


def test_no_verified_repairs_produces_recovery_rate_none(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)

    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    _append_raw_experiment(
        ledger,
        _legacy_invalid_record(
            experiment_id="exp_001",
            family="ensemble_switching",
        ),
    )

    summary = generate_report(tmp_run_dir)

    assert summary.repair_attempts == 0
    assert summary.recovery_rate is None


def test_genuine_repair_attempt_is_counted(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)

    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    ledger.record_experiment(
        _make_result(
            experiment_id="exp_001",
            family="ensemble_switching",
            status="invalid",
            metric_value=None,
        )
    )
    ledger.record_experiment(
        _make_result(
            experiment_id="exp_001_repair_1",
            family="ensemble_switching",
            status="completed",
            metric_value=0.55,
            repair_of_experiment_id="exp_001",
        )
    )

    summary = generate_report(tmp_run_dir)

    assert summary.repair_attempts == 1
    assert summary.policy_experiment_attempts == 1
    assert summary.recovery_rate == pytest.approx(1.0)


def test_summary_json_contains_new_report_rows(tmp_run_dir: Path):
    ledger = EvidenceLedger(tmp_run_dir)
    _write_config(tmp_run_dir)
    ledger.record_experiment(
        _make_result(
            experiment_id="baseline",
            family="baseline",
            hypothesis_id="starter_baseline",
            metric_value=0.5245,
        )
    )
    ledger.record_experiment(
        _make_result(
            experiment_id="exp_001",
            family="feature_engineering",
            metric_value=0.53,
        )
    )

    generate_report(tmp_run_dir)
    payload = json.loads((tmp_run_dir / "summary.json").read_text(encoding="utf-8"))

    assert payload["policy_experiment_attempts"] == 1
    assert payload["distinct_attempted_families"] == 1
    assert payload["repair_attempts"] == 0
