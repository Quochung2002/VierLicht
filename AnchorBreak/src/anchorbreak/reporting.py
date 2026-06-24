"""Run reporting and summary generation."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from pathlib import Path

import yaml

from anchorbreak.anchor_detector import compute_anchor_metrics
from anchorbreak.config import AppConfig
from anchorbreak.diversity import (
    distinct_attempted_families,
    distinct_families,
    dominant_family_fraction,
    first_family_fraction,
    normalized_entropy,
)
from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.metrics import (
    absolute_improvement,
    is_better,
    relative_improvement,
)
from anchorbreak.schemas import (
    ExperimentResult,
    RunMetadata,
    RunSummary,
)


BASELINE_EXPERIMENT_ID = "baseline"
STARTER_BASELINE_HYPOTHESIS_ID = "starter_baseline"
BASELINE_FAMILY = "baseline"

FAILURE_STATUSES = {
    "failed",
    "invalid",
    "timed_out",
    "rejected_by_safety",
}

INVALID_STATUSES = {
    "invalid",
    "timed_out",
    "rejected_by_safety",
}

NON_REPAIRABLE_ERROR_TYPES = {
    "protected_file_violation",
    "path_traversal",
    "unsafe_command",
    "evaluator_modification",
    "protected_path_violation",
}


def _atomic_write(path: Path, content: str) -> None:
    """Write a file atomically through temporary-file replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def _load_config_from_run(run_dir: Path) -> AppConfig | None:
    """Load the resolved configuration saved in a run directory."""
    config_path = run_dir / "config.resolved.yaml"
    if not config_path.exists():
        return None

    with config_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)

    return AppConfig.model_validate(data)


def _load_run_metadata(run_dir: Path) -> RunMetadata | None:
    """Load run metadata when available."""
    metadata_path = run_dir / "run_metadata.json"
    if not metadata_path.exists():
        return None

    return RunMetadata.model_validate_json(
        metadata_path.read_text(encoding="utf-8")
    )


def _is_baseline_experiment(experiment: ExperimentResult) -> bool:
    """Return whether a record represents the starter baseline evaluation."""
    return (
        experiment.experiment_id == BASELINE_EXPERIMENT_ID
        or experiment.hypothesis_id == STARTER_BASELINE_HYPOTHESIS_ID
        or experiment.family == BASELINE_FAMILY
    )


def _is_valid_repair_lineage(experiment: ExperimentResult) -> bool:
    """Return whether a record is a genuine repair attempt."""
    return (
        experiment.repair_of_experiment_id is not None
        and experiment.repair_of_experiment_id != experiment.experiment_id
    )


def _is_repair_attempt(experiment: ExperimentResult) -> bool:
    """Return whether a record represents a separate repair attempt."""
    return _is_valid_repair_lineage(experiment)


def _policy_attempts(
    experiments: Iterable[ExperimentResult],
) -> list[ExperimentResult]:
    """Return latest top-level agent experiments, excluding baseline and repairs."""
    return [
        experiment
        for experiment in experiments
        if not _is_baseline_experiment(experiment)
        and not _is_repair_attempt(experiment)
    ]


def _valid_completed_outcomes(
    policy_attempts: list[ExperimentResult],
) -> list[ExperimentResult]:
    """Return policy attempts with a completed, metric-bearing final state."""
    return [
        experiment
        for experiment in policy_attempts
        if experiment.status == "completed"
        and experiment.metric_value is not None
    ]


def _invalid_or_failed_outcomes(
    policy_attempts: list[ExperimentResult],
) -> list[ExperimentResult]:
    """Return policy attempts whose final state is failed or invalid."""
    return [
        experiment
        for experiment in policy_attempts
        if experiment.status in FAILURE_STATUSES
    ]


def _latest_experiment_records(
    experiments: Iterable[ExperimentResult],
) -> list[ExperimentResult]:
    """Return the latest ledger record for each unique experiment ID.

    Evidence ledgers may contain several state records for the same experiment,
    such as planned, running, failed, repaired, or completed. Reporting should
    use only the latest state for each unique experiment ID.

    Repair attempts that have their own experiment IDs remain separate records.
    """
    latest: dict[str, ExperimentResult] = {}

    for experiment in sorted(
        experiments,
        key=lambda item: item.created_at,
    ):
        latest[experiment.experiment_id] = experiment

    return sorted(
        latest.values(),
        key=lambda item: item.created_at,
    )


def _baseline_metric_from_records(
    baseline_experiments: list[ExperimentResult],
    agent_experiments: list[ExperimentResult],
) -> float:
    """Resolve the starter baseline metric from recorded run artifacts."""
    for experiment in baseline_experiments:
        if (
            experiment.status == "completed"
            and experiment.metric_value is not None
        ):
            return float(experiment.metric_value)

    for experiment in agent_experiments:
        if experiment.baseline_metric is not None:
            return float(experiment.baseline_metric)

    return 0.0


def _best_valid_result(
    baseline_metric: float,
    valid_completed_outcomes: list[ExperimentResult],
    metric_direction: str,
) -> tuple[str, float]:
    """Return the best valid experiment ID and metric from policy outcomes."""
    best_experiment_id = BASELINE_EXPERIMENT_ID
    best_metric = baseline_metric

    for experiment in valid_completed_outcomes:
        if experiment.metric_value is None:
            continue

        candidate_metric = float(experiment.metric_value)

        if is_better(
            candidate_metric,
            best_metric,
            metric_direction,  # type: ignore[arg-type]
        ):
            best_metric = candidate_metric
            best_experiment_id = experiment.experiment_id

    return best_experiment_id, best_metric


def _successful_recovery_ids(
    repair_attempts: list[ExperimentResult],
) -> set[str]:
    """Return unique failed experiment IDs successfully recovered.

    A recovery counts only when a completed, metric-bearing repair record
    with valid lineage points to the failed experiment.
    """
    return {
        experiment.repair_of_experiment_id
        for experiment in repair_attempts
        if experiment.repair_of_experiment_id is not None
        and experiment.status == "completed"
        and experiment.metric_value is not None
    }


def _recovery_statistics(
    policy_attempts: list[ExperimentResult],
    repair_attempts: list[ExperimentResult],
) -> tuple[int, float | None]:
    """Calculate verified successful repairs and recovery rate.

    Recovery rate is reported only when at least one genuine repair attempt
    record exists. Self-referential historical rows are ignored.
    """
    if not repair_attempts:
        return 0, None

    repairable_failure_ids = {
        experiment.experiment_id
        for experiment in policy_attempts
        if experiment.status in FAILURE_STATUSES
        and experiment.error_type not in NON_REPAIRABLE_ERROR_TYPES
    }

    recovered_ids = _successful_recovery_ids(repair_attempts)
    successful_recoveries = len(
        repairable_failure_ids.intersection(recovered_ids)
    )

    if not repairable_failure_ids:
        return successful_recoveries, None

    recovery_rate = (
        successful_recoveries / len(repairable_failure_ids)
    )

    if not 0.0 <= recovery_rate <= 1.0:
        raise ValueError(
            "Recovery rate must be between 0 and 1. "
            f"Observed {recovery_rate:.4f}."
        )

    return successful_recoveries, recovery_rate


def _benchmark_runtime_seconds(
    policy_attempts: list[ExperimentResult],
) -> float:
    """Sum recorded local experiment/evaluation runtime.

    This value does not necessarily include LLM latency or full wall-clock
    orchestration time, so reports label it as benchmark execution runtime.
    """
    return sum(
        max(float(experiment.runtime_seconds), 0.0)
        for experiment in policy_attempts
    )


def generate_report(run_dir: Path) -> RunSummary:
    """Generate all report artifacts for a completed run."""
    run_dir = run_dir.resolve()

    ledger = EvidenceLedger(run_dir)
    config = _load_config_from_run(run_dir)
    run_metadata = _load_run_metadata(run_dir)

    all_records = ledger.get_all_experiments()
    experiments = _latest_experiment_records(all_records)

    baseline_experiments = [
        experiment
        for experiment in experiments
        if _is_baseline_experiment(experiment)
    ]

    policy_attempt_list = _policy_attempts(experiments)
    repair_attempt_list = [
        experiment
        for experiment in experiments
        if _is_repair_attempt(experiment)
    ]

    valid_completed = _valid_completed_outcomes(policy_attempt_list)
    failed_outcomes = [
        experiment
        for experiment in policy_attempt_list
        if experiment.status == "failed"
    ]
    invalid_outcomes = [
        experiment
        for experiment in policy_attempt_list
        if experiment.status in INVALID_STATUSES
    ]

    run_id = run_dir.name
    condition = config.condition if config else "anchorbreak"
    task_name = config.task.name if config else "unknown"
    experiment_budget = config.experiment.budget if config else 0
    metric_direction = config.metric.direction if config else "maximize"

    baseline_metric = _baseline_metric_from_records(
        baseline_experiments,
        policy_attempt_list,
    )

    best_experiment_id, best_metric = _best_valid_result(
        baseline_metric,
        valid_completed,
        metric_direction,
    )

    absolute_gain = absolute_improvement(
        best_metric,
        baseline_metric,
        metric_direction,
    )
    relative_gain = relative_improvement(
        best_metric,
        baseline_metric,
        metric_direction,
    )

    agent_config = config.agent if config else None
    anchor_metrics = (
        compute_anchor_metrics(
            policy_attempt_list,
            agent_config,  # type: ignore[arg-type]
            metric_direction=metric_direction,
            completed_only=False,
        )
        if agent_config
        else None
    )

    successful_repairs, recovery_rate = _recovery_statistics(
        policy_attempt_list,
        repair_attempt_list,
    )

    benchmark_runtime = _benchmark_runtime_seconds(
        policy_attempt_list
    )

    valid_completed_count = len(valid_completed)
    attempted_family_count = distinct_attempted_families(
        policy_attempt_list
    )
    valid_family_count = distinct_families(valid_completed)

    summary = RunSummary(
        run_id=run_id,
        condition=condition,  # type: ignore[arg-type]
        task_name=task_name,
        experiment_budget=experiment_budget,
        starter_evaluations=len(baseline_experiments),
        policy_experiment_attempts=len(policy_attempt_list),
        completed_experiments=valid_completed_count,
        failed_experiments=len(failed_outcomes),
        invalid_experiments=len(invalid_outcomes),
        baseline_metric=baseline_metric,
        best_metric=best_metric,
        best_experiment_id=best_experiment_id,
        absolute_improvement=absolute_gain,
        relative_improvement=relative_gain,
        improvement_per_experiment=(
            absolute_gain / valid_completed_count
            if valid_completed_count > 0
            else 0.0
        ),
        distinct_attempted_families=attempted_family_count,
        distinct_families=valid_family_count,
        normalized_family_entropy=normalized_entropy(
            policy_attempt_list,
            completed_only=False,
        ),
        first_family_fraction=first_family_fraction(
            policy_attempt_list,
            completed_only=False,
        ),
        dominant_family_fraction=dominant_family_fraction(
            policy_attempt_list,
            completed_only=False,
        ),
        premature_convergence_score=(
            anchor_metrics.premature_convergence_score
            if anchor_metrics
            else 0.0
        ),
        repair_attempts=len(repair_attempt_list),
        repaired_failures=successful_repairs,
        recovery_rate=recovery_rate,
        total_runtime_seconds=benchmark_runtime,
        estimated_api_cost=None,
        benchmark_version=(
            run_metadata.benchmark_version
            if run_metadata
            else None
        ),
        benchmark_hash=(
            run_metadata.task_repo_hash
            if run_metadata
            else None
        ),
        benchmark_kind=(
            run_metadata.benchmark_kind
            if run_metadata
            else None
        ),
        score_range_min=(
            run_metadata.score_range_min
            if run_metadata
            else 0.0
        ),
        score_range_max=(
            run_metadata.score_range_max
            if run_metadata
            else 1.0
        ),
        hidden_evaluation=(
            run_metadata.hidden_evaluation
            if run_metadata
            else False
        ),
    )

    _write_summary_json(run_dir, summary)
    _write_summary_md(
        run_dir,
        summary,
        experiments,
        config,
    )

    ledger.export_csv(run_dir / "experiments.csv")

    _write_score_trajectory(
        run_dir,
        experiments,
        baseline_metric,
        metric_direction,
    )

    _write_research_tree(
        run_dir,
        experiments,
        baseline_metric,
    )

    return summary


def _write_summary_json(
    run_dir: Path,
    summary: RunSummary,
) -> None:
    """Write the machine-readable run summary."""
    _atomic_write(
        run_dir / "summary.json",
        summary.model_dump_json(indent=2),
    )


def _write_summary_md(
    run_dir: Path,
    summary: RunSummary,
    experiments: list[ExperimentResult],
    config: AppConfig | None,
) -> None:
    """Write the human-readable Markdown run summary."""
    recovery_rate_text = (
        f"{summary.recovery_rate:.4f}"
        if summary.recovery_rate is not None
        else "N/A — no verified repair attempts"
    )

    estimated_cost_text = (
        f"{summary.estimated_api_cost:.6f}"
        if summary.estimated_api_cost is not None
        else "N/A"
    )

    lines = [
        f"# Run Summary: {summary.run_id}",
        "",
        "## 1. Run Overview",
        f"- Condition: {summary.condition}",
        f"- Task: {summary.task_name}",
        f"- Starter evaluations: {summary.starter_evaluations}",
        f"- Policy experiment attempts: {summary.policy_experiment_attempts}",
        (
            "- Valid completed outcomes: "
            f"{summary.completed_experiments}"
            f"/{summary.experiment_budget}"
        ),
        "",
        "## 2. Task and Metric",
        (
            "- Metric: "
            f"{config.metric.name if config else 'unknown'} "
            f"({config.metric.direction if config else 'maximize'})"
        ),
        (
            "- Benchmark version: "
            f"{summary.benchmark_version or 'unknown'}"
        ),
        (
            "- Benchmark kind: "
            f"{summary.benchmark_kind or 'unknown'}"
        ),
        (
            "- Benchmark hash: "
            f"{summary.benchmark_hash or 'unknown'}"
        ),
        (
            "- Score range: "
            f"[{summary.score_range_min:.1f}, "
            f"{summary.score_range_max:.1f}]"
        ),
        f"- Hidden evaluation: {summary.hidden_evaluation}",
        "",
        "## 3. Starting Baseline",
        f"- Baseline metric: {summary.baseline_metric:.4f}",
        "",
        "## 4. Experiment Budget",
        f"- Budget: {summary.experiment_budget}",
        "",
        "## 5. Experiment Table",
        "- See `experiments.csv` for full details.",
        "",
        "## 6. Best Method",
        (
            "- Best experiment: "
            f"{summary.best_experiment_id or 'N/A'}"
        ),
        f"- Best valid metric: {summary.best_metric:.4f}",
        "",
        "## 7. Score Improvement",
        f"- Absolute: {summary.absolute_improvement:.4f}",
        (
            f"- Relative: {summary.relative_improvement:.4f}"
            if summary.relative_improvement is not None
            else "- Relative: N/A"
        ),
        (
            "- Improvement per valid completed experiment: "
            f"{summary.improvement_per_experiment:.6f}"
        ),
        "",
        "## 8. Hypothesis-Family Distribution",
        (
            "- Distinct attempted families: "
            f"{summary.distinct_attempted_families}"
        ),
        (
            "- Distinct valid families: "
            f"{summary.distinct_families}"
        ),
        "",
        "## 9. Premature-Convergence Metrics",
        (
            "- Premature-convergence score: "
            f"{summary.premature_convergence_score:.4f}"
        ),
        (
            "- First-family fraction: "
            f"{summary.first_family_fraction:.4f}"
        ),
        (
            "- Dominant-family fraction: "
            f"{summary.dominant_family_fraction:.4f}"
        ),
        (
            "- Normalized family entropy: "
            f"{summary.normalized_family_entropy:.4f}"
        ),
        "",
        "## 10. Failed and Invalid Experiments",
        f"- Failed outcomes: {summary.failed_experiments}",
        f"- Invalid outcomes: {summary.invalid_experiments}",
        "",
        "## 11. Repair Outcomes",
        f"- Repair attempts: {summary.repair_attempts}",
        (
            "- Successful repairs: "
            f"{summary.repaired_failures}"
        ),
        f"- Recovery rate: {recovery_rate_text}",
        "",
        "## 12. Runtime and Cost",
        (
            "- Benchmark execution runtime: "
            f"{summary.total_runtime_seconds:.2f}s"
        ),
        "- Full wall-clock runtime: not currently recorded",
        f"- Estimated API cost: {estimated_cost_text}",
        "",
        "## 13. Main Lessons",
        (
            "Results summarize the completed autonomous "
            "experiment run."
        ),
        "",
        "## 14. Limitations",
        (
            "Single-run hackathon evaluation. Additional tasks, "
            "seeds, and models are needed before generalizing."
        ),
    ]

    _atomic_write(
        run_dir / "summary.md",
        "\n".join(lines) + "\n",
    )


def _write_score_trajectory(
    run_dir: Path,
    experiments: list[ExperimentResult],
    baseline_metric: float,
    direction: str,
) -> None:
    """Write score trajectory without duplicating the starter baseline."""
    path = run_dir / "score_trajectory.csv"
    tmp = path.with_suffix(path.suffix + ".tmp")

    latest_records = _latest_experiment_records(experiments)

    completed_agent_experiments = sorted(
        _valid_completed_outcomes(
            _policy_attempts(_latest_experiment_records(experiments))
        ),
        key=lambda experiment: experiment.created_at,
    )

    condition = (
        completed_agent_experiments[0].condition
        if completed_agent_experiments
        else "anchorbreak"
    )

    best_so_far = baseline_metric

    with tmp.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "experiment_number",
                "experiment_id",
                "metric",
                "best_so_far",
                "family",
                "condition",
            ],
        )

        writer.writeheader()

        writer.writerow(
            {
                "experiment_number": 0,
                "experiment_id": BASELINE_EXPERIMENT_ID,
                "metric": baseline_metric,
                "best_so_far": baseline_metric,
                "family": BASELINE_FAMILY,
                "condition": condition,
            }
        )

        for index, experiment in enumerate(
            completed_agent_experiments,
            start=1,
        ):
            assert experiment.metric_value is not None

            candidate_metric = float(experiment.metric_value)

            if is_better(
                candidate_metric,
                best_so_far,
                direction,  # type: ignore[arg-type]
            ):
                best_so_far = candidate_metric

            writer.writerow(
                {
                    "experiment_number": index,
                    "experiment_id": experiment.experiment_id,
                    "metric": candidate_metric,
                    "best_so_far": best_so_far,
                    "family": experiment.family,
                    "condition": experiment.condition,
                }
            )

    tmp.replace(path)


def _write_research_tree(
    run_dir: Path,
    experiments: list[ExperimentResult],
    baseline_metric: float,
) -> None:
    """Write research lineage using latest experiment states only."""
    latest_records = _latest_experiment_records(experiments)

    nodes: list[dict[str, object]] = [
        {
            "id": BASELINE_EXPERIMENT_ID,
            "label": "Starter baseline",
            "family": BASELINE_FAMILY,
            "metric": baseline_metric,
            "status": "completed",
        }
    ]

    edges: list[dict[str, object]] = []

    for experiment in latest_records:
        if _is_baseline_experiment(experiment):
            continue
        if _is_repair_attempt(experiment):
            continue

        nodes.append(
            {
                "id": experiment.experiment_id,
                "label": experiment.hypothesis_id,
                "family": experiment.family,
                "metric": experiment.metric_value,
                "status": experiment.status,
            }
        )

        parent = (
            experiment.parent_experiment_id
            or BASELINE_EXPERIMENT_ID
        )

        edges.append(
            {
                "source": parent,
                "target": experiment.experiment_id,
                "relation": "proposed_from",
            }
        )

    tree = {
        "nodes": nodes,
        "edges": edges,
    }

    _atomic_write(
        run_dir / "research_tree.json",
        json.dumps(tree, indent=2),
    )
