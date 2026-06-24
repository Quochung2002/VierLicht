#!/usr/bin/env python3
"""Compare Greedy Baseline and AnchorBreak run summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.reporting import generate_report
from anchorbreak.schemas import RunSummary


def _load_summary(run_dir: Path) -> RunSummary:
    run_dir = run_dir.resolve()
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        generate_report(run_dir)
        summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"No summary.json in {run_dir}")
    return RunSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))


def _fmt(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _safety_violations(run_dir: Path) -> int:
    ledger = EvidenceLedger(run_dir)
    return sum(
        1
        for exp in ledger.get_all_experiments()
        if exp.status == "rejected_by_safety"
        or exp.error_type == "protected_file_violation"
    )


def _counter_hypothesis_count(run_dir: Path) -> int:
    ledger = EvidenceLedger(run_dir)
    return sum(1 for hyp in ledger.get_all_hypotheses() if hyp.is_counter_hypothesis)


def compare_runs(
    baseline_dir: Path,
    anchorbreak_dir: Path,
    *,
    output_dir: Path | None = None,
) -> Path:
    """Generate a comparison report for two completed runs."""
    baseline = _load_summary(baseline_dir)
    anchor = _load_summary(anchorbreak_dir)
    baseline_safety = _safety_violations(baseline_dir)
    anchor_safety = _safety_violations(anchorbreak_dir)
    baseline_counters = _counter_hypothesis_count(baseline_dir)
    anchor_counters = _counter_hypothesis_count(anchorbreak_dir)

    rows = [
        ("Starter metric", baseline.baseline_metric, anchor.baseline_metric),
        ("Best metric", baseline.best_metric, anchor.best_metric),
        ("Absolute improvement", baseline.absolute_improvement, anchor.absolute_improvement),
        ("Relative improvement", baseline.relative_improvement, anchor.relative_improvement),
        ("Starter evaluations", baseline.starter_evaluations, anchor.starter_evaluations),
        ("Policy experiment attempts", baseline.policy_experiment_attempts, anchor.policy_experiment_attempts),
        ("Valid completed outcomes", baseline.completed_experiments, anchor.completed_experiments),
        ("Failed outcomes", baseline.failed_experiments, anchor.failed_experiments),
        ("Invalid outcomes", baseline.invalid_experiments, anchor.invalid_experiments),
        ("Distinct attempted families", baseline.distinct_attempted_families, anchor.distinct_attempted_families),
        ("Distinct valid families", baseline.distinct_families, anchor.distinct_families),
        ("Normalized family entropy", baseline.normalized_family_entropy, anchor.normalized_family_entropy),
        ("First-family fraction", baseline.first_family_fraction, anchor.first_family_fraction),
        ("Dominant-family fraction", baseline.dominant_family_fraction, anchor.dominant_family_fraction),
        ("Premature-convergence score", baseline.premature_convergence_score, anchor.premature_convergence_score),
        ("Improvement per valid completed outcome", baseline.improvement_per_experiment, anchor.improvement_per_experiment),
        ("Repair attempts", baseline.repair_attempts, anchor.repair_attempts),
        ("Successful repairs", baseline.repaired_failures, anchor.repaired_failures),
        ("Recovery rate", baseline.recovery_rate, anchor.recovery_rate),
        ("Benchmark execution runtime (s)", baseline.total_runtime_seconds, anchor.total_runtime_seconds),
        ("Estimated API cost", baseline.estimated_api_cost, anchor.estimated_api_cost),
        ("Safety violations", baseline_safety, anchor_safety),
        ("Counter-hypothesis count", baseline_counters, anchor_counters),
    ]

    benchmark_version = baseline.benchmark_version or anchor.benchmark_version
    benchmark_kind = baseline.benchmark_kind or anchor.benchmark_kind
    benchmark_hash = baseline.benchmark_hash or anchor.benchmark_hash

    out_dir = output_dir or anchorbreak_dir.parent / f"comparison_{baseline.run_id}_vs_{anchor.run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    md_lines = [
        "# AnchorBreak Controlled Comparison",
        "",
        f"- Benchmark version: `{benchmark_version or 'unknown'}`",
        f"- Benchmark kind: `{benchmark_kind or 'unknown'}`",
        f"- Benchmark hash: `{benchmark_hash or 'unknown'}`",
        f"- Score range: [{baseline.score_range_min:.1f}, {baseline.score_range_max:.1f}]",
        f"- Hidden evaluation: {baseline.hidden_evaluation}",
        "",
        f"- Baseline run: `{baseline.run_id}`",
        f"- AnchorBreak run: `{anchor.run_id}`",
        "",
        "| Metric | Baseline Agent | AnchorBreak |",
        "| --- | ---: | ---: |",
    ]
    for label, b_val, a_val in rows:
        md_lines.append(f"| {label} | {_fmt(b_val)} | {_fmt(a_val)} |")

    narrative: list[str] = ["", "## Narrative", ""]
    if anchor.best_metric > baseline.best_metric:
        narrative.append(
            f"- AnchorBreak achieved a higher best score in this run "
            f"({anchor.best_metric:.4f} vs {baseline.best_metric:.4f})."
        )
    elif anchor.best_metric < baseline.best_metric:
        narrative.append(
            f"- The Greedy Baseline achieved a higher best score in this run "
            f"({baseline.best_metric:.4f} vs {anchor.best_metric:.4f})."
        )
    else:
        narrative.append("- Both conditions reached the same best score in this run.")

    if anchor.distinct_attempted_families > baseline.distinct_attempted_families:
        narrative.append(
            f"- AnchorBreak explored more distinct hypothesis families "
            f"({anchor.distinct_attempted_families} vs {baseline.distinct_attempted_families})."
        )
    elif anchor.distinct_attempted_families < baseline.distinct_attempted_families:
        narrative.append(
            f"- The Greedy Baseline explored more distinct hypothesis families "
            f"({baseline.distinct_attempted_families} vs {anchor.distinct_attempted_families})."
        )

    if anchor.premature_convergence_score < baseline.premature_convergence_score:
        narrative.append(
            f"- AnchorBreak showed a lower premature-convergence score "
            f"({anchor.premature_convergence_score:.4f} vs {baseline.premature_convergence_score:.4f})."
        )

    narrative.extend([
        "",
        "## Limitations",
        "",
        "- The observed result is based on a limited hackathon evaluation.",
        "- Additional tasks, seeds, and models are needed before generalizing.",
        "- Mock-benchmark scores may not reflect real ML benchmark behavior.",
    ])

    md_path = out_dir / "comparison.md"
    md_path.write_text("\n".join(md_lines + narrative) + "\n", encoding="utf-8")

    payload = {
        "benchmark_version": benchmark_version,
        "benchmark_kind": benchmark_kind,
        "benchmark_hash": benchmark_hash,
        "score_range": [baseline.score_range_min, baseline.score_range_max],
        "hidden_evaluation": baseline.hidden_evaluation,
        "baseline_run_id": baseline.run_id,
        "anchorbreak_run_id": anchor.run_id,
        "rows": [{"metric": label, "baseline": b, "anchorbreak": a} for label, b, a in rows],
        "narrative": narrative,
    }
    (out_dir / "comparison.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Baseline and AnchorBreak runs")
    parser.add_argument("--baseline", type=Path, required=True, help="Greedy baseline run directory")
    parser.add_argument("--anchorbreak", type=Path, required=True, help="AnchorBreak run directory")
    parser.add_argument("--output-dir", type=Path, help="Output directory for comparison artifacts")
    args = parser.parse_args()

    out = compare_runs(
        args.baseline.resolve(),
        args.anchorbreak.resolve(),
        output_dir=args.output_dir.resolve() if args.output_dir else None,
    )
    print(f"Comparison written to {out}")


if __name__ == "__main__":
    main()
