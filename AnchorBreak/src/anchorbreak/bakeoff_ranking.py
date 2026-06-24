"""Ranking helpers for Gemini model bake-offs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.gemini_probe import GeminiProbeResult
from anchorbreak.schemas import RunSummary


def _portable_run_dir(run_dir: Path) -> str:
    """Store run paths relative to ``runs/`` for portable configs."""
    resolved = run_dir.resolve()
    parts = resolved.parts
    if "runs" in parts:
        idx = parts.index("runs")
        return str(Path(*parts[idx:]))
    return resolved.name


@dataclass
class BakeoffRunMetrics:
    """Metrics used to rank bake-off candidates (lexicographic order)."""

    model_id: str
    structured_output_validity: float
    patch_application_success: float
    compile_success: float
    protected_path_compliance: float
    hypothesis_family_diversity: int
    counter_hypothesis_family_switching: float
    latency_seconds: float
    final_mock_score: float
    probe_latency_seconds: float
    best_experiment_id: str | None = None
    run_dir: str | None = None

    def rank_key(self) -> tuple:
        """Lexicographic ranking key (higher is better except latency)."""
        return (
            self.structured_output_validity,
            self.patch_application_success,
            self.compile_success,
            self.protected_path_compliance,
            self.hypothesis_family_diversity,
            self.counter_hypothesis_family_switching,
            -self.latency_seconds,
            self.final_mock_score,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _agent_experiments(ledger: EvidenceLedger) -> list:
    return [
        e for e in ledger.get_all_experiments()
        if e.experiment_id != "baseline"
    ]


def extract_run_metrics(
    run_dir: Path,
    summary: RunSummary,
    probe: GeminiProbeResult,
) -> BakeoffRunMetrics:
    """Derive bake-off ranking metrics from a completed AnchorBreak run."""
    ledger = EvidenceLedger(run_dir)
    agent_exps = _agent_experiments(ledger)
    hypotheses = ledger.get_all_hypotheses()

    total_agent = max(len(agent_exps), 1)
    patch_attempted = [
        e for e in agent_exps
        if e.patch_path or e.status in ("completed", "failed", "invalid", "timed_out")
    ]
    patch_success = [
        e for e in agent_exps
        if e.error_type != "patch_application_failure"
        and e.status != "rejected_by_safety"
        and (e.patch_path or e.status == "completed")
    ]
    compile_ok = [
        e for e in agent_exps
        if e.error_type not in ("syntax_error", "patch_application_failure")
    ]
    protected_violations = [
        e for e in agent_exps
        if e.status == "rejected_by_safety"
        or e.error_type == "protected_file_violation"
    ]

    counter_hyps = [h for h in hypotheses if h.is_counter_hypothesis]
    counter_exps = [
        e for e in agent_exps
        if any(e.hypothesis_id == h.hypothesis_id for h in counter_hyps)
    ]
    counter_switched = 0.0
    if counter_exps:
        switched = sum(
            1 for e in counter_exps
            if e.status == "completed" and e.family
        )
        counter_switched = switched / len(counter_exps)

    llm_validity = 1.0 if probe.schema_valid else 0.0
    evaluated = [e for e in agent_exps if e.status in ("completed", "failed", "invalid", "timed_out")]
    if evaluated:
        reached_eval = sum(1 for e in evaluated if e.error_type not in (
            "patch_application_failure",
            "protected_file_violation",
        ))
        llm_validity = min(1.0, 0.5 * llm_validity + 0.5 * (reached_eval / len(evaluated)))

    return BakeoffRunMetrics(
        model_id=probe.model_id,
        structured_output_validity=llm_validity,
        patch_application_success=len(patch_success) / total_agent,
        compile_success=len(compile_ok) / total_agent,
        protected_path_compliance=1.0 if not protected_violations else 0.0,
        hypothesis_family_diversity=summary.distinct_families,
        counter_hypothesis_family_switching=counter_switched,
        latency_seconds=summary.total_runtime_seconds + probe.latency_seconds,
        final_mock_score=summary.best_metric,
        probe_latency_seconds=probe.latency_seconds,
        best_experiment_id=summary.best_experiment_id,
        run_dir=_portable_run_dir(run_dir),
    )


def rank_models(metrics: list[BakeoffRunMetrics]) -> list[BakeoffRunMetrics]:
    """Sort models by lexicographic rank key (best first)."""
    return sorted(metrics, key=lambda m: m.rank_key(), reverse=True)


def write_ranking_report(
    path: Path,
    probes: list[GeminiProbeResult],
    ranked: list[BakeoffRunMetrics],
    selected: BakeoffRunMetrics | None,
) -> None:
    """Write JSON ranking report."""
    payload = {
        "probes": [p.to_dict() for p in probes],
        "ranked_models": [m.to_dict() for m in ranked],
        "selected_model": selected.to_dict() if selected else None,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
