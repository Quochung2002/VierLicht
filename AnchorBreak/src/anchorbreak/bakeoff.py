"""Gemini-only model bake-off with probing, ranking, and frozen model selection."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from anchorbreak.bakeoff_ranking import (
    BakeoffRunMetrics,
    extract_run_metrics,
    rank_models,
    write_ranking_report,
)
from anchorbreak.config import LLMConfig, load_config, save_frozen_model_config
from anchorbreak.controller import run_anchorbreak_agent
from anchorbreak.gemini_probe import GeminiProbeResult, probe_gemini_model, probe_is_runnable
from anchorbreak.reporting import generate_report


def _resolve_base_config(manifest_path: Path, manifest: dict) -> Path:
    base_config = Path(manifest["base_config"])
    if base_config.is_absolute():
        return base_config
    return (manifest_path.parent.parent / base_config).resolve()


def _has_api_key(env_name: str | None) -> bool:
    if not env_name:
        return False
    return bool(os.environ.get(env_name))


def _probe_status_label(result: GeminiProbeResult) -> str:
    if result.status == "available":
        return "available"
    if result.status == "quota_zero":
        return "quota_zero"
    if result.status == "model_not_found":
        return "unavailable"
    return "skipped"


def run_bakeoff(
    manifest_path: Path,
    *,
    models: list[str] | None = None,
    output_dir: Path | None = None,
    skip_missing_keys: bool = True,
) -> Path:
    """Probe Gemini models, run bake-off on viable ones, select frozen model."""
    manifest_path = manifest_path.resolve()
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    base_config_path = _resolve_base_config(manifest_path, manifest)
    if not base_config_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_config_path}")

    project_root = manifest_path.parent.parent
    api_key_env = manifest.get("api_key_env", "GEMINI_API_KEY")
    llm_defaults = manifest.get("llm_defaults", {})
    probe_defaults = manifest.get("probe", {})

    if not _has_api_key(api_key_env):
        msg = f"Missing {api_key_env}; export your Gemini API key before running bake-off"
        if skip_missing_keys:
            raise EnvironmentError(msg)
        raise EnvironmentError(msg)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bakeoff_dir = output_dir or (project_root / "runs" / f"bakeoff_gemini_{stamp}")
    bakeoff_dir.mkdir(parents=True, exist_ok=True)
    bakeoff_run_id = bakeoff_dir.name

    selected_labels = {name.lower() for name in models} if models else None
    probe_results: list[GeminiProbeResult] = []
    run_results: list[dict[str, Any]] = []
    run_metrics: list[BakeoffRunMetrics] = []

    print("=== Phase 1: Gemini structured-output probes ===", flush=True)
    for entry in manifest.get("models", []):
        label = entry["label"]
        model_id = entry["model"]
        if selected_labels and label.lower() not in selected_labels:
            continue

        print(f"Probing {label} ({model_id})...", flush=True)
        probe = probe_gemini_model(
            model_id,
            temperature=llm_defaults.get("temperature", 0.2),
            max_output_tokens=probe_defaults.get("max_output_tokens", 1024),
            max_retries=probe_defaults.get("max_retries", 0),
            api_key_env=api_key_env,
        )
        probe_results.append(probe)
        (bakeoff_dir / f"probe_{label}.json").write_text(
            json.dumps(probe.to_dict(), indent=2),
            encoding="utf-8",
        )
        print(
            f"  status={probe.status} exists={probe.model_exists} "
            f"quota={probe.free_quota_available} latency={probe.latency_seconds:.2f}s "
            f"schema_valid={probe.schema_valid}",
            flush=True,
        )

        if not probe_is_runnable(probe):
            reason = probe.status
            if probe.error and len(probe.error) < 120:
                reason = f"{probe.status}: {probe.error}"
            run_results.append({
                "label": label,
                "model": model_id,
                "phase": "probe",
                "status": "skipped",
                "reason": reason,
                "probe": probe.to_dict(),
            })
            continue

        overrides = {
            "llm": {
                "provider": llm_defaults.get("provider", "gemini"),
                "model": model_id,
                "api_key_env": api_key_env,
                "temperature": llm_defaults.get("temperature", 0.2),
                "max_output_tokens": llm_defaults.get("max_output_tokens", 4000),
                "max_retries": llm_defaults.get("max_retries", 1),
            }
        }
        cfg = load_config(base_config_path, overrides=overrides)
        print(f"\n=== Phase 2: AnchorBreak bake-off for {label} ===", flush=True)

        try:
            summary, run_dir = run_anchorbreak_agent(cfg, use_mock_llm=False)
            generate_report(run_dir)
            metrics = extract_run_metrics(run_dir, summary, probe)
            run_metrics.append(metrics)
            run_results.append({
                "label": label,
                "model": model_id,
                "phase": "bakeoff",
                "status": "completed",
                "probe": probe.to_dict(),
                "metrics": metrics.to_dict(),
                "run_dir": str(run_dir),
                "best_metric": summary.best_metric,
                "best_experiment_id": summary.best_experiment_id,
                "distinct_families": summary.distinct_families,
                "premature_convergence_score": summary.premature_convergence_score,
                "total_runtime_seconds": summary.total_runtime_seconds,
            })
            print(
                f"Done: best={summary.best_metric:.4f} families={summary.distinct_families} "
                f"run={run_dir.name}",
                flush=True,
            )
        except Exception as exc:
            print(f"FAILED {label}: {exc}", file=sys.stderr, flush=True)
            run_results.append({
                "label": label,
                "model": model_id,
                "phase": "bakeoff",
                "status": "failed",
                "probe": probe.to_dict(),
                "error": str(exc),
            })

    ranked = rank_models(run_metrics)
    selected = ranked[0] if ranked else None
    selection_date = datetime.now(timezone.utc).isoformat()

    frozen_path = project_root / "configs" / "frozen_model.yaml"
    if selected:
        llm_config = LLMConfig(
            provider=llm_defaults.get("provider", "gemini"),
            model=selected.model_id,
            api_key_env=api_key_env,
            temperature=llm_defaults.get("temperature", 0.2),
            max_output_tokens=llm_defaults.get("max_output_tokens", 4000),
            max_retries=llm_defaults.get("max_retries", 1),
        )
        save_frozen_model_config(
            frozen_path,
            llm_config,
            bakeoff_run_id=bakeoff_run_id,
            selection_date=selection_date,
            rank_metrics=selected.to_dict(),
        )
        print(f"\nSelected model: {selected.model_id} -> {frozen_path}", flush=True)
    else:
        print("\nNo viable Gemini model selected; frozen_model.yaml not updated.", flush=True)

    write_ranking_report(
        bakeoff_dir / "ranking.json",
        probe_results,
        ranked,
        selected,
    )

    md_lines = [
        "# Gemini Model Bake-off Results",
        "",
        f"Run ID: `{bakeoff_run_id}`",
        f"Generated: {selection_date}",
        "",
        "## Probe Results",
        "",
        "| Model | Exists | Free Quota | Success | Latency (s) | Schema Valid | Status |",
        "| --- | --- | --- | --- | ---: | --- | --- |",
    ]
    for probe in probe_results:
        md_lines.append(
            f"| {probe.model_id} | {probe.model_exists} | {probe.free_quota_available} | "
            f"{probe.request_succeeded} | {probe.latency_seconds:.2f} | "
            f"{probe.schema_valid} | {probe.status} |"
        )

    md_lines.extend([
        "",
        "## Ranking (lexicographic; final score is last tiebreaker)",
        "",
        "| Rank | Model | Struct. Valid | Patch OK | Compile OK | Protected OK | "
        "Families | Counter Switch | Latency (s) | Best Score |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for idx, metrics in enumerate(ranked, start=1):
        md_lines.append(
            f"| {idx} | {metrics.model_id} | {metrics.structured_output_validity:.2f} | "
            f"{metrics.patch_application_success:.2f} | {metrics.compile_success:.2f} | "
            f"{metrics.protected_path_compliance:.2f} | {metrics.hypothesis_family_diversity} | "
            f"{metrics.counter_hypothesis_family_switching:.2f} | "
            f"{metrics.latency_seconds:.2f} | {metrics.final_mock_score:.4f} |"
        )

    if selected:
        md_lines.extend([
            "",
            f"## Selected Model: `{selected.model_id}`",
            "",
            f"Frozen config written to `configs/frozen_model.yaml`",
            f"Bake-off run ID: `{bakeoff_run_id}`",
        ])
    else:
        md_lines.extend(["", "## No model selected", ""])

    skipped = [r for r in run_results if r.get("status") == "skipped"]
    if skipped:
        md_lines.extend(["", "## Skipped Models", ""])
        for row in skipped:
            md_lines.append(f"- **{row['label']}**: {row.get('reason', 'skipped')}")

    (bakeoff_dir / "bakeoff_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (bakeoff_dir / "bakeoff_summary.json").write_text(
        json.dumps({
            "bakeoff_run_id": bakeoff_run_id,
            "selection_date": selection_date,
            "probes": [p.to_dict() for p in probe_results],
            "runs": run_results,
            "ranked": [m.to_dict() for m in ranked],
            "selected_model": selected.model_id if selected else None,
            "frozen_model_path": str(frozen_path) if selected else None,
        }, indent=2),
        encoding="utf-8",
    )

    print(f"\nBake-off summary written to {bakeoff_dir}")
    return bakeoff_dir
