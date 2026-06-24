"""AnchorBreak command-line interface."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from anchorbreak.config import load_config, save_resolved_config
from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.experiment_runner import run_command
from anchorbreak.metric_parser import parse_metric
from anchorbreak.metrics import absolute_improvement
from anchorbreak.reporting import generate_report
from anchorbreak.run_context import (
    compute_task_repo_hash,
    init_run_dir,
    write_run_metadata,
)
from anchorbreak.schemas import ExperimentResult
from anchorbreak.task_inspector import inspect_task
from anchorbreak.task_runtime import (
    build_subprocess_env,
    ensure_task_prepared,
    resolve_run_command,
)
from anchorbreak.workspace import WorkspaceManager

app = typer.Typer(
    name="anchorbreak",
    help="AnchorBreak: preventing premature convergence in autonomous ML research agents",
    no_args_is_help=True,
)

_events_logger: logging.Logger | None = None


def _setup_logging(run_dir: Path | None = None, verbose: bool = False) -> None:
    """Configure human-readable logging and optional JSONL events."""
    global _events_logger
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    if run_dir:
        events_path = run_dir / "events.jsonl"
        _events_logger = logging.getLogger("anchorbreak.events")
        handler = logging.FileHandler(events_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        _events_logger.addHandler(handler)
        _events_logger.setLevel(logging.INFO)


def _log_event(event: dict) -> None:
    if _events_logger:
        _events_logger.info(json.dumps(event, default=str))


@app.command()
def inspect(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write task_summary.json here"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Inspect a task repository and identify metric, commands, and paths."""
    _setup_logging(verbose=verbose)
    cfg = load_config(config)

    summary = inspect_task(cfg)
    summary_json = summary.model_dump_json(indent=2)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(summary_json, encoding="utf-8")
        typer.echo(f"Wrote task summary to {output}")

    typer.echo(f"Task: {summary.task_name}")
    typer.echo(f"Description: {summary.task_description[:200]}")
    typer.echo(f"Metric: {summary.metric_name} ({summary.metric_direction})")
    typer.echo(f"Baseline command: {' '.join(summary.baseline_command)}")
    typer.echo(f"Editable paths: {', '.join(summary.editable_paths)}")
    typer.echo(f"Protected paths: {', '.join(summary.protected_paths)}")
    typer.echo(f"Discovered files: {len(summary.discovered_files)}")
    typer.echo(f"Relevant files: {', '.join(summary.relevant_files)}")


@app.command("evaluate-baseline")
def evaluate_baseline(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file"),
    run_dir: Optional[Path] = typer.Option(None, "--run-dir", help="Existing or new run directory"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the starter baseline in an isolated workspace."""
    cfg = load_config(config)

    ensure_task_prepared(cfg)

    if run_dir:
        run_path = run_dir.resolve()
        run_path.mkdir(parents=True, exist_ok=True)
        run_id = run_path.name
        save_resolved_config(run_path, cfg)
    else:
        run_path, run_id = init_run_dir(cfg)

    _setup_logging(run_path, verbose=verbose)
    _log_event({"event": "run_started", "run_id": run_id, "condition": cfg.condition})

    # Inspect task
    summary = inspect_task(cfg)
    task_summary_path = run_path / "task_summary.json"
    task_summary_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")

    # Compute repo hash and metadata
    repo_hash = compute_task_repo_hash(cfg)
    write_run_metadata(run_path, cfg, repo_hash, run_id)

    # Create isolated workspace
    ws_manager = WorkspaceManager(
        cfg.task.repository_path,
        run_path,
        save_workspaces=cfg.logging.save_workspaces,
    )
    workspace = ws_manager.create_baseline_workspace()

    # Run baseline command
    exp_dir = run_path / "experiments" / "baseline"
    exp_dir.mkdir(parents=True, exist_ok=True)

    result_proc = run_command(
        resolve_run_command(cfg),
        workspace,
        cfg.experiment.timeout_seconds,
        exp_dir,
        env=build_subprocess_env(cfg),
    )

    # Parse metric
    parse_result = parse_metric(
        cfg.metric,
        workspace,
        result_proc.stdout,
        result_proc.stderr,
    )

    if result_proc.timed_out:
        status = "timed_out"
    elif parse_result.status != "ok":
        status = "invalid"
    elif result_proc.return_code != 0:
        status = "failed"
    else:
        status = "completed"

    metric_value = parse_result.value

    experiment = ExperimentResult(
        experiment_id="baseline",
        condition=cfg.condition,  # type: ignore[arg-type]
        hypothesis_id="starter_baseline",
        family="baseline",
        status=status,  # type: ignore[arg-type]
        metric_name=cfg.metric.name,
        metric_value=metric_value,
        baseline_metric=metric_value,
        improvement=0.0 if metric_value is not None else None,
        runtime_seconds=result_proc.runtime_seconds,
        return_code=result_proc.return_code,
        stdout_path=result_proc.stdout_path,
        stderr_path=result_proc.stderr_path,
        error_type="invalid_metric" if status == "invalid" else (
            "timeout" if status == "timed_out" else None
        ),
        error_message=parse_result.status if status == "invalid" else None,
        decision="retain" if status == "completed" else "reject",
        created_at=datetime.now(timezone.utc),
    )

    # Save per-experiment result
    (exp_dir / "result.json").write_text(
        experiment.model_dump_json(indent=2), encoding="utf-8"
    )

    ledger = EvidenceLedger(run_path)
    ledger.record_experiment(experiment)

    _log_event({
        "event": "baseline_complete",
        "run_id": run_id,
        "status": status,
        "metric": metric_value,
    })

    if status == "completed" and metric_value is not None:
        typer.echo(f"Baseline {cfg.metric.name}: {metric_value:.4f}")
        typer.echo(f"Run directory: {run_path}")
    else:
        typer.echo(f"Baseline run finished with status: {status}", err=True)
        if parse_result.status != "ok":
            typer.echo(f"Metric parse status: {parse_result.status}", err=True)
        raise typer.Exit(code=1)


@app.command()
def report(
    run_dir: Path = typer.Option(..., "--run-dir", "-r", help="Path to a run directory"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Generate summary reports for a completed run."""
    _setup_logging(verbose=verbose)
    run_path = run_dir.resolve()
    if not run_path.is_dir():
        typer.echo(f"Run directory not found: {run_path}", err=True)
        raise typer.Exit(code=1)

    summary = generate_report(run_path)
    typer.echo(f"Generated report for run: {summary.run_id}")
    typer.echo(f"  summary.json, summary.md, experiments.csv")
    typer.echo(f"  score_trajectory.csv, research_tree.json")
    typer.echo(f"Best metric: {summary.best_metric:.4f} (improvement: {summary.absolute_improvement:.4f})")


@app.command()
def baseline(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file"),
    mock_llm: bool = typer.Option(False, "--mock-llm", help="Use deterministic mock LLM"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the greedy baseline agent (Phase 2)."""
    cfg = load_config(config)
    if cfg.condition != "baseline":
        typer.echo(f"Warning: config condition is '{cfg.condition}', expected 'baseline'", err=True)

    _setup_logging(verbose=verbose)

    from anchorbreak.controller import run_baseline_agent

    try:
        summary, run_dir = run_baseline_agent(cfg, use_mock_llm=mock_llm)
    except Exception as exc:
        typer.echo(f"Baseline agent failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _setup_logging(run_dir, verbose=verbose)
    _log_event({"event": "baseline_agent_started", "run_id": run_dir.name, "mock_llm": mock_llm})
    _log_event({
        "event": "baseline_agent_complete",
        "run_id": run_dir.name,
        "best_metric": summary.best_metric,
        "best_experiment_id": summary.best_experiment_id,
    })

    typer.echo(f"Baseline agent complete. Run directory: {run_dir}")
    typer.echo(f"Best {cfg.metric.name}: {summary.best_metric:.4f} (experiment: {summary.best_experiment_id})")
    typer.echo(f"Completed experiments: {summary.completed_experiments}")
    typer.echo(f"Absolute improvement: {summary.absolute_improvement:.4f}")


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", help="Path to YAML config file"),
    mock_llm: bool = typer.Option(False, "--mock-llm", help="Use deterministic mock LLM"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run the AnchorBreak agent (Phase 3)."""
    cfg = load_config(config)
    if cfg.condition != "anchorbreak":
        typer.echo(f"Warning: config condition is '{cfg.condition}', expected 'anchorbreak'", err=True)

    _setup_logging(verbose=verbose)

    from anchorbreak.controller import run_anchorbreak_agent

    try:
        summary, run_dir = run_anchorbreak_agent(cfg, use_mock_llm=mock_llm)
    except Exception as exc:
        typer.echo(f"AnchorBreak agent failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _setup_logging(run_dir, verbose=verbose)
    _log_event({"event": "anchorbreak_agent_started", "run_id": run_dir.name, "mock_llm": mock_llm})
    _log_event({
        "event": "anchorbreak_agent_complete",
        "run_id": run_dir.name,
        "best_metric": summary.best_metric,
        "best_experiment_id": summary.best_experiment_id,
        "distinct_families": summary.distinct_families,
        "premature_convergence_score": summary.premature_convergence_score,
    })

    typer.echo(f"AnchorBreak agent complete. Run directory: {run_dir}")
    typer.echo(f"Best {cfg.metric.name}: {summary.best_metric:.4f} (experiment: {summary.best_experiment_id})")
    typer.echo(f"Completed experiments: {summary.completed_experiments}")
    typer.echo(f"Distinct families: {summary.distinct_families}")
    typer.echo(f"Premature-convergence score: {summary.premature_convergence_score:.4f}")
    typer.echo(f"Absolute improvement: {summary.absolute_improvement:.4f}")


@app.command()
def bakeoff(
    manifest: Path = typer.Option(
        Path("configs/bakeoff_models.yaml"),
        "--manifest",
        "-m",
        help="YAML manifest listing models to evaluate",
    ),
    models: Optional[list[str]] = typer.Option(
        None,
        "--models",
        help="Optional subset of model labels",
    ),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output-dir",
        help="Directory for bake-off summary artifacts",
    ),
    require_all_keys: bool = typer.Option(
        False,
        "--require-all-keys",
        help="Fail if any model API key is missing",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run AnchorBreak across multiple LLMs on the mock benchmark."""
    _setup_logging(verbose=verbose)

    from anchorbreak.bakeoff import run_bakeoff

    manifest_path = manifest
    if not manifest_path.is_absolute():
        root = Path(__file__).resolve().parent.parent.parent
        manifest_path = (root / manifest).resolve()

    try:
        bakeoff_dir = run_bakeoff(
            manifest_path,
            models=models,
            output_dir=output_dir.resolve() if output_dir else None,
            skip_missing_keys=not require_all_keys,
        )
    except Exception as exc:
        typer.echo(f"Bake-off failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Bake-off complete. Summary: {bakeoff_dir / 'bakeoff_summary.md'}")


if __name__ == "__main__":
    app()
