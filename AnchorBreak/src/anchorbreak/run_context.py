"""Run directory creation and metadata management."""

from __future__ import annotations

import json
import platform
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

from anchorbreak.config import AppConfig, save_resolved_config
from anchorbreak.benchmark_metadata import benchmark_metadata_for_repo
from anchorbreak.schemas import RunMetadata
from anchorbreak.workspace import WorkspaceManager


def generate_run_id(condition: str, task_name: str) -> str:
    """Generate a unique run identifier."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    suffix = secrets.token_hex(2)
    return f"{condition}_{task_name}_{timestamp}_{suffix}"


def init_run_dir(config: AppConfig, run_id: str | None = None) -> tuple[Path, str]:
    """Create a run directory with the required subdirectories."""
    if run_id is None:
        run_id = generate_run_id(config.condition, config.task.name)

    run_dir = config.logging.run_directory / run_id
    subdirs = [
        "prompts",
        "responses",
        "experiments",
        "best_method",
        "workspaces",
    ]
    for subdir in subdirs:
        (run_dir / subdir).mkdir(parents=True, exist_ok=True)

    save_resolved_config(run_dir, config)
    return run_dir, run_id


def write_run_metadata(
    run_dir: Path,
    config: AppConfig,
    task_repo_hash: str,
    run_id: str,
) -> Path:
    """Write run metadata JSON to the run directory."""
    bench = benchmark_metadata_for_repo(config.task.repository_path)
    metadata = RunMetadata(
        run_id=run_id,
        condition=config.condition,
        task_name=config.task.name,
        started_at=datetime.now(timezone.utc),
        python_version=sys.version,
        platform=platform.platform(),
        task_repo_hash=task_repo_hash,
        random_seed=config.experiment.random_seed,
        model_name=config.llm.model,
        benchmark_version=bench.get("benchmark_version"),
        benchmark_kind=bench.get("benchmark_kind") or config.task.benchmark_kind,
        score_range_min=bench.get("score_range_min", 0.0),
        score_range_max=bench.get("score_range_max", 1.0),
        hidden_evaluation=bench.get("hidden_evaluation", False),
    )
    output = run_dir / "run_metadata.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(output)
    return output


def compute_task_repo_hash(config: AppConfig) -> str:
    """Compute hash of the original task repository."""
    manager = WorkspaceManager(
        config.task.repository_path,
        config.logging.run_directory,
    )
    return manager.compute_dir_hash(config.task.repository_path)
