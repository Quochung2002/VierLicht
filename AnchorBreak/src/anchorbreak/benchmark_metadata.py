"""Benchmark metadata helpers."""

from __future__ import annotations

import json
from pathlib import Path

from anchorbreak.workspace import WorkspaceManager


def load_benchmark_config(repo: Path) -> dict:
    path = repo / "config.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_metadata_for_repo(repo: Path) -> dict:
    """Return benchmark provenance fields for run metadata and summaries."""
    cfg = load_benchmark_config(repo)
    manager = WorkspaceManager(repo, repo.parent / "runs")
    return {
        "benchmark_version": cfg.get("benchmark_version"),
        "benchmark_kind": cfg.get("benchmark_kind", "unknown"),
        "benchmark_hash": manager.compute_dir_hash(repo),
        "score_range_min": float(cfg.get("score_range", [0.0, 1.0])[0]),
        "score_range_max": float(cfg.get("score_range", [0.0, 1.0])[1]),
        "hidden_evaluation": bool(cfg.get("hidden_evaluation", False)),
    }
