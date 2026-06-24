"""Helpers for scoring bounded mock benchmark reference methods."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType


def load_evaluate_module(benchmark_dir: Path) -> ModuleType:
    bench = str(benchmark_dir.resolve())
    if bench not in sys.path:
        sys.path.insert(0, bench)
    path = benchmark_dir / "evaluate.py"
    spec = importlib.util.spec_from_file_location("bounded_evaluate", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["bounded_evaluate"] = module
    spec.loader.exec_module(module)
    return module


def score_with_predictor(
    benchmark_dir: Path,
    predict_fn: Callable[[dict[str, float]], float],
) -> float:
    bench = str(benchmark_dir.resolve())
    if bench not in sys.path:
        sys.path.insert(0, bench)
    evaluate = load_evaluate_module(benchmark_dir)
    method_path = benchmark_dir / "method.py"
    spec = importlib.util.spec_from_file_location("method", method_path)
    assert spec and spec.loader
    method_mod = importlib.util.module_from_spec(spec)
    method_mod.predict = predict_fn  # type: ignore[attr-defined]
    method_mod.RAISE_ERROR = False  # type: ignore[attr-defined]
    sys.modules["method"] = method_mod
    cases = evaluate._load_hidden_cases()  # noqa: SLF001
    return float(evaluate.compute_score(cases))


def load_benchmark_metadata(benchmark_dir: Path) -> dict:
    import json

    from anchorbreak.workspace import WorkspaceManager

    cfg = json.loads((benchmark_dir / "config.json").read_text(encoding="utf-8"))
    manager = WorkspaceManager(benchmark_dir, benchmark_dir.parent / "runs")
    score_range = cfg.get("score_range", [0.0, 1.0])
    return {
        "benchmark_version": cfg.get("benchmark_version"),
        "benchmark_kind": cfg.get("benchmark_kind", "unknown"),
        "benchmark_hash": manager.compute_dir_hash(benchmark_dir),
        "score_range_min": float(score_range[0]),
        "score_range_max": float(score_range[1]),
        "hidden_evaluation": bool(cfg.get("hidden_evaluation", False)),
    }
