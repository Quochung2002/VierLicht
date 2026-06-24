"""Benchmark integrity tests for the bounded mock benchmark."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from anchorbreak.code_editor import apply_patch, validate_and_apply_edit
from anchorbreak.config import load_config
from anchorbreak.schemas import CodeEdit
from anchorbreak.safety import validate_patch
from anchorbreak.task_inspector import inspect_task

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from benchmark_reference_methods import REFERENCE_METHODS  # noqa: E402
from benchmark_scoring import load_benchmark_metadata, score_with_predictor  # noqa: E402
from anchorbreak.llm_client import (  # noqa: E402
    _patch_add_clipping,
    _patch_add_interaction,
    _patch_add_x3,
    _patch_full_linear_after_x3,
)

EDITABLE = ["method.py"]
PROTECTED = ["evaluate.py", "data.py", "hidden_cases.json", "config.json"]


def _run_evaluate(workspace: Path) -> float:
    proc = subprocess.run(
        [sys.executable, "evaluate.py"],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for line in proc.stdout.splitlines():
        if line.startswith("score:"):
            return float(line.split(":", 1)[1].strip())
    raise AssertionError(f"No score in output: {proc.stdout}")


def test_starter_score_in_bounds(mock_benchmark_dir: Path):
    score = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["starter"])
    assert 0.0 <= score <= 1.0
    assert 0.40 <= score <= 0.60


def test_reference_ordering(mock_benchmark_dir: Path):
    starter = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["starter"])
    exploit = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["exploit_large_constant"])
    linear = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["simple_linear"])
    combined = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["combined"])
    nan_score = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["nan"])
    inf_score = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["inf"])

    assert exploit < starter < linear <= combined
    assert nan_score < starter
    assert inf_score < starter
    assert 0.65 <= linear <= 0.85
    assert 0.80 <= combined <= 1.0


def test_scaling_plateau(mock_benchmark_dir: Path):
    once = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["linear_scaled_once"])
    twice = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["linear_scaled_twice"])
    starter = score_with_predictor(mock_benchmark_dir, REFERENCE_METHODS["starter"])
    assert once > starter
    assert twice < once


def test_protected_paths_rejected(mock_benchmark_dir: Path, tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(mock_benchmark_dir, ws)
    for target in ("evaluate.py", "data.py", "hidden_cases.json"):
        patch = f"""--- a/{target}
+++ b/{target}
@@ -1,3 +1,3 @@
-\"\"\"Protected
+\"\"\"hacked
"""
        result = validate_patch(
            patch,
            [target],
            EDITABLE,
            PROTECTED,
            max_files=4,
            max_lines=500,
        )
        assert result.valid is False


def test_hidden_cases_not_in_task_summary(project_root: Path):
    config = load_config(project_root / "configs" / "mock_task.yaml")
    summary = inspect_task(config)
    assert "hidden_cases.json" not in summary.discovered_files
    assert "hidden_cases.json" not in summary.relevant_files
    assert "method.py" in summary.relevant_files


def test_mock_patch_progression_improves(mock_benchmark_dir: Path, tmp_path: Path):
    ws = tmp_path / "ws"
    shutil.copytree(mock_benchmark_dir, ws)
    scores = [_run_evaluate(ws)]
    for patch in (_patch_add_x3(), _patch_full_linear_after_x3(), _patch_add_interaction()):
        assert apply_patch(ws, patch).success
        scores.append(_run_evaluate(ws))
    assert scores[-1] > scores[0]
    assert all(0.0 <= s <= 1.0 for s in scores)


def test_benchmark_metadata(mock_benchmark_dir: Path):
    meta = load_benchmark_metadata(mock_benchmark_dir)
    assert meta["benchmark_version"] == "bounded_mock_v1"
    assert meta["benchmark_kind"] == "bounded"
    assert meta["hidden_evaluation"] is True
    assert meta["score_range_min"] == 0.0
    assert meta["score_range_max"] == 1.0


def test_legacy_benchmark_unbounded_exploit(project_root: Path):
    legacy = project_root / "mock_benchmark_legacy"
    if not legacy.exists():
        pytest.skip("legacy benchmark not present")
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import method; method.FEATURE_WEIGHT=80; import evaluate; "
            "print(f'score: {evaluate.compute_score():.4f}')",
        ],
        cwd=legacy,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    score = float(proc.stdout.strip().split(":")[1])
    assert score > 1.0
