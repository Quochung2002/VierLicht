"""Tests for workspace isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchorbreak.workspace import WorkspaceManager


def test_original_unchanged(mock_benchmark_dir: Path, tmp_path: Path):
    original_content = (mock_benchmark_dir / "method.py").read_text()
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir)
    workspace = manager.create_baseline_workspace()

    # Modify workspace copy
    method_file = workspace / "method.py"
    method_file.write_text("# modified\n")

    # Original must be unchanged
    assert (mock_benchmark_dir / "method.py").read_text() == original_content


def test_workspace_isolation(mock_benchmark_dir: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir)
    ws1 = manager.create_experiment_workspace(mock_benchmark_dir, "exp_001")
    ws2 = manager.create_experiment_workspace(mock_benchmark_dir, "exp_002")

    (ws1 / "method.py").write_text("ws1 content\n")
    assert (ws2 / "method.py").read_text() != "ws1 content\n"


def test_best_method_snapshot(mock_benchmark_dir: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir)
    workspace = manager.create_baseline_workspace()
    (workspace / "method.py").write_text("best version\n")

    dest = manager.snapshot_best_method(workspace)
    assert dest.exists()
    assert (dest / "method.py").read_text() == "best version\n"
    assert (dest / "evaluate.py").exists()


def test_compute_dir_hash(mock_benchmark_dir: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir)
    h1 = manager.compute_dir_hash(mock_benchmark_dir)
    h2 = manager.compute_dir_hash(mock_benchmark_dir)
    assert h1 == h2
    assert len(h1) == 64  # SHA-256 hex


def test_cleanup(mock_benchmark_dir: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir, save_workspaces=False)
    workspace = manager.create_baseline_workspace()
    assert workspace.exists()
    manager.cleanup(workspace)
    assert not workspace.exists()


def test_no_cleanup_when_save_enabled(mock_benchmark_dir: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir, save_workspaces=True)
    workspace = manager.create_baseline_workspace()
    manager.cleanup(workspace)
    assert workspace.exists()


def test_reset_from_parent(mock_benchmark_dir: Path, tmp_path: Path):
    run_dir = tmp_path / "run"
    manager = WorkspaceManager(mock_benchmark_dir, run_dir)
    parent = manager.create_baseline_workspace()
    child = manager.create_experiment_workspace(parent, "exp_001")
    (child / "method.py").write_text("# corrupted by failed patch\n")

    manager.reset_from_parent(child, parent)
    assert (child / "method.py").read_text() == (parent / "method.py").read_text()
