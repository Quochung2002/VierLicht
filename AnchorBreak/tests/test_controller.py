"""Integration tests for the greedy baseline controller."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchorbreak.config import ExperimentConfig, load_config
from anchorbreak.controller import BaselineController
from anchorbreak.llm_client import create_llm_client
from anchorbreak.run_context import init_run_dir
from anchorbreak.workspace import WorkspaceManager


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def baseline_config(project_root: Path):
    cfg = load_config(project_root / "configs" / "mock_task.yaml")
    cfg.condition = "baseline"
    cfg.logging.run_directory = project_root / "runs"
    cfg.experiment = ExperimentConfig(
        budget=3,
        timeout_seconds=cfg.experiment.timeout_seconds,
        max_failure_retries=cfg.experiment.max_failure_retries,
        max_patch_files=cfg.experiment.max_patch_files,
        max_patch_lines=cfg.experiment.max_patch_lines,
        random_seed=cfg.experiment.random_seed,
    )
    return cfg


def test_baseline_agent_mock_llm(baseline_config, project_root: Path):
    """Run greedy baseline with mock LLM on a small budget."""
    mock_benchmark_dir = project_root / "mock_benchmark"
    mgr = WorkspaceManager(mock_benchmark_dir, project_root / "runs")
    original_hash = mgr.compute_dir_hash(mock_benchmark_dir)

    run_dir, run_id = init_run_dir(baseline_config)
    llm = create_llm_client(
        baseline_config.llm,
        run_dir,
        use_mock=True,
        save_prompts=True,
        save_responses=True,
    )
    controller = BaselineController(
        config=baseline_config,
        llm=llm,
        run_dir=run_dir,
        run_id=run_id,
    )
    summary = controller.run()

    assert summary.completed_experiments >= 3
    assert summary.best_metric > summary.baseline_metric
    assert summary.best_experiment_id is not None
    assert (run_dir / "prompts").exists()
    assert (run_dir / "responses").exists()
    assert (run_dir / "best_method" / "method.py").exists()
    assert (run_dir / "summary.json").exists()
    assert len(list((run_dir / "experiments").iterdir())) >= 4

    assert mgr.compute_dir_hash(mock_benchmark_dir) == original_hash
