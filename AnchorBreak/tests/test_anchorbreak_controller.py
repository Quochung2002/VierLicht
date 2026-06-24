"""Integration tests for the AnchorBreak agent."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchorbreak.config import ExperimentConfig, load_config
from anchorbreak.controller import AnchorBreakController
from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.llm_client import create_llm_client
from anchorbreak.run_context import init_run_dir
from anchorbreak.workspace import WorkspaceManager


@pytest.fixture
def anchorbreak_config(project_root: Path):
    cfg = load_config(project_root / "configs" / "mock_task.yaml")
    cfg.condition = "anchorbreak"
    cfg.logging.run_directory = project_root / "runs"
    cfg.experiment = ExperimentConfig(
        budget=6,
        timeout_seconds=cfg.experiment.timeout_seconds,
        max_failure_retries=cfg.experiment.max_failure_retries,
        max_patch_files=cfg.experiment.max_patch_files,
        max_patch_lines=cfg.experiment.max_patch_lines,
        random_seed=cfg.experiment.random_seed,
    )
    cfg.agent.same_family_trigger_count = 2
    cfg.agent.stagnation_trigger_count = 2
    cfg.agent.anchor_threshold = 0.55
    return cfg


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_anchorbreak_agent_mock_llm(anchorbreak_config, project_root: Path):
    mock_benchmark_dir = project_root / "mock_benchmark"
    mgr = WorkspaceManager(mock_benchmark_dir, project_root / "runs")
    original_hash = mgr.compute_dir_hash(mock_benchmark_dir)

    run_dir, run_id = init_run_dir(anchorbreak_config)
    llm = create_llm_client(
        anchorbreak_config.llm,
        run_dir,
        use_mock=True,
        save_prompts=True,
        save_responses=True,
    )
    controller = AnchorBreakController(
        config=anchorbreak_config,
        llm=llm,
        run_dir=run_dir,
        run_id=run_id,
    )
    summary = controller.run()

    ledger = EvidenceLedger(run_dir)
    hypotheses = ledger.get_all_hypotheses()
    initial_families = {h.family for h in hypotheses[:4]}
    assert len(initial_families) >= 4

    assert summary.completed_experiments >= 6
    assert summary.distinct_families >= 2
    assert summary.distinct_families >= summary.completed_experiments // 3
    assert (run_dir / "anchor_metrics.jsonl").exists()
    assert (run_dir / "best_method" / "method.py").exists()

    counter_hyps = [h for h in hypotheses if h.is_counter_hypothesis]
    assert len(counter_hyps) >= 1

    assert mgr.compute_dir_hash(mock_benchmark_dir) == original_hash
