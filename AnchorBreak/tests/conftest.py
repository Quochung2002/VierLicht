"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchorbreak.config import load_config


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture
def mock_config_path(project_root: Path) -> Path:
    return project_root / "configs" / "mock_task.yaml"


@pytest.fixture
def mock_config(mock_config_path: Path):
    return load_config(mock_config_path)


@pytest.fixture
def mock_benchmark_dir(project_root: Path) -> Path:
    return project_root / "mock_benchmark"


@pytest.fixture
def tmp_run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    return run_dir
