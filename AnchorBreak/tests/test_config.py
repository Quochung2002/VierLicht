"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from anchorbreak.config import AppConfig, load_config, save_resolved_config


def test_load_valid_config(mock_config_path: Path, mock_config):
    assert mock_config.task.name == "mock_task"
    assert mock_config.metric.direction == "maximize"
    assert mock_config.experiment.budget >= 1
    assert mock_config.task.repository_path.is_dir()
    assert "data.py" in [str(p) for p in mock_config.task.protected_paths]
    assert "hidden_cases.json" in mock_config.task.inspector_exclude


def test_path_resolution(mock_config_path: Path, project_root: Path):
    config = load_config(mock_config_path)
    expected_repo = (project_root / "mock_benchmark").resolve()
    assert config.task.repository_path == expected_repo
    assert config.logging.run_directory == (project_root / "runs").resolve()


def test_invalid_metric_direction(tmp_path: Path):
    config_data = {
        "task": {
            "name": "test",
            "repository_path": ".",
            "editable_paths": ["a.py"],
            "protected_paths": ["b.py"],
            "baseline_command": ["python", "run.py"],
        },
        "experiment": {"budget": 1, "timeout_seconds": 60},
        "metric": {"name": "score", "direction": "invalid", "source": "stdout", "regex": "score: ([0-9.]+)"},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.dump(config_data))
    with pytest.raises(ValidationError):
        load_config(path)


def test_zero_experiment_budget(tmp_path: Path):
    config_data = {
        "task": {
            "name": "test",
            "repository_path": ".",
            "editable_paths": ["a.py"],
            "protected_paths": ["b.py"],
            "baseline_command": ["python", "run.py"],
        },
        "experiment": {"budget": 0, "timeout_seconds": 60},
        "metric": {"name": "score", "direction": "maximize", "source": "stdout", "regex": "score: ([0-9.]+)"},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.dump(config_data))
    with pytest.raises(ValidationError):
        load_config(path)


def test_negative_timeout(tmp_path: Path):
    config_data = {
        "task": {
            "name": "test",
            "repository_path": ".",
            "editable_paths": ["a.py"],
            "protected_paths": ["b.py"],
            "baseline_command": ["python", "run.py"],
        },
        "experiment": {"budget": 1, "timeout_seconds": -1},
        "metric": {"name": "score", "direction": "maximize", "source": "stdout", "regex": "score: ([0-9.]+)"},
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.dump(config_data))
    with pytest.raises(ValidationError):
        load_config(path)


def test_missing_config_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.yaml")


def test_save_resolved_config(mock_config, tmp_run_dir: Path):
    path = save_resolved_config(tmp_run_dir, mock_config)
    assert path.exists()
    reloaded = load_config(path)
    assert reloaded.task.name == mock_config.task.name


def test_config_overrides(mock_config_path: Path):
    config = load_config(mock_config_path, overrides={"experiment": {"budget": 5}})
    assert config.experiment.budget == 5


def test_project_root_from_slurm_runtime_config(mock_config_path: Path, project_root: Path, tmp_path: Path):
  """Runtime configs under runs/slurm_configs must still resolve prompts from project root."""
  runtime_dir = project_root / "runs" / "slurm_configs" / "test_job"
  runtime_dir.mkdir(parents=True)
  runtime_config = runtime_dir / "anchorbreak.yaml"
  runtime_config.write_text(mock_config_path.read_text(encoding="utf-8"), encoding="utf-8")

  config = load_config(runtime_config)
  assert config.project_root == project_root
  assert (config.project_root / "prompts" / "diverse_hypotheses.md").is_file()
