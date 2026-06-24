"""Tests for task runtime helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from anchorbreak.config import load_config
from anchorbreak.task_runtime import (
    MLRC_CODE_EDIT_MAX_TOKENS,
    build_subprocess_env,
    code_edit_max_tokens,
    edit_prompt_name,
    files_to_modify,
    hash_paths,
    reject_mock_llm_for_task,
    repair_prompt_name,
    should_validate_method_contract,
)


@pytest.fixture
def mlrc_config(project_root: Path):
    return load_config(project_root / "configs" / "mlrc" / "base-competition.yaml")


def test_mock_contract_validation_enabled(mock_config):
    assert should_validate_method_contract(mock_config) is True
    assert files_to_modify(mock_config) == ["method.py"]


def test_mlrc_contract_validation_disabled(mlrc_config):
    assert should_validate_method_contract(mlrc_config) is False
    assert files_to_modify(mlrc_config) == ["methods/MyMethod.py"]
    assert hash_paths(mlrc_config) == ["methods/MyMethod.py"]
    assert edit_prompt_name(mlrc_config) == "edit_code_mlrc"


def test_build_subprocess_env_adds_pythonpath(mlrc_config, monkeypatch):
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = build_subprocess_env(mlrc_config)
    assert "MLRC-Bench" in env["PYTHONPATH"]


def test_mlrc_code_edit_max_tokens(mlrc_config):
    assert code_edit_max_tokens(mlrc_config) == MLRC_CODE_EDIT_MAX_TOKENS
    mlrc_config.llm.code_edit_max_output_tokens = 8000
    assert code_edit_max_tokens(mlrc_config) == 8000


def test_mlrc_repair_prompt_name(mlrc_config):
    assert repair_prompt_name(mlrc_config) == "diagnose_failure_mlrc"


def test_reject_mock_llm_for_mlrc(mlrc_config):
    with pytest.raises(ValueError, match="Mock LLM is not supported"):
        reject_mock_llm_for_task(mlrc_config, use_mock=True)
    reject_mock_llm_for_task(mlrc_config, use_mock=False)
