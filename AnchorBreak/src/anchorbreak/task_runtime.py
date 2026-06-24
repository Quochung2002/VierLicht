"""Task-runtime helpers for bounded-mock and MLRC-Bench repositories."""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path

from anchorbreak.config import AppConfig
from anchorbreak.schemas import ContractValidationResult, TaskSummary

logger = logging.getLogger(__name__)

DEFAULT_MOCK_FILES = ["method.py"]
MLRC_CODE_EDIT_MAX_TOKENS = 12_000


def files_to_modify(config: AppConfig) -> list[str]:
    """Return primary editable file paths used in experiment plans."""
    if config.task.files_to_modify:
        return list(config.task.files_to_modify)
    if config.task.benchmark_kind == "mlrc":
        for path in config.task.editable_paths:
            if path.endswith(".py"):
                return [path]
        return list(config.task.editable_paths[:1])
    return DEFAULT_MOCK_FILES


def hash_paths(config: AppConfig) -> list[str]:
    """Return workspace file paths included in content hashes."""
    if config.task.hash_paths:
        return list(config.task.hash_paths)
    return files_to_modify(config)


def should_validate_method_contract(config: AppConfig) -> bool:
    """Return True when bounded-mock predict() contract checks should run."""
    if config.task.skip_method_contract is not None:
        return not config.task.skip_method_contract
    return config.task.benchmark_kind == "bounded_mock"


def passed_contract() -> ContractValidationResult:
    """Synthetic contract result used when validation is skipped."""
    return ContractValidationResult(
        passed=True,
        error_type=None,
        error_message=None,
        sample_outputs=[],
    )


def edit_prompt_name(config: AppConfig) -> str:
    """Return the prompt template used for code edits."""
    if config.task.edit_prompt:
        return config.task.edit_prompt
    if config.task.benchmark_kind == "mlrc":
        return "edit_code_mlrc"
    return "edit_code"


def repair_prompt_name(config: AppConfig) -> str:
    """Return the prompt template used for failure repairs."""
    if config.task.benchmark_kind == "mlrc":
        return "diagnose_failure_mlrc"
    return "diagnose_failure"


def code_edit_max_tokens(config: AppConfig) -> int:
    """Return max output tokens for structured code-edit responses."""
    if config.llm.code_edit_max_output_tokens is not None:
        return config.llm.code_edit_max_output_tokens
    if config.task.benchmark_kind == "mlrc":
        return max(config.llm.max_output_tokens, MLRC_CODE_EDIT_MAX_TOKENS)
    return config.llm.max_output_tokens


def reject_mock_llm_for_task(config: AppConfig, use_mock: bool) -> None:
    """Disallow mock LLM on tasks that require real repository-specific edits."""
    if use_mock and config.task.benchmark_kind == "mlrc":
        raise ValueError(
            "Mock LLM is not supported for MLRC benchmarks. "
            "Use a live model config (for example frozen_model.yaml) instead."
        )


def code_context_paths(config: AppConfig, task_summary: TaskSummary) -> list[str]:
    """Return workspace-relative paths to include in LLM code context."""
    if task_summary.relevant_files:
        editable = set(config.task.editable_paths)
        selected = [path for path in task_summary.relevant_files if path in editable]
        if selected:
            return selected
    return files_to_modify(config)


def read_workspace_code(
    workspace: Path,
    paths: list[str],
    *,
    max_chars: int = 12_000,
    numbered: bool = True,
) -> str:
    """Read editable workspace files for LLM prompts."""
    chunks: list[str] = []
    total = 0
    for rel in paths:
        path = workspace / rel
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if numbered:
            lines = content.splitlines()
            content = "\n".join(f"{index:4d} | {line}" for index, line in enumerate(lines, start=1))
        if total + len(content) > max_chars:
            content = content[: max_chars - total]
        chunks.append(f"### {rel}\n{content}")
        total += len(content)
        if total >= max_chars:
            break
    return "\n\n".join(chunks)


def resolve_run_command(config: AppConfig) -> list[str]:
    """Return the evaluation command with an optional python executable override."""
    command = list(config.task.baseline_command)
    if config.task.python_executable:
        command[0] = config.task.python_executable
    return command


def build_subprocess_env(config: AppConfig, base: dict[str, str] | None = None) -> dict[str, str]:
    """Build environment variables for benchmark subprocess execution."""
    env = dict(base or os.environ)
    extra = [str(path) for path in config.task.extra_pythonpath if str(path)]
    if extra:
        existing = env.get("PYTHONPATH", "")
        joined = os.pathsep.join(extra + ([existing] if existing else []))
        env["PYTHONPATH"] = joined
    env.update(config.task.run_env)
    return env


def ensure_task_prepared(config: AppConfig) -> None:
    """Run optional task preparation once when a marker file is absent."""
    if not config.task.prepare_command:
        return

    marker = config.task.prepare_marker
    if marker:
        marker_path = (config.task.prepare_cwd or config.task.repository_path) / marker
        if marker_path.exists():
            logger.info("Task preparation marker found at %s; skipping prepare", marker_path)
            return

    cwd = (config.task.prepare_cwd or config.task.repository_path).resolve()
    command = list(config.task.prepare_command)
    if config.task.python_executable:
        command[0] = config.task.python_executable

    logger.info("Running task preparation in %s: %s", cwd, command)
    proc = subprocess.run(
        command,
        cwd=cwd,
        env=build_subprocess_env(config),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Task preparation failed "
            f"(exit {proc.returncode}): {(proc.stderr or proc.stdout)[:1000]}"
        )
