"""Hypothesis generation for the greedy baseline agent."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from anchorbreak.config import AppConfig
from anchorbreak.llm_client import LLMClient
from anchorbreak.prompt_loader import load_prompt
from anchorbreak.task_runtime import (
    code_context_paths,
    code_edit_max_tokens,
    edit_prompt_name,
    repair_prompt_name,
    read_workspace_code,
)
from anchorbreak.schemas import (
    CodeEdit,
    DiverseHypothesesResponse,
    ExperimentResult,
    Hypothesis,
    TaskSummary,
)

logger = logging.getLogger(__name__)


def _read_workspace_code(workspace: Path, relevant_files: list[str], max_chars: int = 12000) -> str:
    """Read relevant editable code from a workspace."""
    return read_workspace_code(workspace, relevant_files, max_chars=max_chars)


def _format_experiment_history(experiments: list[ExperimentResult]) -> str:
    """Serialize prior experiment results for the prompt."""
    records = []
    for exp in experiments:
        records.append({
            "experiment_id": exp.experiment_id,
            "hypothesis_id": exp.hypothesis_id,
            "family": exp.family,
            "status": exp.status,
            "metric_value": exp.metric_value,
            "improvement": exp.improvement,
            "decision": exp.decision,
            "error_type": exp.error_type,
        })
    return json.dumps(records, indent=2)


_TRIVIAL_LR_PATTERN = re.compile(
    r"learning[_\s-]?rate|lr\s*=|lr:|learning_rate",
    re.IGNORECASE,
)


def validate_hypothesis_set(
    hypotheses: list[Hypothesis],
    min_count: int = 4,
) -> list[Hypothesis]:
    """Validate and deduplicate a batch of diverse hypotheses."""
    if len(hypotheses) < min_count:
        raise ValueError(
            f"Expected at least {min_count} hypotheses, got {len(hypotheses)}"
        )

    seen_titles: set[str] = set()
    seen_changes: set[str] = set()
    seen_lr_only: set[str] = set()
    validated: list[Hypothesis] = []

    for hyp in hypotheses:
        if not hyp.family.strip():
            raise ValueError(f"Hypothesis {hyp.hypothesis_id} has empty family")

        title_key = hyp.title.strip().lower()
        if title_key in seen_titles:
            raise ValueError(f"Duplicate hypothesis title: {hyp.title}")
        seen_titles.add(title_key)

        change_key = hyp.proposed_change.strip().lower()
        if change_key in seen_changes:
            raise ValueError(
                f"Duplicate proposed change for hypothesis {hyp.hypothesis_id}"
            )
        seen_changes.add(change_key)

        if _TRIVIAL_LR_PATTERN.search(hyp.proposed_change):
            lr_family = f"lr:{hyp.family}"
            if lr_family in seen_lr_only:
                raise ValueError(
                    "Trivial learning-rate variation is not a distinct family"
                )
            seen_lr_only.add(lr_family)

        validated.append(hyp)

    families = {h.family for h in validated}
    if len(families) < min(min_count, len(validated)):
        raise ValueError(
            f"Insufficient distinct families: {len(families)} for {len(validated)} hypotheses"
        )

    return validated


def generate_diverse_hypotheses(
    llm: LLMClient,
    config: AppConfig,
    task_summary: TaskSummary,
    baseline_workspace: Path,
    count: int,
) -> list[Hypothesis]:
    """Generate an initial batch of diverse hypotheses."""
    system_prompt = load_prompt(config.project_root, "diverse_hypotheses")  # type: ignore[arg-type]
    code_context = _read_workspace_code(
        baseline_workspace, code_context_paths(config, task_summary)
    )
    user_prompt = (
        f"Task summary:\n{task_summary.model_dump_json(indent=2)}\n\n"
        f"Generate exactly {count} conceptually distinct hypotheses.\n\n"
        f"Starter method code:\n{code_context}\n"
    )

    response = llm.generate_structured(
        system_prompt,
        user_prompt,
        DiverseHypothesesResponse,
        metadata={"purpose": "diverse_hypotheses", "count": str(count)},
    )
    return validate_hypothesis_set(response.hypotheses, min_count=count)


def generate_counter_hypothesis(
    llm: LLMClient,
    config: AppConfig,
    task_summary: TaskSummary,
    experiments: list[ExperimentResult],
    dominant_family: str | None,
    remaining_budget: int,
    experiment_index: int,
) -> Hypothesis:
    """Generate a counter-hypothesis from a different family."""
    system_prompt = load_prompt(config.project_root, "counter_hypothesis")  # type: ignore[arg-type]
    user_prompt = (
        f"Task summary:\n{task_summary.model_dump_json(indent=2)}\n\n"
        f"Dominant family: {dominant_family}\n"
        f"Remaining budget: {remaining_budget}\n\n"
        f"Recent experiments:\n{_format_experiment_history(experiments)}\n\n"
        "Propose one counter-hypothesis from a different family."
    )

    hypothesis = llm.generate_structured(
        system_prompt,
        user_prompt,
        Hypothesis,
        metadata={
            "purpose": "counter_hypothesis",
            "experiment_index": str(experiment_index),
            "dominant_family": dominant_family or "",
        },
    )
    return hypothesis.model_copy(update={"is_counter_hypothesis": True})


def generate_baseline_hypothesis(
    llm: LLMClient,
    config: AppConfig,
    task_summary: TaskSummary,
    best_workspace: Path,
    experiments: list[ExperimentResult],
    experiment_index: int,
    best_experiment_id: str,
    remaining_budget: int,
) -> Hypothesis:
    """Generate one greedy refinement hypothesis."""
    system_prompt = load_prompt(config.project_root, "baseline_hypothesis")  # type: ignore[arg-type]
    code_context = _read_workspace_code(
        best_workspace, code_context_paths(config, task_summary)
    )
    user_prompt = (
        f"Task summary:\n{task_summary.model_dump_json(indent=2)}\n\n"
        f"Current best experiment: {best_experiment_id}\n"
        f"Remaining experiment budget: {remaining_budget}\n\n"
        f"Current best method code:\n{code_context}\n\n"
        f"Previous experiment results:\n{_format_experiment_history(experiments)}\n\n"
        "Propose exactly one next experiment that refines the current best method."
    )

    hypothesis = llm.generate_structured(
        system_prompt,
        user_prompt,
        Hypothesis,
        metadata={
            "purpose": "hypothesis",
            "experiment_index": str(experiment_index),
        },
    )
    return hypothesis


def generate_code_edit(
    llm: LLMClient,
    config: AppConfig,
    task_summary: TaskSummary,
    hypothesis: Hypothesis,
    workspace: Path,
    experiment_index: int,
    experiment_id: str,
) -> CodeEdit:
    """Generate a code patch for a selected hypothesis."""
    system_prompt = load_prompt(config.project_root, edit_prompt_name(config))  # type: ignore[arg-type]
    code_context = _read_workspace_code(
        workspace, code_context_paths(config, task_summary)
    )
    user_prompt = (
        f"Task summary:\n{task_summary.model_dump_json(indent=2)}\n\n"
        f"Hypothesis:\n{hypothesis.model_dump_json(indent=2)}\n\n"
        f"Current code:\n{code_context}\n\n"
        f"Editable paths: {config.task.editable_paths}\n"
        f"Protected paths: {config.task.protected_paths}\n"
        f"Max modified files: {config.experiment.max_patch_files}\n"
        f"Max patch lines: {config.experiment.max_patch_lines}\n"
        f"Execution command: {' '.join(config.task.baseline_command)}\n"
    )

    return llm.generate_structured(
        system_prompt,
        user_prompt,
        CodeEdit,
        metadata={
            "purpose": "code_edit",
            "experiment_index": str(experiment_index),
            "experiment_id": experiment_id,
            "hypothesis_id": hypothesis.hypothesis_id,
            "max_output_tokens": str(code_edit_max_tokens(config)),
        },
    )
