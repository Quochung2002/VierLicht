"""Failure classification and repair for experiments."""

from __future__ import annotations

import logging
from pathlib import Path

from anchorbreak.code_editor import validate_and_apply_edit
from anchorbreak.config import AppConfig
from anchorbreak.experiment_runner import truncate_log
from anchorbreak.llm_client import LLMClient
from anchorbreak.prompt_loader import load_prompt
from anchorbreak.schemas import CodeEdit, ContractValidationResult, ExperimentPlan, ExperimentResult, Hypothesis, SubprocessResult
from anchorbreak.task_runtime import code_edit_max_tokens, repair_prompt_name

logger = logging.getLogger(__name__)

NON_REPAIRABLE = {
    "protected_file_violation",
    "path_traversal",
    "unsafe_command",
    "evaluation_modification",
    "forbidden_file_reference",
    "input_mutation",
    "non_deterministic",
}

CONTRACT_REPAIRABLE = {
    "missing_predict",
    "wrong_signature",
    "invalid_return_type",
    "boolean_return",
    "nan_return",
    "infinite_return",
    "runtime_exception",
    "import_error",
    "missing_method_file",
}


def classify_failure(
    return_code: int | None,
    timed_out: bool,
    stdout: str,
    stderr: str,
    safety_rejected: bool = False,
    patch_failed: bool = False,
    syntax_failed: bool = False,
    invalid_metric: bool = False,
) -> str:
    """Classify an experiment failure into a category."""
    if safety_rejected:
        return "protected_file_violation" if "protected" in stderr.lower() else "unsafe_command"
    if patch_failed:
        return "patch_application_failure"
    if syntax_failed:
        return "syntax_error"
    if timed_out:
        return "timeout"

    combined = f"{stdout}\n{stderr}".lower()
    if return_code not in (None, 0):
        if "modulenotfounderror" in combined or "no module named" in combined:
            return "import_error"
        if "memoryerror" in combined or "out of memory" in combined:
            return "out_of_memory"
        if "syntaxerror" in combined:
            return "syntax_error"
        return "runtime_error"
    if invalid_metric:
        return "invalid_metric"
    if "syntaxerror" in combined:
        return "syntax_error"
    return "unknown_failure"


def is_repairable(error_type: str) -> bool:
    """Return True if the failure type may be repaired."""
    return error_type not in NON_REPAIRABLE


def is_contract_repairable(error_type: str | None) -> bool:
    """Return True if a contract validation failure may be repaired."""
    return error_type in CONTRACT_REPAIRABLE


def attempt_repair(
    llm: LLMClient,
    config: AppConfig,
    hypothesis: Hypothesis,
    plan: ExperimentPlan,
    original_edit: CodeEdit,
    proc_result: SubprocessResult,
    workspace: Path,
    relevant_code: str,
    *,
    invalid_metric: bool = False,
) -> tuple[CodeEdit | None, str | None]:
    """Request and apply a minimal repair patch after evaluation failure."""
    error_type = classify_failure(
        proc_result.return_code,
        proc_result.timed_out,
        proc_result.stdout,
        proc_result.stderr,
        invalid_metric=invalid_metric,
    )
    if not is_repairable(error_type):
        return None, "Failure is not repairable"

    error_message = truncate_log(proc_result.stderr, max_chars=4000)
    if not error_message.strip():
        error_message = truncate_log(proc_result.stdout, max_chars=2000)
    if not error_message.strip():
        error_message = error_type

    return attempt_edit_repair(
        llm,
        config,
        hypothesis,
        plan,
        original_edit,
        error_type,
        error_message,
        workspace,
        relevant_code,
    )


def attempt_contract_repair(
    llm: LLMClient,
    config: AppConfig,
    hypothesis: Hypothesis,
    plan: ExperimentPlan,
    original_edit: CodeEdit,
    contract: ContractValidationResult,
    workspace: Path,
    relevant_code: str,
) -> tuple[CodeEdit | None, str | None]:
    """Request and apply a minimal repair patch for a contract failure."""
    if not is_contract_repairable(contract.error_type):
        return None, "Contract failure is not repairable"

    system_prompt = load_prompt(config.project_root, "diagnose_failure")  # type: ignore[arg-type]
    user_prompt = _build_contract_repair_prompt(
        hypothesis,
        plan,
        original_edit,
        contract,
        relevant_code,
        config,
    )

    try:
        repair_edit = llm.generate_structured(
            system_prompt,
            user_prompt,
            CodeEdit,
            metadata={"purpose": "repair", "experiment_id": plan.experiment_id},
        )
    except Exception as exc:
        logger.error("Contract repair generation failed: %s", exc)
        return None, str(exc)

    safety, apply_result, validation = validate_and_apply_edit(
        workspace,
        repair_edit,
        config.task.editable_paths,
        config.task.protected_paths,
        config.experiment.max_patch_files,
        config.experiment.max_patch_lines,
    )
    if not safety.valid:
        return None, "; ".join(safety.reasons)
    if not apply_result.success:
        return None, apply_result.error_message
    if validation and not validation.success:
        return None, validation.error_message

    return repair_edit, None


def attempt_edit_repair(
    llm: LLMClient,
    config: AppConfig,
    hypothesis: Hypothesis,
    plan: ExperimentPlan,
    original_edit: CodeEdit,
    error_type: str,
    error_message: str | None,
    workspace: Path,
    relevant_code: str,
) -> tuple[CodeEdit | None, str | None]:
    """Request and apply a repair patch after patch-apply or syntax validation failure."""
    if not is_repairable(error_type):
        return None, "Failure is not repairable"

    system_prompt = load_prompt(config.project_root, repair_prompt_name(config))  # type: ignore[arg-type]
    user_prompt = _build_edit_repair_prompt(
        hypothesis,
        plan,
        original_edit,
        error_type,
        error_message,
        relevant_code,
        config,
    )

    try:
        repair_edit = llm.generate_structured(
            system_prompt,
            user_prompt,
            CodeEdit,
            metadata={
                "purpose": "repair",
                "experiment_id": plan.experiment_id,
                "max_output_tokens": str(code_edit_max_tokens(config)),
            },
        )
    except Exception as exc:
        logger.error("Edit repair generation failed: %s", exc)
        return None, str(exc)

    safety, apply_result, validation = validate_and_apply_edit(
        workspace,
        repair_edit,
        config.task.editable_paths,
        config.task.protected_paths,
        config.experiment.max_patch_files,
        config.experiment.max_patch_lines,
    )
    if not safety.valid:
        return None, "; ".join(safety.reasons)
    if not apply_result.success:
        return None, apply_result.error_message
    if validation and not validation.success:
        return None, validation.error_message

    return repair_edit, None


def _build_edit_repair_prompt(
    hypothesis: Hypothesis,
    plan: ExperimentPlan,
    original_edit: CodeEdit,
    error_type: str,
    error_message: str | None,
    relevant_code: str,
    config: AppConfig,
) -> str:
    failure_line = error_message or error_type
    return (
        "The workspace has been reset to the parent experiment state.\n"
        "The current source below is authoritative.\n"
        "Write a NEW unified diff against this source only.\n"
        "Do not reuse hunk line numbers or context lines from the failed patch.\n\n"
        f"Hypothesis: {hypothesis.model_dump_json()}\n\n"
        f"Plan: {plan.model_dump_json()}\n\n"
        f"Previous patch attempt (for intent only, not for hunk context):\n"
        f"{original_edit.patch}\n\n"
        f"Failure type: {error_type}\n"
        f"Failure message: {failure_line}\n\n"
        f"Current source before repair:\n{relevant_code}\n\n"
        f"Editable paths: {config.task.editable_paths}\n"
        f"Protected paths: {config.task.protected_paths}\n"
        f"Files to modify: {plan.files_to_modify}\n"
    )


def _build_contract_repair_prompt(
    hypothesis: Hypothesis,
    plan: ExperimentPlan,
    original_edit: CodeEdit,
    contract: ContractValidationResult,
    relevant_code: str,
    config: AppConfig,
) -> str:
    contract_line = contract.error_message or contract.error_type or "unknown contract failure"
    return (
        f"Hypothesis: {hypothesis.model_dump_json()}\n\n"
        f"Plan: {plan.model_dump_json()}\n\n"
        f"Original patch:\n{original_edit.patch}\n\n"
        f"Contract error: {contract_line}\n"
        f"Contract error type: {contract.error_type}\n\n"
        f"Relevant code:\n{relevant_code}\n\n"
        f"Editable paths: {config.task.editable_paths}\n"
        f"Protected paths: {config.task.protected_paths}\n"
    )


def _build_repair_prompt(
    hypothesis: Hypothesis,
    plan: ExperimentPlan,
    original_edit: CodeEdit,
    proc_result: SubprocessResult,
    relevant_code: str,
    config: AppConfig,
) -> str:
    return (
        f"Hypothesis: {hypothesis.model_dump_json()}\n\n"
        f"Plan: {plan.model_dump_json()}\n\n"
        f"Original patch:\n{original_edit.patch}\n\n"
        f"Command: {' '.join(plan.command)}\n"
        f"Return code: {proc_result.return_code}\n"
        f"Stdout:\n{truncate_log(proc_result.stdout)}\n\n"
        f"Stderr:\n{truncate_log(proc_result.stderr)}\n\n"
        f"Relevant code:\n{relevant_code}\n\n"
        f"Editable paths: {config.task.editable_paths}\n"
        f"Protected paths: {config.task.protected_paths}\n"
    )
