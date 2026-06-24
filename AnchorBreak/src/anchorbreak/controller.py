"""Greedy baseline agent controller."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from anchorbreak.anchor_detector import compute_anchor_metrics
from anchorbreak.code_editor import validate_and_apply_edit
from anchorbreak.config import AppConfig
from anchorbreak.critic import propose_counter_hypothesis
from anchorbreak.evidence_ledger import EvidenceLedger
from anchorbreak.experiment_runner import run_command
from anchorbreak.experiment_selector import (
    choose_parent_experiment_id,
    select_next_hypothesis,
)
from anchorbreak.failure_recovery import (
    attempt_contract_repair,
    attempt_edit_repair,
    attempt_repair,
    classify_failure,
    is_contract_repairable,
    is_repairable,
)
from anchorbreak.hypothesis_generator import (
    generate_baseline_hypothesis,
    generate_diverse_hypotheses,
    generate_code_edit,
)
from anchorbreak.llm_client import LLMClient, create_llm_client
from anchorbreak.method_contract import validate_method_contract
from anchorbreak.metric_parser import parse_metric
from anchorbreak.metrics import absolute_improvement, is_better
from anchorbreak.reporting import generate_report
from anchorbreak.run_context import compute_task_repo_hash, init_run_dir, write_run_metadata
from anchorbreak.schemas import (
    ExperimentPlan,
    ExperimentResult,
    Hypothesis,
    RunSummary,
    TaskSummary,
    WorkspaceMetadata,
)
from anchorbreak.task_inspector import inspect_task
from anchorbreak.task_runtime import (
    build_subprocess_env,
    code_context_paths,
    ensure_task_prepared,
    files_to_modify,
    hash_paths,
    passed_contract,
    read_workspace_code,
    reject_mock_llm_for_task,
    resolve_run_command,
    should_validate_method_contract,
)
from anchorbreak.workspace import WorkspaceManager

logger = logging.getLogger(__name__)


@dataclass
class WorkspaceState:
    """Tracks a retained experiment workspace."""

    experiment_id: str
    workspace_path: Path
    metric_value: float


@dataclass
class BaselineController:
    """Greedy baseline research agent."""

    config: AppConfig
    llm: LLMClient
    run_dir: Path
    run_id: str
    workspace_states: dict[str, WorkspaceState] = field(default_factory=dict)
    best_state: WorkspaceState | None = None

    def run(self) -> RunSummary:
        """Execute the full greedy baseline workflow."""
        ensure_task_prepared(self.config)
        ledger = EvidenceLedger(self.run_dir)
        ws_manager = WorkspaceManager(
            self.config.task.repository_path,
            self.run_dir,
            save_workspaces=self.config.logging.save_workspaces,
        )

        task_summary = inspect_task(self.config)
        (self.run_dir / "task_summary.json").write_text(
            task_summary.model_dump_json(indent=2), encoding="utf-8"
        )
        repo_hash = compute_task_repo_hash(self.config)
        write_run_metadata(self.run_dir, self.config, repo_hash, self.run_id)

        baseline_workspace = ws_manager.create_baseline_workspace()
        baseline_result = self._run_baseline_evaluation(
            ledger, ws_manager, baseline_workspace, task_summary
        )
        if baseline_result.metric_value is None:
            raise RuntimeError("Starter baseline failed; cannot continue agent loop")

        baseline_metric = baseline_result.metric_value
        self.best_state = WorkspaceState(
            experiment_id="baseline",
            workspace_path=baseline_workspace,
            metric_value=baseline_metric,
        )
        self.workspace_states["baseline"] = self.best_state

        experiments_completed = 0
        for exp_index in range(self.config.experiment.budget):
            exp_id = f"exp_{exp_index + 1:03d}"
            remaining = self.config.experiment.budget - exp_index

            hypothesis = generate_baseline_hypothesis(
                self.llm,
                self.config,
                task_summary,
                self.best_state.workspace_path,
                ledger.get_all_experiments(),
                exp_index,
                self.best_state.experiment_id,
                remaining,
            )
            ledger.add_hypothesis(hypothesis)

            plan = ExperimentPlan(
                experiment_id=exp_id,
                hypothesis_id=hypothesis.hypothesis_id,
                family=hypothesis.family,
                objective=hypothesis.title,
                files_to_modify=files_to_modify(self.config),
                expected_changes=[hypothesis.proposed_change],
                command=resolve_run_command(self.config),
                timeout_seconds=self.config.experiment.timeout_seconds,
            )

            parent_id = self.best_state.experiment_id
            parent_workspace = self.best_state.workspace_path
            exp_workspace = ws_manager.create_experiment_workspace(parent_workspace, exp_id)
            exp_dir = self.run_dir / "experiments" / exp_id
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "hypothesis.json").write_text(hypothesis.model_dump_json(indent=2), encoding="utf-8")
            (exp_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

            ws_manager.write_workspace_metadata(
                exp_workspace,
                WorkspaceMetadata(
                    workspace_path=str(exp_workspace),
                    parent_path=str(parent_workspace),
                    source_repo=str(self.config.task.repository_path),
                    hash_before=ws_manager.compute_dir_hash(exp_workspace, hash_paths(self.config)),
                ),
                exp_dir,
            )

            result = self._execute_experiment(
                ledger=ledger,
                ws_manager=ws_manager,
                task_summary=task_summary,
                hypothesis=hypothesis,
                plan=plan,
                workspace=exp_workspace,
                exp_dir=exp_dir,
                exp_index=exp_index,
                parent_experiment_id=parent_id,
                baseline_metric=baseline_metric,
            )

            if result.status == "completed" and result.metric_value is not None:
                experiments_completed += 1
                if result.decision == "retain":
                    self.workspace_states[exp_id] = WorkspaceState(
                        experiment_id=exp_id,
                        workspace_path=exp_workspace,
                        metric_value=result.metric_value,
                    )
                    if is_better(
                        result.metric_value,
                        self.best_state.metric_value,
                        self.config.metric.direction,
                    ):
                        self.best_state = self.workspace_states[exp_id]
                else:
                    ws_manager.cleanup(exp_workspace)
            else:
                ws_manager.cleanup(exp_workspace)

            logger.info(
                "Experiment %s finished: status=%s metric=%s decision=%s",
                exp_id,
                result.status,
                result.metric_value,
                result.decision,
            )

        if self.best_state:
            ws_manager.snapshot_best_method(self.best_state.workspace_path)

        return generate_report(self.run_dir)

    def _run_baseline_evaluation(
        self,
        ledger: EvidenceLedger,
        ws_manager: WorkspaceManager,
        workspace: Path,
        task_summary: TaskSummary,
    ) -> ExperimentResult:
        exp_dir = self.run_dir / "experiments" / "baseline"
        exp_dir.mkdir(parents=True, exist_ok=True)

        proc = run_command(
            resolve_run_command(self.config),
            workspace,
            self.config.experiment.timeout_seconds,
            exp_dir,
            env=build_subprocess_env(self.config),
        )
        parse_result = parse_metric(
            self.config.metric, workspace, proc.stdout, proc.stderr
        )
        status, error_type, error_message = self._resolve_status(proc, parse_result)

        result = ExperimentResult(
            experiment_id="baseline",
            condition=self.config.condition,  # type: ignore[arg-type]
            hypothesis_id="starter_baseline",
            family="baseline",
            status=status,
            metric_name=self.config.metric.name,
            metric_value=parse_result.value,
            baseline_metric=parse_result.value,
            improvement=0.0 if parse_result.value is not None else None,
            runtime_seconds=proc.runtime_seconds,
            return_code=proc.return_code,
            stdout_path=proc.stdout_path,
            stderr_path=proc.stderr_path,
            error_type=error_type,
            error_message=error_message,
            decision="retain" if status == "completed" else "reject",
            created_at=datetime.now(timezone.utc),
        )
        (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        ledger.record_experiment(result)
        return result

    def _execute_experiment(
        self,
        ledger: EvidenceLedger,
        ws_manager: WorkspaceManager,
        task_summary: TaskSummary,
        hypothesis: Hypothesis,
        plan: ExperimentPlan,
        workspace: Path,
        exp_dir: Path,
        exp_index: int,
        parent_experiment_id: str,
        baseline_metric: float,
    ) -> ExperimentResult:
        ledger.start_experiment(plan, self.config.condition, self.config.metric.name)

        code_edit = generate_code_edit(
            self.llm,
            self.config,
            task_summary,
            hypothesis,
            workspace,
            exp_index,
            plan.experiment_id,
        )
        (exp_dir / "patch.diff").write_text(code_edit.patch, encoding="utf-8")

        safety, apply_result, validation = validate_and_apply_edit(
            workspace,
            code_edit,
            self.config.task.editable_paths,
            self.config.task.protected_paths,
            self.config.experiment.max_patch_files,
            self.config.experiment.max_patch_lines,
        )

        repairs_attempted = 0
        current_edit = code_edit

        if not safety.valid:
            result = self._make_result(
                plan, parent_experiment_id, baseline_metric,
                status="rejected_by_safety",
                error_type="protected_file_violation" if any(
                    "protected" in r for r in safety.reasons
                ) else "unsafe_command",
                error_message="; ".join(safety.reasons),
                decision="reject",
                patch_path=str(exp_dir / "patch.diff"),
            )
            ledger.fail_experiment(result)
            (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
            return result

        parent_workspace = self.workspace_states[parent_experiment_id].workspace_path
        context_paths = code_context_paths(self.config, task_summary)

        while not apply_result.success or (validation and not validation.success):
            error_type = "patch_application_failure"
            error_message = apply_result.error_message or (
                validation.error_message if validation else "Patch failed"
            )
            if validation and not validation.success:
                error_type = "syntax_error"

            if (
                not is_repairable(error_type)
                or repairs_attempted >= self.config.experiment.max_failure_retries
            ):
                result = self._make_result(
                    plan, parent_experiment_id, baseline_metric,
                    status="failed",
                    error_type=error_type,
                    error_message=error_message,
                    decision="reject",
                    patch_path=str(exp_dir / "patch.diff"),
                )
                ledger.fail_experiment(result)
                (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
                return result

            repairs_attempted += 1
            ws_manager.reset_from_parent(workspace, parent_workspace)
            relevant_code = read_workspace_code(workspace, context_paths)
            repair_edit, repair_error = attempt_edit_repair(
                self.llm,
                self.config,
                hypothesis,
                plan,
                current_edit,
                error_type,
                error_message,
                workspace,
                relevant_code,
            )
            if repair_edit and not repair_error:
                repair_path = exp_dir / f"repair_patch_{repairs_attempted}.diff"
                repair_path.write_text(repair_edit.patch, encoding="utf-8")
                current_edit = repair_edit
                self._record_repair_attempt(
                    ledger,
                    plan,
                    parent_experiment_id,
                    baseline_metric,
                    repairs_attempted,
                    status="completed",
                    patch_path=str(repair_path),
                )
                safety, apply_result, validation = validate_and_apply_edit(
                    workspace,
                    repair_edit,
                    self.config.task.editable_paths,
                    self.config.task.protected_paths,
                    self.config.experiment.max_patch_files,
                    self.config.experiment.max_patch_lines,
                )
                if not safety.valid:
                    result = self._make_result(
                        plan, parent_experiment_id, baseline_metric,
                        status="rejected_by_safety",
                        error_type="unsafe_command",
                        error_message="; ".join(safety.reasons),
                        decision="reject",
                        patch_path=str(repair_path),
                    )
                    ledger.fail_experiment(result)
                    (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
                    return result
                continue

            self._record_repair_attempt(
                ledger,
                plan,
                parent_experiment_id,
                baseline_metric,
                repairs_attempted,
                status="failed",
                error_type=error_type,
                error_message=repair_error or error_message,
                patch_path=str(exp_dir / "patch.diff"),
            )
            error_message = repair_error or error_message
            if repair_error and "context mismatch" in (repair_error or "").lower():
                error_type = "patch_application_failure"
            continue

        contract = passed_contract()
        if should_validate_method_contract(self.config):
            contract = validate_method_contract(workspace)
            while not contract.passed:
                if (
                    not is_contract_repairable(contract.error_type)
                    or repairs_attempted >= self.config.experiment.max_failure_retries
                ):
                    result = self._make_result(
                        plan,
                        parent_experiment_id,
                        baseline_metric,
                        status="invalid",
                        metric_value=None,
                        error_type=contract.error_type or "contract_violation",
                        error_message=contract.error_message,
                        decision="reject",
                        patch_path=str(exp_dir / "patch.diff"),
                    )
                    ledger.fail_experiment(result)
                    (exp_dir / "result.json").write_text(
                        result.model_dump_json(indent=2), encoding="utf-8"
                    )
                    return result

                repairs_attempted += 1
                relevant_code = read_workspace_code(workspace, context_paths)
                repair_edit, repair_error = attempt_contract_repair(
                    self.llm,
                    self.config,
                    hypothesis,
                    plan,
                    current_edit,
                    contract,
                    workspace,
                    relevant_code,
                )
                if repair_edit and not repair_error:
                    repair_path = exp_dir / "repair_patch.diff"
                    repair_path.write_text(repair_edit.patch, encoding="utf-8")
                    current_edit = repair_edit
                    self._record_repair_attempt(
                        ledger,
                        plan,
                        parent_experiment_id,
                        baseline_metric,
                        repairs_attempted,
                        status="completed",
                        patch_path=str(repair_path),
                    )
                else:
                    self._record_repair_attempt(
                        ledger,
                        plan,
                        parent_experiment_id,
                        baseline_metric,
                        repairs_attempted,
                        status="failed",
                        error_type=contract.error_type or "contract_violation",
                        error_message=repair_error or contract.error_message,
                        patch_path=str(exp_dir / "patch.diff"),
                    )
                    result = self._make_result(
                        plan,
                        parent_experiment_id,
                        baseline_metric,
                        status="invalid",
                        metric_value=None,
                        error_type=contract.error_type or "contract_violation",
                        error_message=repair_error or contract.error_message,
                        decision="reject",
                        patch_path=str(exp_dir / "patch.diff"),
                    )
                    ledger.fail_experiment(result)
                    (exp_dir / "result.json").write_text(
                        result.model_dump_json(indent=2), encoding="utf-8"
                    )
                    return result
                contract = validate_method_contract(workspace)

        proc = run_command(
            plan.command,
            workspace,
            plan.timeout_seconds,
            exp_dir,
            env=build_subprocess_env(self.config),
        )
        parse_result = parse_metric(
            self.config.metric, workspace, proc.stdout, proc.stderr
        )

        if proc.return_code != 0 or proc.timed_out or parse_result.status != "ok":
            error_type = classify_failure(
                proc.return_code,
                proc.timed_out,
                proc.stdout,
                proc.stderr,
                invalid_metric=parse_result.status != "ok",
            )
            while (
                is_repairable(error_type)
                and repairs_attempted < self.config.experiment.max_failure_retries
            ):
                repairs_attempted += 1
                ws_manager.reset_from_parent(workspace, parent_workspace)
                relevant_code = read_workspace_code(workspace, context_paths)
                repair_edit, repair_error = attempt_repair(
                    self.llm,
                    self.config,
                    hypothesis,
                    plan,
                    current_edit,
                    proc,
                    workspace,
                    relevant_code,
                    invalid_metric=parse_result.status != "ok",
                )
                if repair_edit and not repair_error:
                    repair_path = exp_dir / f"repair_patch_{repairs_attempted}.diff"
                    repair_path.write_text(repair_edit.patch, encoding="utf-8")
                    current_edit = repair_edit
                    self._record_repair_attempt(
                        ledger,
                        plan,
                        parent_experiment_id,
                        baseline_metric,
                        repairs_attempted,
                        status="completed",
                        patch_path=str(repair_path),
                    )
                    proc = run_command(
                        plan.command,
                        workspace,
                        plan.timeout_seconds,
                        exp_dir,
                        env=build_subprocess_env(self.config),
                    )
                    parse_result = parse_metric(
                        self.config.metric, workspace, proc.stdout, proc.stderr
                    )
                    if (
                        proc.return_code == 0
                        and not proc.timed_out
                        and parse_result.status == "ok"
                    ):
                        break
                    error_type = classify_failure(
                        proc.return_code,
                        proc.timed_out,
                        proc.stdout,
                        proc.stderr,
                        invalid_metric=parse_result.status != "ok",
                    )
                    continue

                self._record_repair_attempt(
                    ledger,
                    plan,
                    parent_experiment_id,
                    baseline_metric,
                    repairs_attempted,
                    status="failed",
                    error_type=error_type,
                    error_message=repair_error or proc.stderr[:500],
                    patch_path=str(exp_dir / "patch.diff"),
                )
                if not is_repairable(error_type):
                    break
                continue

            if proc.return_code != 0 or proc.timed_out or parse_result.status != "ok":
                error_type = classify_failure(
                    proc.return_code,
                    proc.timed_out,
                    proc.stdout,
                    proc.stderr,
                    invalid_metric=parse_result.status != "ok",
                )
                result = self._make_result(
                    plan, parent_experiment_id, baseline_metric,
                    status="timed_out" if proc.timed_out else (
                        "invalid" if parse_result.status != "ok" else "failed"
                    ),
                    metric_value=None,
                    runtime_seconds=proc.runtime_seconds,
                    return_code=proc.return_code,
                    stdout_path=proc.stdout_path,
                    stderr_path=proc.stderr_path,
                    error_type=error_type,
                    error_message=parse_result.status if parse_result.status != "ok" else proc.stderr[:500],
                    decision="reject",
                    patch_path=str(exp_dir / "patch.diff"),
                )
                ledger.fail_experiment(result)
                (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
                return result

        metric_value = parse_result.value
        if metric_value is not None and not contract.passed:
            result = self._make_result(
                plan,
                parent_experiment_id,
                baseline_metric,
                status="invalid",
                metric_value=None,
                runtime_seconds=proc.runtime_seconds,
                return_code=proc.return_code,
                stdout_path=proc.stdout_path,
                stderr_path=proc.stderr_path,
                error_type=contract.error_type or "contract_violation",
                error_message=contract.error_message,
                decision="reject",
                patch_path=str(exp_dir / "patch.diff"),
            )
            ledger.fail_experiment(result)
            (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
            return result

        improvement = (
            absolute_improvement(metric_value, baseline_metric, self.config.metric.direction)
            if metric_value is not None
            else None
        )
        best_metric = self.best_state.metric_value if self.best_state else baseline_metric
        decision = "retain"
        if metric_value is not None and not is_better(
            metric_value, best_metric, self.config.metric.direction
        ):
            decision = "reject"

        result = self._make_result(
            plan, parent_experiment_id, baseline_metric,
            status="completed",
            metric_value=metric_value,
            improvement=improvement,
            runtime_seconds=proc.runtime_seconds,
            return_code=proc.return_code,
            stdout_path=proc.stdout_path,
            stderr_path=proc.stderr_path,
            decision=decision,
            patch_path=str(exp_dir / "patch.diff"),
        )
        ledger.complete_experiment(result)
        (exp_dir / "result.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")

        ws_manager.write_workspace_metadata(
            workspace,
            WorkspaceMetadata(
                workspace_path=str(workspace),
                parent_path=str(self.workspace_states[parent_experiment_id].workspace_path),
                source_repo=str(self.config.task.repository_path),
                hash_after=ws_manager.compute_dir_hash(workspace, hash_paths(self.config)),
            ),
            exp_dir,
        )
        return result

    def _resolve_status(self, proc, parse_result) -> tuple[str, str | None, str | None]:
        if proc.timed_out:
            return "timed_out", "timeout", "Command timed out"
        if parse_result.status != "ok":
            return "invalid", "invalid_metric", parse_result.status
        if proc.return_code != 0:
            return "failed", classify_failure(
                proc.return_code, False, proc.stdout, proc.stderr
            ), proc.stderr[:500]
        return "completed", None, None

    def _record_repair_attempt(
        self,
        ledger: EvidenceLedger,
        plan: ExperimentPlan,
        parent_experiment_id: str,
        baseline_metric: float,
        repair_number: int,
        *,
        status: str,
        metric_value: float | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        patch_path: str | None = None,
    ) -> ExperimentResult:
        """Record a separate repair attempt linked to the original experiment."""
        repair_id = f"{plan.experiment_id}_repair_{repair_number}"
        result = ExperimentResult(
            experiment_id=repair_id,
            condition=self.config.condition,  # type: ignore[arg-type]
            hypothesis_id=plan.hypothesis_id,
            family=plan.family,
            status=status,  # type: ignore[arg-type]
            metric_name=self.config.metric.name,
            metric_value=metric_value,
            baseline_metric=baseline_metric,
            parent_experiment_id=parent_experiment_id,
            repair_of_experiment_id=plan.experiment_id,
            error_type=error_type,
            error_message=error_message,
            patch_path=patch_path,
            decision="undecided",
            created_at=datetime.now(timezone.utc),
        )
        ledger.record_experiment(result)
        return result

    def _make_result(
        self,
        plan: ExperimentPlan,
        parent_experiment_id: str,
        baseline_metric: float,
        *,
        status: str,
        metric_value: float | None = None,
        improvement: float | None = None,
        runtime_seconds: float = 0.0,
        return_code: int | None = None,
        stdout_path: str | None = None,
        stderr_path: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        decision: str = "undecided",
        patch_path: str | None = None,
        repair_of_experiment_id: str | None = None,
    ) -> ExperimentResult:
        return ExperimentResult(
            experiment_id=plan.experiment_id,
            condition=self.config.condition,  # type: ignore[arg-type]
            hypothesis_id=plan.hypothesis_id,
            family=plan.family,
            status=status,  # type: ignore[arg-type]
            metric_name=self.config.metric.name,
            metric_value=metric_value,
            baseline_metric=baseline_metric,
            improvement=improvement,
            runtime_seconds=runtime_seconds,
            return_code=return_code,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            patch_path=patch_path,
            error_type=error_type,
            error_message=error_message,
            decision=decision,  # type: ignore[arg-type]
            parent_experiment_id=parent_experiment_id,
            repair_of_experiment_id=repair_of_experiment_id,
            created_at=datetime.now(timezone.utc),
        )


def run_baseline_agent(
    config: AppConfig,
    *,
    use_mock_llm: bool = False,
) -> tuple[RunSummary, Path]:
    """Run the greedy baseline agent and return summary plus run directory."""
    reject_mock_llm_for_task(config, use_mock_llm)
    run_dir, run_id = init_run_dir(config)
    llm = create_llm_client(
        config.llm,
        run_dir,
        use_mock=use_mock_llm,
        save_prompts=config.logging.save_prompts,
        save_responses=config.logging.save_responses,
    )
    controller = BaselineController(
        config=config,
        llm=llm,
        run_dir=run_dir,
        run_id=run_id,
    )
    summary = controller.run()
    return summary, run_dir


@dataclass
class AnchorBreakController(BaselineController):
    """AnchorBreak agent with diversity-aware selection and counter-hypotheses."""

    candidate_pool: list[Hypothesis] = field(default_factory=list)
    counter_hypotheses_used: int = 0

    def run(self) -> RunSummary:
        """Execute the AnchorBreak research workflow."""
        ensure_task_prepared(self.config)
        ledger = EvidenceLedger(self.run_dir)
        ws_manager = WorkspaceManager(
            self.config.task.repository_path,
            self.run_dir,
            save_workspaces=self.config.logging.save_workspaces,
        )

        task_summary = inspect_task(self.config)
        (self.run_dir / "task_summary.json").write_text(
            task_summary.model_dump_json(indent=2), encoding="utf-8"
        )
        repo_hash = compute_task_repo_hash(self.config)
        write_run_metadata(self.run_dir, self.config, repo_hash, self.run_id)

        baseline_workspace = ws_manager.create_baseline_workspace()
        baseline_result = self._run_baseline_evaluation(
            ledger, ws_manager, baseline_workspace, task_summary
        )
        if baseline_result.metric_value is None:
            raise RuntimeError("Starter baseline failed; cannot continue agent loop")

        baseline_metric = baseline_result.metric_value
        self.best_state = WorkspaceState(
            experiment_id="baseline",
            workspace_path=baseline_workspace,
            metric_value=baseline_metric,
        )
        self.workspace_states["baseline"] = self.best_state

        initial_count = self.config.agent.initial_hypothesis_count
        self.candidate_pool = generate_diverse_hypotheses(
            self.llm,
            self.config,
            task_summary,
            baseline_workspace,
            initial_count,
        )
        for hypothesis in self.candidate_pool:
            ledger.add_hypothesis(hypothesis)

        anchor_metrics_path = self.run_dir / "anchor_metrics.jsonl"

        for exp_index in range(self.config.experiment.budget):
            exp_id = f"exp_{exp_index + 1:03d}"
            remaining = self.config.experiment.budget - exp_index
            experiments = ledger.get_all_experiments()
            family_counts = ledger.get_family_distribution()
            completed_count = len(ledger.get_completed_experiments())

            anchor = compute_anchor_metrics(
                experiments,
                self.config.agent,
                metric_direction=self.config.metric.direction,
                counter_hypotheses_used=self.counter_hypotheses_used,
                remaining_budget=remaining,
            )
            self._log_anchor_metrics(anchor_metrics_path, exp_id, anchor)

            if anchor.counter_hypothesis_required:
                counter = propose_counter_hypothesis(
                    self.llm,
                    self.config,
                    task_summary,
                    experiments,
                    anchor.dominant_family,
                    remaining,
                    exp_index,
                )
                ledger.add_hypothesis(counter)
                self.candidate_pool.insert(0, counter)
                self.counter_hypotheses_used += 1
                logger.info(
                    "Counter-hypothesis triggered: %s (reasons: %s)",
                    counter.hypothesis_id,
                    anchor.trigger_reasons,
                )

            if not self.candidate_pool:
                refill = generate_baseline_hypothesis(
                    self.llm,
                    self.config,
                    task_summary,
                    self.best_state.workspace_path,
                    experiments,
                    exp_index,
                    self.best_state.experiment_id,
                    remaining,
                )
                ledger.add_hypothesis(refill)
                self.candidate_pool.append(refill)

            hypothesis = select_next_hypothesis(
                self.candidate_pool,
                family_counts,
                completed_count,
            )
            if hypothesis is None:
                raise RuntimeError("No hypothesis available for selection")
            self.candidate_pool = [
                h for h in self.candidate_pool if h.hypothesis_id != hypothesis.hypothesis_id
            ]

            tested_families = set(ledger.get_family_distribution().keys())
            parent_id = choose_parent_experiment_id(
                hypothesis,
                self.best_state.experiment_id,
                tested_families,
            )
            parent_workspace = self.workspace_states[parent_id].workspace_path

            plan = ExperimentPlan(
                experiment_id=exp_id,
                hypothesis_id=hypothesis.hypothesis_id,
                family=hypothesis.family,
                objective=hypothesis.title,
                files_to_modify=files_to_modify(self.config),
                expected_changes=[hypothesis.proposed_change],
                command=resolve_run_command(self.config),
                timeout_seconds=self.config.experiment.timeout_seconds,
            )

            exp_workspace = ws_manager.create_experiment_workspace(parent_workspace, exp_id)
            exp_dir = self.run_dir / "experiments" / exp_id
            exp_dir.mkdir(parents=True, exist_ok=True)
            (exp_dir / "hypothesis.json").write_text(
                hypothesis.model_dump_json(indent=2), encoding="utf-8"
            )
            (exp_dir / "plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")

            ws_manager.write_workspace_metadata(
                exp_workspace,
                WorkspaceMetadata(
                    workspace_path=str(exp_workspace),
                    parent_path=str(parent_workspace),
                    source_repo=str(self.config.task.repository_path),
                    hash_before=ws_manager.compute_dir_hash(exp_workspace, hash_paths(self.config)),
                ),
                exp_dir,
            )

            result = self._execute_experiment(
                ledger=ledger,
                ws_manager=ws_manager,
                task_summary=task_summary,
                hypothesis=hypothesis,
                plan=plan,
                workspace=exp_workspace,
                exp_dir=exp_dir,
                exp_index=exp_index,
                parent_experiment_id=parent_id,
                baseline_metric=baseline_metric,
            )

            if result.status == "completed" and result.metric_value is not None:
                if result.decision == "retain":
                    self.workspace_states[exp_id] = WorkspaceState(
                        experiment_id=exp_id,
                        workspace_path=exp_workspace,
                        metric_value=result.metric_value,
                    )
                    if is_better(
                        result.metric_value,
                        self.best_state.metric_value,
                        self.config.metric.direction,
                    ):
                        self.best_state = self.workspace_states[exp_id]
                else:
                    ws_manager.cleanup(exp_workspace)
            else:
                ws_manager.cleanup(exp_workspace)

            logger.info(
                "Experiment %s finished: status=%s metric=%s decision=%s family=%s counter=%s",
                exp_id,
                result.status,
                result.metric_value,
                result.decision,
                hypothesis.family,
                hypothesis.is_counter_hypothesis,
            )

        if self.best_state:
            ws_manager.snapshot_best_method(self.best_state.workspace_path)

        return generate_report(self.run_dir)

    def _log_anchor_metrics(self, path: Path, experiment_id: str, anchor) -> None:
        record = anchor.model_dump(mode="json")
        record["experiment_id"] = experiment_id
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")


def run_anchorbreak_agent(
    config: AppConfig,
    *,
    use_mock_llm: bool = False,
) -> tuple[RunSummary, Path]:
    """Run the AnchorBreak agent and return summary plus run directory."""
    reject_mock_llm_for_task(config, use_mock_llm)
    run_dir, run_id = init_run_dir(config)
    llm = create_llm_client(
        config.llm,
        run_dir,
        use_mock=use_mock_llm,
        save_prompts=config.logging.save_prompts,
        save_responses=config.logging.save_responses,
    )
    controller = AnchorBreakController(
        config=config,
        llm=llm,
        run_dir=run_dir,
        run_id=run_id,
    )
    summary = controller.run()
    return summary, run_dir
