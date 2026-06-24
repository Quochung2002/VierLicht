"""Pydantic schemas for AnchorBreak records."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from anchorbreak.family import normalize_family


class TaskSummary(BaseModel):
    """Summary of an ML benchmark task repository."""

    task_name: str
    task_description: str
    metric_name: str
    metric_direction: Literal["maximize", "minimize"]
    baseline_command: list[str]
    evaluation_command: list[str] | None = None
    editable_paths: list[str]
    protected_paths: list[str]
    constraints: list[str] = Field(default_factory=list)
    discovered_files: list[str] = Field(default_factory=list)
    relevant_files: list[str] = Field(default_factory=list)
    expected_output_description: str | None = None


class Hypothesis(BaseModel):
    """A research hypothesis proposed by the agent."""

    hypothesis_id: str
    title: str
    family: str
    rationale: str
    proposed_change: str
    expected_effect: str
    risks: list[str] = Field(default_factory=list)
    estimated_gain: float = Field(default=0.5, ge=0.0, le=1.0)
    uncertainty_value: float = Field(default=0.5, ge=0.0, le=1.0)
    estimated_cost: float = Field(default=0.5, ge=0.0, le=1.0)
    implementation_risk: float = Field(default=0.5, ge=0.0, le=1.0)
    parent_hypothesis_id: str | None = None
    is_counter_hypothesis: bool = False

    @field_validator("family", mode="before")
    @classmethod
    def normalize_family_label(cls, value: str) -> str:
        return normalize_family(value)


class DiverseHypothesesResponse(BaseModel):
    """Structured response containing multiple diverse hypotheses."""

    hypotheses: list[Hypothesis] = Field(min_length=1)


class ScoredHypothesis(BaseModel):
    """A hypothesis with its selection score."""

    hypothesis: Hypothesis
    selection_score: float
    diversity_bonus: float


class ExperimentPlan(BaseModel):
    """Plan for executing a single experiment."""

    experiment_id: str
    hypothesis_id: str
    family: str
    objective: str
    files_to_modify: list[str]
    expected_changes: list[str]
    command: list[str]
    timeout_seconds: int = Field(gt=0)

    @field_validator("family", mode="before")
    @classmethod
    def normalize_family_label(cls, value: str) -> str:
        return normalize_family(value)


class CodeEdit(BaseModel):
    """A code edit proposed by the LLM."""

    explanation: str
    patch: str
    files_modified: list[str]


class ExperimentResult(BaseModel):
    """Result of a single experiment."""

    experiment_id: str
    condition: Literal["baseline", "anchorbreak"]
    hypothesis_id: str
    family: str
    status: Literal[
        "planned",
        "running",
        "completed",
        "failed",
        "timed_out",
        "invalid",
        "rejected_by_safety",
    ]
    metric_name: str
    metric_value: float | None = None
    baseline_metric: float | None = None
    improvement: float | None = None
    runtime_seconds: float = 0.0
    return_code: int | None = None
    stdout_path: str | None = None
    stderr_path: str | None = None
    patch_path: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    decision: Literal[
        "retain", "reject", "revise", "retry", "combine", "undecided"
    ] = "undecided"
    parent_experiment_id: str | None = None
    repair_of_experiment_id: str | None = None
    created_at: datetime

    @field_validator("family", mode="before")
    @classmethod
    def normalize_family_label(cls, value: str) -> str:
        return normalize_family(value)

    @model_validator(mode="after")
    def validate_repair_lineage(self) -> ExperimentResult:
        """Reject self-referential repair lineage."""
        if (
            self.repair_of_experiment_id is not None
            and self.repair_of_experiment_id == self.experiment_id
        ):
            raise ValueError(
                "experiment_id cannot equal repair_of_experiment_id "
                f"({self.experiment_id})"
            )
        return self


class AnchorMetrics(BaseModel):
    """Premature-convergence and diversity metrics."""

    total_completed_experiments: int
    distinct_families: int
    first_family_fraction: float
    dominant_family_fraction: float
    normalized_family_entropy: float
    premature_convergence_score: float
    dominant_family: str | None = None
    same_family_streak: int = 0
    experiments_since_improvement: int = 0
    counter_hypothesis_required: bool
    trigger_reasons: list[str] = Field(default_factory=list)


class RunSummary(BaseModel):
    """Summary of a complete agent run."""

    run_id: str
    condition: Literal["baseline", "anchorbreak"]
    task_name: str
    experiment_budget: int
    starter_evaluations: int = 1
    policy_experiment_attempts: int = 0
    completed_experiments: int
    failed_experiments: int
    invalid_experiments: int
    baseline_metric: float
    best_metric: float
    best_experiment_id: str | None = None
    absolute_improvement: float
    relative_improvement: float | None = None
    improvement_per_experiment: float
    distinct_attempted_families: int = 0
    distinct_families: int
    normalized_family_entropy: float
    first_family_fraction: float
    dominant_family_fraction: float
    premature_convergence_score: float
    repair_attempts: int = 0
    repaired_failures: int
    recovery_rate: float | None = None
    total_runtime_seconds: float
    estimated_api_cost: float | None = None
    benchmark_version: str | None = None
    benchmark_hash: str | None = None
    benchmark_kind: str | None = None
    score_range_min: float = 0.0
    score_range_max: float = 1.0
    hidden_evaluation: bool = False


class ContractValidationResult(BaseModel):
    """Result of bounded-mock predict() contract validation."""

    passed: bool
    error_type: str | None = None
    error_message: str | None = None
    sample_outputs: list[float] = Field(default_factory=list)


class ParseMetricResult(BaseModel):
    """Result of parsing a metric from experiment output."""

    value: float | None = None
    raw_match: str | None = None
    status: Literal["ok", "missing", "malformed"]


class RunMetadata(BaseModel):
    """Metadata recorded at the start of a run."""

    run_id: str
    condition: str
    task_name: str
    started_at: datetime
    python_version: str
    platform: str
    task_repo_hash: str
    random_seed: int
    model_name: str | None = None
    benchmark_version: str | None = None
    benchmark_kind: str | None = None
    score_range_min: float = 0.0
    score_range_max: float = 1.0
    hidden_evaluation: bool = False


class SubprocessResult(BaseModel):
    """Result of running a subprocess command."""

    stdout: str
    stderr: str
    stdout_path: str
    stderr_path: str
    return_code: int
    runtime_seconds: float
    timed_out: bool = False


class SafetyResult(BaseModel):
    """Result of patch safety validation."""

    valid: bool
    reasons: list[str] = Field(default_factory=list)


class WorkspaceMetadata(BaseModel):
    """Metadata for an isolated experiment workspace."""

    workspace_path: str
    parent_path: str | None = None
    source_repo: str
    hash_before: str | None = None
    hash_after: str | None = None
