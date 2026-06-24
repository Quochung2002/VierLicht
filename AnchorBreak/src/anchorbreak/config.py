"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class TaskConfig(BaseModel):
    """Task repository configuration."""

    name: str
    repository_path: Path
    editable_paths: list[str]
    protected_paths: list[str]
    baseline_command: list[str]
    benchmark_kind: Literal["bounded_mock", "mlrc"] = "bounded_mock"
    files_to_modify: list[str] | None = None
    hash_paths: list[str] | None = None
    skip_method_contract: bool | None = None
    edit_prompt: str | None = None
    python_executable: str | None = None
    extra_pythonpath: list[Path] = Field(default_factory=list)
    run_env: dict[str, str] = Field(default_factory=dict)
    prepare_command: list[str] | None = None
    prepare_cwd: Path | None = None
    prepare_marker: str | None = None
    inspector_exclude: list[str] = Field(default_factory=list)

    @field_validator("editable_paths", "protected_paths")
    @classmethod
    def paths_must_be_nonempty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("path list must not be empty")
        return v


class ExperimentConfig(BaseModel):
    """Experiment budget and limits."""

    budget: int = Field(ge=1)
    timeout_seconds: int = Field(gt=0)
    max_failure_retries: int = Field(ge=0, default=1)
    max_patch_files: int = Field(ge=1, default=4)
    max_patch_lines: int = Field(ge=1, default=500)
    random_seed: int = 42


class AgentConfig(BaseModel):
    """AnchorBreak agent parameters."""

    initial_hypothesis_count: int = Field(ge=1, default=4)
    anchor_threshold: float = Field(ge=0.0, le=1.0, default=0.65)
    max_same_family_fraction: float = Field(ge=0.0, le=1.0, default=0.50)
    same_family_trigger_count: int = Field(ge=1, default=3)
    stagnation_trigger_count: int = Field(ge=1, default=2)
    max_counter_hypotheses: int = Field(ge=0, default=2)


class MetricConfig(BaseModel):
    """Metric parsing configuration."""

    name: str
    direction: Literal["maximize", "minimize"]
    source: Literal["stdout", "stderr", "json", "csv"] = "stdout"
    regex: str | None = None
    output_file: str | None = None
    json_key: str | None = None
    json_list_key: str | None = None

    @model_validator(mode="after")
    def validate_source_requirements(self) -> MetricConfig:
        if self.source in ("stdout", "stderr") and not self.regex:
            raise ValueError(f"regex is required for source={self.source}")
        if self.source == "json" and (not self.output_file or not self.json_key):
            raise ValueError("output_file and json_key are required for source=json")
        if self.source == "csv" and not self.output_file:
            raise ValueError("output_file is required for source=csv")
        return self


class LLMConfig(BaseModel):
    """LLM provider configuration."""

    provider: Literal["openai", "openai_compatible", "gemini", "anthropic", "ollama"] = "openai"
    model: str = "placeholder-model"
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float = Field(ge=0.0, le=2.0, default=0.2)
    max_output_tokens: int = Field(ge=1, default=4000)
    code_edit_max_output_tokens: int | None = Field(default=None, ge=1)
    max_retries: int = Field(ge=0, default=1)


class LoggingConfig(BaseModel):
    """Logging and artifact storage configuration."""

    run_directory: Path = Path("runs")
    save_prompts: bool = True
    save_responses: bool = True
    save_patches: bool = True
    save_workspaces: bool = False


class AppConfig(BaseModel):
    """Top-level application configuration."""

    project_name: str = "anchorbreak"
    condition: Literal["baseline", "anchorbreak"] = "anchorbreak"
    task: TaskConfig
    experiment: ExperimentConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)
    metric: MetricConfig
    llm: LLMConfig = Field(default_factory=LLMConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    # Set during loading; not in YAML
    config_path: Path | None = None
    project_root: Path | None = None


def _resolve_path(base: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def _resolve_project_root(config_path: Path) -> Path:
    """Find AnchorBreak project root for configs under configs/ or runs/."""
    resolved = config_path.resolve()
    for parent in (resolved.parent, *resolved.parents):
        if (parent / "prompts").is_dir() and (parent / "src" / "anchorbreak").is_dir():
            return parent
    project_root = resolved.parent.parent
    if project_root.name == "configs":
        project_root = project_root.parent
    return project_root


def load_frozen_llm_config(frozen_path: Path) -> dict[str, Any]:
    """Load the LLM block from a frozen model config file."""
    frozen_path = frozen_path.resolve()
    if not frozen_path.exists():
        raise FileNotFoundError(f"Frozen model config not found: {frozen_path}")
    with open(frozen_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if "llm" not in data:
        raise ValueError(f"Frozen model config missing 'llm' section: {frozen_path}")
    return data["llm"]


def save_frozen_model_config(
    frozen_path: Path,
    llm_config: LLMConfig,
    *,
    bakeoff_run_id: str,
    selection_date: str,
    rank_metrics: dict[str, Any] | None = None,
) -> Path:
    """Write the selected model configuration for production runs."""
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "selection": {
            "model_id": llm_config.model,
            "provider": llm_config.provider,
            "temperature": llm_config.temperature,
            "max_output_tokens": llm_config.max_output_tokens,
            "max_retries": llm_config.max_retries,
            "api_key_env": llm_config.api_key_env or "GEMINI_API_KEY",
            "selection_date": selection_date,
            "bakeoff_run_id": bakeoff_run_id,
            "rank_metrics": rank_metrics or {},
        },
        "llm": llm_config.model_dump(mode="json"),
    }
    tmp_path = frozen_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.dump(payload, f, default_flow_style=False, sort_keys=False)
    tmp_path.replace(frozen_path)
    return frozen_path


def load_config(
    config_path: Path,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load and validate configuration from a YAML file."""
    config_path = config_path.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if overrides:
        _deep_merge(raw, overrides)

    config_dir = config_path.parent
    frozen_ref = raw.pop("frozen_llm", None)
    if frozen_ref:
        frozen_path = _resolve_path(config_dir, frozen_ref)
        if frozen_path.exists():
            raw["llm"] = {**raw.get("llm", {}), **load_frozen_llm_config(frozen_path)}

    project_root = _resolve_project_root(config_path)

    # Resolve task paths relative to project root
    task_data = raw.get("task", {})
    if "repository_path" in task_data:
        task_data["repository_path"] = _resolve_path(
            project_root, task_data["repository_path"]
        )
    if "prepare_cwd" in task_data and task_data["prepare_cwd"]:
        task_data["prepare_cwd"] = _resolve_path(project_root, task_data["prepare_cwd"])
    if "extra_pythonpath" in task_data:
        task_data["extra_pythonpath"] = [
            _resolve_path(project_root, path) for path in task_data["extra_pythonpath"]
        ]

    logging_data = raw.get("logging", {})
    if "run_directory" in logging_data:
        logging_data["run_directory"] = _resolve_path(
            project_root, logging_data["run_directory"]
        )
    else:
        logging_data["run_directory"] = (project_root / "runs").resolve()

    raw["task"] = task_data
    raw["logging"] = logging_data

    config = AppConfig.model_validate(raw)
    config.config_path = config_path
    config.project_root = project_root
    return config


def save_resolved_config(run_dir: Path, config: AppConfig) -> Path:
    """Write resolved configuration to the run directory."""
    run_dir.mkdir(parents=True, exist_ok=True)
    output_path = run_dir / "config.resolved.yaml"

    data = config.model_dump(mode="json")
    # Convert Path objects to strings for YAML
    data["task"]["repository_path"] = str(config.task.repository_path)
    data["logging"]["run_directory"] = str(config.logging.run_directory)
    if config.config_path:
        data["config_path"] = str(config.config_path)
    if config.project_root:
        data["project_root"] = str(config.project_root)

    tmp_path = output_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    tmp_path.replace(output_path)
    return output_path


def _deep_merge(base: dict, overrides: dict) -> None:
    """Recursively merge override values into base dict."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
