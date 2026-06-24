"""Deterministic task repository inspection."""

from __future__ import annotations

import logging
from pathlib import Path

from anchorbreak.config import AppConfig, TaskConfig
from anchorbreak.schemas import TaskSummary

logger = logging.getLogger(__name__)

IGNORE_DIRS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".eggs",
}

IGNORE_EXTENSIONS = {
    ".pyc", ".pyo", ".so", ".o", ".a", ".dll", ".exe",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z",
    ".pt", ".pth", ".ckpt", ".h5", ".pkl", ".pickle",
    ".npy", ".npz", ".parquet", ".feather",
}

RELEVANT_NAMES = {
    "readme.md", "readme.txt", "readme",
    "method.py", "mymethod.py",
    "evaluate.py", "evaluation.py",
    "main.py", "train.py", "config.json", "config.yaml",
    "requirements.txt", "pyproject.toml", "setup.py",
    "environment.yml", "background.txt", "research_problem.txt",
}

MAX_FILE_SIZE = 100 * 1024  # 100 KB
MAX_FILES = 30
MAX_TOTAL_CHARS = 50_000


def _should_skip(path: Path) -> bool:
    """Return True if a path should be skipped during inspection."""
    for part in path.parts:
        if part in IGNORE_DIRS:
            return True
    if path.suffix.lower() in IGNORE_EXTENSIONS:
        return True
    if path.is_file() and path.stat().st_size > MAX_FILE_SIZE:
        return True
    return False


def _is_relevant(path: Path) -> bool:
    """Heuristic check for task-relevant files."""
    name_lower = path.name.lower()
    if name_lower in RELEVANT_NAMES:
        return True
    if name_lower.endswith((".py", ".yaml", ".yml", ".json", ".txt", ".md", ".sh")):
        return True
    return False


def _read_bounded(path: Path, max_chars: int) -> str:
    """Read up to max_chars from a text file."""
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return content[:max_chars]
    except OSError:
        return ""


def _extract_description(repo: Path, readme_content: str) -> str:
    """Extract a task description from README or fallback."""
    if readme_content.strip():
        paragraphs = [p.strip() for p in readme_content.split("\n\n") if p.strip()]
        for para in paragraphs:
            if not para.startswith("#"):
                return para[:500]
        return paragraphs[0][:500] if paragraphs else "No description available."
    return f"ML benchmark task at {repo.name}"


def _extract_output_description(repo: Path) -> str | None:
    """Infer expected output format from evaluate script."""
    for name in ("evaluate.py", "evaluation.py", "main.py"):
        eval_path = repo / name
        if eval_path.exists():
            header = _read_bounded(eval_path, 2000)
            if "score" in header.lower():
                return "Prints a parseable score line to stdout (e.g. score: 0.5000)"
            return f"Runs {name} and produces benchmark output"
    return None


def inspect_task(
    config: AppConfig,
    use_llm: bool = False,
) -> TaskSummary:
    """Inspect a task repository and return a TaskSummary."""
    if use_llm:
        logger.warning("LLM inspection not implemented in Phase 1; using deterministic inspection")

    repo = config.task.repository_path
    if not repo.is_dir():
        raise FileNotFoundError(f"Task repository not found: {repo}")

    discovered: list[str] = []
    relevant: list[str] = []
    total_chars = 0
    readme_content = ""
    exclude = {p.replace("\\", "/") for p in config.task.inspector_exclude}

    for path in sorted(repo.rglob("*")):
        if _should_skip(path):
            continue
        if not path.is_file():
            continue

        rel = str(path.relative_to(repo)).replace("\\", "/")
        if rel in exclude:
            continue
        discovered.append(rel)

        if rel in ("method.py", "methods/MyMethod.py", "README.md") and len(relevant) < MAX_FILES:
            relevant.append(rel)
            if rel.lower().startswith("readme"):
                readme_content = _read_bounded(path, min(MAX_FILE_SIZE, MAX_TOTAL_CHARS))
            continue

        if _is_relevant(path) and len(relevant) < MAX_FILES:
            if total_chars < MAX_TOTAL_CHARS:
                content = _read_bounded(path, min(MAX_FILE_SIZE, MAX_TOTAL_CHARS - total_chars))
                total_chars += len(content)
                relevant.append(rel)
                if rel.lower().startswith("readme"):
                    readme_content = content

    description = _extract_description(repo, readme_content)
    output_desc = _extract_output_description(repo)

    constraints = [
        f"Editable paths: {', '.join(config.task.editable_paths)}",
        f"Protected paths: {', '.join(config.task.protected_paths)}",
        f"Experiment timeout: {config.experiment.timeout_seconds}s",
        f"Max patch files: {config.experiment.max_patch_files}",
    ]

    return TaskSummary(
        task_name=config.task.name,
        task_description=description,
        metric_name=config.metric.name,
        metric_direction=config.metric.direction,
        baseline_command=config.task.baseline_command,
        evaluation_command=config.task.baseline_command,
        editable_paths=config.task.editable_paths,
        protected_paths=config.task.protected_paths,
        constraints=constraints,
        discovered_files=discovered,
        relevant_files=relevant,
        expected_output_description=output_desc,
    )
