"""Workspace isolation for experiment execution."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path

from anchorbreak.schemas import WorkspaceMetadata

logger = logging.getLogger(__name__)

IGNORE_PATTERNS = {
    ".git",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    "node_modules",
    ".eggs",
    "*.egg-info",
}

MAX_HASH_FILE_SIZE = 100 * 1024  # 100 KB


def _ignore_patterns(directory: str, names: list[str]) -> list[str]:
    """shutil.copytree ignore function."""
    ignored: list[str] = []
    for name in names:
        if name in IGNORE_PATTERNS:
            ignored.append(name)
            continue
        if name.endswith(".pyc") or name.endswith(".pyo"):
            ignored.append(name)
    return ignored


class WorkspaceManager:
    """Manages isolated copies of the task repository."""

    def __init__(
        self,
        source_repo: Path,
        run_dir: Path,
        save_workspaces: bool = False,
    ) -> None:
        self.source_repo = source_repo.resolve()
        self.run_dir = run_dir.resolve()
        self.save_workspaces = save_workspaces
        if not self.source_repo.is_dir():
            raise FileNotFoundError(f"Source repository not found: {self.source_repo}")

    def create_baseline_workspace(self) -> Path:
        """Create an isolated copy of the original repository."""
        workspace = self.run_dir / "workspaces" / "baseline"
        return self._copy_repo(self.source_repo, workspace)

    def create_experiment_workspace(
        self,
        parent_path: Path,
        exp_id: str,
    ) -> Path:
        """Create an isolated workspace from a parent workspace or repo."""
        workspace = self.run_dir / "workspaces" / exp_id
        return self._copy_repo(parent_path.resolve(), workspace)

    def snapshot_best_method(self, workspace: Path, dest: Path | None = None) -> Path:
        """Copy the best-performing method to the run's best_method directory."""
        if dest is None:
            dest = self.run_dir / "best_method"
        dest = dest.resolve()
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(workspace.resolve(), dest, ignore=_ignore_patterns)
        logger.info("Saved best method snapshot to %s", dest)
        return dest

    def reset_from_parent(self, workspace: Path, parent: Path) -> Path:
        """Restore a workspace to match its parent experiment state."""
        return self._copy_repo(parent.resolve(), workspace.resolve())

    def cleanup(self, workspace: Path) -> None:
        """Remove a temporary workspace unless save_workspaces is enabled."""
        if self.save_workspaces:
            return
        workspace = workspace.resolve()
        if workspace.exists() and workspace.is_dir():
            shutil.rmtree(workspace)
            logger.debug("Cleaned up workspace %s", workspace)

    def compute_dir_hash(self, directory: Path, relative_paths: list[str] | None = None) -> str:
        """Compute SHA-256 hash of relevant files in a directory."""
        directory = directory.resolve()
        hasher = hashlib.sha256()

        if relative_paths:
            files = [directory / p for p in relative_paths if (directory / p).is_file()]
        else:
            files = sorted(
                f for f in directory.rglob("*")
                if f.is_file() and f.stat().st_size <= MAX_HASH_FILE_SIZE
                and not any(part in IGNORE_PATTERNS for part in f.parts)
            )

        for filepath in sorted(files, key=lambda p: str(p)):
            rel = filepath.relative_to(directory)
            hasher.update(str(rel).encode())
            hasher.update(filepath.read_bytes())

        return hasher.hexdigest()

    def write_workspace_metadata(
        self,
        workspace: Path,
        metadata: WorkspaceMetadata,
        exp_dir: Path,
    ) -> Path:
        """Write workspace metadata to an experiment directory."""
        exp_dir.mkdir(parents=True, exist_ok=True)
        output = exp_dir / "workspace_metadata.json"
        output.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
        return output

    def _copy_repo(self, source: Path, dest: Path) -> Path:
        """Copy a repository directory to a new workspace."""
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, dest, ignore=_ignore_patterns)
        logger.info("Created workspace at %s from %s", dest, source)
        return dest
