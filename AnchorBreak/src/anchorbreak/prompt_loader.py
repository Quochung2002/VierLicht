"""Load prompt templates from the prompts directory."""

from __future__ import annotations

from pathlib import Path


def load_prompt(project_root: Path, name: str) -> str:
    """Load a prompt markdown file by stem name."""
    path = project_root / "prompts" / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")
