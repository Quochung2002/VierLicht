"""Apply and validate code patches in experiment workspaces."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from anchorbreak.safety import validate_patch
from anchorbreak.schemas import CodeEdit, SafetyResult

logger = logging.getLogger(__name__)

HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _normalize_line(text: str) -> str:
    return text.rstrip("\n\r")


def normalize_patch_text(patch: str) -> str:
    """Normalize common LLM patch formatting issues."""
    text = patch.strip()
    fence = re.match(r"```(?:diff)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()

    normalized_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("--- a/"):
            normalized_lines.append("--- " + line[6:])
        elif line.startswith("+++ b/"):
            normalized_lines.append("+++ " + line[6:])
        elif line.startswith("--- b/"):
            normalized_lines.append("--- " + line[6:])
        else:
            normalized_lines.append(line)

    normalized = "\n".join(normalized_lines)
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    return normalized


def _hunk_old_lines(hunk_body: list[str]) -> list[str]:
    """Extract expected pre-image lines from a unified diff hunk."""
    old_lines: list[str] = []
    for hline in hunk_body:
        if hline.startswith(" ") or hline.startswith("-"):
            old_lines.append(_normalize_line(hline[1:]))
    return old_lines


def _advance_to_line(lines: list[str], cursor: int, expected: str) -> int | None:
    """Advance cursor, skipping blank file lines until `expected` is found."""
    while cursor < len(lines):
        actual = _normalize_line(lines[cursor])
        if actual == expected:
            return cursor
        if actual == "":
            cursor += 1
            continue
        return None
    return None


def _flexible_match_at(file_lines: list[str], old_lines: list[str], start: int) -> bool:
    """Match hunk context allowing extra blank lines in the file."""
    cursor = start
    for expected in old_lines:
        cursor = _advance_to_line(file_lines, cursor, expected)
        if cursor is None:
            return False
        cursor += 1
    return True


def _find_hunk_start(lines: list[str], hunk_body: list[str], hint: int) -> int | None:
    """Locate hunk position by matching context, not only the header line number."""
    old_lines = _hunk_old_lines(hunk_body)
    if not old_lines:
        return hint

    file_lines = [_normalize_line(line) for line in lines]
    window_start = max(0, hint - 40)
    window_end = min(len(file_lines), hint + 41)
    for start in range(window_start, window_end):
        if _flexible_match_at(file_lines, old_lines, start):
            return start

    for start in range(len(file_lines)):
        if _flexible_match_at(file_lines, old_lines, start):
            return start
    return None


def _trim_hunk_body(hunk_body: list[str], old_count: int) -> list[str]:
    """Keep only hunk lines declared by the @@ header; drop orphan LLM context."""
    trimmed: list[str] = []
    old_used = 0
    for hline in hunk_body:
        if not hline:
            break
        if hline.startswith(" "):
            if old_used >= old_count:
                break
            trimmed.append(hline)
            old_used += 1
        elif hline.startswith("-"):
            if old_used >= old_count:
                break
            trimmed.append(hline)
            old_used += 1
        elif hline.startswith("+"):
            trimmed.append(hline)
        elif hline.startswith("\\"):
            trimmed.append(hline)
        else:
            break
    return trimmed


@dataclass
class ApplyPatchResult:
    """Result of applying a patch to a workspace."""

    success: bool
    error_message: str | None = None
    files_modified: list[str] | None = None


@dataclass
class ValidationResult:
    """Result of post-apply syntax validation."""

    success: bool
    error_message: str | None = None


def apply_patch(workspace: Path, patch_text: str) -> ApplyPatchResult:
    """Apply a unified diff patch within a workspace directory."""
    try:
        return _apply_unified_patch(workspace.resolve(), patch_text)
    except OSError as exc:
        return ApplyPatchResult(success=False, error_message=str(exc))


def _apply_unified_patch(workspace: Path, patch_text: str) -> ApplyPatchResult:
    """Apply a unified diff by parsing hunks per file."""
    workspace = workspace.resolve()
    modified_files: list[str] = []
    file_patches: dict[str, list[str]] = {}
    current_file: str | None = None
    current_hunk: list[str] = []
    hunks: list[tuple[str, list[str]]] = []

    for line in patch_text.splitlines():
        if line.startswith("+++ "):
            if current_file and current_hunk:
                hunks.append((current_file, current_hunk))
                current_hunk = []
            raw = line[4:].strip()
            if raw.startswith("b/"):
                raw = raw[2:]
            current_file = raw
            continue
        if line.startswith("@@") and current_file:
            if current_hunk:
                hunks.append((current_file, current_hunk))
            current_hunk = [line]
            continue
        if current_hunk is not None and current_file:
            if line.startswith((" ", "-", "+", "\\")):
                current_hunk.append(line)
            continue

    if current_file and current_hunk:
        hunks.append((current_file, current_hunk))

    for filename, hunk_lines in hunks:
        target = workspace / filename
        if not target.exists():
            return ApplyPatchResult(success=False, error_message=f"Target file not found: {filename}")

        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        header = hunk_lines[0]
        match = HUNK_HEADER.match(header)
        if not match:
            return ApplyPatchResult(success=False, error_message=f"Invalid hunk header: {header}")

        hunk_body = hunk_lines[1:]
        old_count = int(match.group(2) or 1)
        hunk_body = _trim_hunk_body(hunk_body, old_count)
        hint = int(match.group(1)) - 1
        start = _find_hunk_start(lines, hunk_body, hint)
        if start is None:
            return ApplyPatchResult(
                success=False,
                error_message="Patch context mismatch: hunk lines not found in target file",
            )

        cursor = start
        result_lines = lines[:start]

        for hline in hunk_body:
            if hline.startswith(" "):
                expected = _normalize_line(hline[1:])
                matched = _advance_to_line(lines, cursor, expected)
                if matched is None:
                    return ApplyPatchResult(
                        success=False,
                        error_message=(
                            f"Patch context mismatch near line {cursor + 1}: "
                            f"expected {expected!r}"
                        ),
                    )
                result_lines.extend(lines[cursor:matched])
                result_lines.append(lines[matched])
                cursor = matched + 1
            elif hline.startswith("-"):
                expected = _normalize_line(hline[1:])
                matched = _advance_to_line(lines, cursor, expected)
                if matched is None:
                    return ApplyPatchResult(
                        success=False,
                        error_message=(
                            f"Patch removal mismatch near line {cursor + 1}: "
                            f"expected {expected!r}"
                        ),
                    )
                result_lines.extend(lines[cursor:matched])
                cursor = matched + 1
            elif hline.startswith("+"):
                addition = hline[1:]
                result_lines.append(addition + ("\n" if not addition.endswith("\n") else ""))
            elif hline.startswith("\\"):
                continue
            else:
                return ApplyPatchResult(success=False, error_message=f"Invalid hunk line: {hline!r}")

        result_lines.extend(lines[cursor:])
        _write_lines(target, result_lines)
        modified_files.append(filename)

    return ApplyPatchResult(success=True, files_modified=modified_files)


def _write_lines(path: Path, lines: list[str]) -> None:
    content = "".join(lines)
    if lines and not content.endswith("\n"):
        content += "\n"
    path.write_text(content, encoding="utf-8")


def validate_syntax(workspace: Path, files_modified: list[str]) -> ValidationResult:
    """Run compileall on modified Python files."""
    py_files = [workspace / f for f in files_modified if f.endswith(".py")]
    if not py_files:
        return ValidationResult(success=True)

    for py_file in py_files:
        if not py_file.exists():
            return ValidationResult(success=False, error_message=f"File not found: {py_file.name}")

    paths = [str(f) for f in py_files]
    result = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", *paths],
        cwd=workspace,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return ValidationResult(
            success=False,
            error_message=result.stderr.strip() or "Syntax validation failed",
        )
    return ValidationResult(success=True)


def validate_and_apply_edit(
    workspace: Path,
    edit: CodeEdit,
    editable_paths: list[str],
    protected_paths: list[str],
    max_files: int,
    max_lines: int,
) -> tuple[SafetyResult, ApplyPatchResult, ValidationResult | None]:
    """Validate safety, apply patch, and run syntax validation."""
    safety = validate_patch(
        edit.patch,
        edit.files_modified,
        editable_paths,
        protected_paths,
        max_files,
        max_lines,
    )
    if not safety.valid:
        return safety, ApplyPatchResult(success=False, error_message="; ".join(safety.reasons)), None

    normalized_patch = normalize_patch_text(edit.patch)
    apply_result = apply_patch(workspace, normalized_patch)
    if not apply_result.success:
        return safety, apply_result, None

    validation = validate_syntax(workspace, edit.files_modified)
    return safety, apply_result, validation
