"""Patch path-safety validation."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from anchorbreak.schemas import SafetyResult

DIFF_FILE_PATTERN = re.compile(r"^(?:---|\+\+\+)\s+([^\s\t]+)", re.MULTILINE)


def _normalize_path(path: str) -> str:
    """Normalize a path string for comparison."""
    normalized = path.replace("\\", "/")
    if normalized.startswith("./"):
        return normalized[2:]
    return normalized


def _is_path_editable(path: str, editable_paths: list[str]) -> bool:
    """Check if a path is within an editable allowlist entry."""
    norm = _normalize_path(path)
    for editable in editable_paths:
        editable_norm = _normalize_path(editable)
        if norm == editable_norm or norm.startswith(editable_norm + "/"):
            return True
    return False


def _is_path_protected(path: str, protected_paths: list[str]) -> bool:
    """Check if a path matches a protected entry."""
    norm = _normalize_path(path)
    for protected in protected_paths:
        protected_norm = _normalize_path(protected)
        if norm == protected_norm or norm.startswith(protected_norm + "/"):
            return True
    return False


def _extract_patch_paths(patch: str) -> list[str]:
    """Extract file paths referenced in a unified diff."""
    paths: list[str] = []
    for match in DIFF_FILE_PATTERN.finditer(patch):
        raw = match.group(1)
        if raw in ("/dev/null", "dev/null"):
            continue
        # Strip a/ or b/ prefix from diff paths
        if raw.startswith("a/") or raw.startswith("b/"):
            raw = raw[2:]
        paths.append(raw)
    return list(dict.fromkeys(paths))  # deduplicate preserving order


def validate_patch(
    patch: str,
    files_modified: list[str],
    editable_paths: list[str],
    protected_paths: list[str],
    max_files: int,
    max_lines: int,
) -> SafetyResult:
    """Validate a patch before application."""
    reasons: list[str] = []

    if not patch.strip():
        reasons.append("patch is empty")

    if "\x00" in patch:
        reasons.append("patch contains binary/null bytes")

    patch_lines = patch.count("\n") + (1 if patch and not patch.endswith("\n") else 0)
    if patch_lines > max_lines:
        reasons.append(f"patch exceeds maximum line count ({patch_lines} > {max_lines})")

    all_paths = list(dict.fromkeys(files_modified + _extract_patch_paths(patch)))

    if len(all_paths) > max_files:
        reasons.append(f"patch modifies too many files ({len(all_paths)} > {max_files})")

    for path in all_paths:
        norm = _normalize_path(path)

        if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
            reasons.append(f"absolute path not allowed: {path}")
            continue

        if ".." in PurePosixPath(norm).parts:
            reasons.append(f"path traversal not allowed: {path}")
            continue

        if _is_path_protected(norm, protected_paths):
            reasons.append(f"protected file modification not allowed: {path}")
            continue

        if not _is_path_editable(norm, editable_paths):
            reasons.append(f"path outside editable allowlist: {path}")

    return SafetyResult(valid=len(reasons) == 0, reasons=reasons)
