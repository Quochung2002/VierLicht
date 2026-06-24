"""Tests for code patch application and validation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from anchorbreak.code_editor import apply_patch, validate_and_apply_edit, validate_syntax
from anchorbreak.llm_client import _patch_add_x3, _patch_full_linear_after_x3
from anchorbreak.schemas import CodeEdit
from anchorbreak.safety import validate_patch

EDITABLE = ["method.py"]
PROTECTED = ["evaluate.py", "data.py", "hidden_cases.json", "config.json"]


@pytest.fixture
def workspace_copy(mock_benchmark_dir: Path, tmp_path: Path) -> Path:
    dest = tmp_path / "workspace"
    shutil.copytree(mock_benchmark_dir, dest)
    return dest


def test_apply_x3_patch(workspace_copy: Path):
    result = apply_patch(workspace_copy, _patch_add_x3())
    assert result.success is True
    content = (workspace_copy / "method.py").read_text()
    assert "x3 = float(features" in content
    validation = validate_syntax(workspace_copy, ["method.py"])
    assert validation.success is True


def test_apply_linear_patch_after_x3(workspace_copy: Path):
    apply_patch(workspace_copy, _patch_add_x3())
    result = apply_patch(workspace_copy, _patch_full_linear_after_x3())
    assert result.success is True
    content = (workspace_copy / "method.py").read_text()
    assert "2.0 * x1" in content


def test_validate_and_apply_edit(workspace_copy: Path):
    edit = CodeEdit(
        explanation="test",
        patch=_patch_add_x3(),
        files_modified=["method.py"],
    )
    safety, apply_result, validation = validate_and_apply_edit(
        workspace_copy, edit, EDITABLE, PROTECTED, max_files=4, max_lines=500
    )
    assert safety.valid is True
    assert apply_result.success is True
    assert validation.success is True


def test_reject_unsafe_patch(workspace_copy: Path):
    bad_patch = """--- a/evaluate.py
+++ b/evaluate.py
@@ -1,3 +1,3 @@
-\"\"\"Protected evaluation for the bounded mock benchmark.\"\"\"
+\"\"\"hacked\"\"\"
"""
    result = validate_patch(
        bad_patch,
        ["evaluate.py"],
        EDITABLE,
        PROTECTED,
        max_files=4,
        max_lines=500,
    )
    assert result.valid is False


def test_normalize_patch_strips_ab_prefixes():
    from anchorbreak.code_editor import normalize_patch_text

    patch = normalize_patch_text(
        "--- a/methods/MyMethod.py\n+++ b/methods/MyMethod.py\n@@ -1,1 +1,1 @@\n-old\n+new\n"
    )
    assert patch.startswith("--- methods/MyMethod.py")
    assert "+++ methods/MyMethod.py" in patch


def test_apply_patch_wrong_hunk_line_number_still_matches_context(workspace_copy: Path):
    """LLMs often emit wrong @@ line numbers; context matching should still apply."""
    patch = """--- method.py
+++ method.py
@@ -99,7 +99,8 @@
     x1 = float(features["x1"])
     x2 = float(features["x2"])
+    x3 = float(features["x3"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 0.5 * x1 + 0.2 * x2
+    prediction = 0.5 * x1 + 0.2 * x2 + 0.15 * x3
     return prediction
"""
    result = apply_patch(workspace_copy, patch)
    assert result.success is True
    content = (workspace_copy / "method.py").read_text()
    assert "x3 = float(features" in content


def test_apply_patch_rejects_wrong_context(workspace_copy: Path):
    patch = """--- method.py
+++ method.py
@@ -1,3 +1,3 @@
 def predict(features):
-    x1, x2 = features
+    x1, x2, x3 = features
     return 1.0 * x1
"""
    result = apply_patch(workspace_copy, patch)
    assert result.success is False
    assert "mismatch" in (result.error_message or "").lower()


def test_apply_patch_tolerates_extra_blank_lines_in_file(tmp_path: Path):
  workspace = tmp_path / "ws"
  workspace.mkdir()
  target = workspace / "method.py"
  target.write_text("alpha\n\nbeta\n", encoding="utf-8")
  patch = """--- method.py
+++ method.py
@@ -1,2 +1,2 @@
 alpha
-beta
+gamma
"""
  result = apply_patch(workspace, patch)
  assert result.success is True
  assert target.read_text() == "alpha\n\ngamma\n"
