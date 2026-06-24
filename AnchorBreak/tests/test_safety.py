"""Tests for patch safety validation."""

from __future__ import annotations

import pytest

from anchorbreak.safety import validate_patch

EDITABLE = ["method.py", "src"]
PROTECTED = ["evaluate.py", "hidden_test"]


def test_valid_patch():
    patch = """--- a/method.py
+++ b/method.py
@@ -1,3 +1,3 @@
 FEATURE_WEIGHT = 1.0
-REGULARIZATION = 0.0
+REGULARIZATION = 0.1
"""
    result = validate_patch(patch, ["method.py"], EDITABLE, PROTECTED, max_files=4, max_lines=500)
    assert result.valid is True
    assert result.reasons == []


def test_reject_absolute_path():
    patch = """--- a//etc/passwd
+++ b//etc/passwd
"""
    result = validate_patch(patch, ["/etc/passwd"], EDITABLE, PROTECTED, max_files=4, max_lines=500)
    assert result.valid is False
    assert any("absolute" in r for r in result.reasons)


def test_reject_traversal():
    result = validate_patch(
        "patch content",
        ["../evaluate.py"],
        EDITABLE,
        PROTECTED,
        max_files=4,
        max_lines=500,
    )
    assert result.valid is False
    assert any("traversal" in r for r in result.reasons)


def test_reject_protected_file():
    result = validate_patch(
        "--- a/evaluate.py\n+++ b/evaluate.py\n",
        ["evaluate.py"],
        EDITABLE,
        PROTECTED,
        max_files=4,
        max_lines=500,
    )
    assert result.valid is False
    assert any("protected" in r for r in result.reasons)


def test_reject_outside_editable():
    result = validate_patch(
        "--- a/other.py\n+++ b/other.py\n",
        ["other.py"],
        EDITABLE,
        PROTECTED,
        max_files=4,
        max_lines=500,
    )
    assert result.valid is False
    assert any("editable" in r for r in result.reasons)


def test_reject_too_many_files():
    files = [f"method{i}.py" for i in range(5)]
    result = validate_patch("patch", files, EDITABLE, PROTECTED, max_files=4, max_lines=500)
    assert result.valid is False
    assert any("too many" in r for r in result.reasons)


def test_reject_oversized_patch():
    big_patch = "\n".join([f"line {i}" for i in range(600)])
    result = validate_patch(big_patch, ["method.py"], EDITABLE, PROTECTED, max_files=4, max_lines=500)
    assert result.valid is False
    assert any("line count" in r for r in result.reasons)


def test_reject_binary():
    result = validate_patch("patch\x00content", ["method.py"], EDITABLE, PROTECTED, max_files=4, max_lines=500)
    assert result.valid is False
    assert any("binary" in r for r in result.reasons)
