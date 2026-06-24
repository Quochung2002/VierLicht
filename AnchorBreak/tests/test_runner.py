"""Tests for subprocess experiment runner."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from anchorbreak.experiment_runner import run_command


def test_successful_command(tmp_path: Path):
    result = run_command(
        [sys.executable, "-c", "print('hello')"],
        tmp_path,
        timeout_seconds=10,
        log_dir=tmp_path / "logs",
    )
    assert result.return_code == 0
    assert "hello" in result.stdout
    assert Path(result.stdout_path).exists()


def test_nonzero_return_code(tmp_path: Path):
    result = run_command(
        [sys.executable, "-c", "import sys; sys.exit(2)"],
        tmp_path,
        timeout_seconds=10,
        log_dir=tmp_path / "logs",
    )
    assert result.return_code == 2


def test_captured_stderr(tmp_path: Path):
    result = run_command(
        [sys.executable, "-c", "import sys; print('err', file=sys.stderr)"],
        tmp_path,
        timeout_seconds=10,
        log_dir=tmp_path / "logs",
    )
    assert "err" in result.stderr
    assert Path(result.stderr_path).exists()


def test_timeout(tmp_path: Path):
    result = run_command(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        tmp_path,
        timeout_seconds=1,
        log_dir=tmp_path / "logs",
    )
    assert result.timed_out is True
    assert "TIMEOUT" in result.stderr


def test_missing_command(tmp_path: Path):
    result = run_command(
        ["nonexistent_command_xyz"],
        tmp_path,
        timeout_seconds=10,
        log_dir=tmp_path / "logs",
    )
    assert result.return_code == 127


def test_saved_logs(tmp_path: Path):
    log_dir = tmp_path / "logs"
    result = run_command(
        [sys.executable, "-c", "print('logged')"],
        tmp_path,
        timeout_seconds=10,
        log_dir=log_dir,
    )
    stdout_content = Path(result.stdout_path).read_text()
    assert "logged" in stdout_content
