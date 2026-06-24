"""Safe subprocess experiment execution."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from pathlib import Path

from anchorbreak.schemas import SubprocessResult

logger = logging.getLogger(__name__)

MAX_LOG_SIZE = 10 * 1024 * 1024  # 10 MB cap for in-memory reads


def _write_log(path: Path, content: str) -> None:
    """Write log content to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _truncate_for_prompt(content: str, max_chars: int = 8000) -> str:
    """Truncate log content for inclusion in LLM prompts."""
    if len(content) <= max_chars:
        return content
    half = max_chars // 2
    return content[:half] + "\n...[truncated]...\n" + content[-half:]


def run_command(
    command: list[str],
    cwd: Path,
    timeout_seconds: int,
    log_dir: Path,
    env: dict[str, str] | None = None,
) -> SubprocessResult:
    """Run a command safely in an isolated workspace."""
    cwd = cwd.resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / "stdout.log"
    stderr_path = log_dir / "stderr.log"

    start = time.monotonic()
    timed_out = False
    return_code = -1
    stdout = ""
    stderr = ""

    try:
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env=env,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout_seconds)
            return_code = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            return_code = -1
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
            stderr = (stderr or "") + "\n[TIMEOUT] Command exceeded time limit.\n"
            logger.warning("Command timed out after %ds: %s", timeout_seconds, command)
    except FileNotFoundError as exc:
        stderr = f"Command not found: {exc}\n"
        return_code = 127
        logger.error("Command not found: %s", command[0])
    except OSError as exc:
        stderr = f"Failed to execute command: {exc}\n"
        return_code = -1
        logger.error("Failed to execute command %s: %s", command, exc)

    runtime = time.monotonic() - start

    _write_log(stdout_path, stdout or "")
    _write_log(stderr_path, stderr or "")

    logger.info(
        "Command finished in %.2fs (rc=%d, timed_out=%s): %s",
        runtime,
        return_code,
        timed_out,
        command,
    )

    return SubprocessResult(
        stdout=stdout or "",
        stderr=stderr or "",
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
        return_code=return_code,
        runtime_seconds=runtime,
        timed_out=timed_out,
    )


def truncate_log(content: str, max_chars: int = 8000) -> str:
    """Public wrapper for log truncation."""
    return _truncate_for_prompt(content, max_chars)
