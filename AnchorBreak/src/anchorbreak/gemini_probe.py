"""Minimal structured-output probes for Gemini model availability."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

from anchorbreak.config import LLMConfig
from anchorbreak.llm_client import GeminiLLMClient
from anchorbreak.schemas import Hypothesis

ProbeStatus = Literal[
    "available",
    "model_not_found",
    "quota_zero",
    "quota_exhausted",
    "request_failed",
    "schema_invalid",
]


@dataclass
class GeminiProbeResult:
    """Outcome of a single minimal structured-output probe."""

    model_id: str
    model_exists: bool
    free_quota_available: bool
    request_succeeded: bool
    latency_seconds: float
    schema_valid: bool
    status: ProbeStatus
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_PROBE_SYSTEM = "You are a research assistant for ML benchmark optimization."
_PROBE_USER = (
    "Propose one hypothesis to improve a mock benchmark score by editing method.py constants. "
    "Use family 'optimization'."
)


def _classify_gemini_error(exc: Exception) -> tuple[ProbeStatus, bool, bool]:
    """Return (status, model_exists, free_quota_available)."""
    message = str(exc)
    if exc.__cause__:
        message = f"{message} {exc.__cause__}"
    upper = message.upper()

    if "404" in message or "NOT_FOUND" in upper or "NOT FOUND" in upper:
        return "model_not_found", False, False

    if "429" in message or "RESOURCE_EXHAUSTED" in upper:
        if re.search(r"limit:\s*0", message, re.IGNORECASE) or "FREE_TIER" in upper:
            if re.search(r"limit:\s*0", message, re.IGNORECASE):
                return "quota_zero", True, False
        return "quota_exhausted", True, False

    if "403" in message or "PERMISSION_DENIED" in upper:
        return "request_failed", True, False

    return "request_failed", True, False


def probe_gemini_model(
    model_id: str,
    *,
    temperature: float = 0.2,
    max_output_tokens: int = 1024,
    max_retries: int = 0,
    api_key_env: str = "GEMINI_API_KEY",
) -> GeminiProbeResult:
    """Send one minimal structured-output request to a Gemini model."""
    config = LLMConfig(
        provider="gemini",
        model=model_id,
        api_key_env=api_key_env,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        max_retries=max_retries,
    )

    started = time.perf_counter()
    try:
        client = GeminiLLMClient(config)
        result = client.generate_structured(
            _PROBE_SYSTEM,
            _PROBE_USER,
            Hypothesis,
            metadata={"purpose": "probe"},
        )
        latency = time.perf_counter() - started
        schema_valid = bool(result.hypothesis_id and result.title and result.family)
        if not schema_valid:
            return GeminiProbeResult(
                model_id=model_id,
                model_exists=True,
                free_quota_available=True,
                request_succeeded=True,
                latency_seconds=latency,
                schema_valid=False,
                status="schema_invalid",
                error="Parsed response missing required fields",
            )
        return GeminiProbeResult(
            model_id=model_id,
            model_exists=True,
            free_quota_available=True,
            request_succeeded=True,
            latency_seconds=latency,
            schema_valid=True,
            status="available",
        )
    except Exception as exc:
        latency = time.perf_counter() - started
        status, model_exists, free_quota_available = _classify_gemini_error(exc)
        return GeminiProbeResult(
            model_id=model_id,
            model_exists=model_exists,
            free_quota_available=free_quota_available,
            request_succeeded=False,
            latency_seconds=latency,
            schema_valid=False,
            status=status,
            error=str(exc)[:500],
        )


def probe_is_runnable(result: GeminiProbeResult) -> bool:
    """Return True when the model should proceed to the full bake-off."""
    return result.status == "available" and result.schema_valid
