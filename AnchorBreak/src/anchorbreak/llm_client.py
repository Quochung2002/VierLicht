"""LLM client abstraction with OpenAI SDK and mock implementations."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from anchorbreak.config import LLMConfig
from anchorbreak.schemas import CodeEdit, DiverseHypothesesResponse, Hypothesis
from anchorbreak.structured_output import (
    build_structured_user_prompt,
    parse_structured_response,
    schema_instruction,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def resolve_max_output_tokens(config: LLMConfig, metadata: dict[str, str] | None) -> int:
    """Allow per-call token overrides via metadata['max_output_tokens']."""
    if metadata and metadata.get("max_output_tokens"):
        return int(metadata["max_output_tokens"])
    return config.max_output_tokens


class LLMClient(Protocol):
    """Provider-neutral structured-output LLM interface."""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, str] | None = None,
    ) -> T:
        ...


@dataclass
class LLMUsage:
    """Token usage and cost tracking for a single call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float | None = None


@dataclass
class LoggingLLMClient:
    """Wrap an LLM client to persist prompts and responses."""

    client: LLMClient
    run_dir: Path | None
    save_prompts: bool = True
    save_responses: bool = True
    usage_records: list[LLMUsage] = field(default_factory=list)
    _call_counter: int = 0

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, str] | None = None,
    ) -> T:
        self._call_counter += 1
        call_id = f"{self._call_counter:04d}"
        meta = metadata or {}
        label = meta.get("purpose", "call")

        if self.run_dir and self.save_prompts:
            prompt_dir = self.run_dir / "prompts"
            prompt_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{call_id}_{label}"
            (prompt_dir / f"{stem}_system.txt").write_text(system_prompt, encoding="utf-8")
            (prompt_dir / f"{stem}_user.txt").write_text(user_prompt, encoding="utf-8")

        result = self.client.generate_structured(
            system_prompt, user_prompt, response_model, metadata
        )

        if self.run_dir and self.save_responses:
            response_dir = self.run_dir / "responses"
            response_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{call_id}_{label}"
            (response_dir / f"{stem}.json").write_text(
                result.model_dump_json(indent=2), encoding="utf-8"
            )

        if hasattr(self.client, "last_usage"):
            usage = getattr(self.client, "last_usage")
            if usage:
                self.usage_records.append(usage)

        return result


def _resolve_api_key(
    config: LLMConfig,
    fallback_envs: list[str],
    *,
    default: str | None = None,
) -> str:
    env_names = [config.api_key_env] if config.api_key_env else []
    env_names.extend(fallback_envs)
    for name in env_names:
        if not name:
            continue
        value = os.environ.get(name)
        if value:
            return value
    if default is not None:
        return default
    joined = ", ".join(name for name in env_names if name)
    raise EnvironmentError(
        f"API key not found. Set one of: {joined}"
    )


def _record_openai_usage(completion: object) -> LLMUsage:
    usage = getattr(completion, "usage", None)
    return LLMUsage(
        prompt_tokens=getattr(usage, "prompt_tokens", 0) if usage else 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) if usage else 0,
        total_tokens=getattr(usage, "total_tokens", 0) if usage else 0,
    )


def _gemini_retry_delay_seconds(exc: Exception) -> float:
    """Extract suggested retry delay from Gemini rate-limit errors."""
    message = str(exc)
    if exc.__cause__:
        message = f"{message} {exc.__cause__}"
    match = re.search(r"retry in ([0-9.]+)s", message, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.0
    if "429" in message or "RESOURCE_EXHAUSTED" in message.upper():
        return 65.0
    return 1.0


class OpenAICompatibleLLMClient:
    """Structured-output client for OpenAI and OpenAI-compatible APIs."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        fallback_envs: list[str],
        default_api_key: str | None = None,
    ) -> None:
        try:
            from openai import APIConnectionError, APIStatusError, OpenAI, RateLimitError
        except ImportError as exc:
            raise ImportError(
                "openai package is required for this provider. "
                "Install with: pip install 'anchorbreak[openai]'"
            ) from exc

        api_key = _resolve_api_key(config, fallback_envs, default=default_api_key)
        client_kwargs: dict[str, str] = {"api_key": api_key}
        if config.base_url:
            client_kwargs["base_url"] = config.base_url

        self._openai_errors = (APIConnectionError, APIStatusError, RateLimitError)
        self.client = OpenAI(**client_kwargs)
        self.config = config
        self.last_usage: LLMUsage | None = None

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, str] | None = None,
    ) -> T:
        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        max_tokens = resolve_max_output_tokens(self.config, metadata)

        for attempt in range(attempts):
            user_with_schema = build_structured_user_prompt(
                user_prompt,
                response_model,
                attempt=attempt,
                last_error=last_error,
            )
            try:
                if self.config.provider == "openai" and self.config.base_url is None:
                    completion = self.client.beta.chat.completions.parse(
                        model=self.config.model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_with_schema},
                        ],
                        response_format=response_model,
                        temperature=self.config.temperature,
                        max_tokens=max_tokens,
                    )
                    message = completion.choices[0].message
                    if message.parsed is not None:
                        self.last_usage = _record_openai_usage(completion)
                        return message.parsed
                    raise ValueError(message.refusal or "Model returned no parsed output")

                completion = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_with_schema},
                    ],
                    response_format={"type": "json_object"},
                    temperature=self.config.temperature,
                    max_tokens=max_tokens,
                )
                content = completion.choices[0].message.content or ""
                parsed = parse_structured_response(content, response_model)
                self.last_usage = _record_openai_usage(completion)
                return parsed
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Structured parse failed (attempt %d/%d): %s",
                    attempt + 1,
                    attempts,
                    exc,
                )
            except self._openai_errors as exc:
                last_error = exc
                logger.error(
                    "OpenAI-compatible API error (attempt %d/%d): %s",
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt < attempts - 1:
                    time.sleep(1.0)

        raise RuntimeError(
            f"LLM structured generation failed after {attempts} attempts"
        ) from last_error


class OpenAILLMClient(OpenAICompatibleLLMClient):
    """Structured-output client using the official OpenAI Python SDK."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config, fallback_envs=["OPENAI_API_KEY"])


class OllamaLLMClient(OpenAICompatibleLLMClient):
    """Structured-output client for local Ollama (OpenAI-compatible API)."""

    def __init__(self, config: LLMConfig) -> None:
        base_url = config.base_url or os.environ.get(
            "OLLAMA_BASE_URL", "http://localhost:11434/v1"
        )
        merged = config.model_copy(
            update={
                "provider": "openai_compatible",
                "base_url": base_url,
                "api_key_env": config.api_key_env or "OLLAMA_API_KEY",
            }
        )
        super().__init__(
            merged,
            fallback_envs=["OLLAMA_API_KEY"],
            default_api_key="ollama",
        )


class GeminiLLMClient:
    """Structured-output client using the Google GenAI SDK."""

    def __init__(self, config: LLMConfig) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "google-genai package is required for Gemini. "
                "Install with: pip install 'anchorbreak[gemini]'"
            ) from exc

        api_key = _resolve_api_key(config, ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
        self._genai = genai
        self._types = types
        self.client = genai.Client(api_key=api_key)
        self.config = config
        self.last_usage: LLMUsage | None = None
        self._min_request_interval = float(
            os.environ.get("GEMINI_MIN_REQUEST_INTERVAL", "0")
        )
        self._last_request_at = 0.0

    def _throttle(self) -> None:
        if self._min_request_interval <= 0:
            return
        elapsed = time.time() - self._last_request_at
        if elapsed < self._min_request_interval:
            time.sleep(self._min_request_interval - elapsed)

    def _mark_request(self) -> None:
        self._last_request_at = time.time()

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, str] | None = None,
    ) -> T:
        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        max_tokens = resolve_max_output_tokens(self.config, metadata)

        for attempt in range(attempts):
            prompt = (
                f"{system_prompt}\n\n"
                f"{build_structured_user_prompt(user_prompt, response_model, attempt=attempt, last_error=last_error)}"
            )
            try:
                self._throttle()
                response = self.client.models.generate_content(
                    model=self.config.model,
                    contents=prompt,
                    config=self._types.GenerateContentConfig(
                        temperature=self.config.temperature,
                        max_output_tokens=max_tokens,
                        response_mime_type="application/json",
                        response_schema=response_model.model_json_schema(),
                    ),
                )
                self._mark_request()
                text = getattr(response, "text", None) or ""
                if not text and getattr(response, "candidates", None):
                    parts = response.candidates[0].content.parts
                    text = "".join(getattr(part, "text", "") for part in parts)
                parsed = parse_structured_response(text, response_model)
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
                    completion_tokens = getattr(usage, "candidates_token_count", 0) or 0
                    self.last_usage = LLMUsage(
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=prompt_tokens + completion_tokens,
                    )
                return parsed
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Gemini structured parse failed (attempt %d/%d): %s",
                    attempt + 1,
                    attempts,
                    exc,
                )
            except Exception as exc:
                last_error = exc
                logger.error(
                    "Gemini API error (attempt %d/%d): %s",
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt < attempts - 1:
                    delay = _gemini_retry_delay_seconds(exc)
                    logger.info("Retrying Gemini request in %.1fs", delay)
                    time.sleep(delay)

        raise RuntimeError(
            f"Gemini structured generation failed after {attempts} attempts"
        ) from last_error

class AnthropicLLMClient:
    """Structured-output client using the Anthropic Python SDK."""

    def __init__(self, config: LLMConfig) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required for Claude. "
                "Install with: pip install 'anchorbreak[anthropic]'"
            ) from exc

        api_key = _resolve_api_key(config, ["ANTHROPIC_API_KEY"])
        self._anthropic_errors = (
            anthropic.APIConnectionError,
            anthropic.APIStatusError,
            anthropic.RateLimitError,
        )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.config = config
        self.last_usage: LLMUsage | None = None

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, str] | None = None,
    ) -> T:
        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        max_tokens = resolve_max_output_tokens(self.config, metadata)

        for attempt in range(attempts):
            user_with_schema = build_structured_user_prompt(
                user_prompt,
                response_model,
                attempt=attempt,
                last_error=last_error,
            )
            try:
                message = self.client.messages.create(
                    model=self.config.model,
                    max_tokens=max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_with_schema}],
                )
                text_parts = [
                    block.text
                    for block in message.content
                    if getattr(block, "type", None) == "text"
                ]
                parsed = parse_structured_response("".join(text_parts), response_model)
                usage = message.usage
                self.last_usage = LLMUsage(
                    prompt_tokens=usage.input_tokens,
                    completion_tokens=usage.output_tokens,
                    total_tokens=usage.input_tokens + usage.output_tokens,
                )
                return parsed
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning(
                    "Anthropic structured parse failed (attempt %d/%d): %s",
                    attempt + 1,
                    attempts,
                    exc,
                )
            except self._anthropic_errors as exc:
                last_error = exc
                logger.error(
                    "Anthropic API error (attempt %d/%d): %s",
                    attempt + 1,
                    attempts,
                    exc,
                )
                if attempt < attempts - 1:
                    time.sleep(1.0)

        raise RuntimeError(
            f"Anthropic structured generation failed after {attempts} attempts"
        ) from last_error


def _patch_add_x3() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -8,7 +8,8 @@
     x1 = float(features["x1"])
     x2 = float(features["x2"])
+    x3 = float(features["x3"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 0.5 * x1 + 0.2 * x2
+    prediction = 0.5 * x1 + 0.2 * x2 + 0.15 * x3
     return prediction
"""


def _patch_full_linear() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -8,7 +8,8 @@
     x1 = float(features["x1"])
     x2 = float(features["x2"])
+    x3 = float(features["x3"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 0.5 * x1 + 0.2 * x2
+    prediction = 2.0 * x1 + 0.5 * x2 + 0.3 * x3
     return prediction
"""


def _patch_full_linear_after_x3() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -9,8 +9,8 @@
     x2 = float(features["x2"])
     x3 = float(features["x3"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 0.5 * x1 + 0.2 * x2 + 0.15 * x3
+    prediction = 2.0 * x1 + 0.5 * x2 + 0.3 * x3
     return prediction
"""


def _patch_add_interaction() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -9,8 +9,8 @@
     x2 = float(features["x2"])
     x3 = float(features["x3"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 2.0 * x1 + 0.5 * x2 + 0.3 * x3
+    prediction = 2.0 * x1 + 0.5 * x2 + 0.3 * x3 + 0.25 * x1 * x2
     return prediction
"""


def _patch_add_clipping() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -9,7 +9,7 @@
     x2 = float(features["x2"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
     prediction = 0.5 * x1 + 0.2 * x2
-    return prediction
+    return max(-6.0, min(6.0, prediction))
"""


def _patch_interaction_only() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -6,9 +6,9 @@
 def predict(features: dict[str, float]) -> float:
     \"\"\"Predict a continuous target from tabular features.\"\"\"
     x1 = float(features["x1"])
     x2 = float(features["x2"])
-    # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 0.5 * x1 + 0.2 * x2
-    return prediction
+    x3 = float(features["x3"])
+    prediction = 1.5 * x1 * x2 + 0.4 * x3
+    return max(-6.0, min(6.0, prediction))
"""


def _patch_scale_starter() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -9,7 +9,7 @@
     x2 = float(features["x2"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
-    prediction = 0.5 * x1 + 0.2 * x2
+    prediction = 1.2 * (0.5 * x1 + 0.2 * x2)
     return prediction
"""


def _patch_syntax_error() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -9,7 +9,7 @@
     x2 = float(features["x2"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
     prediction = 0.5 * x1 + 0.2 * x2
-    return prediction
+    return prediction syntax_error
"""


def _patch_syntax_repair() -> str:
    return """--- a/method.py
+++ b/method.py
@@ -9,7 +9,7 @@
     x2 = float(features["x2"])
     # Starter uses only two features; x3/x4 may matter on hidden regimes.
     prediction = 0.5 * x1 + 0.2 * x2
-    return prediction syntax_error
+    return prediction
"""


_MOCK_HYPOTHESES = [
    Hypothesis(
        hypothesis_id="hyp_001",
        title="Add x3 feature weight",
        family="feature_engineering",
        rationale="Hidden regimes may depend on x3.",
        proposed_change="Extend predict() with an x3 term.",
        expected_effect="Lower prediction error on hidden cases.",
        risks=["May overfit one regime"],
        estimated_gain=0.6,
        uncertainty_value=0.4,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_002",
        title="Use full linear weights",
        family="optimization",
        rationale="Stronger linear coefficients should reduce error.",
        proposed_change="Set linear weights to 2.0/0.5/0.3.",
        expected_effect="Improved score on linear regimes.",
        risks=["May miss interaction regimes"],
        estimated_gain=0.5,
        uncertainty_value=0.3,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_003",
        title="Add interaction term",
        family="interaction_modeling",
        rationale="Nonlinear coupling may improve predictions.",
        proposed_change="Add x1*x2 interaction to predict().",
        expected_effect="Better fit on interaction regimes.",
        risks=["More complex function"],
        estimated_gain=0.4,
        uncertainty_value=0.2,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_004",
        title="Clip predictions",
        family="robustness",
        rationale="Clipping may reduce outlier penalty.",
        proposed_change="Clip predict() output to [-6, 6].",
        expected_effect="More stable predictions.",
        risks=["May cap useful signal"],
        estimated_gain=0.3,
        uncertainty_value=0.5,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_005",
        title="Scale starter weights",
        family="optimization",
        rationale="Greedy refinement of current linear weights.",
        proposed_change="Multiply starter weights by 1.2.",
        expected_effect="Small incremental gain.",
        risks=["Diminishing returns"],
        estimated_gain=0.2,
        uncertainty_value=0.2,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
]

_MOCK_DIVERSE_HYPOTHESES = [
    Hypothesis(
        hypothesis_id="hyp_ab_001",
        title="Add x3 feature weight",
        family="feature_engineering",
        rationale="Hidden regimes may depend on x3.",
        proposed_change="Extend predict() with an x3 term.",
        expected_effect="Lower prediction error.",
        estimated_gain=0.7,
        uncertainty_value=0.5,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_ab_002",
        title="Clip predictions",
        family="robustness",
        rationale="Clipping may reduce outlier penalty.",
        proposed_change="Clip predict() output.",
        expected_effect="More stable predictions.",
        estimated_gain=0.4,
        uncertainty_value=0.6,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_ab_003",
        title="Use full linear weights",
        family="optimization",
        rationale="Stronger linear coefficients should reduce error.",
        proposed_change="Set linear weights to 2.0/0.5/0.3.",
        expected_effect="Improved linear fit.",
        estimated_gain=0.6,
        uncertainty_value=0.4,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
    Hypothesis(
        hypothesis_id="hyp_ab_004",
        title="Interaction-only predictor",
        family="interaction_modeling",
        rationale="Test a nonlinear interaction-focused model.",
        proposed_change="Use x1*x2 interaction predictor.",
        expected_effect="Better interaction-regime fit.",
        estimated_gain=0.5,
        uncertainty_value=0.5,
        estimated_cost=0.2,
        implementation_risk=0.1,
    ),
]

_MOCK_COUNTER_HYPOTHESIS = Hypothesis(
    hypothesis_id="hyp_counter",
    title="Challenge linear tuning with interactions",
    family="interaction_modeling",
    rationale="Repeated linear tuning may miss nonlinear structure.",
    proposed_change="Switch to an interaction-focused predict() implementation.",
    expected_effect="May outperform pure linear refinement.",
    estimated_gain=0.6,
    uncertainty_value=0.7,
    estimated_cost=0.2,
    implementation_risk=0.1,
    is_counter_hypothesis=True,
)

_PATCH_BY_HYPOTHESIS_ID: dict[str, str] = {
    "hyp_ab_001": _patch_add_x3(),
    "hyp_ab_002": _patch_add_clipping(),
    "hyp_ab_003": _patch_full_linear(),
    "hyp_ab_004": _patch_interaction_only(),
    "hyp_counter": _patch_interaction_only(),
    "hyp_001": _patch_add_x3(),
    "hyp_002": _patch_full_linear(),
    "hyp_003": _patch_add_interaction(),
    "hyp_004": _patch_add_clipping(),
    "hyp_005": _patch_scale_starter(),
}

_MOCK_CODE_EDITS = [
    CodeEdit(
        explanation="Add x3 feature to predict().",
        patch=_patch_add_x3(),
        files_modified=["method.py"],
    ),
    CodeEdit(
        explanation="Use stronger linear weights.",
        patch=_patch_full_linear_after_x3(),
        files_modified=["method.py"],
    ),
    CodeEdit(
        explanation="Add interaction term.",
        patch=_patch_add_interaction(),
        files_modified=["method.py"],
    ),
    CodeEdit(
        explanation="Clip predictions for robustness.",
        patch=_patch_add_clipping(),
        files_modified=["method.py"],
    ),
    CodeEdit(
        explanation="Scale starter weights slightly.",
        patch=_patch_scale_starter(),
        files_modified=["method.py"],
    ),
]


class MockLLMClient:
    """Deterministic LLM client for offline tests and mock baseline runs."""

    def __init__(self, inject_syntax_error_on: int | None = None) -> None:
        self.inject_syntax_error_on = inject_syntax_error_on
        self.call_log: list[dict[str, str]] = []
        self.last_usage: LLMUsage | None = LLMUsage(
            prompt_tokens=10, completion_tokens=20, total_tokens=30, estimated_cost=0.0
        )

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        metadata: dict[str, str] | None = None,
    ) -> T:
        meta = metadata or {}
        purpose = meta.get("purpose", "")
        self.call_log.append({"purpose": purpose, **meta})

        if response_model is DiverseHypothesesResponse:
            count = int(meta.get("count", "4"))
            hyps = _MOCK_DIVERSE_HYPOTHESES[:count]
            return response_model.model_validate({"hypotheses": [h.model_dump() for h in hyps]})  # type: ignore[return-value]

        if response_model is Hypothesis:
            purpose = meta.get("purpose", "")
            if purpose == "counter_hypothesis":
                return response_model.model_validate(_MOCK_COUNTER_HYPOTHESIS.model_dump())  # type: ignore[return-value]
            idx = int(meta.get("experiment_index", len(self.call_log)))
            hypothesis = _MOCK_HYPOTHESES[min(idx, len(_MOCK_HYPOTHESES) - 1)]
            return response_model.model_validate(hypothesis.model_dump())  # type: ignore[return-value]

        if response_model is CodeEdit:
            if purpose == "repair":
                return response_model.model_validate({
                    "explanation": "Remove accidental syntax error while preserving hypothesis.",
                    "patch": _patch_syntax_repair(),
                    "files_modified": ["method.py"],
                })  # type: ignore[return-value]

            hyp_id = meta.get("hypothesis_id", "")
            if hyp_id in _PATCH_BY_HYPOTHESIS_ID:
                return response_model.model_validate({
                    "explanation": f"Apply patch for {hyp_id}",
                    "patch": _PATCH_BY_HYPOTHESIS_ID[hyp_id],
                    "files_modified": ["method.py"],
                })  # type: ignore[return-value]

            idx = int(meta.get("experiment_index", "0"))
            edit = _MOCK_CODE_EDITS[min(idx, len(_MOCK_CODE_EDITS) - 1)]
            if (
                self.inject_syntax_error_on is not None
                and idx == self.inject_syntax_error_on
            ):
                edit = CodeEdit(
                    explanation="Injected syntax error for repair testing.",
                    patch=_patch_syntax_error(),
                    files_modified=["method.py"],
                )
            return response_model.model_validate(edit.model_dump())  # type: ignore[return-value]

        raise ValueError(f"MockLLMClient does not support response model {response_model}")


def create_llm_client(
    config: LLMConfig,
    run_dir: Path | None = None,
    *,
    use_mock: bool = False,
    save_prompts: bool = True,
    save_responses: bool = True,
) -> LLMClient:
    """Create an LLM client, optionally wrapped with logging."""
    if use_mock:
        inner: LLMClient = MockLLMClient()
    elif config.provider == "openai":
        inner = OpenAILLMClient(config)
    elif config.provider == "openai_compatible":
        inner = OpenAICompatibleLLMClient(
            config,
            fallback_envs=[config.api_key_env or "OPENROUTER_API_KEY"],
        )
    elif config.provider == "gemini":
        inner = GeminiLLMClient(config)
    elif config.provider == "ollama":
        inner = OllamaLLMClient(config)
    elif config.provider == "anthropic":
        inner = AnthropicLLMClient(config)
    else:
        raise ValueError(f"Unsupported LLM provider: {config.provider}")

    if run_dir is None:
        return inner

    return LoggingLLMClient(
        client=inner,
        run_dir=run_dir,
        save_prompts=save_prompts,
        save_responses=save_responses,
    )
