"""Helpers for JSON-schema structured LLM responses."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_CODE_EDIT_EXAMPLE = """{
  "explanation": "Increase the neighbor list size to explore more candidates.",
  "patch": "--- methods/MyMethod.py\\n+++ methods/MyMethod.py\\n@@ -44,7 +44,7 @@\\n         for item in next_item_dict:\\n             counter = Counter(next_item_dict[item])\\n-            next_item_map[item] = [i[0] for i in counter.most_common(100)]\\n+            next_item_map[item] = [i[0] for i in counter.most_common(200)]\\n",
  "files_modified": ["methods/MyMethod.py"]
}"""


def looks_like_schema_definition(data: object) -> bool:
    """Detect when a model echoed JSON Schema metadata instead of an instance."""
    if not isinstance(data, dict):
        return False
    schema_keys = {"type", "properties", "description", "title", "$defs", "required"}
    if "properties" in data and "type" in data:
        return True
    keys = set(data.keys())
    if keys and keys <= schema_keys:
        return True
    if keys == {"description", "type"}:
        return True
    return False


def schema_instruction(response_model: type[BaseModel]) -> str:
    """Appendable instruction that asks the model for schema-conformant JSON."""
    if response_model.__name__ == "CodeEdit":
        return (
            "\n\nReturn one JSON object only. Do NOT return JSON Schema metadata "
            "(no top-level \"type\", \"properties\", or \"description\" fields).\n"
            "Fill in real values for exactly these three keys:\n"
            "- explanation: short string\n"
            "- patch: complete unified diff string (use \\n between lines)\n"
            "- files_modified: array of edited relative paths\n\n"
            "Hunk headers (@@ ... @@) must match the numbered source lines in the prompt.\n"
            "Example shape:\n"
            f"{_CODE_EDIT_EXAMPLE}"
        )

    schema = json.dumps(response_model.model_json_schema(), indent=2)
    return (
        "\n\nRespond with a single JSON object that conforms to this JSON schema. "
        "Output only raw JSON with no markdown fences or commentary:\n"
        f"{schema}"
    )


def parse_retry_hint(response_model: type[BaseModel], error: Exception) -> str:
    """Extra user-message text appended after a failed structured parse."""
    message = str(error)
    if response_model.__name__ == "CodeEdit":
        return (
            "\n\nPREVIOUS RESPONSE REJECTED: "
            f"{message}\n"
            "Return a JSON object with explanation, patch, and files_modified filled in. "
            "Do not return JSON Schema. The patch must be a unified diff against the "
            "numbered source shown above."
        )
    return (
        "\n\nPREVIOUS RESPONSE REJECTED: "
        f"{message}\n"
        "Return corrected raw JSON only."
    )


def build_structured_user_prompt(
    user_prompt: str,
    response_model: type[BaseModel],
    *,
    attempt: int = 0,
    last_error: Exception | None = None,
) -> str:
    """Build the user prompt suffix for structured-output LLM calls."""
    text = user_prompt + schema_instruction(response_model)
    if attempt > 0 and last_error is not None:
        text += parse_retry_hint(response_model, last_error)
    return text


def parse_structured_response(text: str, response_model: type[T]) -> T:
    """Parse model text into a validated Pydantic object."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty model response")

    fence = re.match(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()

    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response is not valid JSON: {exc}") from exc

    if looks_like_schema_definition(data):
        raise ValueError(
            "Model returned a JSON schema definition instead of a data instance"
        )

    try:
        result = response_model.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"Response failed schema validation: {exc}") from exc

    if response_model.__name__ == "CodeEdit":
        from anchorbreak.code_editor import normalize_patch_text

        normalized_patch = normalize_patch_text(result.patch)  # type: ignore[attr-defined]
        if "@@" not in normalized_patch:
            raise ValueError("Patch is missing unified diff hunk headers (@@ ... @@)")
        if result.patch != normalized_patch:  # type: ignore[attr-defined]
            result = result.model_copy(update={"patch": normalized_patch})

    return result
