"""Tests for structured JSON output parsing."""

from anchorbreak.schemas import CodeEdit, Hypothesis
from anchorbreak.structured_output import (
    looks_like_schema_definition,
    parse_structured_response,
    schema_instruction,
)


def test_schema_instruction_contains_title():
    text = schema_instruction(Hypothesis)
    assert "hypothesis_id" in text
    assert "JSON schema" in text


def test_code_edit_schema_instruction_uses_example_not_schema():
    text = schema_instruction(CodeEdit)
    assert "explanation" in text
    assert "files_modified" in text
    assert "Do NOT return JSON Schema" in text
    assert "Example shape:" in text
    assert "model_json_schema" not in text


def test_looks_like_schema_definition():
    assert looks_like_schema_definition({"type": "object", "description": "A code edit"})
    assert not looks_like_schema_definition(
        {"explanation": "x", "patch": "@@\n", "files_modified": ["method.py"]}
    )


def test_reject_schema_echo_for_code_edit():
    raw = '{"type": "object", "description": "A code edit", "properties": {}}'
    try:
        parse_structured_response(raw, CodeEdit)
        raise AssertionError("expected schema echo to be rejected")
    except ValueError as exc:
        assert "schema definition" in str(exc)


def test_parse_fenced_json():
    raw = """```json
{
  "hypothesis_id": "hyp_001",
  "title": "Test",
  "family": "optimization",
  "rationale": "Because",
  "proposed_change": "Change weight",
  "expected_effect": "Higher score"
}
```"""
    hyp = parse_structured_response(raw, Hypothesis)
    assert hyp.hypothesis_id == "hyp_001"
    assert hyp.family == "optimization"


def test_parse_code_edit_normalizes_patch_paths():
    raw = """{
      "explanation": "test",
      "patch": "--- a/methods/MyMethod.py\\n+++ b/methods/MyMethod.py\\n@@ -1,1 +1,1 @@\\n-old\\n+new\\n",
      "files_modified": ["methods/MyMethod.py"]
    }"""
    edit = parse_structured_response(raw, CodeEdit)
    assert edit.patch.startswith("--- methods/MyMethod.py")
    assert "+++ methods/MyMethod.py" in edit.patch


def test_parse_embedded_json():
    raw = 'Here is the result:\n{"hypothesis_id":"hyp_002","title":"T","family":"arch","rationale":"r","proposed_change":"p","expected_effect":"e"}'
    hyp = parse_structured_response(raw, Hypothesis)
    assert hyp.hypothesis_id == "hyp_002"
    assert hyp.family == "architecture"
