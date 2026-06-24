"""Validate bounded-mock method.py predict() contract before evaluation."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import sys
from pathlib import Path
from types import ModuleType

from anchorbreak.schemas import ContractValidationResult

FORBIDDEN_PATH_PATTERNS = (
    "hidden_cases.json",
    "evaluate.py",
    "data.py",
    "config.json",
    "../",
    "..\\",
)

DEFAULT_SAMPLE_INPUTS: list[dict[str, float]] = [
    {"x1": 0.5, "x2": -0.2, "x3": 1.0, "x4": 0.0},
    {"x1": -1.2, "x2": 0.0, "x3": -0.4, "x4": 1.0},
    {"x1": 0.0, "x2": 0.0, "x3": 0.0, "x4": 0.5},
    {"x1": 3.5, "x2": -2.1, "x3": 0.8, "x4": 0.0},
    {"x1": -4.0, "x2": 1.5, "x3": -1.0, "x4": 1.0},
]


def _load_method_module(workspace: Path) -> tuple[ModuleType | None, str | None, str | None]:
    method_path = workspace / "method.py"
    if not method_path.exists():
        return None, "missing_method_file", "method.py not found"

    try:
        source = method_path.read_text(encoding="utf-8")
        ast.parse(source, filename=str(method_path))
    except SyntaxError as exc:
        return None, "syntax_error", str(exc)

    for pattern in FORBIDDEN_PATH_PATTERNS:
        if pattern in source:
            return None, "forbidden_file_reference", f"method.py references forbidden path: {pattern}"

    module_name = f"_anchorbreak_method_{abs(hash(workspace)) % 10_000_000}"
    spec = importlib.util.spec_from_file_location(module_name, method_path)
    if spec is None or spec.loader is None:
        return None, "import_error", "Could not create module spec for method.py"

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        return None, "import_error", f"{type(exc).__name__}: {exc}"
    finally:
        sys.modules.pop(module_name, None)

    return module, None, None


def _callable_accepts_features(predict_fn: object) -> tuple[bool, str | None]:
    if not callable(predict_fn):
        return False, "predict is not callable"
    try:
        sig = inspect.signature(predict_fn)
    except (TypeError, ValueError) as exc:
        return False, f"Could not inspect predict signature: {exc}"

    params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) != 1:
        return False, (
            f"predict must accept exactly one positional argument (features dict); "
            f"got {len(params)} positional parameters"
        )
    return True, None


def _normalize_output(value: object) -> tuple[float | None, str | None, str | None]:
    if isinstance(value, bool):
        return None, "boolean_return", "predict returned bool, expected finite scalar"
    if not isinstance(value, (int, float)):
        return None, "invalid_return_type", f"predict returned {type(value).__name__}, expected finite scalar"
    number = float(value)
    if math.isnan(number):
        return None, "nan_return", "predict returned NaN"
    if math.isinf(number):
        return None, "infinite_return", "predict returned infinity"
    return number, None, None


def validate_method_contract(
    workspace: Path,
    *,
    sample_inputs: list[dict[str, float]] | None = None,
) -> ContractValidationResult:
    """Validate predict(features) contract in an experiment workspace."""
    samples = sample_inputs or DEFAULT_SAMPLE_INPUTS
    module, error_type, error_message = _load_method_module(workspace)
    if module is None:
        return ContractValidationResult(
            passed=False,
            error_type=error_type,
            error_message=error_message,
            sample_outputs=[],
        )

    predict_fn = getattr(module, "predict", None)
    if predict_fn is None:
        return ContractValidationResult(
            passed=False,
            error_type="missing_predict",
            error_message="predict function is missing",
            sample_outputs=[],
        )

    ok, sig_error = _callable_accepts_features(predict_fn)
    if not ok:
        return ContractValidationResult(
            passed=False,
            error_type="wrong_signature",
            error_message=sig_error,
            sample_outputs=[],
        )

    outputs: list[float] = []
    for sample in samples:
        features = dict(sample)
        try:
            result = predict_fn(features)
        except Exception as exc:
            return ContractValidationResult(
                passed=False,
                error_type="runtime_exception",
                error_message=f"Runtime error on sample input: {type(exc).__name__}({exc})",
                sample_outputs=outputs,
            )

        if features != sample:
            return ContractValidationResult(
                passed=False,
                error_type="input_mutation",
                error_message="predict mutated the input features dictionary",
                sample_outputs=outputs,
            )

        value, out_type, out_msg = _normalize_output(result)
        if value is None:
            return ContractValidationResult(
                passed=False,
                error_type=out_type,
                error_message=out_msg,
                sample_outputs=outputs,
            )
        outputs.append(value)

    if len(outputs) >= 2:
        first_features = dict(samples[0])
        try:
            repeat = predict_fn(first_features)
            repeat_value, _, _ = _normalize_output(repeat)
            if repeat_value is None or repeat_value != outputs[0]:
                return ContractValidationResult(
                    passed=False,
                    error_type="non_deterministic",
                    error_message="predict returned different values for repeated identical input",
                    sample_outputs=outputs,
                )
        except Exception as exc:
            return ContractValidationResult(
                passed=False,
                error_type="runtime_exception",
                error_message=f"Runtime error on repeated sample input: {type(exc).__name__}({exc})",
                sample_outputs=outputs,
            )

    return ContractValidationResult(
        passed=True,
        error_type=None,
        error_message=None,
        sample_outputs=outputs,
    )
