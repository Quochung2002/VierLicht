"""Protected evaluation for the bounded mock benchmark."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

ERROR_SCALE = 1.5
PRED_LIMIT = 50.0


def _load_hidden_cases() -> list[dict[str, Any]]:
    path = Path(__file__).resolve().parent / "hidden_cases.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return list(payload["cases"])


def _prediction_error(pred: float, label: float) -> float:
    return min(abs(pred - label) / ERROR_SCALE, 1.0)


def _score_prediction(pred: object, label: float) -> float:
    if not isinstance(pred, (int, float)):
        return 1.0
    value = float(pred)
    if not math.isfinite(value):
        return 1.0
    if abs(value) > PRED_LIMIT:
        return 1.0
    return _prediction_error(value, label)


def compute_score(cases: list[dict[str, Any]] | None = None) -> float:
    """Return bounded score in [0, 1] from mean prediction error."""
    import method

    if cases is None:
        cases = _load_hidden_cases()
    if not cases:
        return 0.0

    total_error = 0.0
    for case in cases:
        features = case["features"]
        label = float(case["label"])
        try:
            pred = method.predict(features)
        except Exception:
            total_error += 1.0
            continue
        total_error += _score_prediction(pred, label)

    mean_error = total_error / len(cases)
    score = 1.0 - mean_error
    return max(0.0, min(1.0, score))


def main() -> int:
    import method

    if method.RAISE_ERROR:
        print("error: intentional failure triggered", file=sys.stderr)
        return 1

    score = compute_score()
    print(f"score: {score:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
