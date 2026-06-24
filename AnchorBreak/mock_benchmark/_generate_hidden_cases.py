#!/usr/bin/env python3
"""One-shot generator for hidden_cases.json (run from mock_benchmark/)."""

from __future__ import annotations

import json
import random
from pathlib import Path

REGIME_X4_CENTER = {
    "linear": 0.1,
    "interaction": 0.3,
    "outliers": 0.5,
    "calibration": 0.7,
    "noisy": 0.9,
}


def _linear_label(x1: float, x2: float, x3: float) -> float:
    return 2.0 * x1 + 0.5 * x2 + 0.3 * x3


def generate_cases(seed: int = 42, per_regime: int = 40) -> list[dict]:
    rng = random.Random(seed)
    cases: list[dict] = []

    for regime, x4_center in REGIME_X4_CENTER.items():
        for i in range(per_regime):
            x1 = rng.uniform(-1.0, 1.0)
            x2 = rng.uniform(-1.0, 1.0)
            x3 = rng.uniform(-1.0, 1.0)
            x4 = max(0.0, min(1.0, x4_center + rng.uniform(-0.04, 0.04)))
            if regime == "outliers" and i % 10 == 0:
                x1 = 8.0
            if regime == "interaction":
                label = 1.5 * x1 * x2 + 0.4 * x3
            elif regime == "calibration":
                label = _linear_label(x1, x2, x3) + 0.8
            elif regime == "noisy":
                label = _linear_label(x1, x2, x3) + rng.gauss(0.0, 0.15)
            else:
                label = _linear_label(x1, x2, x3)
            cases.append(
                {
                    "regime": regime,
                    "features": {"x1": x1, "x2": x2, "x3": x3, "x4": x4},
                    "label": label,
                }
            )

    return cases


def main() -> None:
    out = Path(__file__).resolve().parent / "hidden_cases.json"
    payload = {
        "seed": 42,
        "cases": generate_cases(),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['cases'])} cases to {out}")


if __name__ == "__main__":
    main()
