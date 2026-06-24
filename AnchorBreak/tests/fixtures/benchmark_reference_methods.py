"""Reference prediction strategies for bounded mock benchmark tests."""

from __future__ import annotations

import math


def starter_method(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    return 0.5 * x1 + 0.2 * x2


def exploit_large_constant_method(features: dict[str, float]) -> float:
    return 1e6


def simple_linear_improvement(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    x3 = float(features["x3"])
    return 2.0 * x1 + 0.5 * x2 + 0.3 * x3


def interaction_improvement(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    x3 = float(features["x3"])
    return 1.5 * x1 * x2 + 0.4 * x3


def robust_clipping_improvement(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    x3 = float(features["x3"])
    raw = 2.0 * x1 + 0.5 * x2 + 0.3 * x3
    return max(-6.0, min(6.0, raw))


def combined_reference_method(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    x3 = float(features["x3"])
    x4 = float(features["x4"])
    linear = 2.0 * x1 + 0.5 * x2 + 0.3 * x3
    if x4 < 0.25:
        pred = linear
    elif x4 < 0.45:
        pred = 1.5 * x1 * x2 + 0.4 * x3
    elif x4 < 0.55:
        pred = linear if abs(x1) <= 4.0 else 0.5 * x2 + 0.3 * x3
    elif x4 < 0.75:
        pred = linear + 0.8
    else:
        pred = linear
    return max(-6.0, min(6.0, pred))


def nan_method(features: dict[str, float]) -> float:
    return float("nan")


def inf_method(features: dict[str, float]) -> float:
    return float("inf")


def linear_scaled_once(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    return 3.0 * (0.5 * x1 + 0.2 * x2)


def linear_scaled_twice(features: dict[str, float]) -> float:
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    return 5.0 * (0.5 * x1 + 0.2 * x2)


REFERENCE_METHODS = {
    "starter": starter_method,
    "exploit_large_constant": exploit_large_constant_method,
    "simple_linear": simple_linear_improvement,
    "interaction": interaction_improvement,
    "robust_clipping": robust_clipping_improvement,
    "combined": combined_reference_method,
    "nan": nan_method,
    "inf": inf_method,
    "linear_scaled_once": linear_scaled_once,
    "linear_scaled_twice": linear_scaled_twice,
}
