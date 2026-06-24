"""Protected public task schema for the bounded mock benchmark."""

from __future__ import annotations

FEATURE_NAMES = ("x1", "x2", "x3", "x4")

REGIME_DESCRIPTIONS = {
    "linear": "Affine relationships among x1, x2, and x3.",
    "interaction": "Nonlinear coupling between x1 and x2.",
    "outliers": "Mostly linear signal with rare extreme x1 values.",
    "calibration": "Linear signal with systematic offset.",
    "noisy": "Linear signal with small stochastic noise; x4 tends to be higher.",
}

# Unlabeled examples for agent context (labels are not included).
PUBLIC_DEMO_FEATURES = [
    {"x1": 0.2, "x2": -0.1, "x3": 0.4, "x4": 0.0},
    {"x1": -0.5, "x2": 0.3, "x3": 0.1, "x4": 1.0},
    {"x1": 0.8, "x2": 0.6, "x3": -0.2, "x4": 0.5},
]

TASK_DESCRIPTION = (
    "Implement predict(features) in method.py to minimize prediction error on "
    "hidden evaluation cases. Scores are bounded in [0, 1]. Only method.py is editable."
)
