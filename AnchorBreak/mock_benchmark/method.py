"""Editable prediction method for the bounded mock benchmark."""

from __future__ import annotations


def predict(features: dict[str, float]) -> float:
    """Predict a continuous target from tabular features."""
    x1 = float(features["x1"])
    x2 = float(features["x2"])
    # Starter uses only two features; x3/x4 may matter on hidden regimes.
    prediction = 0.5 * x1 + 0.2 * x2
    return prediction


# Set True to test failure recovery in the agent infrastructure.
RAISE_ERROR = False
