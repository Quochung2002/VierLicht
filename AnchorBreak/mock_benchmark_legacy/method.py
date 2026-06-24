"""Editable method file for the mock benchmark."""

FEATURE_WEIGHT = 1.0
REGULARIZATION = 0.0
USE_INTERACTION = False
RAISE_ERROR = False


def compute_features() -> float:
    """Compute a feature score from configurable parameters."""
    base = FEATURE_WEIGHT * 0.5
    if USE_INTERACTION:
        base += FEATURE_WEIGHT * REGULARIZATION * 0.3
    return base
