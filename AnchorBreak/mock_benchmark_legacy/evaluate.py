"""Protected evaluation script for the mock benchmark."""

import sys

import method


def compute_score() -> float:
    """Compute deterministic score from method parameters."""
    weight = method.FEATURE_WEIGHT
    reg = method.REGULARIZATION
    interaction_bonus = 0.15 if method.USE_INTERACTION else 0.0
    return 0.1 + 0.4 * weight - 0.1 * reg + interaction_bonus


def main() -> int:
    if method.RAISE_ERROR:
        print("error: intentional failure triggered", file=sys.stderr)
        return 1

    score = compute_score()
    print(f"score: {score:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
