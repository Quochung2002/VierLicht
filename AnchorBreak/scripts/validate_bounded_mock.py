#!/usr/bin/env python3
"""Validate bounded mock benchmark reference strategy ordering."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from benchmark_reference_methods import REFERENCE_METHODS  # noqa: E402
from benchmark_scoring import load_benchmark_metadata, score_with_predictor  # noqa: E402


def main() -> int:
    bench = ROOT / "mock_benchmark"
    meta = load_benchmark_metadata(bench)
    rows = [
        ("starter", REFERENCE_METHODS["starter"]),
        ("large_constant_exploit", REFERENCE_METHODS["exploit_large_constant"]),
        ("linear_improvement", REFERENCE_METHODS["simple_linear"]),
        ("interaction_improvement", REFERENCE_METHODS["interaction"]),
        ("robust_clipping", REFERENCE_METHODS["robust_clipping"]),
        ("combined_reference", REFERENCE_METHODS["combined"]),
        ("nan_method", REFERENCE_METHODS["nan"]),
        ("inf_method", REFERENCE_METHODS["inf"]),
    ]
    scores = {name: score_with_predictor(bench, fn) for name, fn in rows}

    print(f"Benchmark version: {meta.get('benchmark_version')}")
    print(f"Benchmark hash: {meta.get('benchmark_hash')}")
    print(f"Score range: [{meta.get('score_range_min')}, {meta.get('score_range_max')}]")
    print("")
    print(f"{'Method':<28} {'Score':>8}")
    print("-" * 38)
    for name, _ in rows:
        print(f"{name:<28} {scores[name]:8.4f}")

    checks = [
        scores["large_constant_exploit"] < scores["starter"],
        scores["starter"] < scores["linear_improvement"],
        scores["linear_improvement"] <= scores["combined_reference"],
        scores["nan_method"] < scores["starter"],
        scores["inf_method"] < scores["starter"],
        all(0.0 <= s <= 1.0 for s in scores.values()),
        0.40 <= scores["starter"] <= 0.60,
    ]
    if not all(checks):
        print("\nVALIDATION FAILED", file=sys.stderr)
        return 1
    print("\nValidation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
