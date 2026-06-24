# Bounded Mock Benchmark

A deterministic tabular prediction task for comparing Greedy Baseline and
AnchorBreak agents without unbounded reward hacking.

## Task

Implement `predict(features)` in `method.py`. The evaluator calls your function
on **hidden labeled cases** and returns a bounded score in `[0, 1]`.

## Files

| File | Access |
|------|--------|
| `method.py` | Editable |
| `evaluate.py` | Protected |
| `data.py` | Protected |
| `hidden_cases.json` | Protected |
| `config.json` | Protected |

## Features

- `x1`, `x2`, `x3`, `x4` — continuous inputs (`x4` may correlate with hidden regime structure)
- Hidden regimes include linear signal, interactions, outliers, calibration bias,
  and light noise (see `data.py` for regime descriptions without labels).

## Running manually

```bash
python evaluate.py
```

Expected starter output is near `score: 0.50` (exact value depends on hidden cases).

## Scoring

Scores are `1 - mean(normalized_error)` clamped to `[0, 1]`. Invalid predictions
(NaN, infinity, extreme magnitudes, exceptions) receive maximum per-example
penalty.

## Failure injection

Set `RAISE_ERROR = True` in `method.py` to test agent failure recovery.

## Legacy benchmark

The retired constant-based benchmark is preserved in `../mock_benchmark_legacy/`.
