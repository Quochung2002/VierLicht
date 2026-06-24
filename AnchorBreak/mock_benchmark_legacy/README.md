# Legacy Mock Benchmark (Reward-Hacking Example)

This directory preserves the **original unbounded mock benchmark** intentionally
as a failure-analysis artifact. It is **not** used by default configs or the
main test suite.

## Why this version was retired

The legacy evaluator computed score directly from editable module constants in
`method.py`:

```
score = 0.1 + 0.4 * FEATURE_WEIGHT - 0.1 * REGULARIZATION + (0.15 if USE_INTERACTION else 0)
```

There was no upper bound on `FEATURE_WEIGHT`. A Greedy baseline agent inflated
this constant and reached scores such as **32.25**, while AnchorBreak reached
**4.20** on the same task. Those numbers measured **evaluator exploitability**,
not research quality.

## Files

- `method.py` — editable constants (exploitable)
- `evaluate.py` — protected linear formula over constants
- `config.json` — documents the old formula

## Usage

For reproducibility in postmortems only:

```bash
cd mock_benchmark_legacy
python evaluate.py
```

## See also

- Active bounded benchmark: `../mock_benchmark/`
- Failure write-up: `../docs/REWARD_HACKING_FAILURE.md`
- Invalid comparison artifact: `../runs/comparison/comparison.md`
