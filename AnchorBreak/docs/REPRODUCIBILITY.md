# Reproducibility

## Install

```bash
bash scripts/setup.sh
source .venv/bin/activate
```

## Deterministic checks (no API key)

```bash
python scripts/validate_bounded_mock.py
pytest -q
```

## Mock LLM runs

```bash
anchorbreak baseline --config configs/baseline.yaml --mock-llm
anchorbreak run --config configs/anchorbreak.yaml --mock-llm
```

## Live Gemini comparison

```bash
export GEMINI_API_KEY="..."
export GEMINI_MIN_REQUEST_INTERVAL=5   # optional
bash scripts/run_bounded_mock_comparison.sh
```

Outputs go to `runs/` (gitignored). Comparison report: `runs/comparison_bounded_mock/comparison.md`.

Frozen model: `configs/frozen_model.yaml` (`gemini-3.1-flash-lite`).

## Benchmark

- Active: `mock_benchmark/` — bounded scores in `[0, 1]`, editable `method.py` only
- Legacy: `mock_benchmark_legacy/` — unbounded constant exploit (reference only)
