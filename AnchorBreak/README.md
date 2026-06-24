# AnchorBreak

Semi-autonomous ML research agent comparing a **Greedy Baseline** vs **AnchorBreak** (hypothesis diversity + counter-hypotheses) on a bounded mock benchmark.

## Setup

```bash
bash scripts/setup.sh
source .venv/bin/activate
pytest -q
python scripts/validate_bounded_mock.py
```

## Usage

```bash
# Inspect task (no LLM)
anchorbreak inspect --config configs/mock_task.yaml

# Mock LLM (no API key)
anchorbreak baseline --config configs/baseline.yaml --mock-llm
anchorbreak run --config configs/anchorbreak.yaml --mock-llm

# Live Gemini comparison
export GEMINI_API_KEY="..."
bash scripts/run_bounded_mock_comparison.sh

# Local Ollama (no API key)
ollama pull qwen2.5-coder:14b
cp configs/frozen_model.ollama.example.yaml configs/frozen_model.yaml
anchorbreak run --config configs/anchorbreak.yaml
```

## MLRC-Bench tasks

Clone [MLRC-Bench](https://github.com/yunx-z/MLRC-Bench) beside this repo (or set `MLRC_ROOT`):

```bash
# sibling layout: anchor_break/  MLRC-Bench/
export GEMINI_API_KEY="..."
export MLRC_ROOT="../MLRC-Bench"   # optional if cloned as ../MLRC-Bench

# List tasks
python scripts/generate_mlrc_config.py --list

# Generate config for any task (also done automatically by run.sh if missing)
python scripts/generate_mlrc_config.py meta-learning

# Run locally (CPU-only tasks like product-recommendation need a task conda env)
TASK=product-recommendation TASK_ENV=product-recommendation RUN_LOCAL=1 \
  bash scripts/run.sh --worker

# Any other MLRC task
TASK=machine_unlearning RUN_LOCAL=1 bash scripts/run.sh --worker

# Slurm submit
TASK=base-competition bash scripts/run.sh
```

Task-specific conda envs: create from each task's `scripts/environment.yml` under MLRC-Bench, or set `TASK_PYTHON` to the env's `python` binary. AnchorBreak itself runs in `.venv`; benchmark eval uses the task env.

Configs live in `configs/mlrc/<task>.yaml`. Mock LLM (`--mock-llm`) is not supported for MLRC tasks.

Set the LLM in `configs/frozen_model.yaml` (see `configs/frozen_model.example.yaml` or `configs/frozen_model.ollama.example.yaml` for local Ollama) or run the model bakeoff. Experiment outputs go to `runs/` and are gitignored.

## Layout

| Path | Role |
|------|------|
| `src/anchorbreak/` | Core package |
| `configs/` | YAML configs |
| `mock_benchmark/` | Active bounded benchmark |
| `mock_benchmark_legacy/` | Legacy reward-hacking artifact |
| `tests/` | Pytest suite |
| `scripts/` | Setup, validation, comparison |
| `prompts/` | LLM prompt templates |

API keys: copy `configs/secrets.env.example` to `~/.config/anchorbreak/secrets.env` or set `GEMINI_API_KEY` in the environment. Ollama runs need no API key (`pip install -e ".[openai]"` and `ollama serve`). Never commit keys.

See `docs/REPRODUCIBILITY.md` for full reproduction steps.
