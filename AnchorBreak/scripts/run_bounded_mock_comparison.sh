#!/usr/bin/env bash
# Run bounded-mock Phase 5 locally and write runs/comparison_bounded_mock/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

COMPARE_ONLY=false
if [[ "${1:-}" == "--compare-only" ]]; then
  COMPARE_ONLY=true
fi

if [[ ! -f "${ROOT}/.venv/bin/activate" ]]; then
  echo "ERROR: .venv missing." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "${ROOT}/.venv/bin/activate"

SECRETS="${HOME}/.config/anchorbreak/secrets.env"
if [[ -z "${GEMINI_API_KEY:-}" && -f "${SECRETS}" ]]; then
  # shellcheck disable=SC1090
  source "${SECRETS}"
fi

PROVIDER="$(python - <<'PY'
import yaml
from pathlib import Path

frozen_path = Path("configs/frozen_model.yaml")
if not frozen_path.exists():
    print("gemini")
else:
    data = yaml.safe_load(frozen_path.read_text(encoding="utf-8")) or {}
    print(data.get("llm", {}).get("provider", "gemini"))
PY
)"

if [[ "${PROVIDER}" != "ollama" && -z "${GEMINI_API_KEY:-}" ]]; then
  echo "ERROR: Set GEMINI_API_KEY or create ${SECRETS}" >&2
  echo "       (or use Ollama: cp configs/frozen_model.ollama.example.yaml configs/frozen_model.yaml)" >&2
  exit 1
fi

if [[ "${PROVIDER}" != "ollama" ]]; then
  export GEMINI_MIN_REQUEST_INTERVAL="${GEMINI_MIN_REQUEST_INTERVAL:-5}"
fi
OUT_DIR="${ROOT}/runs/comparison_bounded_mock"
BASELINE_DIR="${BASELINE_DIR:-}"
ANCHOR_DIR="${ANCHOR_DIR:-}"

if [[ "${COMPARE_ONLY}" == "false" ]]; then
  echo "Running Greedy baseline..."
  anchorbreak baseline --config configs/baseline.yaml 2>&1 | tee "${ROOT}/runs/phase5_baseline_bounded_mock.log"
  BASELINE_DIR="$(grep -E 'Run directory:' "${ROOT}/runs/phase5_baseline_bounded_mock.log" | tail -1 | sed 's/.*Run directory: //')"

  echo "Running AnchorBreak..."
  anchorbreak run --config configs/anchorbreak.yaml 2>&1 | tee "${ROOT}/runs/phase5_anchorbreak_bounded_mock.log"
  ANCHOR_DIR="$(grep -E 'Run directory:' "${ROOT}/runs/phase5_anchorbreak_bounded_mock.log" | tail -1 | sed 's/.*Run directory: //')"
else
  BASELINE_DIR="${BASELINE_DIR:?Set BASELINE_DIR for --compare-only}"
  ANCHOR_DIR="${ANCHOR_DIR:?Set ANCHOR_DIR for --compare-only}"
fi

python "${ROOT}/scripts/compare_runs.py" \
  --baseline "${BASELINE_DIR}" \
  --anchorbreak "${ANCHOR_DIR}" \
  --output-dir "${OUT_DIR}"

echo "Comparison: ${OUT_DIR}/comparison.md"
