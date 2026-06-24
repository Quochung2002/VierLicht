#!/usr/bin/env bash
# start_council.sh — launch Ollama on GPUs 0-2, run council on GPU 3.
#
# Usage:
#   bash scripts/start_council.sh [runner args...]
#
# Example:
#   bash scripts/start_council.sh --agent-max-steps 50 --max-time 18000
#
# GPU layout:
#   GPU 0-2  Ollama model server  (LLM inference for the council)
#   GPU 3    python main.py       (ML training experiments)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# --------------------------------------------------------------------------- #
# Config — override via env vars if needed                                     #
# --------------------------------------------------------------------------- #
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://localhost:11434/v1}"
OLLAMA_HOST="${OLLAMA_HOST:-0.0.0.0:11434}"
COUNCIL_GPUS="${COUNCIL_GPUS:-0,1,2}"   # GPUs reserved for Ollama
TRAIN_GPU="${TRAIN_GPU:-3}"              # GPU reserved for training

# Results dirs — override these to point at a PVC mount (k8s) or scratch path (SLURM)
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/workspace}"

MODELS=(
    "gemma4:26b"
    "qwen3:32b"
    "ministral-3:14b"
    "llama3.2-vision:11b"
)

# --------------------------------------------------------------------------- #
# 1. Start Ollama (if not already running)                                     #
# --------------------------------------------------------------------------- #
if ! curl -sf "http://localhost:11434" > /dev/null 2>&1; then
    echo "[start_council] Starting Ollama on GPUs ${COUNCIL_GPUS} ..."
    mkdir -p /data/.ollama
    HOME=/data CUDA_VISIBLE_DEVICES="${COUNCIL_GPUS}" OLLAMA_HOST="${OLLAMA_HOST}" \
        OLLAMA_CONTEXT_LENGTH=8192 \
        OLLAMA_KEEP_ALIVE=-1 \
        ollama serve > /tmp/ollama.log 2>&1 &
    OLLAMA_PID=$!
    echo "[start_council] Ollama PID=${OLLAMA_PID}, waiting for server ..."
    # Wait up to 60s for Ollama to be ready
    OLLAMA_READY=0
    for i in $(seq 1 60); do
        if curl -sf "http://localhost:11434" > /dev/null 2>&1; then
            echo "[start_council] Ollama ready."
            OLLAMA_READY=1
            break
        fi
        sleep 1
    done
    if [ "${OLLAMA_READY}" -eq 0 ]; then
        echo "[start_council] ERROR: Ollama did not start after 60s. Check /tmp/ollama.log:"
        tail -20 /tmp/ollama.log
        exit 1
    fi
else
    echo "[start_council] Ollama already running, skipping start."
    OLLAMA_PID=""
fi

# --------------------------------------------------------------------------- #
# 2. Pull models (idempotent — skips if already present)                       #
# --------------------------------------------------------------------------- #
for MODEL in "${MODELS[@]}"; do
    echo "[start_council] Pulling ${MODEL} ..."
    ollama pull "${MODEL}"
done

# --------------------------------------------------------------------------- #
# 3. Run the council — training subprocess sees only GPU 3                     #
# --------------------------------------------------------------------------- #
echo "[start_council] Launching CouncilAgent (training GPU=${TRAIN_GPU}) ..."
cd "${REPO_ROOT}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPU}" \
OLLAMA_BASE_URL="${OLLAMA_BASE_URL}" \
PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}" \
    python -m MLAgentBench.runner \
        --task machine_unlearning \
        --agent-type CouncilAgent \
        --log-dir "${LOG_DIR}" \
        --work-dir "${WORK_DIR}" \
        "$@"

EXIT_CODE=$?

# --------------------------------------------------------------------------- #
# 4. Tear down Ollama if we started it                                         #
# --------------------------------------------------------------------------- #
if [ -n "${OLLAMA_PID:-}" ]; then
    echo "[start_council] Stopping Ollama (PID=${OLLAMA_PID}) ..."
    kill "${OLLAMA_PID}" 2>/dev/null || true
fi

exit "${EXIT_CODE}"
