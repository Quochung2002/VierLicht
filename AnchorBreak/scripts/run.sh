#!/usr/bin/env bash
#
# Submit or run AnchorBreak experiments on Slurm (MLRC-Bench tasks).
#
# Usage:
#   bash scripts/run.sh                              # submit AnchorBreak on product-recommendation
#   bash scripts/run.sh --worker                     # run job body (used by sbatch --wrap)
#   MODE=baseline bash scripts/run.sh                # submit greedy baseline only
#   MODE=both bash scripts/run.sh                    # submit baseline then AnchorBreak + compare
#   TASK=base-competition bash scripts/run.sh
#   MODE=evaluate-baseline bash scripts/run.sh       # baseline eval only (no LLM loop)
#   RUN_LOCAL=1 bash scripts/run.sh --worker         # execute locally without sbatch
#
# Env vars (optional):
#   MODE            anchorbreak (default), baseline, both, evaluate-baseline
#   TASK            any MLRC-Bench task name (default: product-recommendation)
#   MLRC_ROOT       path to MLRC-Bench clone (default: ../MLRC-Bench)
#   MOCK_LLM        0 (default), 1 — bounded-mock tasks only; not supported for MLRC
#   CONFIG          override YAML path (default: configs/mlrc/${TASK}.yaml)
#   PARTITION       clip (default), scavenger, nexus
#   TIME            08:00:00 (default)
#   MEM             32G (default)
#   CPUS            4 (default)
#   GPU_SPEC        unset (CPU-only default); e.g. gpu:rtxa6000:1
#   NODELIST        pin node, e.g. clip12
#   LOGDIR          ${ROOT}/runs/slurm_logs
#   TASK_PYTHON     explicit benchmark python (overrides conda detection)
#   CONDA_SH        path to conda.sh (auto-detected)
#   TASK_ENV        conda env for benchmark eval python (default: same as TASK)
#   GEMINI_API_KEY  required unless MOCK_LLM=1
#   ANCHORBREAK_SECRETS  default: ~/.config/anchorbreak/secrets.env

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLRC_ROOT="${MLRC_ROOT:-${ROOT}/../MLRC-Bench}"
LOGDIR="${LOGDIR:-${ROOT}/runs/slurm_logs}"
mkdir -p "${LOGDIR}"

MODE="${MODE:-anchorbreak}"
TASK="${TASK:-product-recommendation}"
MOCK_LLM="${MOCK_LLM:-0}"
RUN_LOCAL="${RUN_LOCAL:-0}"
CONFIG="${CONFIG:-${ROOT}/configs/mlrc/${TASK}.yaml}"
TASK_ENV="${TASK_ENV:-${TASK}}"

reject_mock_llm_for_mlrc() {
  if [[ "${MOCK_LLM}" != "1" ]]; then
    return 0
  fi
  if [[ "${CONFIG}" == *"/mlrc/"* ]]; then
    echo "ERROR: MOCK_LLM=1 is not supported for MLRC tasks (${TASK}). Use a live model instead." >&2
    exit 1
  fi
}

ensure_task_config() {
  if [[ -f "${CONFIG}" ]]; then
    return 0
  fi
  if [[ ! -d "${MLRC_ROOT}/MLAgentBench/benchmarks_base/${TASK}" ]]; then
    echo "ERROR: Config not found (${CONFIG}) and MLRC task '${TASK}' not under ${MLRC_ROOT}" >&2
    echo "Clone MLRC-Bench next to AnchorBreak, or set MLRC_ROOT / CONFIG." >&2
    echo "List tasks: python scripts/generate_mlrc_config.py --list --mlrc-root ${MLRC_ROOT}" >&2
    exit 1
  fi
  echo "Generating config for MLRC task '${TASK}' -> ${CONFIG}"
  python "${ROOT}/scripts/generate_mlrc_config.py" "${TASK}" \
    --mlrc-root "${MLRC_ROOT}" \
    --output "${CONFIG}"
}

CONDA_SH="${CONDA_SH:-}"
if [[ -z "${CONDA_SH}" ]]; then
  for candidate in \
    "${HOME}/miniconda3/etc/profile.d/conda.sh" \
    "/fs/nexus-scratch/hnyowusu/installs/miniconda3/etc/profile.d/conda.sh" \
    "/nfshomes/${USER}/miniconda3/etc/profile.d/conda.sh"
  do
    if [[ -f "${candidate}" ]]; then
      CONDA_SH="${candidate}"
      break
    fi
  done
fi

PARTITION="${PARTITION:-clip}"
case "${PARTITION}" in
  clip)
    SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-clip}"
    SBATCH_QOS="${SBATCH_QOS:-high}"
    ;;
  scavenger)
    SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-scavenger}"
    SBATCH_QOS="${SBATCH_QOS:-scavenger}"
    ;;
  nexus)
    SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-nexus}"
    SBATCH_QOS="${SBATCH_QOS:-normal}"
    ;;
  *)
    SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-}"
    SBATCH_QOS="${SBATCH_QOS:-normal}"
    ;;
esac

TIME="${TIME:-08:00:00}"
MEM="${MEM:-32G}"
CPUS="${CPUS:-4}"
GPU_SPEC="${GPU_SPEC:-}"

resolve_task_python() {
  if [[ -n "${TASK_PYTHON:-}" && -x "${TASK_PYTHON}" ]]; then
    echo "${TASK_PYTHON}"
    return
  fi

  local conda_roots=(
    "/fs/nexus-scratch/hnyowusu/installs/miniconda3"
    "${HOME}/miniconda3"
    "/nfshomes/${USER}/miniconda3"
    "/fs/nexus-scratch/hnyowusu/conda_envs"
  )
  for root in "${conda_roots[@]}"; do
    local candidate="${root}/envs/${TASK_ENV}/bin/python"
    if [[ -x "${candidate}" ]]; then
      echo "${candidate}"
      return
    fi
  done

  if [[ ! -f "${CONDA_SH}" ]]; then
    echo ""
    return
  fi
  # shellcheck disable=SC1090
  source "${CONDA_SH}"
  if conda env list | awk '{print $1}' | grep -qx "${TASK_ENV}"; then
    conda run -n "${TASK_ENV}" which python
  else
    echo ""
  fi
}

write_runtime_config() {
  local out_config="$1"
  local condition="$2"
  local task_python="${3:-}"

  MOCK_LLM="${MOCK_LLM}" python - "${CONFIG}" "${out_config}" "${condition}" "${task_python}" <<'PY'
import os
import sys
from pathlib import Path

import yaml

src, dst, condition, task_python = sys.argv[1:5]
data = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
data["condition"] = condition

if task_python:
    data.setdefault("task", {})["python_executable"] = task_python

root = Path(src).resolve().parents[2]
mlrc_root = Path(os.environ.get("MLRC_ROOT", root.parent / "MLRC-Bench")).resolve()
task = data.get("task", {})
repo = task.get("repository_path")
if repo and not Path(repo).is_absolute():
    task["repository_path"] = str((root / repo).resolve())
if task.get("prepare_cwd") and not Path(task["prepare_cwd"]).is_absolute():
    task["prepare_cwd"] = str((root / task["prepare_cwd"]).resolve())
if task.get("extra_pythonpath"):
    task["extra_pythonpath"] = [
        str((root / p).resolve()) if not Path(p).is_absolute() else str(Path(p).resolve())
        for p in task["extra_pythonpath"]
    ]
data["task"] = task
data["logging"] = {
    **data.get("logging", {}),
    "run_directory": str((root / data.get("logging", {}).get("run_directory", "runs")).resolve()),
}

if os.environ.get("MOCK_LLM", "0") != "1":
    frozen_path = Path(src).resolve().parent.parent / "frozen_model.yaml"
    if frozen_path.exists():
        frozen = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
        data["llm"] = {**data.get("llm", {}), **frozen.get("llm", {})}

Path(dst).parent.mkdir(parents=True, exist_ok=True)
Path(dst).write_text(yaml.dump(data, default_flow_style=False, sort_keys=False), encoding="utf-8")
print(dst)
PY
}

load_secrets() {
  local secrets="${ANCHORBREAK_SECRETS:-${HOME}/.config/anchorbreak/secrets.env}"
  if [[ -z "${GEMINI_API_KEY:-}" && -f "${secrets}" ]]; then
    # shellcheck disable=SC1090
    source "${secrets}"
  fi
  if [[ "${MOCK_LLM}" == "1" ]]; then
    return
  fi
  local provider
  provider="$(cd "${ROOT}" && python - <<'PY'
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
  if [[ "${provider}" == "ollama" ]]; then
    return
  fi
  if [[ -z "${GEMINI_API_KEY:-}" ]]; then
    echo "ERROR: Set GEMINI_API_KEY or MOCK_LLM=1 (secrets file: ${secrets})" >&2
    exit 1
  fi
  export GEMINI_MIN_REQUEST_INTERVAL="${GEMINI_MIN_REQUEST_INTERVAL:-5}"
}

run_worker() {
  local job_tag="$1"
  local log_prefix="${LOGDIR}/${job_tag}"

  ensure_task_config
  reject_mock_llm_for_mlrc

  echo "============ AnchorBreak worker started: $(date) ============="
  echo "ROOT=${ROOT} TASK=${TASK} MODE=${MODE} MOCK_LLM=${MOCK_LLM}"

  if [[ -f /usr/share/Modules/init/bash ]]; then
    # shellcheck disable=SC1091
    source /usr/share/Modules/init/bash
  fi

  if [[ ! -f "${ROOT}/.venv/bin/activate" ]]; then
    echo "ERROR: Missing AnchorBreak venv. Run: bash scripts/setup.sh" >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "${ROOT}/.venv/bin/activate"

  local task_python=""
  task_python="$(resolve_task_python || true)"
  if [[ -n "${task_python}" ]]; then
    echo "Task python: ${task_python}"
  else
    echo "WARN: conda env '${TASK_ENV}' not found; using venv python for benchmark eval"
    task_python="${ROOT}/.venv/bin/python"
  fi

  load_secrets

  local runtime_dir="${ROOT}/runs/slurm_configs/${job_tag}"
  mkdir -p "${runtime_dir}"

  cd "${ROOT}"

  local mock_flag=()
  if [[ "${MOCK_LLM}" == "1" ]]; then
    mock_flag=(--mock-llm)
  fi

  case "${MODE}" in
    evaluate-baseline)
      local cfg
      cfg="$(write_runtime_config "${runtime_dir}/evaluate.yaml" anchorbreak "${task_python}")"
      anchorbreak evaluate-baseline --config "${cfg}" \
        2>&1 | tee "${log_prefix}_evaluate.log"
      ;;
    baseline)
      local cfg
      cfg="$(write_runtime_config "${runtime_dir}/baseline.yaml" baseline "${task_python}")"
      anchorbreak baseline --config "${cfg}" "${mock_flag[@]}" \
        2>&1 | tee "${log_prefix}_baseline.log"
      ;;
    anchorbreak)
      local cfg
      cfg="$(write_runtime_config "${runtime_dir}/anchorbreak.yaml" anchorbreak "${task_python}")"
      anchorbreak run --config "${cfg}" "${mock_flag[@]}" \
        2>&1 | tee "${log_prefix}_anchorbreak.log"
      ;;
    both)
      local baseline_cfg anchor_cfg baseline_dir anchor_dir
      baseline_cfg="$(write_runtime_config "${runtime_dir}/baseline.yaml" baseline "${task_python}")"
      anchor_cfg="$(write_runtime_config "${runtime_dir}/anchorbreak.yaml" anchorbreak "${task_python}")"

      anchorbreak baseline --config "${baseline_cfg}" "${mock_flag[@]}" \
        2>&1 | tee "${log_prefix}_baseline.log"
      baseline_dir="$(grep -E 'Run directory:' "${log_prefix}_baseline.log" | tail -1 | sed 's/.*Run directory: //')"

      anchorbreak run --config "${anchor_cfg}" "${mock_flag[@]}" \
        2>&1 | tee "${log_prefix}_anchorbreak.log"
      anchor_dir="$(grep -E 'Run directory:' "${log_prefix}_anchorbreak.log" | tail -1 | sed 's/.*Run directory: //')"

      python "${ROOT}/scripts/compare_runs.py" \
        --baseline "${baseline_dir}" \
        --anchorbreak "${anchor_dir}" \
        --output-dir "${ROOT}/runs/comparison_${TASK}_${job_tag}"

      echo "Comparison: ${ROOT}/runs/comparison_${TASK}_${job_tag}/comparison.md"
      ;;
    *)
      echo "Unknown MODE='${MODE}'" >&2
      exit 1
      ;;
  esac

  echo "============ AnchorBreak worker finished: $(date) ============="
}

submit_job() {
  ensure_task_config
  reject_mock_llm_for_mlrc

  local job_tag="${MODE}_${TASK}_$(date +%Y%m%d_%H%M%S)"
  local sbatch_extra=()

  if [[ -n "${NODELIST:-}" ]]; then
    sbatch_extra+=(--nodelist="${NODELIST}")
  fi
  if [[ -n "${GPU_SPEC}" ]]; then
    sbatch_extra+=(--gres="${GPU_SPEC}")
  fi
  if [[ -n "${SBATCH_ACCOUNT}" ]]; then
    sbatch_extra+=(--account="${SBATCH_ACCOUNT}")
  fi

  local wrap_cmd
  wrap_cmd="export MODE='${MODE}' TASK='${TASK}' MOCK_LLM='${MOCK_LLM}' CONFIG='${CONFIG}' \
TASK_ENV='${TASK_ENV}' MLRC_ROOT='${MLRC_ROOT}' CONDA_SH='${CONDA_SH}' ROOT='${ROOT}' LOGDIR='${LOGDIR}'; \
bash '${ROOT}/scripts/run.sh' --worker '${job_tag}'"

  echo "Submitting Slurm job: ${job_tag}"
  echo "  MODE=${MODE} TASK=${TASK} PARTITION=${PARTITION} TIME=${TIME} MEM=${MEM} CPUS=${CPUS}"
  echo "  CONFIG=${CONFIG}"
  echo "  MOCK_LLM=${MOCK_LLM}"

  sbatch --parsable "${sbatch_extra[@]}" \
    --job-name="ab_${MODE}_${TASK}" \
    --output="${LOGDIR}/ab_${MODE}_${TASK}_%j.out" \
    --error="${LOGDIR}/ab_${MODE}_${TASK}_%j.err" \
    --time="${TIME}" \
    --mem="${MEM}" \
    --cpus-per-task="${CPUS}" \
    --partition="${PARTITION}" \
    --qos="${SBATCH_QOS}" \
    --wrap "${wrap_cmd}"
}

if [[ "${1:-}" == "--worker" ]]; then
  run_worker "${2:-${MODE}_${TASK}_local_$(date +%Y%m%d_%H%M%S)}"
  exit 0
fi

if [[ "${RUN_LOCAL}" == "1" ]]; then
  run_worker "${MODE}_${TASK}_local_$(date +%Y%m%d_%H%M%S)"
  exit 0
fi

jid="$(submit_job)"
echo "Submitted job ${jid}"
echo "Logs -> ${LOGDIR}/ab_${MODE}_${TASK}_${jid}.out"
echo "Monitor: squeue -u ${USER}"
