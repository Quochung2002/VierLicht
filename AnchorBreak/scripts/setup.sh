#!/usr/bin/env bash
# One-time local development setup.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

resolve_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    echo "${PYTHON}"
    return
  fi

  python_meets_requirement() {
    local exe="$1"
    [[ -n "${exe}" && -x "${exe}" ]] \
      && "${exe}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
      2>/dev/null
  }

  local candidate resolved=""
  for candidate in python3.12 python3.11 python3.13 python3; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      resolved="$(command -v "${candidate}")"
      if python_meets_requirement "${resolved}"; then
        echo "${resolved}"
        return
      fi
    fi
  done

  for candidate in \
    "${HOME}/installs/miniconda3/bin/python3.12" \
    "${HOME}/installs/miniconda3/bin/python3.11" \
    "${HOME}/miniconda3/bin/python3.12" \
    "${HOME}/anaconda3/bin/python3.12"; do
    if python_meets_requirement "${candidate}"; then
      echo "${candidate}"
      return
    fi
  done

  if [[ -f /usr/share/Modules/init/bash ]]; then
    # shellcheck disable=SC1091
    source /usr/share/Modules/init/bash
    for mod in Python3/3.12.3 Python3/3.11.11 Python3/3.13.2; do
      module load "${mod}" 2>/dev/null || continue
      if command -v python3 >/dev/null 2>&1; then
        resolved="$(command -v python3)"
        if python_meets_requirement "${resolved}"; then
          echo "${resolved}"
          return
        fi
      fi
    done
  fi

  cat >&2 <<EOF
ERROR: Python 3.11+ is required.

Try one of:
  PYTHON=\${HOME}/installs/miniconda3/bin/python3.12 bash scripts/setup.sh
  module load Python3/3.12.3 && bash scripts/setup.sh
  conda activate base && bash scripts/setup.sh
EOF
  exit 1
}

PYTHON="$(resolve_python)"
if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "ERROR: ${PYTHON} not found." >&2
  exit 1
fi

echo "Using: $("${PYTHON}" --version)"

venv_python_ok() {
  [[ -x .venv/bin/python ]] \
    && .venv/bin/python -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)' \
    2>/dev/null
}

if [[ -d .venv ]] && ! venv_python_ok; then
  echo "Removing incompatible .venv (requires Python 3.11+)..."
  rm -rf .venv
fi

if [[ ! -d .venv ]]; then
  "${PYTHON}" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[llm,dev]"

SECRETS_DIR="${HOME}/.config/anchorbreak"
mkdir -p "${SECRETS_DIR}"
if [[ ! -f "${SECRETS_DIR}/secrets.env" ]]; then
  cp configs/secrets.env.example "${SECRETS_DIR}/secrets.env"
  echo "Created ${SECRETS_DIR}/secrets.env — add your GEMINI_API_KEY before LLM runs."
fi

echo ""
echo "Setup complete. Next steps:"
echo "  source .venv/bin/activate"
echo "  pytest -q"
echo "  python scripts/validate_bounded_mock.py"
echo ""
echo "For LLM runs, export GEMINI_API_KEY or edit ${SECRETS_DIR}/secrets.env"
