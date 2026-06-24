#!/usr/bin/env bash
# Source this file to put user-local Ollama on PATH.
#   source scripts/ollama_env.sh
#   ollama serve   # in another terminal, or: nohup ollama serve >~/ollama.log 2>&1 &

ollama_binary_ok() {
  local root="$1"
  [[ -n "${root}" && -f "${root}/bin/ollama" ]]
}

resolve_ollama_root() {
  local candidate
  for candidate in \
    "${OLLAMA_ROOT:-}" \
    "/fs/nexus-scratch/${USER}/installs/ollama" \
    "/fs/nexus-scratch/hnyowusu/installs/ollama" \
    "${HOME}/installs/ollama"; do
    if ollama_binary_ok "${candidate}"; then
      echo "${candidate}"
      return
    fi
  done
  return 1
}

resolved="$(resolve_ollama_root)" || {
  echo "Ollama not found. Searched:" >&2
  echo "  /fs/nexus-scratch/${USER}/installs/ollama" >&2
  echo "  /fs/nexus-scratch/hnyowusu/installs/ollama" >&2
  echo "  ${HOME}/installs/ollama" >&2
  echo "Install with: bash scripts/install_ollama.sh" >&2
  return 1 2>/dev/null || exit 1
}

OLLAMA_ROOT="${resolved}"
export OLLAMA_ROOT
export PATH="${OLLAMA_ROOT}/bin:${PATH}"
export LD_LIBRARY_PATH="${OLLAMA_ROOT}/lib/ollama:${LD_LIBRARY_PATH:-}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/fs/nexus-scratch/${USER}/.ollama/models}"
mkdir -p "${OLLAMA_MODELS}"
