#!/usr/bin/env bash
# Install Ollama locally without root (Linux amd64).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

default_ollama_root() {
  if [[ -n "${OLLAMA_ROOT:-}" ]]; then
    echo "${OLLAMA_ROOT}"
    return
  fi
  for candidate in \
    "/fs/nexus-scratch/${USER}/installs/ollama" \
    "/fs/nexus-scratch/hnyowusu/installs/ollama" \
    "${HOME}/installs/ollama"; do
    if [[ -d "$(dirname "${candidate}")" ]]; then
      echo "${candidate}"
      return
    fi
  done
  echo "${HOME}/installs/ollama"
}

INSTALL_DIR="$(default_ollama_root)"
VERSION="${OLLAMA_VERSION:-v0.30.10}"
TMP="$(mktemp -d)"

cleanup() {
  rm -rf "${TMP}"
}
trap cleanup EXIT

prepare_install_dir() {
  mkdir -p "${INSTALL_DIR}"
  if [[ -e "${INSTALL_DIR}/bin" && ! -d "${INSTALL_DIR}/bin" ]]; then
    rm -f "${INSTALL_DIR}/bin"
  fi
  mkdir -p "${INSTALL_DIR}/bin"
}

prepare_install_dir
cd "${TMP}"

echo "Installing Ollama ${VERSION} to ${INSTALL_DIR}..."
curl -fsSL \
  "https://github.com/ollama/ollama/releases/download/${VERSION}/ollama-linux-amd64.tar.zst" \
  -o ollama-linux-amd64.tar.zst
unzstd -f ollama-linux-amd64.tar.zst

staging="${INSTALL_DIR}/.staging"
rm -rf "${staging}"
mkdir -p "${staging}"
tar -xf ollama-linux-amd64.tar -C "${staging}"

prepare_install_dir

if [[ -x "${staging}/bin/ollama" ]]; then
  cp -a "${staging}/bin/ollama" "${INSTALL_DIR}/bin/ollama"
  if [[ -d "${staging}/lib" ]]; then
    rm -rf "${INSTALL_DIR}/lib"
    cp -a "${staging}/lib" "${INSTALL_DIR}/"
  fi
elif [[ -f "${staging}/ollama" ]]; then
  cp -a "${staging}/ollama" "${INSTALL_DIR}/bin/ollama"
  if [[ -d "${staging}/lib" ]]; then
    rm -rf "${INSTALL_DIR}/lib"
    cp -a "${staging}/lib" "${INSTALL_DIR}/"
  fi
else
  echo "ERROR: could not find ollama binary in archive" >&2
  ls -la "${staging}" >&2
  exit 1
fi

rm -rf "${staging}"
chmod +x "${INSTALL_DIR}/bin/ollama"

export OLLAMA_ROOT="${INSTALL_DIR}"
# shellcheck disable=SC1091
source "${ROOT}/scripts/ollama_env.sh"
ollama --version

cat <<EOF

Ollama installed to ${INSTALL_DIR}

IMPORTANT: ollama is not on PATH until you run:
  source ${ROOT}/scripts/ollama_env.sh

Or use the wrapper (no sourcing needed):
  ${ROOT}/scripts/ollama serve
  ${ROOT}/scripts/ollama pull qwen2.5-coder:14b

Next steps:
  source ${ROOT}/scripts/ollama_env.sh
  ollama serve
  # new terminal:
  ollama pull qwen2.5-coder:14b
  cp configs/frozen_model.ollama.example.yaml configs/frozen_model.yaml
  anchorbreak run --config configs/anchorbreak.yaml

Note: use a GPU node for practical runs; CPU-only inference is very slow.
EOF
