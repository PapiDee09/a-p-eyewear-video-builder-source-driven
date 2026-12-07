#!/usr/bin/env bash
set -euo pipefail

# Lightweight local launcher for Eyewear Video Builder (macOS / Linux)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PY="${REPO_ROOT}/.venv/bin/python"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "Virtual environment not found at ${VENV_PY}."
  echo "Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export EYB_HOST="${EYB_HOST:-127.0.0.1}"
export EYB_PORT="${EYB_PORT:-8080}"
export EYB_DATA_DIR="${EYB_DATA_DIR:-${REPO_ROOT}/data}"
export EYB_CATALOG_MODE="${EYB_CATALOG_MODE:-filesystem}"
export EYB_CATALOG_ROOT="${EYB_CATALOG_ROOT:-${EYB_DATA_DIR}/catalog}"

echo "Launching Eyewear Video Builder on http://${EYB_HOST}:${EYB_PORT}"
echo "Catalog root: ${EYB_CATALOG_ROOT}"
echo "Data directory: ${EYB_DATA_DIR}"
exec "${VENV_PY}" -m eyewear_video_builder "$@"
