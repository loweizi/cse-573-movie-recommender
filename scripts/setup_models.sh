#!/usr/bin/env bash
# One-command macOS/Linux setup. Run from anywhere.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
if [[ ! -x backend/.venv/bin/python ]]; then
  echo 'Creating backend/.venv...'
  "$PYTHON" -m venv backend/.venv
fi
"$ROOT/backend/.venv/bin/python" -m pip install -r backend/requirements.txt
"$ROOT/backend/.venv/bin/python" scripts/setup_models.py "$@"
