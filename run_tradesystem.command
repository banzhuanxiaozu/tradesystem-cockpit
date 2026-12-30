#!/bin/zsh
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

VENV_PY=".venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] venv not found. Run ./setup_macos.command first."
  read -k 1 "REPLY?Press any key to close..."
  echo
  exit 1
fi

"$VENV_PY" "tradesystem.py"

