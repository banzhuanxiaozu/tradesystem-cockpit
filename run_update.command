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

# Optional: pass a custom DATA_PATH (total-strategy data root), e.g.
#   ./run_update.command /Volumes/SSD/TradeData
if [ "${1:-}" = "" ]; then
  "$VENV_PY" "update.py"
else
  "$VENV_PY" "update.py" --data-path "$1"
fi

read -k 1 "REPLY?Press any key to close..."
echo

