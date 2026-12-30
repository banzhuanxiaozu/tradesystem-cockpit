#!/bin/zsh
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
export PIP_DISABLE_PIP_VERSION_CHECK=1

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 not found. Please install Python 3.10+ (recommended 3.11)."
  echo "Tip: brew install python@3.11"
  read -k 1 "REPLY?Press any key to close..."
  echo
  exit 1
fi

VENV_DIR=".venv"
VENV_PY="$VENV_DIR/bin/python"

if [ ! -x "$VENV_PY" ]; then
  echo "Creating virtualenv: $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi

REQ_FILE="requirements_macos.txt"
if [ ! -f "$REQ_FILE" ]; then
  REQ_FILE="requirements.txt"
fi

WHEELS_DIR="wheels"
HAS_WHEELS=0
if [ -d "$WHEELS_DIR" ]; then
  if ls "$WHEELS_DIR"/*.whl >/dev/null 2>&1; then
    HAS_WHEELS=1
  fi
fi

if [ "$HAS_WHEELS" -eq 1 ]; then
  echo "Installing from local wheelhouse (offline): $WHEELS_DIR"
  if \
    "$VENV_PY" -m pip install --no-index --find-links "$WHEELS_DIR" -U pip setuptools wheel \
    && "$VENV_PY" -m pip install --no-index --find-links "$WHEELS_DIR" --only-binary=:all: -r "$REQ_FILE"; then
    :
  else
    echo
    echo "[WARN] Offline install failed."
    echo "If you have Internet access, we can retry online installation."
    echo -n "Retry online install? [y/N] "
    read -r REPLY
    if [[ "$REPLY" == "y" || "$REPLY" == "Y" || "$REPLY" == "yes" || "$REPLY" == "YES" ]]; then
      echo "Upgrading pip (online)..."
      "$VENV_PY" -m pip install -U pip setuptools wheel
      echo "Installing requirements (online)..."
      "$VENV_PY" -m pip install -r "$REQ_FILE"
    else
      echo "Cancelled. Please check your Python version and/or wheels directory, then retry."
      read -k 1 "REPLY?Press any key to close..."
      echo
      exit 1
    fi
  fi
else
  echo "Upgrading pip (online)..."
  "$VENV_PY" -m pip install -U pip setuptools wheel
  echo "Installing requirements (online)..."
  "$VENV_PY" -m pip install -r "$REQ_FILE"
fi

echo
echo "Setup complete."
echo "Next:"
echo "  - ./run_update.command (optional, refresh data; requires network)"
echo "  - ./run_tradesystem.command (launch UI)"
echo
read -k 1 "REPLY?Press any key to close..."
echo
