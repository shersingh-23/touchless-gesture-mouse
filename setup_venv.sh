#!/usr/bin/env bash
# Sets up an isolated Python virtual environment for the
# Hand Gesture Mouse Controller project (Linux / macOS).
#
# Usage:
#   chmod +x setup_venv.sh
#   ./setup_venv.sh
set -e

PYTHON_BIN=${PYTHON_BIN:-python3}
VENV_DIR="venv"

echo "== Hand Gesture Mouse Controller: venv setup =="
echo "Using interpreter: $($PYTHON_BIN --version)"

if [ ! -d "$VENV_DIR" ]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    echo "Created virtual environment at ./$VENV_DIR"
else
    echo "Virtual environment already exists at ./$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo "Upgrading pip ..."
pip install --upgrade pip setuptools wheel

echo "Installing project dependencies from requirements.txt ..."
pip install -r requirements.txt

echo ""
echo "Done. To activate this environment in a new shell, run:"
echo "  source venv/bin/activate"
echo ""
echo "Then verify the setup with:"
echo "  python tests/test_cnn.py          # confirms backprop math is correct"
echo "  python src/train.py               # (optional) retrain the CNN"
echo "  python src/gesture_mouse_controller.py   # run the live mouse controller"
