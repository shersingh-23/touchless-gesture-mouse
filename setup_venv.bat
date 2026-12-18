@echo off
REM Sets up an isolated Python virtual environment for the
REM Hand Gesture Mouse Controller project (Windows).
REM Usage: setup_venv.bat

echo == Hand Gesture Mouse Controller: venv setup ==

if not exist venv (
    python -m venv venv
    echo Created virtual environment at .\venv
) else (
    echo Virtual environment already exists at .\venv
)

call venv\Scripts\activate.bat

echo Upgrading pip ...
python -m pip install --upgrade pip setuptools wheel

echo Installing project dependencies from requirements.txt ...
pip install -r requirements.txt

echo.
echo Done. To activate this environment in a new shell, run:
echo   venv\Scripts\activate.bat
echo.
echo Then verify the setup with:
echo   python tests\test_cnn.py
echo   python src\train.py
echo   python src\gesture_mouse_controller.py
