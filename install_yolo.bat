@echo off
REM Qodora ANPR v1.1.0 - install YOLO plate detection (ONNX Runtime, CPU)
REM 1) installs onnxruntime into .venv  2) downloads + SHA256-verifies model
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)
echo Installing ONNX Runtime into .venv ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements-yolo.txt
if errorlevel 1 (
  echo ERROR: pip install failed. Check internet connection.
  pause
  exit /b 1
)
echo Downloading YOLO plate model from Hugging Face (12.3 MB)...
".venv\Scripts\python.exe" download_model.py
if errorlevel 1 (
  echo ERROR: model download/verification failed. See message above.
  pause
  exit /b 1
)
echo.
echo YOLO installed. Start Qodora ANPR with run.bat - Settings page will
echo show "YOLO ready". Engine default is Auto (YOLO first).
pause
