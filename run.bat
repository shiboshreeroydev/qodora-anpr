@echo off
title Qodora ANPR
cd /d %~dp0
echo ============================================
echo   QODORA ANPR - Number Plate Recognition
echo ============================================
where python >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python not found. Install Python 3.10+ from https://www.python.org/downloads/
  echo         IMPORTANT: tick "Add python.exe to PATH" during install.
  pause
  exit /b 1
)
if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate.bat
echo Installing / checking dependencies...
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q
if errorlevel 1 (
  echo [ERROR] Dependency install failed. Check internet connection.
  pause
  exit /b 1
)
where tesseract >nul 2>nul
if errorlevel 1 (
  echo.
  echo [WARNING] Tesseract OCR not found on PATH.
  echo   Plate DETECTION will run, but reading plate TEXT needs Tesseract.
  echo   Install: https://github.com/UB-Mannheim/tesseract/wiki
  echo   Then add C:\Program Files\Tesseract-OCR to PATH ^(see README^),
  echo   or set TESSERACT_CMD in .env
  echo.
)
echo Starting server at http://127.0.0.1:5000
echo Default login (first run): admin / Admin@123  - change it immediately.
start "" http://127.0.0.1:5000
python app.py
pause
