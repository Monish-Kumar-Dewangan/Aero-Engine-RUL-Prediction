@echo off
cd /d "%~dp0"
title Aero-Engine RUL Prediction - Dashboard Launcher
cls
echo =====================================================================
echo      AERO-ENGINE RUL PREDICTION & PROGNOSTICS DASHBOARD
echo         NASA C-MAPSS Benchmark . INT395 Supervised Learning
echo =====================================================================
echo.

if exist .venv\Scripts\python.exe (
    set "PYTHON_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>nul
    if %ERRORLEVEL% equ 0 (
        set "PYTHON_EXE=python"
    ) else (
        echo [ERROR] Python not found. Please activate your virtual environment.
        pause
        exit /b 1
    )
)

echo [INFO] Detected Python: %PYTHON_EXE%
echo [INFO] Launching Streamlit Research Dashboard...
echo [INFO] Browser will open automatically at http://localhost:8501
echo.

"%PYTHON_EXE%" -m streamlit run app/streamlit_app.py

pause
