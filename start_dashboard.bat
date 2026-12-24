@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ==================================================
echo   Glacier Quant Terminal  (2 Slots x 25%% / 09:25 Auto)
echo   冰川恒静，默有千钧  ^|  http://127.0.0.1:8765
echo ==================================================
echo.

.venv\Scripts\python.exe scripts\30_run_dashboard.py
if errorlevel 1 (
    echo.
    echo [FAILED] Could not start Glacier Quant Terminal.
    pause
    exit /b 1
)
