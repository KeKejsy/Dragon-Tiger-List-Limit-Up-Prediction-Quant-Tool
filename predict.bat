@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   Predict T+1  (full pool, auto fallback)
echo ============================================
echo.

.venv\Scripts\python.exe scripts\16_daily_forecast.py

echo.
echo --------------------------------------------
echo Done. Full report: data\processed\forecast_report.txt
echo --------------------------------------------
pause
