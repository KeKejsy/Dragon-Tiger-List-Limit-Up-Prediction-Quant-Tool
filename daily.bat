@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   Daily pipeline: update data - features - dataset - forecast
echo   Run this after 18:00 (LHB published)
echo ============================================
echo.

echo [1/4] update raw data (LHB + daily + minute + seal)
.venv\Scripts\python.exe scripts\21_update_latest.py
if errorlevel 1 goto err

echo.
echo [2/4] rebuild LHB features
.venv\Scripts\python.exe scripts\03_build_features.py
if errorlevel 1 goto err

echo.
echo [3/4] rebuild dataset
.venv\Scripts\python.exe scripts\05_build_dataset.py
if errorlevel 1 goto err

echo.
echo [4/4] forecast
.venv\Scripts\python.exe scripts\16_daily_forecast.py --core-only
if errorlevel 1 goto err

echo.
echo ============================================
echo   All done. Report: data\processed\forecast_report.txt
echo ============================================
pause
exit /b 0

:err
echo.
echo [FAILED] step above returned an error, stop here.
pause
exit /b 1
