@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo   Daily pipeline: data - features - dataset - forecast - track
echo   Run this after 18:00 (LHB published)
echo ============================================
echo.

echo [1/5] update raw data (LHB + daily + minute + seal)
.venv\Scripts\python.exe scripts\21_update_latest.py
if errorlevel 1 goto err

echo.
echo [2/5] rebuild LHB features
.venv\Scripts\python.exe scripts\03_build_features.py
if errorlevel 1 goto err

echo.
echo [3/5] rebuild dataset
.venv\Scripts\python.exe scripts\05_build_dataset.py
if errorlevel 1 goto err

echo.
echo [4/5] forecast + backfill missing days
.venv\Scripts\python.exe scripts\16_daily_forecast.py --backfill
if errorlevel 1 goto err

echo.
echo [5/5] track live: saved predictions vs actual
.venv\Scripts\python.exe scripts\23_track_live.py

echo.
echo ============================================
echo   All done.
echo   Forecast : data\processed\forecast_report.txt
echo   Live track: data\processed\live_track_report.txt
echo ============================================
pause
exit /b 0

:err
echo.
echo [FAILED] step above returned an error, stop here.
pause
exit /b 1
