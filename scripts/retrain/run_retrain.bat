@echo off
rem One-click retrain: 10 -> 03 -> 05 -> 16, results archived under data\retrain_runs\
rem Usage:  run_retrain.bat                 full rebuild + retrain
rem         run_retrain.bat skipbuild       retrain only (data already rebuilt)
setlocal
chcp 65001 >nul
cd /d "%~dp0..\.."

set EXTRA=
if /i "%1"=="skipbuild" set EXTRA=--skip-build
if /i "%1"=="pending"   set EXTRA=--with-pending

echo ============================================================
echo [retrain] %date% %time%
echo ============================================================
".venv\Scripts\python.exe" "scripts\retrain\20_retrain.py" %EXTRA% --tag "manual"
set RC=%errorlevel%
echo [retrain] exit code = %RC%
echo [retrain] results: data\retrain_runs\
if /i "%2"=="pause" pause
exit /b %RC%
