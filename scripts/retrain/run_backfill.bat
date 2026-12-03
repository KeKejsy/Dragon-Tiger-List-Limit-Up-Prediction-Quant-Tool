@echo off
rem Run the minute backfill until everything is filled, restarting on crash.
rem Usage:  double-click, or  run_backfill.bat pause
setlocal
chcp 65001 >nul
cd /d "%~dp0..\.."

set MAX_RESTART=12
set /a N=0

:loop
set /a N+=1
echo.
echo ============================================================
echo [run_backfill] attempt %N% / %MAX_RESTART%   %date% %time%
echo ============================================================
".venv\Scripts\python.exe" "scripts\retrain\26_backfill_minute.py" --rounds 2
set RC=%errorlevel%
echo [run_backfill] exit code = %RC%

if "%RC%"=="0" goto done
if %N% GEQ %MAX_RESTART% goto giveup

echo [run_backfill] not finished, restart in 120s ...
ping -n 121 127.0.0.1 >nul
goto loop

:done
echo.
echo [run_backfill] ALL DONE
if /i "%1"=="pause" pause
exit /b 0

:giveup
echo.
echo [run_backfill] reached MAX_RESTART. Check _tmp\minute_backfill_fail.txt
if /i "%1"=="pause" pause
exit /b 1
