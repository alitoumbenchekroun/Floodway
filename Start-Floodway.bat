@echo off
setlocal
cd /d "%~dp0"
title Floodway - local planner
if exist ".venv\Scripts\python.exe" goto install
echo Creating the local Python environment...
where py >nul 2>nul
if errorlevel 1 (
    python -m venv .venv
) else (
    py -3 -m venv .venv
)
if errorlevel 1 goto failed
:install
if exist ".venv\floodway-live-installed.txt" goto run
echo Installing packages. The first start needs internet access.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo installed > ".venv\floodway-live-installed.txt"
:run
echo Launching Floodway. Keep this window open.
set "mode="
if /i "%~1"=="--demo" set "mode=--demo"
".venv\Scripts\python.exe" app.py %mode%
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start Floodway. Check Python, your connection and the error above.
echo See README.md for manual setup.
pause
exit /b 1
