@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m autotrader
) else (
    python -m autotrader
)
if errorlevel 1 pause
