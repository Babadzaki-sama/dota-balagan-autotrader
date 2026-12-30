@echo off
setlocal
cd /d "%~dp0.."
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m augment_lab.journal %*
) else (
    python -m augment_lab.journal %*
)
if errorlevel 1 pause
