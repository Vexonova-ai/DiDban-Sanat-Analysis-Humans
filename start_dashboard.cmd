@echo off
cd /d "%~dp0"
uv run --no-sync python -m scripts.dashboard
if errorlevel 1 pause
