@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m embox_bioacustico gui
) else (
    python -m embox_bioacustico gui
)
