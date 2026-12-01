@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" run_cycles.py --config "configs\cycles_dfn.json" --open
pause
