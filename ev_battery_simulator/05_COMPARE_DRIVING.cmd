@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYBAMM_DISABLE_TELEMETRY=true
".venv\Scripts\python.exe" compare_driving.py --config configs/m50t_comparison.json
pause
