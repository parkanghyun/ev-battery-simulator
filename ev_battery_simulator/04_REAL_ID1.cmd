@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYBAMM_DISABLE_TELEMETRY=true
if not exist ".venv\Scripts\python.exe" (
  echo Run 00_SETUP.cmd first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" simulate.py --config configs/m50t_id1_replay.json --open
pause
