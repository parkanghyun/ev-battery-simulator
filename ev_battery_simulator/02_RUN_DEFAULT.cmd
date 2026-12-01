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
".venv\Scripts\python.exe" simulate.py --open
if errorlevel 1 (
  echo Simulation failed. Read the message above.
  pause
  exit /b 1
)
echo Outputs saved in the outputs folder.
pause
