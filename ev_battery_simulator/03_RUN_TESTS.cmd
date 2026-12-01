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
".venv\Scripts\python.exe" -m unittest discover -s tests -p "test_m50t*.py" -v
if errorlevel 1 (
  echo Tests failed.
  pause
  exit /b 1
)
echo Tests passed.
pause
