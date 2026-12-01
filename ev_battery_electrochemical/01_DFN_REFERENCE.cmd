@echo off
setlocal
set "TASK_DFN_ROOT=%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYBAMM_DISABLE_TELEMETRY=true"
set "PYTHONIOENCODING=utf-8"
set "TASK_DFN_PYTHON=%TASK_DFN_ROOT%.venv\Scripts\python.exe"
if not exist "%TASK_DFN_PYTHON%" set "TASK_DFN_PYTHON=%TASK_DFN_ROOT%..\ev_battery_simulator\.venv\Scripts\python.exe"
if not exist "%TASK_DFN_PYTHON%" (
  echo Python environment missing. See README.md.
  pause
  exit /b 1
)
pushd "%TASK_DFN_ROOT%"
echo E78 effective DFN candidate - 60-second cell reference, not a calibrated EV twin.
"%TASK_DFN_PYTHON%" -B run_dfn.py
set "TASK_DFN_EXIT=%ERRORLEVEL%"
popd
pause
exit /b %TASK_DFN_EXIT%
