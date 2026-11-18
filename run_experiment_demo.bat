@echo off
rem ======================================================================
rem  run_experiment_demo.bat - small version of the experiment:
rem  5 test issues (one per repository) x 4 strategies x 1 trial = 20
rem  DeepSeek requests (about 1 minute, well under US$0.01), then metrics.
rem  Raw results: results\raw\demo\   Analysis: results\demo\
rem  Each run starts fresh; a previous demo is moved to results\raw\_previous\
rem ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run setup.bat first.
    goto :fail
)
call ".venv\Scripts\activate.bat"
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
echo ============================================================
echo  run_experiment_demo.bat - demonstration experiment
echo ============================================================
python -m triage check --need-key
if errorlevel 1 goto :fail
python -m triage experiment --config config\experiment_demo.json
if errorlevel 1 goto :fail
python -m triage analyze --run demo
if errorlevel 1 goto :fail
echo.
echo Raw results: results\raw\demo\outcomes.jsonl, attempts.jsonl, run.log
echo Metrics:     results\demo\summary.md and CSV files
call :maybe_pause
exit /b 0

:fail
echo run_experiment_demo.bat FAILED.
call :maybe_pause
exit /b 1

:maybe_pause
echo %cmdcmdline% | find /i "%~nx0" >nul && pause
exit /b 0
