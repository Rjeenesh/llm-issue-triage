@echo off
rem ======================================================================
rem  run_analysis.bat - reproduces the analysis from stored results only
rem  (no LLM requests, no API key needed):
rem    1. trains/evaluates the non-LLM baselines   -> results\baselines\
rem    2. metrics, statistics, tables and figures  -> results\<run>\
rem       for every run found in results\raw\ (demo, full, pilot, ...)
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
echo  run_analysis.bat - baselines, metrics and statistics
echo ============================================================
python -m triage check
if errorlevel 1 goto :fail
echo [1/2] Baselines ^(TF-IDF + logistic regression, kNN vote, constant^) - about 1-2 minutes ...
python -m triage baselines
if errorlevel 1 goto :fail
echo [2/2] Metrics and statistical tests for every recorded run ...
python -m triage analyze --all
if errorlevel 1 goto :fail
echo.
echo Baselines:  results\baselines\baseline_metrics_full_test.csv
echo Per run:    results\^<run^>\summary.md, metrics_*.csv, statistical_tests.csv, fig_*.png
call :maybe_pause
exit /b 0

:fail
echo run_analysis.bat FAILED.
call :maybe_pause
exit /b 1

:maybe_pause
echo %cmdcmdline% | find /i "%~nx0" >nul && pause
exit /b 0
