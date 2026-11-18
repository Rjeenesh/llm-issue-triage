@echo off
rem ======================================================================
rem  run_experiment.bat [full^|pilot^|full_test] [/y]
rem    full       (default) the experiment in the final report:
rem               300 test issues x 4 strategies x 3 trials = 3,600 requests
rem    pilot      30 TRAINING issues x 4 strategies = 120 requests
rem    full_test  optional: all 1,500 test issues, 2 strategies, 1 trial
rem  Shows a cost estimate and asks for confirmation (skip with /y).
rem  Resumable: if interrupted, run the same command again.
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

set "WHICH=full"
set "YES="
for %%A in (%*) do (
    if /i "%%~A"=="/y" (set "YES=1") else set "WHICH=%%~A"
)
set "CFG=config\experiment_%WHICH%.json"
if not exist "%CFG%" (
    echo [ERROR] Unknown experiment "%WHICH%". Use full, pilot or full_test.
    goto :fail
)
echo ============================================================
echo  run_experiment.bat - %WHICH%  ^(%CFG%^)
echo ============================================================
python -m triage check --need-key
if errorlevel 1 goto :fail
python -m triage estimate --config "%CFG%"
if errorlevel 1 goto :fail
if not defined YES (
    choice /c YN /m "Start or resume this run"
    if errorlevel 2 (
        echo Cancelled.
        exit /b 0
    )
)
python -m triage experiment --config "%CFG%"
set "RC=%ERRORLEVEL%"
if "%RC%"=="3" (
    echo The run is PAUSED ^(see message above^). Completed requests are saved; run the same command to resume.
    goto :fail
)
if not "%RC%"=="0" goto :fail
python -m triage analyze --run %WHICH%
if errorlevel 1 goto :fail
echo.
echo Raw results: results\raw\%WHICH%\    Analysis: results\%WHICH%\summary.md
call :maybe_pause
exit /b 0

:fail
echo run_experiment.bat FAILED or PAUSED.
call :maybe_pause
exit /b 1

:maybe_pause
echo %cmdcmdline% | find /i "%~nx0" >nul && pause
exit /b 0
