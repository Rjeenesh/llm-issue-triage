@echo off
rem ======================================================================
rem  run.bat [input.json] - end-to-end run of the system on one issue.
rem  Default input: examples\input\sample_issue.json
rem  Classifies the issue with all four prompting strategies (4 DeepSeek
rem  requests) and writes a full behind-the-scenes trace to
rem  outputs\run_<timestamp>\ and refreshes the copies in examples\.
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

set "INPUT=%~1"
if "%INPUT%"=="" set "INPUT=examples\input\sample_issue.json"
if not exist "%INPUT%" (
    echo [ERROR] Input file "%INPUT%" not found.
    goto :fail
)

echo ============================================================
echo  run.bat - classify one issue: %INPUT%
echo ============================================================
python -m triage check --need-key
if errorlevel 1 goto :fail
python -m triage classify --input "%INPUT%"
set "RC=%ERRORLEVEL%"
if "%RC%"=="4" (
    echo [WARNING] The run finished, but at least one strategy did not return a valid label.
    echo           See examples\logs\sample_run.log ^(failures are recorded, not hidden^).
    set "RC=0"
)
if not "%RC%"=="0" goto :fail
echo.
echo Output:        examples\output\sample_output.json  ^(and outputs\run_*\^)
echo Prompt sent:   examples\prompts\sample_prompt.txt
echo Raw response:  examples\llm_responses\sample_llm_response.txt
echo Component data examples\intermediate\module_*.json
echo Log:           examples\logs\sample_run.log
call :maybe_pause
exit /b 0

:fail
echo run.bat FAILED.
call :maybe_pause
exit /b 1

:maybe_pause
echo %cmdcmdline% | find /i "%~nx0" >nul && pause
exit /b 0
