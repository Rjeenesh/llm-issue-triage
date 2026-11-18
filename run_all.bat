@echo off
rem ======================================================================
rem  run_all.bat - master reproducibility workflow (run setup.bat first and
rem  put the DeepSeek key in .env). Stages:
rem    0 environment and configuration check
rem    1 automated tests (offline, no API calls)
rem    2 run.bat                  end-to-end sample with trace   (4 requests)
rem    3 run_experiment_demo.bat  demonstration experiment       (20 requests)
rem    4 run_analysis.bat         baselines + metrics + statistics
rem  The full experiment is NOT run here (3,600 requests); use run_experiment.bat.
rem ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
set "S0=NOT RUN" & set "S1=NOT RUN" & set "S2=NOT RUN" & set "S3=NOT RUN" & set "S4=NOT RUN"
echo ############################################################
echo  run_all.bat - LLM Issue Triage reproducibility workflow
echo  %DATE% %TIME%
echo ############################################################

echo.
echo === Stage 0: environment and configuration check ===
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] .venv not found. Run setup.bat first.
    set "S0=FAILED"
    goto :summary
)
call ".venv\Scripts\activate.bat"
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
python -m triage check --need-key
if errorlevel 1 (
    set "S0=FAILED"
    goto :summary
)
set "S0=PASSED"

echo.
echo === Stage 1: automated tests ^(pytest, offline^) ===
python -m pytest -q tests
if errorlevel 1 (set "S1=FAILED") else (set "S1=PASSED")

echo.
echo === Stage 2: end-to-end sample ^(run.bat^) ===
call "%~dp0run.bat"
if errorlevel 1 (set "S2=FAILED") else (set "S2=PASSED")

echo.
echo === Stage 3: demonstration experiment ^(run_experiment_demo.bat^) ===
call "%~dp0run_experiment_demo.bat"
if errorlevel 1 (set "S3=FAILED") else (set "S3=PASSED")

echo.
echo === Stage 4: analysis ^(run_analysis.bat^) ===
call "%~dp0run_analysis.bat"
if errorlevel 1 (set "S4=FAILED") else (set "S4=PASSED")

:summary
echo.
echo ############################################################
echo  SUMMARY
echo    Stage 0  environment check        %S0%
echo    Stage 1  automated tests          %S1%
echo    Stage 2  run.bat sample           %S2%
echo    Stage 3  demo experiment          %S3%
echo    Stage 4  analysis                 %S4%
echo.
echo  Where to look:
echo    Sample trace ^(input-^>prompt-^>response-^>output^):  examples\  ^(copy of outputs\run_*\^)
echo      examples\prompts\sample_prompt.txt, examples\llm_responses\sample_llm_response.txt,
echo      examples\intermediate\module_*.json, examples\logs\sample_run.log, examples\output\
echo    Demo experiment raw data:  results\raw\demo\  ^(outcomes.jsonl, attempts.jsonl, run.log^)
echo    Demo metrics:              results\demo\summary.md
echo    Full experiment ^(report^):  results\full\summary.md   ^(raw: results\raw\full\^)
echo    Baselines:                 results\baselines\
echo ############################################################
set "RC=0"
for %%S in ("%S0%" "%S1%" "%S2%" "%S3%" "%S4%") do if not "%%~S"=="PASSED" set "RC=1"
echo %cmdcmdline% | find /i "%~nx0" >nul && pause
exit /b %RC%
