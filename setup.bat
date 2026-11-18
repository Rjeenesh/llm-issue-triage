@echo off
rem ======================================================================
rem  setup.bat - prepares everything needed to run the project.
rem  Finds Python 3.12+, creates .venv, installs requirements.txt, creates
rem  folders and .env, downloads + verifies + prepares the NLBSE'24 dataset.
rem  Safe to run again (it skips what already exists).
rem ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
echo ============================================================
echo  LLM Issue Triage - setup
echo  Project folder: %CD%
echo ============================================================

echo [1/6] Looking for Python 3.12 or newer ...
set "PY="
for %%V in (3.13 3.12 3.14) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.12 or newer was not found.
    echo         Install Python 3.13 from https://www.python.org/downloads/windows/
    echo         ^(tick "Add python.exe to PATH" in the installer^), then run setup.bat again.
    goto :fail
)
for /f "delims=" %%P in ('%PY% -c "import sys; print(sys.version.split()[0])"') do set "PYVER=%%P"
echo       Using: %PY%  ^(Python %PYVER%^)

echo [2/6] Creating virtual environment .venv ...
if exist ".venv\Scripts\python.exe" (
    echo       .venv already exists - reusing it
) else (
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Could not create the virtual environment in "%CD%\.venv".
        goto :fail
    )
)

echo [3/6] Installing Python packages from requirements.txt ^(first run: 1-3 minutes^) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip --disable-pip-version-check -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt --disable-pip-version-check -q
if errorlevel 1 (
    echo [ERROR] Package installation failed. Check the internet connection ^(or proxy^) and run setup.bat again.
    goto :fail
)
echo       Packages installed.

echo [4/6] Creating folders ...
for %%D in (data\raw data\processed experiments results results\raw results\baselines outputs examples\input examples\prompts examples\llm_responses examples\intermediate examples\logs examples\output) do (
    if not exist "%%D" mkdir "%%D"
)

echo [5/6] Creating .env from .env.example ...
if exist ".env" (
    echo       .env already exists - kept unchanged
) else (
    copy /y ".env.example" ".env" >nul
    echo       Created .env
)

echo [6/6] Downloading, verifying ^(SHA-256^) and preparing the NLBSE'24 dataset ...
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
".venv\Scripts\python.exe" -m triage prepare
if errorlevel 1 (
    echo [ERROR] Dataset preparation failed - see the message above.
    goto :fail
)

echo.
echo ============================================================
echo  SETUP COMPLETE
echo  Next steps:
echo    1. Open the file .env in this folder ^(e.g. notepad .env^)
echo       and paste your DeepSeek key after DEEPSEEK_API_KEY=
echo    2. Run run_all.bat
echo ============================================================
call :maybe_pause
exit /b 0

:fail
echo.
echo SETUP FAILED - fix the problem above and run setup.bat again.
call :maybe_pause
exit /b 1

:maybe_pause
rem Pause only when the script was double-clicked in Explorer (window would close otherwise).
echo %cmdcmdline% | find /i "%~nx0" >nul && pause
exit /b 0
