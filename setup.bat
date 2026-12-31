@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "PIP_CACHE_DIR=%~dp0.cache\pip"
set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
if not exist "%PIP_CACHE_DIR%" mkdir "%PIP_CACHE_DIR%"
if not exist "%TEMP%" mkdir "%TEMP%"

echo ==============================================
echo   FramePick AI - Local Offline Environment Setup
echo ==============================================
echo Workspace : %~dp0
echo Temp/Cache: %~dp0.tmp , %~dp0.cache\pip
echo.

set "PYTHON_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.11 -c "import sys" >nul 2>&1
    if %errorlevel%==0 (
        set "PYTHON_CMD=py -3.11"
    )
)
if not defined PYTHON_CMD (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PYTHON_CMD=python"
    ) else (
        echo [ERROR] Python was not found on PATH. Install Python 3.11+ and retry.
        pause
        exit /b 1
    )
)

echo Using Python: %PYTHON_CMD%
%PYTHON_CMD% --version

if not exist ".venv\Scripts\python.exe" (
    echo Creating isolated virtual environment in .venv ...
    %PYTHON_CMD% -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

echo Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo [ERROR] Failed to upgrade pip.
    pause
    exit /b 1
)

echo Installing dependencies from requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install dependencies.
    pause
    exit /b 1
)

echo Downloading official local model assets (one-time)...
".venv\Scripts\python.exe" download_models.py
if %errorlevel% neq 0 (
    echo [ERROR] Model asset download failed.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] FramePick AI setup complete!
echo Run run.bat to launch the PySide6 Obsidian Studio app.
echo ^(Legacy Tkinter fallback remains available via run_legacy.bat.^)
pause
