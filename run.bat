@echo off
setlocal EnableExtensions

cd /d "%~dp0"

set "TEMP=%~dp0.tmp"
set "TMP=%~dp0.tmp"
if not exist "%TEMP%" mkdir "%TEMP%"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "%~dp0app_qt.py" %*
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] FramePick AI exited with error code %errorlevel%.
    echo Tip: You can launch the legacy Tkinter interface with run_legacy.bat
    pause
)
