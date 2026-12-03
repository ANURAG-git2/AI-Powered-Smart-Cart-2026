@echo off
setlocal
title Smart Cart
pushd "%~dp0"
if errorlevel 1 (
    echo Could not open the Smart Cart project folder.
    pause >nul
    exit /b 1
)

if exist ".venv_feature\Scripts\python.exe" (
    set "PATH=%CD%\.venv_feature\Scripts;%PATH%"
) else if exist ".venv\Scripts\python.exe" (
    set "PATH=%CD%\.venv\Scripts;%PATH%"
)

echo Starting Smart Cart...
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -ExecutionPolicy Bypass -File ".\scripts\servers.ps1" start
set "smartCartExit=%errorlevel%"
if not "%smartCartExit%"=="0" (
    echo.
    echo Smart Cart could not start. Check the error above and the .runtime logs.
    echo If dependencies are missing, see "Local setup on Windows" in README.md.
    pause >nul
    popd
    exit /b %smartCartExit%
)

set "smartCartUrl=http://127.0.0.1:8501/?ui=table-v2"
echo Smart Cart is ready: %smartCartUrl%
if /i not "%~1"=="--no-browser" (
    start "" "%smartCartUrl%"
    if errorlevel 1 (
        echo Could not open your default browser. Open the address above manually.
        pause >nul
    )
)
popd
exit /b 0
