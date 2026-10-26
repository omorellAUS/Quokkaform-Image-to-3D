@echo off
rem QuokkaForm portable launcher: first run sets everything up, then opens
rem the QuokkaForm window (no console, no browser).
setlocal
set "APPDIR=%~dp0"
set "RUNTIME=%LOCALAPPDATA%\QuokkaForm\runtime"
if exist "%RUNTIME%\venv\quokkaform-setup.json" if exist "%RUNTIME%\venv\Scripts\pythonw.exe" goto :run
echo QuokkaForm is not set up on this PC yet. Starting the setup...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%APPDIR%installer\setup_runtime.ps1"
if errorlevel 1 (
    echo.
    echo Setup did not finish. Fix the problem shown above and run QuokkaForm.cmd again.
    pause
    exit /b 1
)
:run
start "" "%RUNTIME%\venv\Scripts\pythonw.exe" "%APPDIR%app\desktop.py" %*
exit /b 0
