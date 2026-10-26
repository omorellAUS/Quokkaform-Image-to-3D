@echo off
rem QuokkaForm Setup (repair): installs or repairs Python 3.10, the packages
rem and the GPU components, and offers the model download. Safe to run again.
rem Options are passed on, e.g.  "QuokkaForm Setup.cmd" -Reinstall
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0installer\setup_runtime.ps1" %*
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
