@echo off
setlocal

echo ========================================
echo   Free Image-to-3D  -  Windows Launcher
echo   (TRELLIS, CUDA GPU build)
echo ========================================

cd /d "%~dp0"

rem ---- TRELLIS runtime settings (see microsoft/TRELLIS README) ----
rem ATTN_BACKEND: flash_attn (default, wheel installed below) or xformers
rem SPCONV_ALGO:  native is recommended for single runs (faster startup)
if not defined ATTN_BACKEND set ATTN_BACKEND=flash_attn
if not defined SPCONV_ALGO set SPCONV_ALGO=native

rem Dependencies are installed once; delete this file (or run
rem "start.bat --reinstall") to force a reinstall.
set "MARKER=venv\.deps_installed"
if /i "%~1"=="--reinstall" if exist "%MARKER%" del "%MARKER%"

rem ---- Python 3.10 is required (flash-attn / kaolin wheels are cp310) ----
if exist "venv\Scripts\python.exe" goto :check_venv

set "PY="
py -3.10 -c "import sys" >nul 2>&1 && set "PY=py -3.10"
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo Python 3.10 was not found. Install Python 3.10 ^(64-bit^) from python.org
    echo and add it to PATH. Other versions are not supported by the TRELLIS wheels.
    goto :fail
)

echo Creating virtual environment with %PY% ...
%PY% -m venv venv
if errorlevel 1 (
    echo Failed to create venv.
    goto :fail
)

:check_venv
venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)"
if errorlevel 1 (
    echo The existing "venv" folder is not Python 3.10.
    echo Delete the "venv" folder and run start.bat again.
    goto :fail
)

call venv\Scripts\activate.bat

rem ---- TRELLIS source (model.py looks for .\TRELLIS) ----
if not exist "TRELLIS\trellis\pipelines\__init__.py" (
    echo.
    echo Cloning TRELLIS...
    git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git TRELLIS
    if errorlevel 1 (
        echo Failed to clone TRELLIS. Make sure Git is installed and on PATH.
        goto :fail
    )
)

if exist "%MARKER%" goto :run

echo.
echo First run: installing dependencies (this takes a while)...
echo Building nvdiffrast / diffoctreerast / diff-gaussian-rasterization needs
echo the CUDA 12.4 toolkit and Visual Studio 2022 C++ Build Tools.

python -m pip install --upgrade pip setuptools wheel ninja
if errorlevel 1 goto :fail

echo.
echo Installing PyTorch 2.5.1 + CUDA 12.4...
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
if errorlevel 1 (
    echo CUDA torch install failed.
    goto :fail
)

echo.
echo Installing remaining dependencies...
rem --no-build-isolation: the CUDA extensions import torch in their setup.py
pip install --no-build-isolation -r requirements.txt
if errorlevel 1 (
    echo requirements.txt install failed.
    goto :fail
)

echo.
echo Verifying PyTorch / CUDA...
python -c "import sys, torch; print('Torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); sys.exit(0 if torch.__version__.startswith('2.5.1') and torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo Expected torch 2.5.1+cu124 with a working CUDA GPU.
    goto :fail
)

echo installed> "%MARKER%"

:run
echo.
echo Starting application (ATTN_BACKEND=%ATTN_BACKEND%, SPCONV_ALGO=%SPCONV_ALGO%)...
python app\main.py

pause
exit /b 0

:fail
echo.
echo Setup failed. Fix the error above and run start.bat again.
pause
exit /b 1
