@echo off
setlocal
title QuokkaForm Images To Mesh Expert

echo ========================================
echo   QuokkaForm Images To Mesh Expert
echo   Windows Launcher (TRELLIS, CUDA GPU build)
echo ========================================

cd /d "%~dp0"

rem ---- TRELLIS runtime settings (see microsoft/TRELLIS README) ----
rem ATTN_BACKEND: flash_attn (default, wheel installed below) or xformers
rem SPCONV_ALGO:  native is recommended for single runs (faster startup)
if not defined ATTN_BACKEND set ATTN_BACKEND=flash_attn
if not defined SPCONV_ALGO set SPCONV_ALGO=native

rem Options (any order):
rem   --reinstall        reinstall the Python packages
rem   --download-models  download all models (TRELLIS, DINOv2, BiRefNet lite,
rem                      SAM 2.1 Small, about 4.3 GB) with progress, then exit
rem   --no-pause         do not wait for a key press at the end (installers)
rem   --desktop          open the app in its own QuokkaForm window (as the
rem                      installed app does) instead of http://127.0.0.1:7860
rem Dependencies are installed once; delete this file (or run
rem "start.bat --reinstall") to force a reinstall.
set "MARKER=venv\.deps_installed"
set "DOWNLOAD_ONLY="
set "NO_PAUSE="
set "DESKTOP="
for %%a in (%*) do (
    if /i "%%~a"=="--reinstall" if exist "%MARKER%" del "%MARKER%"
    if /i "%%~a"=="--download-models" set "DOWNLOAD_ONLY=1"
    if /i "%%~a"=="--no-pause" set "NO_PAUSE=1"
    if /i "%%~a"=="--desktop" set "DESKTOP=1"
)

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
echo Building nvdiffrast / diff-gaussian-rasterization needs
echo the CUDA 12.4 toolkit and Visual Studio 2022 C++ Build Tools.

rem setuptools is pinned: newer releases removed distutils._msvccompiler,
rem which torch 2.5.1 needs to compile CUDA extensions on Windows.
python -m pip install --upgrade pip wheel ninja "setuptools==69.5.1"
if errorlevel 1 goto :fail

rem ---- MSVC compiler (cl.exe) for the CUDA extensions ----
where cl >nul 2>&1
if not errorlevel 1 goto :have_cl
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :no_cl
set "VSPATH="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSPATH=%%i"
if not defined VSPATH goto :no_cl
if not exist "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" goto :no_cl
echo Loading Visual Studio C++ build environment...
call "%VSPATH%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1
if errorlevel 1 goto :no_cl
:have_cl
set DISTUTILS_USE_SDK=1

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
rem SAM2_BUILD_CUDA=0: install SAM 2 without compiling its optional CUDA extension
set SAM2_BUILD_CUDA=0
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
rem ---- Packages added after the first install (no --reinstall needed) ----
python -c "import sam2" >nul 2>&1
if errorlevel 1 (
    echo.
    echo Installing SAM 2 for "Select object" ^(one time, small^)...
    set SAM2_BUILD_CUDA=0
    pip install --no-build-isolation sam2==1.1.0 hydra-core==1.3.7 iopath==0.1.10
    if errorlevel 1 echo WARNING: SAM 2 install failed - "Select object" will not work, everything else will.
)

rem plyfile (TRELLIS Gaussian code) and pywebview (desktop window) were added
rem to requirements.txt later; install them into older venvs once.
python -c "import plyfile, webview" >nul 2>&1
if errorlevel 1 (
    echo.
    echo Installing plyfile and pywebview ^(one time, small^)...
    pip install plyfile==1.1.2 pywebview==6.2.1
    if errorlevel 1 echo WARNING: plyfile / pywebview install failed.
)

if not defined DOWNLOAD_ONLY goto :start_app
echo.
echo Downloading models (about 4.3 GB on a first install; finished files are kept)...
python -m app.download_models
set "RC=%ERRORLEVEL%"
goto :done

:start_app
echo.
echo Starting application (ATTN_BACKEND=%ATTN_BACKEND%, SPCONV_ALGO=%SPCONV_ALGO%)...
if defined DESKTOP (
    rem Desktop window; output also goes to %LOCALAPPDATA%\QuokkaForm\logs
    python app\desktop.py
) else (
    python app\main.py
)
set "RC=%ERRORLEVEL%"

:done
if not defined NO_PAUSE pause
exit /b %RC%

:no_cl
echo.
echo The Visual Studio C++ compiler (cl.exe) was not found.
echo Install "Build Tools for Visual Studio 2022" with the
echo "Desktop development with C++" workload, then run start.bat again:
echo   https://visualstudio.microsoft.com/visual-cpp-build-tools/
goto :fail

:fail
echo.
echo Setup failed. Fix the error above and run start.bat again.
if not defined NO_PAUSE pause
exit /b 1
