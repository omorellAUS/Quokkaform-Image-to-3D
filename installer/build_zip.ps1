<#
.SYNOPSIS
    Build the portable QuokkaForm zip (and optionally setup.exe) on Windows.

.DESCRIPTION
    Runs installer\build_zip.py with the dev folder's venv (it has torch,
    which building the sam2 wheel needs; run start.bat once first).
    Output: dist\QuokkaForm\ and dist\QuokkaForm-<version>-portable.zip.
    With -Installer it then compiles installer\QuokkaForm.iss with Inno
    Setup 6 (ISCC.exe) into installer\Output\QuokkaForm-Setup-<version>.exe.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File installer\build_zip.ps1 -Installer
#>
[CmdletBinding()]
param(
    [switch]$Installer,
    [string]$Python
)
$ErrorActionPreference = 'Stop'
$Repo = Split-Path -Parent $PSScriptRoot

if (-not $Python) {
    $Python = Join-Path $Repo 'venv\Scripts\python.exe'
    if (-not (Test-Path $Python)) {
        throw 'venv\Scripts\python.exe not found. Run start.bat once (it creates the venv), or pass -Python <python.exe with torch>.'
    }
}

Write-Host "Building the portable folder and zip with $Python ..." -ForegroundColor Cyan
& $Python (Join-Path $PSScriptRoot 'build_zip.py') '--python' $Python
if ($LASTEXITCODE -ne 0) { throw "build_zip.py failed (exit code $LASTEXITCODE)." }

if ($Installer) {
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    )
    $iscc = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $iscc) { throw 'Inno Setup 6 (ISCC.exe) not found. Install it from https://jrsoftware.org/isdl.php' }
    Write-Host "Compiling the installer with $iscc ..." -ForegroundColor Cyan
    & $iscc (Join-Path $PSScriptRoot 'QuokkaForm.iss')
    if ($LASTEXITCODE -ne 0) { throw "ISCC failed (exit code $LASTEXITCODE)." }
    Write-Host ('Done: ' + (Join-Path $PSScriptRoot 'Output')) -ForegroundColor Green
}
