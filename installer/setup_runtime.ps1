<#
.SYNOPSIS
    QuokkaForm first-run setup / repair (Windows 10/11 x64).

.DESCRIPTION
    Installs everything QuokkaForm needs for the current user, without admin
    rights and without a system Python:
      1. checks the NVIDIA GPU, driver and VRAM, RAM and free disk (friendly messages)
      2. Python 3.10 (uv download, else the same pinned build directly,
         else an installed Python 3.10) -> %LOCALAPPDATA%\QuokkaForm\runtime\python
      3. a virtual environment         -> %LOCALAPPDATA%\QuokkaForm\runtime\venv
      4. the pinned packages (installer\requirements-lock-win.txt, torch 2.5.1 + CUDA 12.4)
      5. nvdiffrast: bundled wheel, else the pinned prebuilt wheel (SHA-256
         checked), else built on this PC (needs CUDA toolkit + VS Build Tools)
      6. diff-gaussian-rasterization: bundled wheel, else built on this PC;
         if that is not possible QuokkaForm still works without textures/video
      7. verifies the installation, offers the model download (about 4.3 GB)
    Safe to run again: finished parts are skipped. Log files go to
    %LOCALAPPDATA%\QuokkaForm\logs\setup-<date>.log.

.PARAMETER Reinstall
    Delete the virtual environment and install everything again.
.PARAMETER Models
    ask (default), yes or no: download the AI models at the end.
.PARAMETER Unattended
    Never ask (use the defaults) and never wait for Enter.
.PARAMETER FromInstaller
    Started by setup.exe: wait for Enter at the end if something needs reading.

.NOTES
    Keep this file ASCII only: Windows PowerShell 5.1 reads scripts without a
    BOM in the ANSI code page.
#>
[CmdletBinding()]
param(
    [switch]$Reinstall,
    [ValidateSet('ask', 'yes', 'no')][string]$Models = 'ask',
    [switch]$Unattended,
    [switch]$FromInstaller
)

$ErrorActionPreference = 'Continue'   # native tools report through exit codes
$ProgressPreference = 'SilentlyContinue'  # Invoke-WebRequest is very slow with the progress bar
# GitHub needs TLS 1.2; Windows PowerShell 5.1 may default to older protocols.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# ----------------------------------------------------------------- settings
$AppDir    = Split-Path -Parent $PSScriptRoot           # the install folder
$DataDir   = Join-Path $env:LOCALAPPDATA 'QuokkaForm'
$Runtime   = Join-Path $DataDir 'runtime'
$Venv      = Join-Path $Runtime 'venv'
$VenvPy    = Join-Path $Venv 'Scripts\python.exe'
$Marker    = Join-Path $Venv 'quokkaform-setup.json'
$Downloads = Join-Path $Runtime 'downloads'
$LogDir    = Join-Path $DataDir 'logs'
$Wheels    = Join-Path $AppDir 'wheels'
$Lock      = Join-Path $PSScriptRoot 'requirements-lock-win.txt'
$Verify    = Join-Path $PSScriptRoot 'verify_runtime.py'

$MinDriver = [version]'551.61'      # CUDA 12.4 on Windows
$MinVramMB = 8000                   # below this TRELLIS does not fit
$GoodVramMB = 11500                 # 12 GB cards: everything at default settings

# nvdiffrast 0.4.0 for torch 2.5 / CUDA 12.4 / Python 3.10 (third-party build,
# github.com/PozzettiAndrea/cuda-wheels). The release tag is not immutable,
# so the file is pinned by its SHA-256; a different file is never installed.
$NvdrWheelName = 'nvdiffrast-0.4.0+cu124torch2.5-cp310-cp310-win_amd64.whl'
$NvdrWheelUrl  = 'https://github.com/PozzettiAndrea/cuda-wheels/releases/download/nvdiffrast-latest/nvdiffrast-0.4.0%2Bcu124torch2.5-cp310-cp310-win_amd64.whl'
$NvdrWheelSha  = '63a17c0b23308ef7253d90ca0a763f1cf0e6916b1885621a0da4b5a3f271b873'
# Python 3.10 for the runtime. uv installs it; the same python-build-standalone
# build (the one uv 0.13.5 picks for 3.10.22) is the direct-download fallback.
$PyVersion    = '3.10.22'
$PyRoot       = Join-Path $Runtime 'python'
$PyDirName    = 'cpython-3.10.22-windows-x86_64-none'
$PyArchive    = 'cpython-3.10.22+20261009-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
$PyArchiveUrl = 'https://github.com/astral-sh/python-build-standalone/releases/download/20261009/cpython-3.10.22%2B20261009-x86_64-pc-windows-msvc-install_only_stripped.tar.gz'
$PyArchiveSha = 'f20288c45ff11e7fe026f40ddcfb2acfe695cec18860746639e289142a589745'
# Sources (GitHub archives at pinned commits; no Git needed)
$NvdrSource = 'nvdiffrast @ https://github.com/NVlabs/nvdiffrast/archive/253ac4fcea7de5f396371124af597e6cc957bfae.zip'
$DgrSource  = 'diff_gaussian_rasterization @ https://github.com/autonomousvision/mip-splatting/archive/dda02ab5ecf45d6edb8c540d9bb65c7e451345a9.zip#subdirectory=submodules/diff-gaussian-rasterization'

New-Item -ItemType Directory -Force -Path $LogDir, $Runtime, $Downloads | Out-Null
$LogFile = Join-Path $LogDir ('setup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
$script:Warnings = @()
$script:BuildToolsReady = $false

# ------------------------------------------------------------------ helpers
function Add-LogLine([string]$Text) {
    try { [System.IO.File]::AppendAllText($LogFile, $Text + "`r`n") } catch { $null = $_ }  # logging must never stop the setup
}

function Say([string]$Text, [string]$Color = 'Gray') {
    Write-Host $Text -ForegroundColor $Color
    Add-LogLine $Text
}

function Step([string]$Text) {
    Say ''
    Say ('==> ' + $Text) 'Cyan'
}

function Warn([string]$Text) {
    Say ('WARNING: ' + $Text) 'Yellow'
    $script:Warnings += $Text
}

function Finish([int]$Code) {
    $needsReading = ($Code -ne 0) -or ($script:Warnings.Count -gt 0)
    if ($FromInstaller -and $needsReading -and -not $Unattended) {
        Read-Host 'Press Enter to close this window' | Out-Null
    }
    exit $Code
}

function Fail([string]$Text) {
    Say ''
    Say ('SETUP STOPPED: ' + $Text) 'Red'
    Say ('Log file: ' + $LogFile)
    Say 'Fix the problem and run "QuokkaForm Setup (repair)" from the Start menu.'
    Finish 1
}

function Ask([string]$Question, [bool]$Default) {
    if ($Unattended) { return $Default }
    $hint = '[y/N]'
    if ($Default) { $hint = '[Y/n]' }
    $answer = Read-Host ($Question + ' ' + $hint)
    Add-LogLine ($Question + ' -> ' + $answer)
    if ([string]::IsNullOrWhiteSpace($answer)) { return $Default }
    return $answer.Trim().ToLower().StartsWith('y')
}

# Run a program, show and log its output (stdout and stderr), return the exit code.
function Invoke-Tool([string]$Exe, [string[]]$Arguments) {
    Add-LogLine ('> "' + $Exe + '" ' + ($Arguments -join ' '))
    $script:ToolOutput = @()
    & $Exe @Arguments 2>&1 | ForEach-Object {
        $line = "$_"
        Write-Host $line
        Add-LogLine $line
        $script:ToolOutput += $line
    }
    return $LASTEXITCODE
}

# The error lines of the last Invoke-Tool call (for messages).
function Get-ToolError {
    $errors = @($script:ToolOutput | Where-Object { $_ -match '^\s*(error|cause|caused by)' })
    if ($errors.Count -eq 0) { $errors = @($script:ToolOutput | Select-Object -Last 3) }
    return (($errors | ForEach-Object { $_.Trim() }) -join ' / ')
}

# True if the runtime's Python can import the module.
function Test-Import([string]$Module) {
    if (-not (Test-Path $VenvPy)) { return $false }
    & $VenvPy -c ('import ' + $Module) 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Invoke-UvInstall([string[]]$Arguments) {
    $all = @('pip', 'install', '--python', $VenvPy) + $Arguments
    return (Invoke-Tool $Uv $all)
}

function Get-NvidiaGpu {
    $smi = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
    if (-not (Test-Path $smi)) {
        $cmd = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
        if ($null -eq $cmd) { return $null }
        $smi = $cmd.Source
    }
    $out = & $smi '--query-gpu=name,driver_version,memory.total' '--format=csv,noheader,nounits' 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    $parts = @(@($out)[0].Split(',') | ForEach-Object { $_.Trim() })
    if ($parts.Count -lt 3) { return $null }
    $vram = 0
    [void][int]::TryParse($parts[2], [ref]$vram)
    return [pscustomobject]@{ Name = $parts[0]; Driver = $parts[1]; VramMB = $vram }
}

# Find the CUDA 12.x toolkit and the MSVC compiler and load them into this
# process's environment. Returns $true when a CUDA extension can be built.
function Initialize-Toolchain {
    if ($script:BuildToolsReady) { return $true }

    # Visual Studio 2022 C++ Build Tools (cl.exe), loaded through vcvars64.bat
    if ($null -eq (Get-Command 'cl.exe' -ErrorAction SilentlyContinue)) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        $vs = $null
        if (Test-Path $vswhere) {
            $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        }
        if (-not $vs) {
            Warn ('The Visual Studio C++ compiler was not found. Install "Build Tools for Visual Studio 2022" with ' +
                  'the "Desktop development with C++" workload: https://visualstudio.microsoft.com/visual-cpp-build-tools/')
            return $false
        }
        $vcvars = Join-Path (@($vs)[0]) 'VC\Auxiliary\Build\vcvars64.bat'
        if (-not (Test-Path $vcvars)) {
            Warn ('vcvars64.bat is missing in ' + $vs + '. Repair the Visual Studio Build Tools (C++ workload).')
            return $false
        }
        Say ('Loading the Visual Studio C++ environment: ' + $vcvars)
        # A small .cmd file avoids quoting trouble with paths that contain spaces.
        $envCmd = Join-Path $Downloads 'vcvars-env.cmd'
        [System.IO.File]::WriteAllText($envCmd, ('@call "' + $vcvars + '" >nul 2>&1' + "`r`n" + '@set' + "`r`n"))
        $dump = & cmd.exe /d /c $envCmd
        foreach ($line in $dump) {
            if ($line -match '^([^=]+)=(.*)$') {
                [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
            }
        }
        if ($null -eq (Get-Command 'cl.exe' -ErrorAction SilentlyContinue)) {
            Warn 'cl.exe is still not available after vcvars64.bat. Repair the Visual Studio Build Tools.'
            return $false
        }
    }

    # CUDA toolkit 12.x (12.4 recommended, it matches PyTorch's CUDA)
    $cuda = $env:CUDA_PATH_V12_4
    if (-not $cuda) { $cuda = $env:CUDA_PATH }
    if (-not $cuda -or -not (Test-Path (Join-Path $cuda 'bin\nvcc.exe'))) {
        $root = Join-Path $env:ProgramFiles 'NVIDIA GPU Computing Toolkit\CUDA'
        $cuda = $null
        if (Test-Path $root) {
            $found = Get-ChildItem $root -Directory -Filter 'v12.*' | Sort-Object Name -Descending | Select-Object -First 1
            if ($found) { $cuda = $found.FullName }
        }
    }
    if (-not $cuda -or -not (Test-Path (Join-Path $cuda 'bin\nvcc.exe'))) {
        Warn ('The NVIDIA CUDA Toolkit 12.4 was not found. Install it from ' +
              'https://developer.nvidia.com/cuda-12-4-0-download-archive (Windows, x86_64).')
        return $false
    }
    $nvccVersion = (& (Join-Path $cuda 'bin\nvcc.exe') --version 2>&1 | Out-String)
    if ($nvccVersion -notmatch 'release 12\.') {
        Warn ('The CUDA Toolkit in ' + $cuda + ' is not version 12.x. Install CUDA 12.4.')
        return $false
    }
    $env:CUDA_PATH = $cuda
    $env:CUDA_HOME = $cuda
    $env:Path = (Join-Path $cuda 'bin') + ';' + (Join-Path $Venv 'Scripts') + ';' + $env:Path
    $env:DISTUTILS_USE_SDK = '1'
    Say ('Build tools ready: CUDA in ' + $cuda + ', MSVC cl.exe found.')
    $script:BuildToolsReady = $true
    return $true
}

# True if $Exe is a working 64-bit Python 3.10.
function Test-Python([string]$Exe) {
    if (-not $Exe -or -not (Test-Path -LiteralPath $Exe)) { return $false }
    & $Exe -c 'import sys, struct; sys.exit(0 if sys.version_info[:2] == (3, 10) and struct.calcsize(''P'') == 8 else 1)' 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Test-ReparsePoint([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue
    return ($null -ne $item) -and (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

# A Python 3.10 already unpacked in runtime\python, in a real folder (never
# through uv's 'cpython-3.10-...' junction). Newest patch version first.
function Find-RuntimePython {
    $dirs = @(Get-ChildItem -LiteralPath $PyRoot -Directory -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^cpython-3\.10\.\d+-windows-x86_64-none$' -and -not (Test-ReparsePoint $_.FullName) } |
        Sort-Object { [int]($_.Name -replace '^cpython-3\.10\.(\d+)-.*$', '$1') } -Descending)
    foreach ($d in $dirs) {
        $exe = Join-Path $d.FullName 'python.exe'
        if (Test-Python $exe) { return $exe }
    }
    return $null
}

# 1st way: uv downloads and unpacks Python. uv then also makes a
# 'cpython-3.10-...' junction; some PCs block that (Windows error 448
# "untrusted mount point", e.g. OneDrive Files On-Demand or security
# software) and uv reports failure although Python is unpacked and fine.
# QuokkaForm never uses the junction, so only the unpacked folder counts.
function Install-PythonWithUv {
    $env:UV_PYTHON_INSTALL_DIR = $PyRoot
    $code = Invoke-Tool $Uv @('python', 'install', $PyVersion, '--no-bin', '--no-registry')
    Remove-Item Env:UV_PYTHON_INSTALL_DIR -ErrorAction SilentlyContinue
    $script:UvPythonError = ''
    if ($code -ne 0) { $script:UvPythonError = Get-ToolError }
    $exe = Find-RuntimePython
    if ($exe -and $code -ne 0) {
        Say ('uv could not make its optional "cpython-3.10" folder link (' + $script:UvPythonError + ').') 'Yellow'
        Say 'That link is not needed: Python itself was unpacked correctly and is used directly.' 'Yellow'
    }
    return $exe
}

# 2nd way: the same Python build downloaded directly (SHA-256 checked) and
# unpacked with Windows' own tar.exe.
function Install-PythonDirect {
    $archive = Join-Path $Downloads $PyArchive
    $target = Join-Path $PyRoot $PyDirName
    $tmp = Join-Path $PyRoot '.quokkaform-unpack'
    try {
        if (-not (Test-Path -LiteralPath $archive)) {
            Say ('Downloading Python ' + $PyVersion + ': ' + $PyArchiveUrl)
            Invoke-WebRequest -UseBasicParsing -Uri $PyArchiveUrl -OutFile ($archive + '.part')
            Move-Item -Force -LiteralPath ($archive + '.part') -Destination $archive
        }
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash.ToLower()
        if ($hash -ne $PyArchiveSha) {
            Remove-Item -LiteralPath $archive -ErrorAction SilentlyContinue
            Say ('The Python download has an unexpected SHA-256 (' + $hash + '); not using it.') 'Yellow'
            return $null
        }
        $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
        if (-not (Test-Path -LiteralPath $tar)) {
            $cmd = Get-Command 'tar.exe', 'tar' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -eq $cmd) { Say 'tar.exe (part of Windows 10 1803 and newer) was not found.' 'Yellow'; return $null }
            $tar = $cmd.Source
        }
        if (Test-Path -LiteralPath $tmp) { Remove-Item -Recurse -Force -LiteralPath $tmp }
        New-Item -ItemType Directory -Force -Path $tmp | Out-Null
        if ((Invoke-Tool $tar @('-xzf', $archive, '-C', $tmp)) -ne 0) { return $null }
        if (Test-Path -LiteralPath $target) { Remove-Item -Recurse -Force -LiteralPath $target }
        Move-Item -LiteralPath (Join-Path $tmp 'python') -Destination $target
        Remove-Item -Recurse -Force -LiteralPath $tmp -ErrorAction SilentlyContinue
    } catch {
        Say ('Direct Python download / unpack failed: ' + $_.Exception.Message) 'Yellow'
        return $null
    }
    $exe = Join-Path $target 'python.exe'
    if (Test-Python $exe) { return $exe }
    return $null
}

# 3rd way: a 64-bit Python 3.10 already installed on this PC (python.org).
function Find-SystemPython {
    $candidates = @()
    $launcher = Get-Command 'py.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) {
        $out = & $launcher.Source '-3.10-64' '-c' 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0 -and $out) { $candidates += ("" + @($out)[0]).Trim() }
    }
    foreach ($c in @(Get-Command 'python.exe' -All -ErrorAction SilentlyContinue)) {
        if ($c.Source -notmatch '\\WindowsApps\\') { $candidates += $c.Source }   # skip the Microsoft Store stub
    }
    $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python310\python.exe')
    if ($env:ProgramFiles) { $candidates += (Join-Path $env:ProgramFiles 'Python310\python.exe') }
    foreach ($exe in $candidates) {
        if (Test-Python $exe) { return $exe }
    }
    return $null
}

# The venv must point at the real Python folder, not at a junction.
function Repair-VenvHome([string]$BaseExe) {
    $cfg = Join-Path $Venv 'pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $cfg)) { return }
    $want = Split-Path -Parent $BaseExe
    $lines = @(Get-Content -LiteralPath $cfg)
    $changed = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if ($lines[$i] -match '^\s*home\s*=\s*(.*?)\s*$') {
            $current = $Matches[1]
            if ($current -ne $want) {
                Say ('pyvenv.cfg: home ' + $current + ' -> ' + $want)
                $lines[$i] = 'home = ' + $want
                $changed = $true
            }
        }
    }
    if ($changed) { [System.IO.File]::WriteAllLines($cfg, [string[]]$lines) }
}

# ---------------------------------------------------------------- 0. start
$Version = 'unknown'
$versionFile = Join-Path $AppDir 'VERSION.txt'
if (Test-Path $versionFile) { $Version = (Get-Content $versionFile -TotalCount 1).Trim() }
Say '========================================================' 'Cyan'
Say ('  ' + $Version + ' - setup / repair') 'Cyan'
Say '  QuokkaForm Images To Mesh Expert (free, non-commercial use)' 'Cyan'
Say '========================================================' 'Cyan'
Say ('Install folder: ' + $AppDir)
Say ('Runtime folder: ' + $Runtime)
Say ('Log file:       ' + $LogFile)

if (-not [Environment]::Is64BitOperatingSystem) { Fail 'QuokkaForm needs 64-bit Windows 10 or 11.' }

$running = $null
if ([System.Threading.Mutex]::TryOpenExisting('QuokkaFormDesktop', [ref]$running)) {
    $running.Dispose()
    Fail 'QuokkaForm is open. Close the QuokkaForm window, then run the setup again.'
}

# ------------------------------------------------------------ 1. NVIDIA GPU
Step 'Checking the NVIDIA graphics card and driver'
$gpu = Get-NvidiaGpu
if ($null -eq $gpu) {
    Say 'No NVIDIA graphics card or driver was found (nvidia-smi did not answer).' 'Yellow'
    Say 'QuokkaForm needs an NVIDIA GPU (RTX 3060 12 GB or better recommended) with driver 551.61 or newer:'
    Say '  https://www.nvidia.com/drivers  (or the NVIDIA App)'
    if (-not (Ask 'Continue the setup anyway?' $false)) { Fail 'No NVIDIA GPU / driver.' }
    Warn 'No NVIDIA GPU / driver found; QuokkaForm will not be able to make models until one is installed.'
} else {
    Say ('GPU: ' + $gpu.Name + ', ' + [math]::Round($gpu.VramMB / 1024, 1) + ' GB VRAM, driver ' + $gpu.Driver)
    $driver = $null
    try { $driver = [version]$gpu.Driver } catch { $driver = $null }  # unusual version text: skip the check
    if ($null -ne $driver -and $driver -lt $MinDriver) {
        Warn ('The NVIDIA driver ' + $gpu.Driver + ' is too old for CUDA 12.4. Install driver 551.61 or newer from ' +
              'https://www.nvidia.com/drivers, restart the PC, then start QuokkaForm.')
    }
    if ($gpu.VramMB -gt 0 -and $gpu.VramMB -lt $MinVramMB) {
        Warn ('This GPU has only ' + [math]::Round($gpu.VramMB / 1024, 1) + ' GB of VRAM. TRELLIS needs about 8 GB at ' +
              'least (12 GB recommended); generating will probably run out of memory.')
    } elseif ($gpu.VramMB -gt 0 -and $gpu.VramMB -lt $GoodVramMB) {
        Warn ('This GPU has ' + [math]::Round($gpu.VramMB / 1024, 1) + ' GB of VRAM (12 GB recommended). ' +
              'Use Texture bake "Fast" and keep the 360 video short if you run out of memory.')
    }
}

# ------------------------------------------------- 1b. RAM and free disk
Step 'Checking system RAM and free disk space'
$ramGB = $null
try {
    $ramGB = [math]::Round((Get-CimInstance -ClassName Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory / 1GB, 0)
} catch {
    try { $ramGB = [math]::Round((Get-WmiObject -Class Win32_ComputerSystem -ErrorAction Stop).TotalPhysicalMemory / 1GB, 0) } catch { $ramGB = $null }
}
if ($null -eq $ramGB) {
    Say 'System RAM: could not be read.'
} else {
    Say ('System RAM: ' + $ramGB + ' GB')
    if ($ramGB -lt 12) {
        Warn ('This PC has ' + $ramGB + ' GB of RAM. 16 GB or more is recommended; with less, close other programs and ' +
              'pick IS-Net or U2-Net for background removal (BiRefNet needs about 6-7 GB).')
    } elseif ($ramGB -lt 16) {
        Warn ('This PC has ' + $ramGB + ' GB of RAM (16 GB or more recommended). Close other programs while generating.')
    }
}
$freeGB = $null
try {
    $freeGB = [math]::Round(([System.IO.DriveInfo]::new([System.IO.Path]::GetPathRoot($DataDir))).AvailableFreeSpace / 1GB, 1)
} catch { $freeGB = $null }
if ($null -eq $freeGB) {
    Say 'Free disk space: could not be read.'
} else {
    Say ('Free disk space on ' + [System.IO.Path]::GetPathRoot($DataDir) + ': ' + $freeGB + ' GB (about 15 GB needed: packages ~8 GB + models ~4.4 GB)')
    if ($freeGB -lt 15) {
        Warn ('Only ' + $freeGB + ' GB free on ' + [System.IO.Path]::GetPathRoot($DataDir) + '. QuokkaForm needs about 15 GB ' +
              '(Python and packages ~8 GB, AI models ~4.4 GB, plus room to work). Free up space before continuing.')
    }
}

# ------------------------------------------------------------------- 2. uv
Step 'Preparing uv (Python package manager)'
$Uv = Join-Path $AppDir 'tools\uv.exe'
if (-not (Test-Path $Uv)) {
    $cmd = Get-Command 'uv.exe' -ErrorAction SilentlyContinue
    if ($null -eq $cmd) { Fail ('uv.exe is missing from ' + (Join-Path $AppDir 'tools') + '. Reinstall QuokkaForm.') }
    $Uv = $cmd.Source
}
$env:UV_CACHE_DIR = Join-Path $DataDir 'cache\uv'
# Python is chosen explicitly below (full path, never uv's minor-version
# junction), so uv must not look for or download one by itself.
Remove-Item Env:UV_PYTHON_INSTALL_DIR -ErrorAction SilentlyContinue
Remove-Item Env:UV_PYTHON_PREFERENCE -ErrorAction SilentlyContinue
$env:UV_PYTHON_DOWNLOADS = 'manual'          # only the explicit 'uv python install' below
$env:UV_NO_CONFIG = '1'                      # ignore any uv.toml of the user
$env:UV_HTTP_TIMEOUT = '300'
$env:SAM2_BUILD_CUDA = '0'
$env:PYTHONUTF8 = '1'
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
if ((Invoke-Tool $Uv @('--version')) -ne 0) { Fail 'uv.exe does not run.' }

# ------------------------------------------------------- 3. Python + venv
Step 'Python 3.10 and the QuokkaForm environment'
if ($Reinstall -and (Test-Path $Venv)) {
    Say 'Removing the old environment (-Reinstall) ...'
    Remove-Item -Recurse -Force $Venv -ErrorAction SilentlyContinue
    if (Test-Path $Venv) { Fail ('Could not delete ' + $Venv + '. Close QuokkaForm (and any Python) and try again.') }
}
if (Test-Path $VenvPy) {
    & $VenvPy -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else 1)' 2>$null
    if ($LASTEXITCODE -ne 0) {
        Say 'The existing environment is broken or not Python 3.10; making a new one.' 'Yellow'
        Remove-Item -Recurse -Force $Venv -ErrorAction SilentlyContinue
    }
}
if (-not (Test-Path $VenvPy)) {
    New-Item -ItemType Directory -Force -Path $PyRoot | Out-Null
    $BasePy = Find-RuntimePython
    if ($BasePy) {
        Say ('Python 3.10 is already unpacked: ' + $BasePy)
    } else {
        $BasePy = Install-PythonWithUv
    }
    if (-not $BasePy) {
        Say 'uv could not install Python; downloading the same Python build directly ...' 'Yellow'
        $BasePy = Install-PythonDirect
    }
    if (-not $BasePy) {
        Say 'Looking for a Python 3.10 (64-bit) already installed on this PC ...' 'Yellow'
        $BasePy = Find-SystemPython
        if ($BasePy) {
            Warn ('Using the Python 3.10 installed at ' + $BasePy + '. Keep it installed while you use QuokkaForm ' +
                  '(QuokkaForm does not change it).')
        }
    }
    if (-not $BasePy) {
        $detail = ''
        if ($script:UvPythonError) { $detail = ' uv reported: ' + $script:UvPythonError + '.' }
        if ($script:UvPythonError -match '448|untrusted mount point') {
            Fail ('Could not set up Python 3.10.' + $detail + ' Windows error 448 means a file-system filter (often OneDrive ' +
                  'Files On-Demand or security software) blocked a folder link; it is not an internet problem. ' +
                  'Install Python 3.10 64-bit from https://www.python.org/downloads/release/python-31011/ ' +
                  '(Windows installer 64-bit), then run the repair again: it will use that Python.')
        }
        Fail ('Could not set up Python 3.10.' + $detail + ' Check the internet connection (github.com must be reachable), ' +
              'or install Python 3.10 64-bit from https://www.python.org/downloads/release/python-31011/ and run the repair again.')
    }
    # A half-made environment from an earlier failed run is removed first.
    if (Test-Path $Venv) { Remove-Item -Recurse -Force $Venv -ErrorAction SilentlyContinue }
    if ((Invoke-Tool $Uv @('venv', $Venv, '--python', $BasePy)) -ne 0) {
        Fail ('Could not create the Python environment in ' + $Venv + ' (uv: ' + (Get-ToolError) + '). ' +
              'Close QuokkaForm and any Python windows, then run the repair again.')
    }
    Repair-VenvHome $BasePy
    if (-not (Test-Python $VenvPy)) { Fail ('The new Python environment in ' + $Venv + ' does not start.') }
    Say ('Environment ready: ' + $Venv + ' (Python ' + $BasePy + ')')
}
Remove-Item $Marker -ErrorAction SilentlyContinue

# ------------------------------------------------------------ 4. packages
Step 'Installing the Python packages (first time: about 3.5 GB download, PyTorch is most of it)'
$pkgArgs = @('-r', $Lock, '--index-strategy', 'unsafe-best-match', '--only-binary', 'sam2')
if (Test-Path $Wheels) { $pkgArgs += @('--find-links', $Wheels) }
if ((Invoke-UvInstall $pkgArgs) -ne 0) {
    Fail 'Installing the Python packages failed (see the messages above; often the internet connection - run the setup again to continue).'
}

# ----------------------------------------------------------- 5. nvdiffrast
Step 'nvdiffrast (NVIDIA rasteriser, needed for every model)'
if ((-not $Reinstall) -and (Test-Import 'nvdiffrast.torch')) {
    Say 'Already installed.'
} else {
    $done = $false
    $local = Get-ChildItem $Wheels -Filter 'nvdiffrast-*.whl' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($local) {
        Say ('Installing the bundled wheel ' + $local.Name)
        $done = ((Invoke-UvInstall @('--no-deps', '--reinstall', $local.FullName)) -eq 0) -and (Test-Import 'nvdiffrast.torch')
    }
    if (-not $done) {
        $file = Join-Path $Downloads $NvdrWheelName
        try {
            if (-not (Test-Path $file)) {
                Say ('Downloading the prebuilt wheel: ' + $NvdrWheelUrl)
                Invoke-WebRequest -UseBasicParsing -Uri $NvdrWheelUrl -OutFile ($file + '.part')
                Move-Item -Force ($file + '.part') $file
            }
            $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLower()
            if ($hash -ne $NvdrWheelSha) {
                Remove-Item $file -ErrorAction SilentlyContinue
                Say ('The downloaded wheel has an unexpected SHA-256 (' + $hash + '); not installing it.') 'Yellow'
            } else {
                $done = ((Invoke-UvInstall @('--no-deps', '--reinstall', $file)) -eq 0) -and (Test-Import 'nvdiffrast.torch')
            }
        } catch {
            Say ('Prebuilt nvdiffrast download failed: ' + $_.Exception.Message) 'Yellow'
        }
    }
    if (-not $done) {
        Say 'Building nvdiffrast on this PC (a few minutes) ...'
        if (Initialize-Toolchain) {
            $done = ((Invoke-UvInstall @('--no-build-isolation', '--no-deps', '--reinstall', $NvdrSource)) -eq 0) -and (Test-Import 'nvdiffrast.torch')
        }
    }
    if (-not $done) { Fail 'nvdiffrast could not be installed. Install the CUDA 12.4 toolkit and the Visual Studio 2022 C++ Build Tools, then run the setup again.' }
}

# --------------------------------------------- 6. Gaussian rasteriser
Step 'diff-gaussian-rasterization (textures and the 360 video)'
if ((-not $Reinstall) -and (Test-Import 'diff_gaussian_rasterization')) {
    Say 'Already installed.'
} else {
    $done = $false
    $local = Get-ChildItem $Wheels -Filter 'diff_gaussian_rasterization-*.whl' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($local) {
        Say ('Installing the bundled wheel ' + $local.Name)
        $done = ((Invoke-UvInstall @('--no-deps', '--reinstall', $local.FullName)) -eq 0) -and (Test-Import 'diff_gaussian_rasterization')
    }
    if (-not $done) {
        Say 'Building it on this PC (needs the CUDA 12.4 toolkit and VS 2022 C++ Build Tools; 5-15 minutes) ...'
        if (Initialize-Toolchain) {
            $done = ((Invoke-UvInstall @('--no-build-isolation', '--no-deps', '--reinstall', $DgrSource)) -eq 0) -and (Test-Import 'diff_gaussian_rasterization')
        }
    }
    if (-not $done) {
        Warn ('diff-gaussian-rasterization is not installed: QuokkaForm works, but only with Texture bake "None" ' +
              'and without the 360 video. Install the build tools named above and run "QuokkaForm Setup (repair)".')
    }
}

# --------------------------------------------------------------- 7. verify
Step 'Checking the installation'
Push-Location $AppDir
$verifyCode = Invoke-Tool $VenvPy @($Verify, '--app-dir', $AppDir)
Pop-Location
if ($verifyCode -eq 1) { Fail 'Some required components do not work (see above).' }
$stamp = '{"version": "' + $Version + '", "date": "' + (Get-Date -Format 's') + '"}'
[System.IO.File]::WriteAllText($Marker, $stamp)

# ------------------------------------------------------------- 8. WebView2
$wv2 = '{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}'
$wv2Keys = @("HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\$wv2",
             "HKLM:\SOFTWARE\Microsoft\EdgeUpdate\Clients\$wv2",
             "HKCU:\SOFTWARE\Microsoft\EdgeUpdate\Clients\$wv2")
$wv2Found = $false
foreach ($k in $wv2Keys) {
    $pv = (Get-ItemProperty -Path $k -Name pv -ErrorAction SilentlyContinue).pv
    if ($pv -and $pv -ne '0.0.0.0') { $wv2Found = $true }
}
if (-not $wv2Found) {
    Warn ('The Microsoft Edge WebView2 Runtime is not installed; the QuokkaForm window needs it. Get the ' +
          '"Evergreen Bootstrapper" from https://developer.microsoft.com/microsoft-edge/webview2/')
}

# --------------------------------------------------------------- 9. models
Step 'AI models (TRELLIS, DINOv2, BiRefNet lite, SAM 2.1 Small; about 4.3 GB)'
$getModels = $false
if ($Models -eq 'yes') { $getModels = $true }
elseif ($Models -eq 'ask') {
    Say 'Without them the first generation downloads them silently and looks stuck for many minutes.'
    $getModels = Ask 'Download the models now?' $true
}
if ($getModels) {
    Push-Location $AppDir
    & $VenvPy -m app.download_models
    $modelCode = $LASTEXITCODE
    Pop-Location
    Add-LogLine ('download_models exit code ' + $modelCode)
    if ($modelCode -ne 0) {
        Warn ('The model download did not finish. Run "QuokkaForm Setup (repair)" again (finished files are kept) ' +
              'or use Setup > Models in the app.')
    }
} else {
    Say 'Skipped. Download them later in the app: Setup > Models > Download missing models.'
}

# -------------------------------------------------------------- 10. summary
Say ''
if ($script:Warnings.Count -gt 0) {
    Say 'QuokkaForm is installed, with these notes:' 'Yellow'
    foreach ($w in $script:Warnings) { Say (' - ' + $w) 'Yellow' }
} else {
    Say 'QuokkaForm is ready.' 'Green'
}
Say 'Start QuokkaForm from the Start menu (QuokkaForm), the desktop shortcut, or QuokkaForm.cmd in the program folder.'
Say ('Log file: ' + $LogFile)
Finish 0
