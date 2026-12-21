# bootstrap.ps1 - Lethe first-run environment and launcher.
#
# Lethe needs torch/transformers, so the installer does not freeze them. This
# script creates an isolated .venv next to the install, installs the project
# and its optional extras, then runs the CLI (or the web UI when no command is
# given). Logs are per-user under %LOCALAPPDATA%\Lethe\logs.
#
# ASCII-only by rule. No elevation is required.

[CmdletBinding()]
param(
    [switch]$Cpu,
    [switch]$NoLaunch,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ScriptArgs
)

$ErrorActionPreference = 'Stop'

$PackagingDir = $PSScriptRoot
$Root = Split-Path -Parent $PackagingDir
$DataDir = Join-Path $env:LOCALAPPDATA 'Lethe'
$LogDir = Join-Path $DataDir 'logs'
$LogPath = Join-Path $LogDir 'bootstrap.log'
$VenvDir = Join-Path $Root '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$SetupEnv = Join-Path $Root 'scripts\setup-env.ps1'

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log {
    param([string]$Message)
    $line = '{0} {1}' -f (Get-Date).ToUniversalTime().ToString('o'), $Message
    Write-Host $line
    try { Add-Content -LiteralPath $LogPath -Value $line -Encoding ASCII } catch { }
}

function Fail {
    param([string]$Message)
    Write-Log "ERROR: $Message"
    Write-Host ''
    Write-Host "Lethe failed: $Message" -ForegroundColor Red
    Write-Host "Log: $LogPath" -ForegroundColor Yellow
    exit 1
}

function Find-Python {
    foreach ($name in @('python', 'python3', 'py')) {
        $cmd = Get-Command $name -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        try {
            $version = & $cmd.Source --version 2>&1
            if ($version -match 'Python (\d+)\.(\d+)') {
                $major = [int]$Matches[1]
                $minor = [int]$Matches[2]
                if ($major -gt 3 -or ($major -eq 3 -and $minor -ge 10)) {
                    return $cmd.Source
                }
            }
        } catch {
            continue
        }
    }
    return $null
}

function Install-Python {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if (-not $winget) { return $false }
    Write-Log 'Python 3.10+ not found; attempting winget install of Python 3.12...'
    & $winget.Source install --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements -e --silent
    if ($LASTEXITCODE -ne 0) { return $false }
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    return $true
}

function Test-Venv {
    if (-not (Test-Path -LiteralPath $VenvPython)) { return $false }
    & $VenvPython -c "import torch, transformers" 2>&1 | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Prepare-Environment {
    if (Test-Venv) { return }

    $python = Find-Python
    if (-not $python) {
        if (-not (Install-Python)) { Fail 'Python 3.10+ is required and could not be installed automatically.' }
        $python = Find-Python
    }
    if (-not $python) { Fail 'Python 3.10+ was not found on PATH after installation.' }
    Write-Log "Using Python: $python"

    if (-not (Test-Path -LiteralPath $VenvDir)) {
        Write-Log 'Creating per-user virtual environment...'
    } else {
        Write-Log 'Virtual environment exists but is incomplete; repairing...'
    }

    $useCpu = $Cpu
    if (-not $Cpu -and -not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        $useCpu = $true
    }

    Write-Log "Installing Lethe environment (CPU=$useCpu)..."
    if ($useCpu) {
        & $SetupEnv -Python $python -Extras 'all' -Cpu
    } else {
        & $SetupEnv -Python $python -Extras 'all'
    }
    if ($LASTEXITCODE -ne 0) { Fail "setup-env.ps1 failed with exit code $LASTEXITCODE." }
}

$mutex = New-Object System.Threading.Mutex($false, 'Local\Lethe-SingleInstance')
$hasMutex = $false
try { $hasMutex = $mutex.WaitOne(0) } catch { $hasMutex = $false }
if (-not $hasMutex) {
    Write-Log 'Another Lethe instance is already running; exiting.'
    exit 0
}

try {
    Write-Log "Root: $Root"
    Prepare-Environment
    Write-Log 'Verifying torch/transformers...'
    & $VenvPython -c "import torch, transformers" 2>&1 | Out-Null
    if ($LASTEXITCODE -ne 0) { Fail 'torch/transformers import check failed.' }

    if ($ScriptArgs -contains '--version') {
        $version = & $VenvPython -c "import importlib.metadata; print(importlib.metadata.version('abliterate'))"
        if ($LASTEXITCODE -ne 0) { Fail 'Could not read installed package version.' }
        Write-Host "Lethe $version"
        exit 0
    }

    if ($NoLaunch) {
        Write-Log 'Environment ready; --NoLaunch requested.'
        exit 0
    }

    if ($ScriptArgs.Count -eq 0) {
        Write-Log 'Starting Lethe web UI...'
        & $VenvPython -m abliterate.cli ui
    } else {
        Write-Log "Running: abliterate $($ScriptArgs -join ' ')"
        & $VenvPython -m abliterate.cli @ScriptArgs
    }
    exit $LASTEXITCODE
}
finally {
    if ($hasMutex) {
        try { $mutex.ReleaseMutex() } catch { }
    }
    $mutex.Dispose()
}