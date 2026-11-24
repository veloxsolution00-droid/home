$ErrorActionPreference = "Stop"

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    $python = "python"
}

$env:PATH = "C:\Program Files\nodejs;" + $env:PATH
Set-Location -Path $PSScriptRoot

& $python run.py --dev
