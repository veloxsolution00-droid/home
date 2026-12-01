$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found at .venv. Create it and install dependencies first:`n  uv venv .venv`n  uv pip install --python .venv\Scripts\python.exe -r requirements.txt"
}
Write-Host "Starting backend on 0.0.0.0:8000 (local + LAN access enabled)..." -ForegroundColor Cyan
& $python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
