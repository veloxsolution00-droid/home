$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found at .venv. Create it and install dependencies first:`n  uv venv .venv`n  uv pip install --python .venv\Scripts\python.exe -r requirements.txt"
}
Write-Host "Starting backend on 127.0.0.1:8000 (local loopback)..." -ForegroundColor Cyan
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
