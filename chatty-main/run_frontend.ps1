$ErrorActionPreference = "Stop"
$env:PATH = "C:\Program Files\nodejs;" + $env:PATH
Set-Location -Path (Join-Path $PSScriptRoot "app\frontend")
Write-Host "Starting DOC AI React Frontend (Vite) on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
npm run dev
