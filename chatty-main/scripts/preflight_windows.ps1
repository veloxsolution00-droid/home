$ErrorActionPreference = "Continue"
Write-Host "RND2 Windows preflight" -ForegroundColor Cyan
$RepoRoot = if (Test-Path (Join-Path $PSScriptRoot "app")) { $PSScriptRoot } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
Write-Host "Project: $RepoRoot"

Write-Host "`n[Python]"
py --version
if ($LASTEXITCODE -ne 0) { Write-Warning "Python launcher not found." }

Write-Host "`n[Remote GPU Ollama]"
$ollamaHost = $env:OLLAMA_HOST
if (-not $ollamaHost -and (Test-Path (Join-Path $RepoRoot ".env"))) {
    $line = Get-Content (Join-Path $RepoRoot ".env") | Where-Object { $_ -match '^\s*OLLAMA_HOST\s*=' } | Select-Object -First 1
    if ($line) { $ollamaHost = ($line -split '=', 2)[1].Trim().Trim('"').Trim("'") }
}
if (-not $ollamaHost -or $ollamaHost -match '<|FRIEND_IP|localhost|127\.0\.0\.1|::1') {
    Write-Warning "OLLAMA_HOST is not configured with your friend's LAN IP ($ollamaHost). Set OLLAMA_HOST=http://<FRIEND_IP>:11434 in .env (no local CPU fallback)."
} else {
    $tagsUrl = "$($ollamaHost.TrimEnd('/'))/api/tags"
    try {
        $health = Invoke-RestMethod -Uri $tagsUrl -TimeoutSec 10
        Write-Host "Remote GPU Ollama reachable at $ollamaHost. Models: $($health.models.Count)" -ForegroundColor Green
    } catch {
        Write-Warning "Cannot connect to remote GPU Ollama at $tagsUrl. Check your friend's Wi-Fi IP, firewall (port 11434), and OLLAMA_HOST=0.0.0.0 on the GPU PC."
    }
}

Write-Host "`n[Tesseract]"
$tesseract = Get-Command tesseract -ErrorAction SilentlyContinue
if ($tesseract) {
    tesseract --version
} elseif (Test-Path "C:\Program Files\Tesseract-OCR\tesseract.exe") {
    & "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
} else {
    Write-Warning "Tesseract not found. Install it and set TESSERACT_CMD in .env."
}

Write-Host "`n[Python dependencies]"
$python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path $python) {
    & $python -c "import fastapi, chromadb, fitz, docx, pptx, openpyxl, PIL, pytesseract, onnxruntime, tokenizers; print('Required Python imports: OK')"
} else {
    Write-Warning "Virtual environment missing. Create .venv and install requirements.txt."
}

Write-Host "`n[Persistent data]"
$data = Join-Path $RepoRoot "data"
if (Test-Path $data) {
    Get-ChildItem $data -Force | Select-Object Name, Mode
} else {
    Write-Host "No data directory yet; it will be created on first run."
}

Write-Host "`nPreflight complete. Warnings above must be resolved before client PDF testing." -ForegroundColor Yellow
