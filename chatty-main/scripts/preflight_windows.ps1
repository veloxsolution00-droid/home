$ErrorActionPreference = "Continue"
Write-Host "RND2 Windows preflight" -ForegroundColor Cyan
$RepoRoot = if (Test-Path (Join-Path $PSScriptRoot "app")) { $PSScriptRoot } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
Write-Host "Project: $RepoRoot"

Write-Host "`n[Python]"
py --version
if ($LASTEXITCODE -ne 0) { Write-Warning "Python launcher not found." }

Write-Host "`n[Ollama]"
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if ($ollama) {
    ollama list
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5
        Write-Host "Ollama API reachable. Models: $($health.models.Count)"
    } catch { Write-Warning "Ollama CLI exists, but local API is not reachable. Start Ollama." }
} else { Write-Warning "Ollama CLI not found." }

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
    & $python -c "import fastapi, streamlit, chromadb, fitz, docx, pptx, openpyxl, PIL, pytesseract; print('Required Python imports: OK')"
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
