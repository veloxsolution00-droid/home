<#
.SYNOPSIS
  Builds a single Windows installer (RND2_Setup.exe) bundling the FastAPI backend, React SPA, and vendored ONNX models for Ollama-backed inference.
.DESCRIPTION
  Before running this script, stage the ONNX assets in the repo root:
    1. models\reranker\bge-reranker-base-int8\ (model_quantized.onnx + tokenizer.json, ~270 MB)
    2. models\embeddings\bge-small-en-v1.5-int8\ (model_quantized.onnx + tokenizer.json, ~35 MB)
    3. bin\tesseract\tesseract.exe + tessdata (optional for scanned PDF OCR)
  LLM generation (`qwen2.5:3b`) runs via local or remote Ollama (`ollama pull qwen2.5:3b`).
#>
$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

Write-Host "=== 1. Checking required staged ONNX and frontend assets ===" -ForegroundColor Cyan
$required = @(
    "models\reranker\bge-reranker-base-int8",
    "models\embeddings\bge-small-en-v1.5-int8",
    "app\frontend\dist\index.html"
)
foreach ($item in $required) {
    if (-not (Test-Path $item)) {
        throw "Missing required staged asset: $item"
    }
}

Write-Host "=== 2. Building lean Python venv (requirements-exe.txt, NO PyTorch/Streamlit) ===" -ForegroundColor Cyan
if (-not (Test-Path ".venv_exe")) {
    python -m venv .venv_exe
}
& ".\.venv_exe\Scripts\pip.exe" install --upgrade pip
& ".\.venv_exe\Scripts\pip.exe" install -r requirements-exe.txt

Write-Host "=== 3. Freezing RND2.exe via PyInstaller (--onedir) ===" -ForegroundColor Cyan
& ".\.venv_exe\Scripts\pyinstaller.exe" --clean --noconfirm packaging\windows\rnd2.spec

Write-Host "=== 4. Compiling single RND2_Setup.exe via Inno Setup ===" -ForegroundColor Cyan
$iscc = @(
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $iscc) {
    Write-Warning "Inno Setup (ISCC.exe) not found. Install Inno Setup 6, then run: ISCC.exe packaging\windows\installer.iss"
    exit 0
}

& $iscc "packaging\windows\installer.iss"

$outExe = Join-Path $RepoRoot "dist_installer\RND2_Setup.exe"
if (Test-Path $outExe) {
    $gb = [math]::Round((Get-Item $outExe).Length / 1GB, 3)
    Write-Host "=== DONE: $outExe ($gb GB) ===" -ForegroundColor Green
    if ($gb -gt 1.9) {
        Write-Warning "Installer exceeded 1.9 GB target ($gb GB). Check staged model quantizations."
    }
}
