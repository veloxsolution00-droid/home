<#
.SYNOPSIS
  Builds a single Windows installer (RND2_Setup.exe) bundling the FastAPI backend, React SPA, and vendored ONNX models for Ollama-backed inference.
.DESCRIPTION
  Before running this script, stage the ONNX assets in the repo root:
    1. models\reranker\bge-reranker-base-int8\ (model_quantized.onnx + tokenizer.json, ~270 MB)
    2. models\embeddings\bge-small-en-v1.5-int8\ (model_quantized.onnx + tokenizer.json, ~35 MB)
    3. bin\tesseract\tesseract.exe + tessdata (optional for scanned PDF OCR)
    4. packaging\ollama\ (standalone ollama.exe + pre-seeded qwen2.5:3b model) — run
       scripts\stage_ollama_bundle.ps1 first, or pass -SkipOllamaBundle for an
       external-Ollama build.
  LLM generation (`qwen2.5:3b`) runs via the bundled Ollama server, or an external
  local/remote Ollama when the bundle is skipped.
#>
param(
    # Skip bundling the Ollama runtime + qwen2.5:3b model (produces a smaller installer
    # that requires Ollama to be installed on each target desktop).
    [switch]$SkipOllamaBundle,
    # Skip bundling local Tesseract OCR (scanned/image PDFs then fall back to text-only).
    [switch]$SkipTesseract
)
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

if (-not $SkipOllamaBundle) {
    Write-Host "=== 1b. Checking bundled Ollama runtime + model ===" -ForegroundColor Cyan
    $ollamaExe = "packaging\ollama\ollama.exe"
    if (-not (Test-Path $ollamaExe)) {
        throw "Missing bundled Ollama runtime ($ollamaExe). Run scripts\stage_ollama_bundle.ps1 first, or pass -SkipOllamaBundle for an external-Ollama build."
    }
    $ollamaModels = "packaging\ollama\models\manifests"
    if (-not (Test-Path $ollamaModels)) {
        Write-Warning "No staged Ollama models found at packaging\ollama\models\manifests. The installer will ship the runtime only; the model must be pulled on first run."
    }
}

Write-Host "=== 1c. Staging local Tesseract OCR (offline scanned-PDF support) ===" -ForegroundColor Cyan
if ($SkipTesseract) {
    Write-Host "  Skipped (-SkipTesseract)."
} elseif (Test-Path "bin\tesseract\tesseract.exe") {
    Write-Host "  Already staged at bin\tesseract."
} else {
    $tessSrc = @(
        "C:\Program Files\Tesseract-OCR",
        "C:\Program Files (x86)\Tesseract-OCR",
        (Join-Path $env:LOCALAPPDATA "Programs\Tesseract-OCR")
    ) | Where-Object { Test-Path (Join-Path $_ "tesseract.exe") } | Select-Object -First 1

    if (-not $tessSrc) {
        Write-Warning "Tesseract not found on this build machine; scanned/image PDFs will not be OCR-processed in the installer."
    } else {
        $tessDst = "bin\tesseract"
        New-Item -ItemType Directory -Force -Path $tessDst | Out-Null
        Copy-Item (Join-Path $tessSrc "tesseract.exe") $tessDst -Force
        # Runtime DLLs only - skip the training tools, HTML docs, and the uninstaller.
        Get-ChildItem $tessSrc -Filter "*.dll" -File | ForEach-Object { Copy-Item $_.FullName $tessDst -Force }
        # English language + orientation/script data, placed beside the exe (Tesseract's default lookup).
        $tdSrc = Join-Path $tessSrc "tessdata"
        $tdDst = Join-Path $tessDst "tessdata"
        New-Item -ItemType Directory -Force -Path $tdDst | Out-Null
        foreach ($f in @("eng.traineddata", "osd.traineddata", "pdf.ttf")) {
            $p = Join-Path $tdSrc $f
            if (Test-Path $p) { Copy-Item $p $tdDst -Force }
        }
        $mb = [math]::Round((Get-ChildItem $tessDst -Recurse -File | Measure-Object Length -Sum).Sum / 1MB, 1)
        Write-Host "  Staged Tesseract into bin\tesseract ($mb MB)."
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
    "C:\Program Files\Inno Setup 6\ISCC.exe",
    (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
) | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
if (-not $iscc) {
    $iscc = (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source
}

if (-not $iscc) {
    Write-Warning "Inno Setup (ISCC.exe) not found. Install Inno Setup 6, then run: ISCC.exe packaging\windows\installer.iss"
    exit 0
}

& $iscc "packaging\windows\installer.iss"

$outExe = Join-Path $RepoRoot "dist_installer\RND2_Setup.exe"
if (Test-Path $outExe) {
    $gb = [math]::Round((Get-Item $outExe).Length / 1GB, 3)
    Write-Host "=== DONE: $outExe ($gb GB) ===" -ForegroundColor Green
    # Expected: ~1.5 GB without the bundle; ~2.2 GB with Ollama runtime + qwen2.5:3b.
    $sizeCapGb = if ($SkipOllamaBundle) { 1.9 } else { 2.6 }
    if ($gb -gt $sizeCapGb) {
        Write-Warning "Installer is $gb GB (expected <= $sizeCapGb GB). Check staged Ollama runtime/models and ONNX quantizations."
    }
    # Hard ceiling: a single Setup.exe needs Inno Setup >= 6.5.2 to exceed 2 GB; max is 4 GB.
    if ($gb -gt 4.0) {
        Write-Warning "Installer exceeds 4 GB. A single RND2_Setup.exe requires Inno Setup >= 6.5.2; otherwise set DiskSpanning=yes in installer.iss."
    }
}
