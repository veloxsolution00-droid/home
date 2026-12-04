<#
.SYNOPSIS
  Stages a self-contained, CPU-only Ollama runtime + the qwen2.5:3b model into
  packaging\ollama\ so build_windows_exe.ps1 can produce a fully offline RND2_Setup.exe.
.DESCRIPTION
  1. Downloads the official Ollama Windows standalone zip (pinned version) and verifies
     its SHA-256 against the release's sha256sum.txt.
  2. Extracts it and copies only the runtime needed for CPU inference into packaging\ollama
     (the CUDA/Vulkan backend folders, ~2.2 GB, are excluded by default).
  3. Copies ONLY the qwen2.5:3b manifest and the blobs it references from the local
     Ollama model store (other models are not copied).

  Resulting layout consumed by installer.iss:
    packaging\ollama\ollama.exe
    packaging\ollama\lib\ollama\*
    packaging\ollama\models\manifests\registry.ollama.ai\library\qwen2.5\3b
    packaging\ollama\models\blobs\sha256-*
#>
param(
    [string]$Model = "qwen2.5:3b",
    [string]$Dest = "",
    [string]$OllamaVersion = "v0.40.20",
    # Include the CUDA/Vulkan backends (~2.2 GB) for GPU-capable desktops.
    [switch]$IncludeGpuBackends
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if (-not $Dest) { $Dest = Join-Path $RepoRoot "packaging\ollama" }
$cache = if ($env:OLLAMA_BUNDLE_CACHE) { $env:OLLAMA_BUNDLE_CACHE } else { Join-Path $env:USERPROFILE ".rnd2-ollama-cache" }

$zipName = "ollama-windows-amd64.zip"
$zipUrl = "https://github.com/ollama/ollama/releases/download/$OllamaVersion/$zipName"
$sumUrl = "https://github.com/ollama/ollama/releases/download/$OllamaVersion/sha256sum.txt"

Write-Host "=== 1. Fetching official Ollama $OllamaVersion runtime ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $cache | Out-Null
$zip = Join-Path $cache $zipName
$sumFile = Join-Path $cache "sha256sum-$OllamaVersion.txt"

if (-not (Test-Path $sumFile)) {
    curl.exe -L --fail -o $sumFile $sumUrl
}
if (-not (Test-Path $zip) -or (Get-Item $zip).Length -eq 0) {
    Write-Host "  Downloading $zipName (~1.7 GB)..."
    curl.exe -L --fail -o $zip $zipUrl
}

Write-Host "=== 2. Verifying SHA-256 ===" -ForegroundColor Cyan
$line = Select-String -Path $sumFile -Pattern ([regex]::Escape($zipName) + '$') | Select-Object -First 1
if (-not $line) { throw "Could not find $zipName in $sumFile" }
$expected = ($line.Line -split '\s+')[0].ToLower()
$actual = (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower()
if ($actual -ne $expected) {
    throw "SHA-256 mismatch for ${zipName}: got $actual, expected $expected"
}
Write-Host "  OK: $actual"

Write-Host "=== 3. Extracting ===" -ForegroundColor Cyan
$ex = Join-Path $cache "extracted-$OllamaVersion"
if (Test-Path $ex) { Remove-Item $ex -Recurse -Force }
New-Item -ItemType Directory -Force -Path $ex | Out-Null
if (Get-Command tar.exe -ErrorAction SilentlyContinue) {
    & tar.exe -xf $zip -C $ex
} else {
    Expand-Archive -Path $zip -DestinationPath $ex -Force
}

Write-Host "=== 4. Staging runtime into $Dest ===" -ForegroundColor Cyan
# Remove any previously staged runtime (keep the model store).
foreach ($item in @("ollama.exe", "ollama app.exe", "app.ico", "lib")) {
    $p = Join-Path $Dest $item
    if (Test-Path $p) { Remove-Item $p -Recurse -Force }
}
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
Copy-Item (Join-Path $ex "ollama.exe") -Destination $Dest -Force

$libSrc = Join-Path $ex "lib\ollama"
$libDst = Join-Path $Dest "lib\ollama"
New-Item -ItemType Directory -Force -Path $libDst | Out-Null
$gpuDirs = @("cuda_v12", "cuda_v13", "vulkan")
Get-ChildItem $libSrc -Force | Where-Object {
    $IncludeGpuBackends -or ($gpuDirs -notcontains $_.Name)
} | ForEach-Object {
    Copy-Item $_.FullName -Destination $libDst -Recurse -Force
}

if (-not (Test-Path (Join-Path $libDst "llama-server.exe"))) {
    throw "llama-server.exe missing from staged runtime - bundle would not be able to run inference."
}
$rtMb = [math]::Round((Get-ChildItem $Dest -Recurse -File | Where-Object { $_.FullName -notmatch '\\models\\' } | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "  Runtime staged: $rtMb MB (GPU backends excluded: $(-not $IncludeGpuBackends))"

Write-Host "=== 5. Locating the local Ollama model store ===" -ForegroundColor Cyan
$parts = $Model.Split(":")
$name = $parts[0]
$tag = if ($parts.Count -gt 1) { $parts[1] } else { "latest" }
$manifestRel = "manifests\registry.ollama.ai\library\$name\$tag"

# Check the system drive (C:) first, then every other fixed drive (E:, D:, ...), so a
# model store that lives off C: (e.g. OLLAMA_MODELS=E:\OllamaModels) is still found.
$candidates = New-Object System.Collections.Generic.List[string]
if ($env:OLLAMA_MODELS) { $candidates.Add($env:OLLAMA_MODELS) }
$candidates.Add((Join-Path $env:USERPROFILE ".ollama\models"))
Get-PSDrive -PSProvider FileSystem |
    Where-Object { $_.Name -match '^[A-Za-z]$' } |
    Sort-Object { if ($_.Name -ieq 'C') { 0 } else { 1 } }, Name |
    ForEach-Object {
        $candidates.Add((Join-Path $_.Root ".ollama\models"))
        $candidates.Add((Join-Path $_.Root "OllamaModels"))
    }
$candidates = $candidates | Where-Object { $_ } | Select-Object -Unique

$store = $null
foreach ($cand in $candidates) {
    if (Test-Path (Join-Path $cand $manifestRel)) { $store = $cand; break }
}
if (-not $store) {
    throw "Ollama model store containing '$Model' was not found. Searched:`n  $($candidates -join "`n  ")`nRun 'ollama pull $Model' first."
}
$manifestSrc = Join-Path $store $manifestRel
Write-Host "  Store: $store"

Write-Host "=== 6. Copying '$Model' manifest + blobs (selective) ===" -ForegroundColor Cyan
$manifest = Get-Content $manifestSrc -Raw | ConvertFrom-Json
$digests = New-Object System.Collections.Generic.List[string]
if ($manifest.config) { $digests.Add([string]$manifest.config.digest) }
foreach ($layer in $manifest.layers) { $digests.Add([string]$layer.digest) }
$digests = $digests | Select-Object -Unique

$manifestDstDir = Join-Path $Dest "models\manifests\registry.ollama.ai\library\$name"
New-Item -ItemType Directory -Force -Path $manifestDstDir | Out-Null
Copy-Item $manifestSrc (Join-Path $manifestDstDir $tag) -Force

$blobSrcDir = Join-Path $store "blobs"
$blobDstDir = Join-Path $Dest "models\blobs"
New-Item -ItemType Directory -Force -Path $blobDstDir | Out-Null

$totalBytes = 0
foreach ($digest in $digests) {
    $blobName = $digest -replace ":", "-"   # sha256:xxxx -> sha256-xxxx
    $src = Join-Path $blobSrcDir $blobName
    if (-not (Test-Path $src)) {
        throw "Referenced blob missing: $src"
    }
    Copy-Item $src (Join-Path $blobDstDir $blobName) -Force
    $totalBytes += (Get-Item $src).Length
}

$sizeGb = [math]::Round($totalBytes / 1GB, 2)
Write-Host "=== DONE: staged $($digests.Count) model blobs ($sizeGb GB) into $Dest ===" -ForegroundColor Green
Write-Host "Next: run packaging\windows\build_windows_exe.ps1 to produce RND2_Setup.exe." -ForegroundColor Green
