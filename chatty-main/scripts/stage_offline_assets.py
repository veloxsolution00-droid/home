"""Staging script for RND2 Windows offline assets.
Downloads and stages:
  1. bin/llama-server.exe + supporting dlls (from llama.cpp release)
  2. models/embeddings/bge-small-en-v1.5-int8 (model_quantized.onnx + tokenizer.json)
  3. models/reranker/bge-reranker-base-int8 (model_quantized.onnx + tokenizer.json)
  4. models/llm/qwen2.5-3b-instruct-q3_k_s.gguf
"""
import hashlib
import io
import os
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256 = {
    "bin/llama-server.exe": "3f174185d1af380f434d674eb7df396a9c6246c7c3ea42379c46cdbf690ad784",
    "models/llm/qwen2.5-3b-instruct-q3_k_s.gguf": "aeb739c9983dc35a1b6290593ff9c94f2247e8c911177a03497b27f479e8bc0c",
    "models/embeddings/bge-small-en-v1.5-int8/model_quantized.onnx": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    "models/embeddings/bge-small-en-v1.5-int8/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "models/reranker/bge-reranker-base-int8/model_quantized.onnx": "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244",
    "models/reranker/bge-reranker-base-int8/tokenizer.json": "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

BIN_DIR = REPO_ROOT / "bin"
MODELS_DIR = REPO_ROOT / "models"
LLM_DIR = MODELS_DIR / "llm"
RERANKER_DIR = MODELS_DIR / "reranker" / "bge-reranker-base-int8"
EMBED_DIR = MODELS_DIR / "embeddings" / "bge-small-en-v1.5-int8"

def report(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def stage_bin():
    report("--- 1. Staging bin/llama-server.exe ---")
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    target_exe = BIN_DIR / "llama-server.exe"
    if target_exe.exists() and target_exe.stat().st_size > 100000:
        report(f"llama-server.exe already exists ({target_exe.stat().st_size / (1024*1024):.2f} MB). Skipping download.")
        return

    url = "https://github.com/ggerganov/llama.cpp/releases/download/b12606/llama-b12606-bin-win-cpu-x64.zip"
    report(f"Downloading llama.cpp release from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        zip_bytes = resp.read()
    report(f"Downloaded zip: {len(zip_bytes) / (1024*1024):.2f} MB. Extracting to {BIN_DIR}...")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            name = Path(member.filename).name
            # Extract server exe, dlls, and license
            if name.endswith(".exe") or name.endswith(".dll") or "LICENSE" in name:
                target_file = BIN_DIR / name
                with z.open(member) as src, open(target_file, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    report(f"Extracted bin directory: {len(list(BIN_DIR.glob('*')))} files.")
    assert target_exe.exists(), "llama-server.exe was not extracted!"

def stage_embeddings():
    report("--- 2. Staging models/embeddings/bge-small-en-v1.5-int8 ---")
    EMBED_DIR.mkdir(parents=True, exist_ok=True)
    target_onnx = EMBED_DIR / "model_quantized.onnx"
    target_tok = EMBED_DIR / "tokenizer.json"

    if not target_tok.exists() or target_tok.stat().st_size == 0:
        report("Downloading bge-small tokenizer.json from Xenova/bge-small-en-v1.5...")
        f = hf_hub_download(repo_id="Xenova/bge-small-en-v1.5", filename="tokenizer.json")
        shutil.copyfile(f, target_tok)
        report(f"Staged {target_tok} ({target_tok.stat().st_size / 1024:.1f} KB)")

    if not target_onnx.exists() or target_onnx.stat().st_size == 0:
        report("Downloading bge-small onnx/model_quantized.onnx from Xenova/bge-small-en-v1.5...")
        f = hf_hub_download(repo_id="Xenova/bge-small-en-v1.5", filename="onnx/model_quantized.onnx")
        shutil.copyfile(f, target_onnx)
        report(f"Staged {target_onnx} ({target_onnx.stat().st_size / (1024*1024):.2f} MB)")

def stage_reranker():
    report("--- 3. Staging models/reranker/bge-reranker-base-int8 ---")
    RERANKER_DIR.mkdir(parents=True, exist_ok=True)
    target_onnx = RERANKER_DIR / "model_quantized.onnx"
    target_tok = RERANKER_DIR / "tokenizer.json"

    if not target_tok.exists() or target_tok.stat().st_size == 0:
        report("Downloading bge-reranker tokenizer.json from Xenova/bge-reranker-base...")
        f = hf_hub_download(repo_id="Xenova/bge-reranker-base", filename="tokenizer.json")
        shutil.copyfile(f, target_tok)
        report(f"Staged {target_tok} ({target_tok.stat().st_size / 1024:.1f} KB)")

    if not target_onnx.exists() or target_onnx.stat().st_size == 0:
        report("Downloading bge-reranker onnx/model_quantized.onnx from Xenova/bge-reranker-base...")
        f = hf_hub_download(repo_id="Xenova/bge-reranker-base", filename="onnx/model_quantized.onnx")
        shutil.copyfile(f, target_onnx)
        report(f"Staged {target_onnx} ({target_onnx.stat().st_size / (1024*1024):.2f} MB)")

def stage_llm():
    report("--- 4. Staging models/llm/qwen2.5-3b-instruct-q3_k_s.gguf ---")
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    target_gguf = LLM_DIR / "qwen2.5-3b-instruct-q3_k_s.gguf"

    if target_gguf.exists() and target_gguf.stat().st_size > 1000000000:
        report(f"qwen2.5-3b-instruct-q3_k_s.gguf already exists ({target_gguf.stat().st_size / (1024*1024*1024):.2f} GB). Skipping download.")
        return

    report("Downloading Qwen2.5-3B-Instruct-Q3_K_S.gguf from bartowski/Qwen2.5-3B-Instruct-GGUF (~1.44 GB)...")
    f = hf_hub_download(repo_id="bartowski/Qwen2.5-3B-Instruct-GGUF", filename="Qwen2.5-3B-Instruct-Q3_K_S.gguf")
    report(f"Downloaded to cache: {f}. Copying to {target_gguf}...")
    shutil.copyfile(f, target_gguf)
    report(f"Staged {target_gguf} ({target_gguf.stat().st_size / (1024*1024*1024):.2f} GB)")

def verify():
    report("=== VERIFICATION OF ALL STAGED ASSETS ===")
    checks = [
        BIN_DIR / "llama-server.exe",
        EMBED_DIR / "model_quantized.onnx",
        EMBED_DIR / "tokenizer.json",
        RERANKER_DIR / "model_quantized.onnx",
        RERANKER_DIR / "tokenizer.json",
        LLM_DIR / "qwen2.5-3b-instruct-q3_k_s.gguf",
    ]
    all_ok = True
    for c in checks:
        rel = c.relative_to(REPO_ROOT).as_posix()
        if c.exists() and c.stat().st_size > 0:
            sz_mb = c.stat().st_size / (1024 * 1024)
            actual_hash = _sha256_file(c)
            expected_hash = EXPECTED_SHA256.get(rel)
            if expected_hash and actual_hash != expected_hash:
                report(f"  FAILED: {rel} SHA-256 mismatch (got {actual_hash[:12]}, expected {expected_hash[:12]})!")
                all_ok = False
            else:
                report(f"  OK: {rel} ({sz_mb:.2f} MB, sha256={actual_hash[:12]})")
        else:
            report(f"  FAILED: {rel} is missing or empty!")
            all_ok = False
    return all_ok

if __name__ == "__main__":
    report(f"Staging offline assets into {REPO_ROOT}...")
    stage_bin()
    stage_embeddings()
    stage_reranker()
    stage_llm()
    ok = verify()
    if ok:
        report("All offline assets successfully placed and verified!")
    else:
        sys.exit(1)
