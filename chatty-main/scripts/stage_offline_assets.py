"""Staging script for RND2 offline ONNX retrieval/reranker assets.
Downloads and stages:
  1. models/embeddings/bge-small-en-v1.5-int8 (model_quantized.onnx + tokenizer.json)
  2. models/reranker/bge-reranker-base-int8 (model_quantized.onnx + tokenizer.json)
  3. models/nli/nli-deberta-v3-xsmall-int8 (model_quantized.onnx + tokenizer.json + config.json)
     Claim-support verifier: checks that each cited answer sentence is entailed
     by its cited passage. Optional; the app degrades gracefully without it.

LLM generation runs via Ollama (`ollama pull qwen2.5:3b` locally or on the remote GPU host).
"""
import hashlib
import shutil
import sys
import time
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256 = {
    "models/embeddings/bge-small-en-v1.5-int8/model_quantized.onnx": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
    "models/embeddings/bge-small-en-v1.5-int8/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "models/reranker/bge-reranker-base-int8/model_quantized.onnx": "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244",
    "models/reranker/bge-reranker-base-int8/tokenizer.json": "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    "models/nli/nli-deberta-v3-xsmall-int8/model_quantized.onnx": "3fac2500c45c75af42c7711de0d1b93d59577456100208be0dc1f9e8811946b6",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

MODELS_DIR = REPO_ROOT / "models"
RERANKER_DIR = MODELS_DIR / "reranker" / "bge-reranker-base-int8"
EMBED_DIR = MODELS_DIR / "embeddings" / "bge-small-en-v1.5-int8"
NLI_DIR = MODELS_DIR / "nli" / "nli-deberta-v3-xsmall-int8"
NLI_REPO = "Xenova/nli-deberta-v3-xsmall"

def report(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def stage_embeddings():
    report("--- 1. Staging models/embeddings/bge-small-en-v1.5-int8 ---")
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
    report("--- 2. Staging models/reranker/bge-reranker-base-int8 ---")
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

def stage_nli():
    report("--- 3. Staging models/nli/nli-deberta-v3-xsmall-int8 ---")
    NLI_DIR.mkdir(parents=True, exist_ok=True)
    for remote, local in (("tokenizer.json", "tokenizer.json"), ("config.json", "config.json"),
                          ("onnx/model_quantized.onnx", "model_quantized.onnx")):
        target = NLI_DIR / local
        if not target.exists() or target.stat().st_size == 0:
            report(f"Downloading {remote} from {NLI_REPO}...")
            f = hf_hub_download(repo_id=NLI_REPO, filename=remote)
            shutil.copyfile(f, target)
            report(f"Staged {target} ({target.stat().st_size / (1024*1024):.2f} MB)")


def verify():
    report("=== VERIFICATION OF ALL STAGED OFFLINE ONNX ASSETS ===")
    checks = [
        EMBED_DIR / "model_quantized.onnx",
        EMBED_DIR / "tokenizer.json",
        RERANKER_DIR / "model_quantized.onnx",
        RERANKER_DIR / "tokenizer.json",
        NLI_DIR / "model_quantized.onnx",
        NLI_DIR / "tokenizer.json",
        NLI_DIR / "config.json",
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
    report(f"Staging offline ONNX assets into {REPO_ROOT}...")
    stage_embeddings()
    stage_reranker()
    stage_nli()
    ok = verify()
    if ok:
        report("All offline ONNX assets verified. Ensure Ollama has `qwen2.5:3b` pulled locally or remotely.")
    else:
        sys.exit(1)
