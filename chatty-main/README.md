# RND2 — Document Intelligence Platform (Remote LAN GPU Ollama + Local ONNX)

A private, internal-network RAG and document intelligence platform. Upload documents locally and ask factual, comparative, numerical, financial, scenario, or multi-part questions grounded strictly in your indexed files—with traceable inline citations (`[1]`, `[2]`), claim-level validation, and no external cloud calls.

---

## Architecture Overview

```text
Application Machine (Localhost / Opt-In LAN)        Remote GPU Machine (Internal LAN Only)
+-------------------------------------------+       +------------------------------------+
| React 19 / Vite SPA (app/frontend/dist)   |       | Ollama Server (0.0.0.0:11434)      |
| FastAPI Backend (:8000)                   | HTTP  | Firewall restricted to App IP      |
|  - Host/CORS/Auth/Rate-Limit Guardrails   +------>| Model: qwen2.5:3b (GPU accelerated)|
|  - BGE Small ONNX Embeddings (384-d)      | LAN   +------------------------------------+
|  - BGE Base ONNX Cross-Encoder Reranker   |
|  - ChromaDB + SQLite WAL & FTS5           |
|  - Deterministic Claims & Unit Normalizer |
+-------------------------------------------+
```

* **Zero silent fallback:** When `REQUIRE_REMOTE_OLLAMA=true` (default), `LLM_BACKEND=ollama` is enforced at startup and `llama_cpp` / loopback CPU fallbacks are disabled.
* **Pure ONNX retrieval locally:** Embeddings (`bge-small-en-v1.5-int8`) and cross-encoder reranking (`bge-reranker-base-int8`) run locally via `onnxruntime` and `tokenizers` with `local_files_only` assets under `models/`.

---

## Quick Start & Installation

### 1. Install Python Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Copy `.env.example` to `.env` and set your remote GPU machine's internal LAN IP:
```dotenv
LLM_BACKEND=ollama
REQUIRE_REMOTE_OLLAMA=true
OLLAMA_HOST=http://<FRIEND_LAN_IP>:11434
GENERATION_MODEL=qwen2.5:3b
OLLAMA_KEEP_ALIVE=-1

EMBEDDING_BACKEND=onnx
EMBEDDING_MODEL=bge-small-en-v1.5-int8
EMBEDDING_MODEL_PATH=./models/embeddings/bge-small-en-v1.5-int8

RERANKER_BACKEND=onnx
RERANKER_MODEL=BAAI/bge-reranker-base
RERANKER_MODEL_PATH=./models/reranker/bge-reranker-base-int8
```

On the remote GPU host (`11434`), ensure Ollama listens on LAN and restrict port `11434` via host firewall exclusively to the application machine IP. Do **not** expose Ollama to the public internet.

### 3. Run the Application
```powershell
# Default startup (FastAPI + built React SPA at http://127.0.0.1:8000)
.\.venv\Scripts\python.exe run.py

# Frontend + backend dev HMR
.\.venv\Scripts\python.exe run.py --dev

# Enforce loopback-only binding regardless of .env
.\.venv\Scripts\python.exe run.py --local-only
```

* Health check: `GET http://127.0.0.1:8000/health` (verifies remote Ollama `/api/ps` GPU offload, `onnxruntime`/`tokenizers`, ChromaDB, SQLite, and Tesseract OCR).
* **LAN teammate sharing:** `ALLOW_LAN_ACCESS=false` is the secure single-user default. Only set `ALLOW_LAN_ACCESS=true` on trusted internal networks alongside `API_ACCESS_TOKEN=<strong-secret>` and rate limiting (`RATE_LIMIT_REQUESTS_PER_MINUTE=120`).

---

## Automated Testing & Evaluation

### Run Unit & Integration Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Run Isolated Benchmark Harness
```powershell
.\.venv\Scripts\python.exe evaluation\benchmark_100\run_benchmark.py --dataset evaluation\benchmark_100\eval_unique_100_dataset.jsonl
```
All evaluation runs isolate storage via `DATA_PATH` so production `data/` indexes and historical `evaluation/` reports are never overwritten.

---

## Configuration Reference (`.env.example`)

| Key | Default | Description |
| :--- | :--- | :--- |
| `LLM_BACKEND` | `ollama` | Must be `ollama` when `REQUIRE_REMOTE_OLLAMA=true` |
| `REQUIRE_REMOTE_OLLAMA` | `true` | Blocks loopback/local CPU fallback |
| `OLLAMA_HOST` | `""` (required) | Internal LAN Ollama endpoint (e.g. `http://192.168.0.199:11434`) |
| `GENERATION_MODEL` | `qwen2.5:3b` | Pinned Ollama generation model |
| `OLLAMA_KEEP_ALIVE` | `30m` | Residency hint (`-1` keeps model loaded between turns) |
| `ALLOW_LAN_ACCESS` | `false` | Opt-in LAN binding (`0.0.0.0`) and private-LAN host validation |
| `API_ACCESS_TOKEN` | `""` | Optional Bearer/`X-API-Key` token required for API endpoints when set |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `120` | Per-IP rate cap on `/chat`, `/documents/upload`, `/admin/*` |
| `EMBEDDING_BACKEND` | `onnx` | Local ONNX INT8 embeddings (`onnxruntime` + `tokenizers`) |
| `RERANKER_BACKEND` | `onnx` | Local ONNX INT8 cross-encoder reranker |
| `MODEL_CONTEXT_TOKENS` | `8192` | Prompt + output token budget passed as `num_ctx` |
| `MAX_CONTEXT_CHARS` | `9200` | Evidence character ceiling per prompt |
| `VERIFY_ANSWERS` | `false` | Optional second-pass LLM verifier; deterministic claim/numeric checks always run |
