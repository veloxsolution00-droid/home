# RND2 — Offline Document Intelligence Platform

A fully offline, local-only (`127.0.0.1`) document intelligence and RAG platform. Upload local documents and ask factual, comparative, numerical, scenario, or multi-part questions grounded strictly in your files—with traceable inline citations (`[1]`, `[2]`), zero cloud calls, and zero external telemetry.

Designed to run efficiently on standard consumer CPU hardware (e.g., Intel Core i3, 4 physical cores, 8 GB RAM) with total query response times under 30 seconds and a self-contained offline installer footprint strictly under 1.9 GB.

---

## Architecture Overview

The system architecture is organized into clean, decoupled layers operating strictly within local loopback (`127.0.0.1`):

```
+-----------------------------------------------------------------------------------+
|                           Client Presentation Layer                               |
|   React 19 / Vite SPA (app/frontend/dist)  |  Optional Legacy Streamlit (app/ui)  |
+-----------------------------------------+-----------------------------------------+
                                          | REST JSON (127.0.0.1:8000)
+-----------------------------------------v-----------------------------------------+
|                    FastAPI Gateway & Loopback Security                            |
|       - Strict Loopback CORS & IP binding     - GET /health (Model & Store checks)|
|       - Async Ingestion Job Management        - POST /chat (Grounded QA & Table)  |
+-------------------+---------------------------------------------+-----------------+
                    |                                             |
+-------------------v-------------------+       +-----------------v-----------------+
|      Document Ingestion Pipeline      |       |    Hybrid Retrieval Engine        |
|  - security.py (Magic bytes, bombs)   |       |  - Pure ONNX INT8 Embeddings      |
|  - extractor.py (26 formats + OCR)    |       |    (bge-small-en-v1.5-int8)       |
|  - classify.py (Content-only layout)  |       |  - ChromaDB (Dense Cosine HNSW)   |
|  - chunker.py (1200 / 180 overlap)    |       |  - SQLite FTS5 (BM25 Lexical)     |
+-------------------+-------------------+       |  - Reciprocal Rank Fusion (k=60)  |
                    |                           |  - Pure ONNX INT8 Cross-Encoder   |
+-------------------v-------------------+       |    (bge-reranker-base-int8)       |
|       Durable Local Storage           |       |  - Evidence Sufficiency Pre-Gate  |
|  - ChromaDB (data/chroma_db)          |       +-----------------+-----------------+
|  - SQLite WAL (data/metadata)         |                         |
+---------------------------------------+       +-----------------v-----------------+
                                                |  Low-Latency CPU Generation &     |
                                                |       Deterministic Guardrails    |
                                                |  - Qwen 2.5 3B Q3_K_S GGUF        |
                                                |    (llama-server.exe / Ollama)    |
                                                |  - Deterministic Citation Align   |
                                                |  - Numeric Claim Verification     |
                                                |  - Clean Immediate Abstention     |
                                                +-----------------------------------+
```

---

## Key Architectural Highlights

### 1. Smart Port Resolution & Process Orchestration (`packaging/windows/launcher.py`)
* **Port Conflict Detection:** The launcher probes `127.0.0.1:11434`. If an existing Ollama service is detected, the launcher automatically starts the bundled `bin/llama-server.exe` on dedicated port `11435` and dynamically configures `OLLAMA_BASE_URL="http://127.0.0.1:11435"`.
* **CPU Tuning Flags:** Embedded `llama-server.exe` is initialized with optimal CPU threading and batching parameters:
  `-c 4096 -t {cpu_count} -tb {cpu_count} -b 512 -ub 256 --prio 2 -np 1`
* **Automated Startup:** Spawns the local LLM server, checks readiness via `/health`, boots FastAPI on port `8000`, and opens the default web browser to `http://127.0.0.1:8000`.

### 2. Low-Latency CPU Optimization (< 30s Target)
* **Zero-PyTorch ONNX Pipeline:** Both the embedding model (`bge-small-en-v1.5-int8`, 32.4 MB) and cross-encoder reranker (`bge-reranker-base-int8`, 266.4 MB) execute via `onnxruntime` CPU, eliminating over 800 MB of PyTorch runtime bloat and avoiding GPU requirements.
* **Streamlined Query Understanding:** `LLM_QUERY_UNDERSTANDING_ENABLED=false` by default activates a deterministic rule-based query planner and vocabulary corrector, bypassing an expensive 28-second LLM pre-retrieval roundtrip.
* **Bounded Context Budget:** Prompt context is strictly capped (`MAX_CONTEXT_CHARS=5000`, `ANSWER_MAX_TOKENS=256`, `MODEL_CONTEXT_TOKENS=4096`) to keep prompt evaluation and token generation within 8–14 seconds on 4-thread CPUs.

### 3. Grounded Guardrails & Validation
* **Deterministic Citation Alignment:** Instead of triggering a 35-second second-pass LLM repair prompt when citations are missing, `_cite_generated_answer` matches sentence text directly against retrieved passage boundaries in 0.001 seconds.
* **Numeric Claim Validator:** `validate_numeric_claims` strips parenthetical page/source citations (e.g., `(Page 2)`) before auditing numeric facts to prevent false-positive claim rejections. If an unverified figure is encountered, it gracefully recovers via verbatim passage extraction rather than failing closed.
* **Fast Clean Abstention:** Unmatched question anchor detection (`_has_unmatched_question_anchor`) paired with expanded refusal cues (`_DENIAL_CUE`) immediately returns the standard string:
  `"No relevant information was found in the uploaded documents."` (`status="insufficient_evidence"`, `abstained=True`), preventing rambling internal refusal leaks.
* **OCR Typo Resilience:** Automatically normalizes common OCR scanning discrepancies (such as `milion` -> `million`) in financial statements.

### 4. Multi-Document Comparison (PRD §6.11)
* Enforces per-document retrieval quotas (`document_id` scoping + `per_document_min` round-robin selection).
* Normalizes currency aliases (`$`/`USD`, `₹`/`Rs.`/`INR`, `€`/`EUR`, `£`/`GBP`) and reporting periods (`FY 2024` → `FY2024`).
* Emits source-attributed markdown tables and structured JSON comparison matrices.

---

## Offline Deliverable Budget (< 1.9 GB)

The offline distribution package fits comfortably under the strict 1.9 GB ceiling:

| Component | Path | Size | Description |
| :--- | :--- | :--- | :--- |
| **LLM Server** | `bin/llama-server.exe` (+ DLLs) | 62.63 MB | Standalone CPU llama.cpp server |
| **LLM Weights** | `models/llm/qwen2.5-3b-instruct-q3_k_s.gguf` | 1,386.98 MB | Quantized Qwen 2.5 3B Instruct |
| **Cross-Encoder** | `models/reranker/bge-reranker-base-int8/` | 282.67 MB | Quantized ONNX INT8 reranker |
| **Embeddings** | `models/embeddings/bge-small-en-v1.5-int8/` | 33.12 MB | Quantized ONNX INT8 embeddings |
| **Total Assets** | — | **1,765.40 MB (1.724 GB)** | **~180 MB under 1.9 GB limit** |

---

## Directory Layout

```text
app/
├── core/         # Config (.env loading), loopback security, CORS, document scope
├── ingestion/    # 26-format extractor (PyMuPDF, Office, OCR, defusedxml) & content-only classifier
├── question/     # Query planner, intent detection & vocabulary correction
├── retrieval/    # ChromaDB + FTS5 store, RRF, ONNX INT8 reranker & embedder, LLM client
├── reasoning/    # §6.11 multi-document comparison tables, calculator, conflict resolver
├── rag/          # Chat orchestrator, citations, numeric validator, verification, workflow trace
├── cache/        # Dependency-fingerprinted LRU + SQLite exact cache
├── storage/      # SQLite WAL metadata (documents.sqlite3), FTS5 index, sessions, jobs
├── services/     # Document lifecycle & background ingestion queue
├── frontend/     # React 19 / Vite primary SPA (src/ + pre-built dist/)
└── ui/           # Optional legacy Streamlit UI
bin/              # Offline Windows binaries (llama-server.exe + CPU dependencies)
models/           # Staged offline models (LLM GGUF, ONNX embeddings, ONNX reranker)
packaging/windows/# PyInstaller spec, Inno Setup script, launcher.py, and build scripts
evaluation/       # Verified ground truth datasets, baseline metrics & run_rag_eval.py
scripts/          # Offline staging, asset audits, and benchmark_10.py
tests/            # Unit, regression, security, and live smoke tests
data/             # Local runtime storage (uploads, extracted, chroma_db, metadata, logs)
```

---

## Quick Start & Running

### Option 1: Standalone Launcher (Recommended for Windows)
Runs the smart port resolver, spins up the LLM engine, launches FastAPI, and opens the React web UI:
```powershell
.\.venv\Scripts\python.exe packaging\windows\launcher.py
```
* Access the web UI at: **`http://127.0.0.1:8000`**
* Health endpoint check: **`http://127.0.0.1:8000/health`**

### Option 2: Direct FastAPI Backend
If you already have `llama-server.exe` or Ollama running:
```powershell
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11435" # or 11434
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Option 3: Development Mode (React Dev Server)
If editing frontend components in `app/frontend/src`:
```powershell
cd app/frontend
npm run dev
# Access at http://127.0.0.1:5173 (proxied to backend on 8000)
```

---

## Benchmarking & Evaluation

### 1. 10-Case Latency & Accuracy Benchmark
Tests verified core cases covering factual QA, financial quantities, Exensio/eProbe platforms, gross margin comparisons, and unanswerable abstentions:
```powershell
.\.venv\Scripts\python.exe scripts\benchmark_10.py
```
* Measures: Retrieval Hit Rate, Top Similarity, Generation Accuracy, Citation Compliance, and Latency breakdown (`< 30s` target).
* Results output to: `evaluation/benchmark_10_results.json`.

### 2. Full 100-Case End-to-End Evaluation Harness
```powershell
.\.venv\Scripts\python.exe evaluation/scripts/run_rag_eval.py
```
* Evaluates cold-cache performance across all 7 evaluation categories with deduplicated nDCG@5 scoring.

### 3. Unit and Integration Test Suite
```powershell
.\.venv\Scripts\pytest
```

---

## Configuration Reference (`.env`)

Key configuration flags tuned for local CPU operation:

| Key | Recommended Value | Description |
| :--- | :--- | :--- |
| `LLM_BACKEND` | `llama_cpp` | Uses local `llama-server.exe` / Ollama compatible API |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11435` | Target loopback inference port |
| `GENERATION_MODEL` | `qwen2.5-3b-instruct-q3_k_s.gguf` | Quantized 3B instruction model |
| `EMBEDDING_BACKEND` | `onnx` | Zero-PyTorch ONNX CPU embedding runtime |
| `EMBEDDING_MODEL_PATH` | `./models/embeddings/bge-small-en-v1.5-int8` | Path to ONNX quantized embedding model |
| `RERANKER_BACKEND` | `onnx` | Zero-PyTorch ONNX CPU cross-encoder runtime |
| `RERANKER_MODEL_PATH` | `./models/reranker/bge-reranker-base-int8` | Path to ONNX quantized reranker model |
| `MAX_CONTEXT_CHARS` | `5000` | Bounded evidence context budget to ensure < 30s latency |
| `ANSWER_MAX_TOKENS` | `256` | Maximum generation tokens per answer turn |
| `MODEL_CONTEXT_TOKENS` | `4096` | Context window size allocated in `llama-server` |
| `LLM_QUERY_UNDERSTANDING_ENABLED`| `false` | Fast CPU path: uses rule planner instead of 28s LLM roundtrip |
| `VERIFY_ANSWERS` | `false` | Relies on deterministic validation guardrails |
