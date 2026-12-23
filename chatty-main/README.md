# RND2 — Universal & Document-Specific AI Platform (Local / Remote Ollama + Local ONNX)

A private, universal + document-grounded AI chatbot. Chat naturally on general topics, query specific uploaded files, compare across multiple documents, or blend document evidence with general reasoning—with automatic four-way source routing, traceable inline citations (`[1]`, `[2]`), claim-level provenance, and zero cloud dependencies.

---

## Architecture Overview

```text
Application Machine (Localhost / Opt-In LAN)        Ollama Inference Target (Local OR Remote LAN GPU)
+-------------------------------------------+       +------------------------------------------------+
| React 19 / Vite SPA (app/frontend/dist)   |       | Local PC Ollama (http://127.0.0.1:11434)       |
| FastAPI Backend (:8000)                   | HTTP  |   OR Remote GPU Ollama (OLLAMA_REMOTE_HOST)    |
|  - Host/CORS/Auth/Rate-Limit Guardrails   +------>| Model: qwen2.5:3b                              |
|  - 4-Way Source Router + Semantic Probe   |       +------------------------------------------------+
|  - BGE Small ONNX Embeddings (384-d)      |
|  - BGE Base ONNX Cross-Encoder Reranker   |
|  - ChromaDB + SQLite WAL, FTS5 & 4d Cache |
+-------------------------------------------+
```

* **Switchable Local <-> Remote Ollama:** Configure saved `OLLAMA_LOCAL_HOST` (`http://127.0.0.1:11434`) and `OLLAMA_REMOTE_HOST` (e.g. `http://192.168.0.199:11434`) and toggle via `OLLAMA_TARGET=local|remote`, `scripts/switch_ollama.py`, `run.py --ollama`, or `POST /admin/ollama-target`. When `REQUIRE_REMOTE_OLLAMA=true` (remote mode), loopback/local CPU fallbacks remain strictly blocked.
* **Pure ONNX retrieval locally:** Embeddings (`bge-small-en-v1.5-int8`) and cross-encoder reranking (`bge-reranker-base-int8`) run locally via `onnxruntime` and `tokenizers` under `models/`. *(The unused legacy `qwen2.5-3b-instruct-q3_k_s.gguf` file was removed.)*
* **Four-way source routing (`scope_mode="auto"` default):** Routes dynamically between `general_knowledge`, `single_document`, `multi_document`, and `mixed_document_and_general` using distinctive lexical overlap + Stage-2 BGE `semantic_relevance_probe`, while preserving explicit `general`, `selected`, `compare`, and `collection` scopes.
* **4-day cache lifecycle (`CACHE_TTL_SECONDS=345600`):** Expired SQLite `cache_entries` (> 4 days old) are purged automatically on query arrival (`memory_cleared: true`, `memory_notice: "The previous memory has been cleared."`) and displayed in the React UI (inline stream banner + toast notification) before storing the new query. Sidebar `chat_sessions` remain preserved.
* **Query-based dynamic output token budgeting (`answer_planner.py` + `chat.py`):** Reuses existing query classification and requirement extraction (no extra LLM or retrieval calls, `~0.2 ms` overhead) to choose `num_predict` per answer type: `simple_factual=128`, `definition=128`, `comparison=320`, `detailed_comparison=384`, and `-1` (natural stop) for `short_explanation`, `normal_explanation`, `analytical`, and `multi_part`. Falls back safely to legacy fixed tiers on classification errors or contradictory modifiers. A `MAX_QUERY_LATENCY_SECONDS=120.0` context-scoped timeout prevents runaway CPU waits while capturing full Ollama completion metadata (`done`, `done_reason`, `eval_count`, `eval_duration`, `prompt_eval_count`, `total_duration`) and 4-state completeness classification.
* **Query-interpretation & zero-hardcoded evidence selection:** Vocabulary typo correction (`planner.py:correct_query_from_vocabulary`) guards morphological verb/noun pairs (e.g. `compare`/`compared`, `explain`/`explained`, `describe`/`described`, `analyze`/`analyzed`) while preserving genuine typos (including double-`s` fixes like `proces`→`process` and acronym typos like `cdd`→`ccd`). The original query is always preserved for planning, scoping, and diagnostics; corrected text is searched only as an additional variant and passed as a grounded prompt hint when it improves evidence coverage. Explicit `scope_mode="compare"` requests with 2+ documents are never single-doc narrowed. In `evidence_selector.py`, all 39 legacy domain acronyms were removed in favor of inline definition learning (`Full Name (ACR)`) and algorithmic cross-text initialism matching (`learn_acronyms_from_pair`), with all 12 scoring weights/thresholds configurable in `app/core/config.py`.
* **Architecture diagram:** See [architecture.mmd](architecture.mmd) for the updated end-to-end Mermaid flow.

---

## Quick Start & Installation

### 1. Install Python Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)
Copy `.env.example` to `.env` and configure your local/remote Ollama target:
```dotenv
LLM_BACKEND=ollama
OLLAMA_TARGET=local
OLLAMA_LOCAL_HOST=http://127.0.0.1:11434
OLLAMA_REMOTE_HOST=http://<FRIEND_LAN_IP>:11434
REQUIRE_REMOTE_OLLAMA=false
OLLAMA_HOST=http://127.0.0.1:11434
GENERATION_MODEL=qwen2.5:3b
OLLAMA_KEEP_ALIVE=-1

EMBEDDING_BACKEND=onnx
EMBEDDING_MODEL=bge-small-en-v1.5-int8
EMBEDDING_MODEL_PATH=./models/embeddings/bge-small-en-v1.5-int8

RERANKER_BACKEND=onnx
RERANKER_MODEL=BAAI/bge-reranker-base
RERANKER_MODEL_PATH=./models/reranker/bge-reranker-base-int8

CACHE_TTL_SECONDS=345600
LLM_QUERY_UNDERSTANDING_ENABLED=false
```

Switch anytime between your own PC and the remote GPU host:
```powershell
# Switch to local PC Ollama (127.0.0.1:11434)
.\.venv\Scripts\python.exe scripts\switch_ollama.py local

# Switch back to saved remote GPU Ollama (or pass a new LAN IP)
.\.venv\Scripts\python.exe scripts\switch_ollama.py remote
.\.venv\Scripts\python.exe scripts\switch_ollama.py remote http://192.168.0.199:11434

# Inspect active Ollama target and connectivity
.\.venv\Scripts\python.exe scripts\switch_ollama.py status
```

When using a remote GPU host (`11434`), ensure Ollama listens on LAN and restrict port `11434` via host firewall exclusively to the application machine IP. Do **not** expose Ollama to the public internet.

### 3. Run the Application
```powershell
# Default startup (FastAPI + built React SPA at http://127.0.0.1:8000)
.\.venv\Scripts\python.exe run.py

# Launch explicitly with local PC or remote GPU Ollama
.\.venv\Scripts\python.exe run.py --ollama local
.\.venv\Scripts\python.exe run.py --ollama remote

# Frontend + backend dev HMR
.\.venv\Scripts\python.exe run.py --dev

# Enforce loopback-only binding regardless of .env
.\.venv\Scripts\python.exe run.py --local-only
```

* Health check: `GET http://127.0.0.1:8000/health` (verifies Ollama, separate ONNX `embedding` and `reranking` readiness checks, ChromaDB, SQLite, and Tesseract OCR).
* Runtime target endpoints: `GET /admin/ollama-target` and `POST /admin/ollama-target` (`{"target": "local" | "remote", "persist": true}`).
* Admin reconciliation: `POST /admin/reconcile` (`?purge_orphans=true` for explicit opt-in orphan vector/FTS cleanup).
* **LAN teammate sharing:** `ALLOW_LAN_ACCESS=false` is the secure single-user default. Only set `ALLOW_LAN_ACCESS=true` on trusted internal networks alongside `API_ACCESS_TOKEN=<strong-secret>` and rate limiting (`RATE_LIMIT_REQUESTS_PER_MINUTE=120`).

---

## Automated Testing & Evaluation

### Run Unit & Integration Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Run Live Evaluations
```powershell
# 5-case quick live corpus evaluation against running backend
.\.venv\Scripts\python.exe tests\eval_live_corpus.py --quick

# Full 22-case live corpus evaluation
.\.venv\Scripts\python.exe tests\eval_live_corpus.py

# Offline retrieval evaluation against a labelled JSONL question set
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py path\to\eval.jsonl
```

### Latest Verified Local CPU Benchmark (`bench_20_final_results.json`)
On 42 indexed PDFs (`qwen2.5:3b`, CPU-only, `CACHE_ENABLED=false`, `DYNAMIC_OUTPUT_BUDGET_ENABLED=true`, `MAX_QUERY_LATENCY_SECONDS=120.0`, `COMP=320/384`):
* **Expected source accuracy:** `100.0%` (`19/19`) | **False abstentions:** `0.0%` (`0/19`) | **Correct abstention:** `100.0%` (`1/1`)
* **Timeouts / over 120s:** `0/20` (`max=111.53s`, `mean=57.16s`, `p50=45.94s`, `p95=110.22s`, `retrieval mean=3.01s`, `6.1 tok/s`)
* **Citation validity:** `95.0%` (`19/20`) | **Truncation rate:** `15.0%` (`3/20`) | **Completeness rate:** `80.0%` (`16/20`)

---

## Configuration Reference (`.env.example`)

| Key | Default | Description |
| :--- | :--- | :--- |
| `LLM_BACKEND` | `ollama` | Must be `ollama` when `REQUIRE_REMOTE_OLLAMA=true` |
| `OLLAMA_TARGET` | `local` | Active Ollama profile (`local` or `remote`) |
| `OLLAMA_LOCAL_HOST` | `http://127.0.0.1:11434` | Local PC Ollama endpoint when `OLLAMA_TARGET=local` |
| `OLLAMA_REMOTE_HOST` | `""` | Saved LAN GPU Ollama endpoint when `OLLAMA_TARGET=remote` |
| `REQUIRE_REMOTE_OLLAMA` | `true` | Blocks loopback/local CPU fallback when in remote mode |
| `OLLAMA_HOST` | `""` (required) | Active Ollama endpoint (auto-synced by target switcher) |
| `GENERATION_MODEL` | `qwen2.5:3b` | Pinned Ollama generation model |
| `ANSWER_MAX_TOKENS` | `480` | Maximum tokens generated per answer |
| `OLLAMA_KEEP_ALIVE` | `30m` (`.env.example` uses `5m`) | Residency hint (`-1` keeps model loaded between turns) |
| `ALLOW_LAN_ACCESS` | `false` | Opt-in LAN binding (`0.0.0.0`) and private-LAN host validation |
| `API_ACCESS_TOKEN` | `""` | Optional Bearer/`X-API-Key` token required for API endpoints when set |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `120` | Per-IP rate cap on `/chat`, `/documents/upload`, `/admin/*` |
| `EMBEDDING_BACKEND` | `onnx` | Local ONNX INT8 embeddings (`onnxruntime` + `tokenizers`) |
| `RERANKER_BACKEND` | `onnx` | Local ONNX INT8 cross-encoder reranker |
| `CACHE_TTL_SECONDS` | `345600` | Persistent cache lifetime in seconds (4 days) |
| `LLM_QUERY_UNDERSTANDING_ENABLED` | `false` | Optional pre-retrieval LLM JSON parser (`true` uses `QUERY_UNDERSTANDING_MAX_TOKENS`) |
| `QUERY_UNDERSTANDING_MAX_TOKENS` | `120` (`256` recommended when enabled) | Max tokens for optional JSON query understanding |
| `MODEL_CONTEXT_TOKENS` | `5120` | Prompt + output token budget passed as `num_ctx` |
| `MAX_CONTEXT_CHARS` | `9200` | Evidence character ceiling per prompt |
| `VERIFICATION_MODE` | `selective` | Claim verification mode: `off`, `selective` (default; same-model second pass only for risky drafts), or `always`. Legacy `VERIFY_ANSWERS` maps true→always / false→off; deterministic claim & numeric checks always run. |
| `DYNAMIC_OUTPUT_BUDGET_ENABLED` | `true` | Enables query-based dynamic `num_predict` budgeting (`false` restores legacy `0.55×`/`0.80×`/`1.0×` tiers) |
| `DEFAULT_OUTPUT_TOKENS` / `MIN_OUTPUT_TOKENS` / `MAX_OUTPUT_TOKENS` | `352` / `128` / `512` | Fallback budget and clamping bounds for positive dynamic budgets |
| `BUDGET_SIMPLE_FACTUAL_TOKENS` / `BUDGET_DEFINITION_TOKENS` | `128` / `128` | Output token caps for simple factual and definition queries |
| `BUDGET_SHORT_EXPLANATION_TOKENS` / `BUDGET_NORMAL_EXPLANATION_TOKENS` | `-1` / `-1` | `-1` disables artificial cap (natural EOS stop) |
| `BUDGET_ANALYTICAL_TOKENS` / `BUDGET_MULTI_PART_TOKENS` | `-1` / `-1` | `-1` disables artificial cap (natural EOS stop) |
| `BUDGET_COMPARISON_TOKENS` / `BUDGET_DETAILED_COMPARISON_TOKENS` | `320` / `384` | Bounded comparison caps keeping CPU-only comparisons under `120s` |
| `MAX_QUERY_LATENCY_SECONDS` | `120.0` | Hard context-scoped HTTP generation timeout ceiling |
| `EVIDENCE_*` | see `config.py` | Configurable selection weights & dedup thresholds (12 keys) |
| `CUSTOM_ACRONYMS_JSON` | `""` | Optional JSON dict of custom acronym expansions (none hardcoded in code) |
