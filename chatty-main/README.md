# RND2 — Universal & Document-Specific AI Platform (Local / Remote Ollama + Local ONNX)

A private, universal + document-grounded AI chatbot. Chat naturally on general topics, query specific uploaded files, compare across multiple documents, or blend document evidence with general reasoning—with automatic four-way source routing, traceable inline citations (`[1]`, `[2]`), claim-level provenance, and zero cloud dependencies.

For what has changed, the latest evaluation results and what is still pending, see `PROJECT_STATUS.md`. For a client presentation, see `DEMO_GUIDE.md`.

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
|  - DeBERTa-v3 ONNX NLI claim verifier     |
|  - ChromaDB + SQLite WAL, FTS5 & 4d Cache |
+-------------------------------------------+
```

* **Switchable Local <-> Remote Ollama:** Configure saved `OLLAMA_LOCAL_HOST` (`http://127.0.0.1:11434`) and `OLLAMA_REMOTE_HOST` (e.g. `http://192.168.0.199:11434`) and toggle via `OLLAMA_TARGET=local|remote`, `scripts/switch_ollama.py`, `run.py --ollama`, or `POST /admin/ollama-target`. When `REQUIRE_REMOTE_OLLAMA=true` (remote mode), loopback/local CPU fallbacks remain strictly blocked.
* **Pure ONNX retrieval locally:** Embeddings (`bge-small-en-v1.5-int8`) and cross-encoder reranking (`bge-reranker-base-int8`) run locally via `onnxruntime` and `tokenizers` under `models/`. *(The unused legacy `qwen2.5-3b-instruct-q3_k_s.gguf` file was removed.)*
* **Four-way source routing (`scope_mode="auto"` default):** Routes dynamically between `general_knowledge`, `single_document`, `multi_document`, and `mixed_document_and_general` using distinctive lexical overlap + Stage-2 BGE `semantic_relevance_probe`, while preserving explicit `general`, `selected`, `compare`, and `collection` scopes.
* **Document-agnostic by design:** no rule depends on a subject area (finance, legal, HR, ...). Document types are recognised by layout only (prose, table/spreadsheet, question bank), acronyms are learned from the documents themselves (initials and inline definitions such as "Service Level Agreement (SLA)"), and document names are matched by what is distinctive in the uploaded library.
* **Complex and multi-part questions:** independent parts ("What is X? Who is Y?") are answered one by one. Parts that depend on each other (comparison, total or average, if/then conditions, cause and effect, ranking, or a later part that refers back with "it/that/they") are retrieved per part, every part is guaranteed at least one passage, and one cited answer is written from the pooled evidence (`MAX_JOINT_QUESTION_PARTS`, default 4; longer requirement lists are answered part by part).
* **Context that crosses page breaks:** when a chunk ends mid-sentence at the bottom of a page (or starts mid-sentence at the top), the continuation from the neighbouring page is attached as supporting context, so facts split across pages are not lost.
* **Headline figures kept with their labels:** PDFs often lay out "stat tiles" (for example `90%` above "Improved Security Visibility"), and text extraction returns all the figures first and all the labels after. Extraction re-pairs them (`90% Improved Security Visibility`) when the layout is unambiguous, and leaves the text unchanged when it is not. Documents uploaded before this change keep the old text until they are uploaded again.
* **Document names recognised in questions:** besides distinctive title words, a question can name a document by an acronym in its file name ("SIEM", "PAM") or by a two-word phrase from it ("Threat Hunting"). When a question names a document this way, other documents that merely share a phrase with it are not used, so one product's figures are not attributed to another.
* **Comparisons answered one document at a time:** "Compare X and Y" over two to four named documents is split into one question per document. Each part is answered only from that document's passages, then the parts are shown side by side (`reasoning_mode: "per_document"`), so the model never sees both documents' figures in one prompt.
* **Empty and wrongly denied answers caught:** a draft that has citations but no actual content ("was released in year [1]", "supports the following: [1]") is rejected. A draft that only says the topic is "not mentioned", while the retrieved passages do contain it, triggers one re-read of the evidence. The question-word check also matches word families ("compatible" and "compatibility"), so wording differences no longer cause refusals.
* **Meaning-level claim check:** after citation and numeric validation, every cited sentence is scored against its cited passage by a local NLI model (`models/nli/nli-deberta-v3-xsmall-int8`, staged by `scripts/stage_offline_assets.py`). A sentence that the cited passage confidently contradicts is removed; if nothing verifiable is left, the answer is withheld. Sentences the model cannot confirm (paraphrase, arithmetic, synthesis) are kept and reported as `unverified` in `retrieval.claim_support`.
* **Streaming progress (`POST /chat/stream`):** server-sent events report each stage (searching, passages found, writing, verifying) while the answer is prepared, then deliver the same JSON body as `/chat`. Draft text is never streamed: the answer is sent only after it has been verified.
* **4-day cache lifecycle (`CACHE_TTL_SECONDS=345600`):** Expired SQLite `cache_entries` (> 4 days old) are purged automatically on query arrival (`memory_cleared: true`, `memory_notice: "The previous memory has been cleared."`) and displayed in the React UI (inline stream banner + toast notification) before storing the new query. Sidebar `chat_sessions` remain preserved.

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

**One click (Windows):** double-click `Start_Chatbot.bat`. It makes sure Ollama is running, starts the app on this PC only and opens the browser. For a client presentation, follow `DEMO_GUIDE.md` with the sample files in `demo_documents/`. Back up the library with `scripts\backup_data.py` (stop the app first).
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

* Health check: `GET http://127.0.0.1:8000/health` (verifies Ollama, `onnxruntime`/`tokenizers`, ChromaDB, SQLite, and Tesseract OCR).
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

# Multi-domain end-to-end evaluation (builds a PDF/DOCX/XLSX/TXT corpus, starts an isolated
# server with its own data folder, scores facts, tables, cross-page, joint/logical,
# false-premise and unanswerable questions). Questions: scripts\universal_eval_questions.json
.\.venv\Scripts\python.exe scripts\universal_eval.py

# Evaluation on your own uploaded library. Copies data\ to evaluation\library\runtime and
# starts its own server on port 8766, so the real library and chat history are untouched.
# Questions: evaluation\library\questions.json (made by evaluation\library\build_questions.py).
# --reingest re-uploads the original files so the latest extraction is used;
# --limit N asks N questions per scenario; --only <scenario>; --resume continues a stopped run.
.\.venv\Scripts\python.exe scripts\library_eval.py --reingest --limit 7

# Offline retrieval evaluation against a labelled JSONL question set
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py path\to\eval.jsonl
```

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
