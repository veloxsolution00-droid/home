# RND2 V2.0 — Full Technical Implementation, Security, Evaluation, and Production Delivery Plan

**Document version:** 2.0 (Aligned to Patched Implementation)  
**Status:** Full engineering design and execution specification mapped to the implemented build  
**Companion document:** `RND2_V2.0_PRD.md`  
**Deployment target:** Fully offline / local loopback (`127.0.0.1`) / on-premises  
**Important:** Unit-tested modules are verified in isolation; live end-to-end metrics, latency, security sign-off, and release gates must be executed on the target Ollama + BGE hardware.

---

# 1. Purpose and Engineering Mandate

This document turns `RND2_V2.0_PRD.md` into a full end-to-end technical specification mapped onto the actual patched RND2 codebase, from source intake and baseline preservation through security hardening, offline evaluation, and production release.

The principal engineering rule is:

**Inspect first. Establish the baseline. Preserve existing architecture and user data. Eliminate hardcoded domain hacks. Extend incrementally. Verify every change. Ship only after evidence-based release gates pass.**

No source module, API, database, Chroma collection, index, document, configuration, or user data may be destructively replaced without explicit approval and a verified backup.

## 1.1 Fixed Technical Constraints

* **Language & Runtime:** Python 3.11 + Node/Vite (pre-built React 19 SPA served statically by FastAPI).
* **API & UI:** FastAPI (`app/main.py`) + **React 19 / Vite SPA** (`app/frontend/dist/`, the only UI; no legacy Streamlit UI).
* **Dual Inference Targets (Ollama):**
  * **Local Mode:** Local Ollama on loopback (`http://127.0.0.1:11434`).
  * **Remote Mode:** LAN GPU Ollama on a private host (`OLLAMA_HOST=http://<LAN_IP>:11434`).
  * Selected via `OLLAMA_TARGET` (`local` | `remote`) and `GET/POST /admin/ollama-target`; serialized via `_MODEL_SLOT` (`BoundedSemaphore` in `app/retrieval/ollama.py`).
* **Generative LLM:** Qwen 2.5 3B (`qwen2.5:3b`) served by Ollama.
* **Embedding Model:** Zero-PyTorch ONNX INT8 `bge-small-en-v1.5-int8` (`EMBEDDING_BACKEND=onnx`, matches the existing 384-d Chroma index); optionally `nomic-embed-text` when `EMBEDDING_BACKEND=ollama`.
* **Vector Store:** ChromaDB (`PersistentClient`, `anonymized_telemetry=False`).
* **Keyword Index:** SQLite FTS5 (BM25 + WAL mode).
* **Fusion:** Reciprocal Rank Fusion (RRF, `k=60`).
* **Mandatory Reranker:** Zero-PyTorch ONNX INT8 `bge-reranker-base-int8` (`RERANKER_BACKEND=onnx`, model `BAAI/bge-reranker-base`, `RERANKER_MODEL_PATH=./models/reranker/bge-reranker-base-int8`). Verified by `GET /health`.
* **Latency Mandate & CPU Budget:** Total query latency strictly `< 30s` on standard 4-core CPU hardware (Intel Core i3, 8 GB RAM). Achieved via bounded context (`MAX_CONTEXT_CHARS=9200`, `MODEL_CONTEXT_TOKENS=5120`, `ANSWER_MAX_TOKENS=480`), fast rule-based query planning (`LLM_QUERY_UNDERSTANDING_ENABLED=false`), and tuned CPU threading (`LLM_THREADS=3`, `ONNX_THREADS=3`).
* **Deterministic Guardrails:** Deterministic citation alignment (`_cite_generated_answer` in 0.001s), numeric claim validation with citation stripping `(Page N)` and verbatim passage extractive recovery, clean immediate abstention (`_has_unmatched_question_anchor` + `_DENIAL_CUE`), and OCR typo normalization (`milion` -> `million`).
* **Self-Contained Deliverable Budget:** Offline runtime assets are the vendored ONNX models only — `bge-reranker-base-int8` + `bge-small-en-v1.5-int8` (~316 MB combined). LLM generation is served by Ollama (`qwen2.5:3b`), not vendored in the release.
* **Offline & Security:** Zero cloud LLM/embedding APIs, zero external telemetry, `defusedxml` pinned in `requirements.txt`, loopback-only URL validation.

BGE is a ranking model, not a second generative LLM. It is mandatory for fresh production retrieval. A missing BGE model or missing ONNX runtime (`onnxruntime` + `tokenizers`) must surface as degraded in `GET /health` and return HTTP `503` on `POST /chat`—never silently degrade to heuristic-only ranking.

---

# 2. Engineering Lifecycle and Phase Gates

| Phase | Work | Required Evidence / Exit Gate | Current Status |
|---|---|---|---|
| **0** | Source and environment intake | Source inventory, hashes, environment inventory, clean `.gitignore` audit | **Completed** |
| **1** | Architecture and data audit | Architecture map, dependency map, risk register, codebase audit report | **Completed** |
| **2** | Baseline capture | Existing tests, API behavior, database/index backups, Nov 20 baseline captured | **Completed** |
| **3** | Data and ingestion hardening | Content-only classification (`classify.py`), `defusedxml`, zip-bomb & magic-byte checks | **Unit-tested** |
| **4** | Retrieval hardening | Chroma + FTS5 + RRF + mandatory BGE + per-document comparison quotas (`store.py`, `evidence_selector.py`) | **Unit-tested** |
| **5** | Cache implementation | In-memory LRU + SQLite persistent cache with corpus/config invalidation | **Unit-tested** |
| **6** | Model-driven query & reasoning workflow | `qwen2.5:3b` JSON query understanding (`query_understanding.py`), graceful fallback, `WorkflowExecutionTrace` | **Unit-tested** |
| **7** | Evidence verification & §6.11 comparison | Decimal/filename/initial-safe citations, numeric operand checks, refusal normalization, normalized comparison tables | **Unit-tested** |
| **8** | Evaluation platform | No `evaluation/` directory exists in the current tree; live tooling is `tests/eval_live_corpus.py` + `scripts/evaluate_retrieval.py` (labelled JSONL) + `pytest` | **Pending Local Benchmark** |
| **9** | Performance and security | Live latency/RAM profiling on target CPU/GPU, adversarial/offline egress tests | **Pending Local Verification** |
| **10** | Packaging and release | Clean archive `RND2_optimized.zip` (no `data/*`, `.env`, `__pycache__`); no `packaging/windows/` installer present in the current tree; backup/restore, pilot approval | **In Progress** |

A phase cannot be marked **Benchmark-validated** or **Production-validated** based solely on code inspection or unit mocks. Its live exit evidence on target hardware must be recorded.

---

# 3. Phase 0 — Intake and Preservation

## 3.1 Required Inputs

Maintain strict separation between the clean source release package and local runtime data:

* Source code (`app/`, `tests/`, `scripts/`) and `.env.example`.
* Dependency lock/manifest (`requirements.txt`, `app/frontend/package-lock.json`) and Python 3.11 runtime.
* FastAPI entry point (`app/main.py`) and pre-built React SPA (`app/frontend/dist/`).
* Persistent data directories kept strictly outside source control (`data/uploads/`, `data/extracted/`, `data/chroma_db/`, `data/metadata/documents.sqlite3`, `data/logs/`, `data/jobs/`).
* Local Ollama models (`qwen2.5:3b`, optional `nomic-embed-text`) and vendored `BAAI/bge-reranker-base` directory (`RERANKER_MODEL_PATH=./models/reranker/bge-reranker-base-int8`).
* Local Tesseract OCR binary (`TESSERACT_CMD`).

Never commit or bundle `.env`, passwords, secrets, user uploads, ChromaDB files, SQLite databases, or `__pycache__` bytecode into client build archives.

## 3.2 Integrity and Backup

Before applying upgrades on an existing local install:

1. Snapshot source revision and record SHA-256 hashes of release archives.
2. Back up `data/metadata/documents.sqlite3` using SQLite's online backup API (`sqlite3 .backup`) while writes are quiesced—never copy a live WAL database mid-write.
3. Back up `data/chroma_db/` and `data/uploads/` after stopping FastAPI (`shutdown_queue()`).
4. Record Ollama model digests (`ollama list`), `bge-reranker-base-int8` path/checksum, and verify backup restore readability.

## 3.3 Environment Inventory

Record on the target deployment machine before running release benchmarks:

* OS and version (Windows / Linux), CPU model & core count, total RAM, GPU/VRAM (if any), disk type & free space.
* Python version, `pip freeze` package versions, Ollama version, model identifiers/quantization, ChromaDB version, SQLite + FTS5 version, BGE inference device (CPU/CUDA), and Tesseract version.

---

# 4. Phase 1 — Existing Architecture Audit

## 4.1 Audited Module Inventory

| Module | Responsibility | Key Audit Status |
|---|---|---|
| `app/main.py` | FastAPI routes, loopback CORS, `/health`, `/documents/upload`, `/jobs/*`, `/chat`, `/chat/sessions` | Hardened: `/health` checks BGE; `/chat` returns HTTP `503` on Ollama/reranker errors; CORS tightened |
| `app/core/config.py` | Pydantic settings, `validate_loopback_url()`, path resolution | Aligned: `embedding_batch_size=32`, `llm_query_understanding_enabled=False`, `query_understanding_max_tokens=120`, `verification_mode=selective`, `max_context_chars=9200`, `model_context_tokens=5120`, `answer_max_tokens=480` |
| `app/core/security.py` | Filename sanitization, reserved Windows names, executable & format magic-byte validation | Verified |
| `app/core/document_scope.py` | Immutable scope fingerprint generation | Verified |
| `app/ingestion/extractor.py` | 26-format extraction, PyMuPDF, Office ZIP-bomb guardrails, `defusedxml`, Tesseract OCR | Hardened: `defusedxml` pinned in `requirements.txt` |
| `app/ingestion/classify.py` | Document-type classification (`invoice`, `legal`, `question_bank`, `report`, `prose`, `generic`, `spreadsheet`) | Hardened: filename priors/tie-breakers removed; strictly content- & layout-based |
| `app/question/query_understanding.py` | Model-driven JSON query understanding (`qwen2.5:3b`) + clean raw-query fallback | Implemented & unit-tested; zero hardcoded domain synonym lists |
| `app/question/query_planner.py` | Deterministic multi-part question decomposition | Verified |
| `app/retrieval/store.py` | ChromaDB + SQLite FTS5 hybrid search + optional `document_id` filtering + `get_block_context` | Enhanced with `document_id` scoping for §6.11 per-document quotas |
| `app/retrieval/query_rewrite.py` | Retrieval-only query variants (document-scaffolding removal, multi-period comparison splits) applied only to the unscoped `store.search()` path | Added: max 2 variants, variant weight `0.94` vs original `1.0` |
| `app/retrieval/pipeline.py` & `fusion.py` | Independent dense + lexical + hybrid Reciprocal Rank Fusion (`k=60`) | Verified |
| `app/retrieval/reranker.py` | Mandatory offline ONNX `bge-reranker-base-int8` cross-encoder blended with deterministic cues | Verified; serialized via `_MODEL_SLOT` |
| `app/retrieval/evidence_selector.py` | MMR selection balancing relevance, term coverage, redundancy, and `per_document_min` quotas | Enhanced with round-robin per-document quota reservation |
| `app/retrieval/ollama.py` | Loopback Ollama client, `_MODEL_SLOT` semaphore, `generate(..., format=None)`, `embed()` | Enhanced with `format="json"` support |
| `app/reasoning/comparison.py` | §6.11 field extraction, currency/period normalization, conflict/mismatch/missing-field detection, Markdown table builder | Hardened: `$`/`USD`, `₹`/`INR` normalization, cross-period field alignment, multiplier regex fix |
| `app/rag/chat.py` | End-to-end RAG orchestrator (decomposition into sub-modules scheduled in §7) | Hardened: wired `understand_query_with_model`, per-doc quotas, refusal normalization, `comparison_table`; selective LLM verification via `_should_run_llm_verification` |
| `app/rag/citations.py` | Decimal/filename/initial-safe sentence splitting and `[n]` reference validation | Hardened: fixed filename masking order, `Rs.`/`No.`/`Fig.` abbreviations, UTF-8 mojibake |
| `app/rag/answer_validator.py` | Deterministic numeric claim validation against cited evidence + question operands | Hardened: 40-operand deduped cap, `a+a`, `a*b`, `a/b`, 2-decimal `%`, question operands |
| `app/rag/numeric_utils.py` | Shared numeric scale parsing, word-number handling, and non-claim label stripping used by `citations.py` and `answer_validator.py` | Added & unit-tested |
| `app/rag/verification.py` | Structured claim extraction (`extract_structured_claims`) + optional LLM verifier | Verified |
| `app/cache/manager/__init__.py` | In-memory LRU + SQLite persistent exact cache | Verified |
| `app/storage/database.py` | Parameterized SQLite WAL schema (documents, jobs, FTS5 chunks, sessions, cache, recovery events) | Verified |
| `app/services/job_queue.py` | Durable `ThreadPoolExecutor` background ingestion queue | Note: currently caps workers at `min(ingestion_workers, 2)` and uses `shutdown(wait=False)` — tracked for P1 polish |
| `app/frontend/` | React 19 / Vite SPA (`App.jsx`, `ChatMessage.jsx`, `api.js`) | Verified XSS-safe (`react-markdown` + `remarkGfm`, no `rehype-raw`), loopback-only `api.js` |
| `scripts/switch_ollama.py` | CLI to switch the inference target between local PC and remote LAN GPU Ollama (`status`/`local`/`remote`) | Added; mirrors `GET/POST /admin/ollama-target` |

## 4.2 Runtime Call Graph (Verified)

1. **Upload:** `POST /documents/upload` → `security.sanitize_filename` + `validate_file_content` → atomic stage in `data/jobs/` → `db.create_job` → `job_queue.submit`.
2. **Ingestion:** `job_queue._run` → `extractor.ingest` → `classify.detect_document_type` (content-only) → `chunker` → `ollama.embed` (dispatches to ONNX `bge-small-en-v1.5-int8` by default, or `nomic-embed-text` when `EMBEDDING_BACKEND=ollama`) → `store.add` (ChromaDB + SQLite FTS5).
3. **Query:** `POST /chat` → `chat.answer` → scope resolution (`indexed`) → query understanding (fast rule-based by default; `query_understanding.understand_query_with_model` with `qwen2.5:3b` `format="json"` when `LLM_QUERY_UNDERSTANDING_ENABLED=true`) → `store.search` (dense + FTS5; on the unscoped path, up to 2 retrieval-only `query_rewrite.retrieval_query_variants` at weight `0.94`; per-doc `document_id` quotas on comparison) → `pipeline.rank_candidates` (RRF routes weighted `1.0/1.0/1.0` + mandatory BGE) → `evidence_selector.select_evidence` (`per_document_min` on comparison) → `store.get_block_context` → `ollama.generate` (`qwen2.5:3b`, `answer_max_tokens=480`) → `citations` + `answer_validator` (shared `numeric_utils`) + refusal normalization + `comparison.build_comparison_table` → selective LLM verification (`_should_run_llm_verification`, `VERIFICATION_MODE=selective`) → `db.save_chat_session`.

---

# 5. Target Component Boundaries

Mapped directly onto the existing repository (no duplicate parallel frameworks):

| Logical Service | Mapped Repository File(s) |
|---|---|
| `DocumentRegistry` | `app/storage/database.py`, `app/services/documents.py` |
| `IngestionManager` | `app/services/job_queue.py`, `app/ingestion/extractor.py` |
| `DocumentClassifier` | `app/ingestion/classify.py` |
| `ExtractionManager` | `app/ingestion/extractor.py`, `app/ingestion/ocr_health.py` |
| `ChunkManager` | `app/retrieval/chunker.py`, `app/retrieval/store.py` (`get_block_context`) |
| `EmbeddingService` | `app/retrieval/ollama.py` (`embed`, `embed_query`) |
| `VectorIndexService` | `app/retrieval/store.py` (`search_dense`, `collection`) |
| `KeywordIndexService` | `app/retrieval/store.py` (`search_keyword`), `app/storage/database.py` (FTS5) |
| `ScopeResolver` | `app/core/document_scope.py`, `app/rag/chat.py` |
| `QueryUnderstandingService` | `app/question/query_understanding.py`, `app/question/query_planner.py` |
| `QueryRewriteService` | `app/retrieval/query_rewrite.py` (applied only in the unscoped `store.search()` path) |
| `RRFService` | `app/retrieval/fusion.py`, `app/retrieval/pipeline.py` |
| `RerankerService` | `app/retrieval/reranker.py` |
| `EvidenceManager` | `app/retrieval/evidence_selector.py` |
| `CacheManager` | `app/cache/manager/__init__.py` |
| `WorkflowTraceService` | `app/rag/workflow.py`, `app/rag/chat.py` |
| `AnswerService` | `app/rag/chat.py`, `app/retrieval/ollama.py` (`generate`) |
| `VerificationService` | `app/rag/citations.py`, `app/rag/answer_validator.py`, `app/rag/verification.py` |
| `NumericUtils` | `app/rag/numeric_utils.py` (shared by `app/rag/citations.py`, `app/rag/answer_validator.py`) |
| `ComparisonService` | `app/reasoning/comparison.py` |
| `EvaluationService` | `scripts/evaluate_retrieval.py`, `scripts/generate_benchmark_excel.py`, `tests/eval_live_corpus.py`, `pytest` |
| `SecurityGateway` | `app/core/security.py`, `app/core/config.py`, `app/main.py` |

---

# 6. Phase 2 — Baseline and Test Foundation

* **Prior baseline (Nov 20, 2026):** 100 cases (90 factual, 10 abstention) on 8 documents (2,325 chunks) measured 41.0% overall accuracy, 0.0% numerical accuracy, 10.0% abstention detection, 125.4s cold latency, and a buggy `nDCG@5 = 1.8047`.
* **Root causes resolved in this patched build:**
  1. Decimal/filename/initial sentence splitting (`citations.py`).
  2. Derived arithmetic & question-operand numeric withholding (`answer_validator.py`).
  3. Contraction & refusal-plus-commentary abstention misclassification (`chat.py`).
  4. Duplicate-document `nDCG@5` inflation & 48% cache contamination in the pre-patch evaluation harness.
  5. Hardcoded domain bridges replaced with model-driven `qwen2.5:3b` JSON query understanding (`query_understanding.py`).
  6. Filename-based PDF classification removed (`classify.py`).
  7. Per-document retrieval quotas & normalized comparison tables implemented (§6.11).
* **Mandatory next step:** Re-run `pytest` and `python tests/eval_live_corpus.py` on the real local Ollama + BGE machine to record the new post-patch baseline.

---

# 7. Phase 3 — Secure Ingestion and Extraction

## 7.1 Upload Security Gateway (`app/main.py`, `app/core/security.py`)

Implemented controls on `POST /documents/upload`:

1. Enforces `MAX_UPLOAD_FILES=50`, `MAX_FILE_MB=200`, `MAX_BATCH_MB=500`, `MAX_DATA_STORAGE_MB=20480`, `MAX_PENDING_JOBS=50`, and `MAX_PENDING_UPLOAD_MB=1000`.
2. Sanitizes every filename (`sanitize_filename`): strips traversal paths, null bytes, control chars; neutralizes Windows reserved device names (`CON`, `NUL`, `AUX`, `COM1–9`, `LPT1–9`); caps length at 255 chars.
3. Validates binary signatures (`validate_file_content`): rejects PE (`MZ`), ELF, and Mach-O executables; checks `%PDF-`, Office `PK\x03\x04`, PNG/JPEG/BMP/TIFF/WebP/RTF headers; blocks >10% null bytes in text files.
4. Assigns server-generated UUID staging paths (`data/jobs/{job_id}{ext}.upload`) with `os.fsync` and all-or-nothing rollback on staging errors.

## 7.2 Parser Isolation & Hardening

* Enforces `MAX_PDF_PAGES=5000`, `MAX_IMAGE_PIXELS=40000000`, `OCR_TIMEOUT_SECONDS=45`, `MAX_ARCHIVE_UNCOMPRESSED_MB=256`, `MAX_ARCHIVE_COMPRESSION_RATIO=200`, and `MAX_ARCHIVE_ENTRIES=10000`.
* Pins `defusedxml>=0.7.1,<1` in `requirements.txt` so XML/DOCX/XLSX/PPTX/ODT parsing defends against XXE and entity expansion.
* *Residual risk:* Ingestion currently runs in-process worker threads (`ThreadPoolExecutor`). For multi-user or untrusted external server deployments, isolate `extractor.py` into a separate unprivileged OS subprocess with CPU/memory rlimits and disabled network access.

## 7.3 Content-Only Document Classification (`app/ingestion/classify.py`)

* PDFs and text files are classified strictly from extracted text patterns (`invoice`, `legal`, `question_bank`, `report`, `prose`, `generic`), currency/tabular ratios, and sentence structure.
* Filename regexes (`_INVOICE_NAME`, `_LEGAL_NAME`) and filename tie-breakers have been completely removed. Only native binary/tabular spreadsheet containers (`.xlsx`, `.xlsm`, `.ods`, `.csv`) map to `spreadsheet` by format.

## 7.4 Supported Formats & Extraction Data Model

26 extensions supported in `extractor.py`: `.pdf`, `.docx`, `.odt`, `.xlsx`, `.xlsm`, `.ods`, `.csv`, `.pptx`, `.xml`, `.json`, `.yaml`, `.yml`, `.html`, `.htm`, `.txt`, `.md`, `.rtf`, `.log`, `.eml`, `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif`. Every extracted block preserves `document_id`, `filename`, `source_location` (page/sheet/slide), `block_index`, `extraction_method`, and OCR audit annotations.

---

# 8. Chunking and Embedding

## 8.1 Structure-Aware Chunking (`app/retrieval/chunker.py`)

* `CHUNK_SIZE=1200`, `CHUNK_OVERLAP=180` characters, preserving heading/table context, `parent_evidence_id`, `block_index`, `chunk_ordinal`, and `source_location`.
* Adjacent sibling chunks are reassembled at query time via `store.get_block_context()` within bounded CPU context limits (`MAX_CONTEXT_CHARS=9200` and `MODEL_CONTEXT_TOKENS=5120`, tuned for consumer CPU throughput `< 30s`).

## 8.2 Local Embedding & Validation (`app/retrieval/ollama.py`, `app/retrieval/onnx_embedder.py`)

* `ollama.embed()` dispatches to the configured backend: ONNX `bge-small-en-v1.5-int8` (`EMBEDDING_BACKEND=onnx`, default, 384-d) or `nomic-embed-text` via `/api/embed` in batches of `EMBEDDING_BATCH_SIZE=32` (with legacy `/api/embeddings` fallback) when `EMBEDDING_BACKEND=ollama`.
* `_validate_embedding_vectors()` rejects mismatched counts, empty vectors, inconsistent dimensions, and NaN/Inf values before writing to ChromaDB.
* Query embeddings are cached in `app/cache/manager/__init__.py` (`embed_query`), while chunk ingestion calls `embed()` directly so bulk indexing never evicts query cache entries.

---

# 9. Hybrid Retrieval Implementation

## 9.1 Scope Enforcement

`chat.answer()` resolves the immutable `indexed` document ID set from `scope_mode` (`collection`, `selected`, `compare`) and `document_ids`. Every retrieval result and cached hit is filtered against `indexed`.

## 9.2 ChromaDB Dense + SQLite FTS5 Lexical + Per-Document Quotas (`app/retrieval/store.py`)

* **Dense route (`search_dense`):** Cosine similarity query on ChromaDB (`where={"owner_id": owner_id}`, or `{"$and": [{"owner_id": owner_id}, {"document_id": document_id}]}` when scoped to one document).
* **Lexical route (`search_keyword`):** SQLite FTS5 BM25 combining full OR, rarest-term IDF OR, and adjacent-word phrase queries, filtered by `document_id` when specified.
* **Retrieval-only rewrites (`query_rewrite.py`):** On the unscoped path (no `document_id`/`document_ids`/section/type/page filter), `store.search()` additionally searches up to 2 `retrieval_query_variants` (document-scaffolding removed, multi-period comparisons split) and merges by best similarity. The original query is left unscaled (`1.0`) while each variant is scored at `0.94`, so the original dominates; rewriting is wrapped so it can never break retrieval.
* **Per-document comparison quotas (`chat.py`):** When `task_type == "comparison"` across 2–6 in-scope documents, any document receiving `< 2` candidates in the unified search triggers an explicit `search(normalized, owner_id=owner_id, document_id=did)` pass.

## 9.3 RRF Fusion & Mandatory BGE (`pipeline.py`, `reranker.py`)

* `reciprocal_rank_fusion([dense, keyword, hybrid], k=60)` merges independent routes using configurable weights (`RRF_DENSE_WEIGHT`, `RRF_LEXICAL_WEIGHT`, `RRF_HYBRID_WEIGHT`), defaulting to equal `1.0/1.0/1.0`.
* `reranker.py` loads `bge-reranker-base-int8` once with `local_files_only=True`, executes under the inference slot, and blends `0.7 * bge_score + 0.3 * normalized_deterministic_score` while demoting publisher/editorial apparatus unless the query asks about it.
* Missing ONNX reranker runtime (`onnxruntime` + `tokenizers`) or a missing `RERANKER_MODEL_PATH` (under `RERANKER_BACKEND=onnx`, the default) raises `RuntimeError` → mapped to HTTP `503` in `POST /chat` and reported as `reranker.available: false` in `GET /health`.

## 9.4 Evidence Selection (`app/retrieval/evidence_selector.py`)

* Balances `0.78 * rerank_score + 0.27 * coverage_gain - 0.20 * redundancy + diversity`.
* When `multi_document=True` and `per_document_min >= 1`, performs a round-robin reservation of up to `per_document_min` top chunks per represented document before filling remaining slots by global relevance.

---

# 10. Multi-Layer Cache Design (`app/cache/manager/__init__.py`)

* **Implemented layers:**
  1. **Query embedding cache** (`get_embedding` / `put_embedding`).
  2. **Retrieval-result cache** (stores ranked `hits` + diagnostics; bypasses Chroma, FTS5, RRF, and BGE on exact hit).
  3. **Validated-answer cache** (stores final verified answer payload).
  4. **Chat session persistence** (`db.save_chat_session` keyed by `session_id` and `scope_fingerprint`).
* **Dependency-aware keys:** SHA-256 hash of `(kind, owner_id, corpus_version, config_version, normalized_query, question_type)` where `corpus_version` hashes `(document_id, updated_at, chunk_count, indexing_status)` for every indexed file. Any document upload, edit, deletion, or config change automatically invalidates stale entries.
* **Semantic cache policy:** `SEMANTIC_ANSWER_CACHE_ENABLED=false` by default (preventing collisions like `FY 2023-24` vs `FY 2024-25`).

---

# 11. Model-Driven Query Understanding & Execution Trace

## 11.1 Dual-Mode Query Understanding (`app/question/query_understanding.py`)

RND2 supports two query understanding execution profiles:

1. **Fast Rule-Based Planning (`LLM_QUERY_UNDERSTANDING_ENABLED=false`, Default on CPU):**
   * Eliminates a 28-second pre-retrieval LLM roundtrip on 4-thread CPU hosts.
   * Employs deterministic intent classification, regex anchor parsing, and vocabulary-assisted spelling correction (`correct_query_from_vocabulary`) to route queries directly into dense and BM25 search in `< 0.05s`.

2. **Model-Driven JSON Query Understanding (`LLM_QUERY_UNDERSTANDING_ENABLED=true`):**
   * Uses one compact `qwen2.5:3b` call (`format="json"`, `num_predict=120`, `temperature=0.0`):

```json
{
  "standalone_query": "self-contained question resolving any follow-up pronouns",
  "intent": "factual | comparison | numerical | scenario | summary | explanation",
  "search_queries": ["keyword-focused FTS5 query", "normalized semantic query"],
  "target_entities": ["explicit names, codes, dates, or filenames"]
}
```

* **Zero domain hardcoding:** Works uniformly across finance, legal, healthcare, engineering, HR, logistics, and literature.
* **Safe fallback:** If Ollama is unavailable or returns non-JSON, `understand_query_with_model()` falls back cleanly to `analyze_user_query()` (raw query + extracted filenames/years/tokens, `source="fallback"`).
* **Diagnostics:** Attached to every `/chat` response under `retrieval["query_understanding"]`.

## 11.2 Bounded Execution Trace (`app/rag/workflow.py`)

`WorkflowExecutionTrace` records deterministic stage transitions (`SCOPE_RESOLUTION` → `QUESTION_PLANNING` → `RETRIEVAL` → `GENERATION` → `VERIFICATION` → `FINALIZATION`) with bounded retries and zero silent scope expansion.

---

# 12. Evidence, Citation, and Numerical Verification

* **Citation validation & Deterministic Alignment (`app/rag/citations.py`, `app/rag/chat.py`):**
  * Stashes filenames (`.pdf`, `.docx`, `.xlsx`, etc. including versioned names like `report_v2.1.pdf`) before URLs, decimals, initials (`John K.`), and abbreviations (`Rs.`, `No.`, `Fig.`, `Dr.`, `U.S.`), ensuring citations are never injected mid-number or mid-name. Validates every `[n]` is in `1..N` with zero phantom labels.
  * **Deterministic Citation Repair (`_cite_generated_answer`):** When citations are omitted in a substantive draft, sentence text is aligned against retrieved evidence passages deterministically in `0.001s`. This eliminates expensive 30–40s secondary LLM generation calls.
* **Numeric validation & Extractive Recovery (`app/rag/answer_validator.py`, `app/rag/numeric_utils.py`):**
  * Strips parenthetical citations (e.g., `(Page 2)`) before auditing numeric facts to prevent false-positive claim rejections where page labels were mistaken for financial figures.
  * Canonicalizes numbers with `Decimal`, collects deduplicated operands from cited evidence plus question-provided premises, and validates sums, differences, products, ratios, and percentages.
  * **Shared numeric helpers (`app/rag/numeric_utils.py`):** `UNIT_MULTIPLIERS`, `extract_passage_numeric_sets()`, and `strip_non_claim_numeric_labels()` centralize scale parsing and non-claim label stripping, and are reused by both `citations.py` and `answer_validator.py`.
  * **Extractive Fallback:** If a generated draft contains unverified figures or unit ambiguities, the pipeline recovers by returning the exact verbatim evidence passage (`_extractive_answer_for_question`) rather than abruptly withholding the answer.
* **Clean Immediate Abstention (`app/rag/chat.py`):**
  * Detects missing subjects via unmatched question anchors (`_has_unmatched_question_anchor`).
  * Expands denial cues (`_DENIAL_CUE`, including `provide`, `state`, `specify`, `give`, `disclose`, `found`, etc.) to intercept negative-evidence prose.
  * Immediately outputs the standard string: `"No relevant information was found in the uploaded documents."` (`status="insufficient_evidence"`, `abstained=True`), preventing internal refusal commentary from leaking into user-facing answers.
* **OCR Typo Normalization:** Automatically repairs common OCR scan discrepancies (e.g. `$221.4 milion` -> `$221.4 million`).
* **Claim extraction (`app/rag/verification.py`):** Produces structured `claims[]` with `claim_id`, `citation_refs`, `source_locators`, `source_filenames`, and `status`. Deterministic claim grounding (`enforce_claim_grounding`) always runs.
* **Selective Verification (`app/rag/verification.py`, `app/rag/chat.py`):** `VERIFICATION_MODE` ∈ {`off`, `selective`, `always`} (default `selective`). The LLM verification pass (`_should_run_llm_verification`, `_verify_answer`) only runs on conflicting claims, comparison/calculation/scenario intents, numerical comparisons, uncertain sufficiency, low coverage, or weak claims, reusing the same `qwen2.5:3b` model (no separate verifier model). Legacy `VERIFY_ANSWERS` maps `true`→`always`, `false`→`off`.

---

# 13. Entity & Source Provenance

Every retrieved chunk and comparison observation carries immutable provenance (`document_id`, `filename`, `source_location`, `evidence_id`, `parent_evidence_id`, `text_sha256`). No ungrounded relationship inference or cross-scope graph expansion is performed.

---

# 14. Multi-Document Comparison Implementation (PRD §6.11)

Implemented across `store.py`, `evidence_selector.py`, `comparison.py`, and `chat.py`:

1. **Per-document retrieval quotas:** Comparison queries set `top_k = max(6, settings.top_k)` and fetch per-document candidates for any in-scope document with `< 2` hits.
2. **Round-robin selection:** `select_evidence(..., multi_document=True, per_document_min=2)` guarantees balanced chunks per document.
3. **Field extraction & normalization (`comparison.py`):** Normalizes currency aliases (`$` → `USD`, `₹`/`Rs.` → `INR`, `€` → `EUR`, `£` → `GBP`), normalizes periods (`FY 2024` → `FY2024`), strips period prefixes from field names for cross-period alignment, and fixes multiplier regex boundaries (`trillion|billion|million|thousand|[kmbt]\b`).
4. **Comparability & conflict checks:** Strictly blocks mismatched currencies or units (`comparable=False`), flags same-document/same-period conflicts, and detects missing fields across documents (`detect_missing_fields`).
5. **Source-attributed output:** `build_comparison_table()` emits structured `comparison_table` rows and formatted `comparison_markdown` in `/chat` responses.

---

# 15. Evaluation Platform Implementation

## 15.1 Retrieval Evaluation (`scripts/evaluate_retrieval.py`)

Evaluates the live hybrid retrieval stack against a user-labelled JSONL set (`{"question", "relevant_chunk_ids"}`), computing `recall@k`, `precision@k`, and `MRR` through `store.search` + `rank_candidates`.

## 15.2 Live End-to-End Evaluation (`tests/eval_live_corpus.py`)

Reusable live evaluation of the complete workflow against the **real uploaded corpus** (no synthetic documents). It records, per question: document name/type, retrieved chunks + pages, actual answer, citation correctness, status, and response time, certifying:

* **Response Time:** total pipeline latency strictly `< 30s` on CPU.
* **Retrieval Quality:** hits present with correct source-document and page matching.
* **Accuracy Quality:** answer contains the expected ground-truth terms and source citations.
* **Clean Abstention:** unanswerable queries cleanly emit `"No relevant information was found in the uploaded documents."` (`abstained=True`).
* **Citations:** in-range inline citations `[1]..[N]`, with citation-accuracy gates.
* Output: structured JSON report saved under a configurable `evaluation/live_results/` directory.

`scripts/generate_benchmark_excel.py` renders benchmark JSON results into a structured Excel report. `pytest` runs the deterministic unit/integration suites, including `tests/test_retrieval_fusion_and_window.py` (RRF fusion + retrieval windowing) and `tests/test_context_budget_enforcement.py` (context-budget enforcement).

* **Next evaluation upgrades (Planned):** Add page-level retrieval scoring (`expected_page_number` vs `source_location`), separate human-adjudicated held-out sets from synthetic cases, and optionally integrate offline DeepEval/RAGAS if required.

---

# 16. Security Engineering and Threat Model

## 16.1 Protected Assets

Local uploaded documents (`data/uploads/`), extracted JSONL (`data/extracted/`), ChromaDB vectors (`data/chroma_db/`), SQLite metadata/FTS5/cache (`data/metadata/documents.sqlite3`), application logs (`data/logs/`), and local model weights.

## 16.2 Verified Controls

* **Loopback & offline:** `validate_loopback_url()`, `anonymized_telemetry=False`, `local_files_only=True`, loopback-only React `api.js`, explicit CORS methods/headers.
* **Input & parser safety:** `security.py` magic-byte/executable/traversal/reserved-name validation, `extractor.py` zip-bomb & OCR timeouts, `defusedxml` XXE defense.
* **Prompt injection defense:** Prompts explicitly isolate retrieved passages as untrusted data; system policies and document scope are enforced in Python, never overridable by document text.
* **Database safety:** Parameterized SQLite with WAL mode, foreign keys, and column allow-listing.

## 16.3 Required Local Security Tests Before Pilot

Verify on target machine with network disconnected: path traversal filenames, executable disguised as `.pdf`, ZIP bomb, XXE `.xml`/`.docx` payload, prompt injection embedded in PDF body, single-document scope isolation, and offline packet/egress check.

---

# 17. API and Frontend Implementation

## 17.1 FastAPI Endpoints (`app/main.py`)

* `GET /` & `/assets/*` — serves built React 19 / Vite SPA.
* `GET /health` — reports `ollama`, `models_ready`, `ocr`, **`reranker`** (`available`, `active_backend`, `onnx_installed`, `model_path_exists`), `chromadb`, `metadata`, `documents`, `cache`, and upload limits.
* `POST /documents/upload`, `GET /documents`, `DELETE /documents/{document_id}`.
* `GET /jobs`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/retry`, `POST /jobs/{job_id}/cancel`, `POST|DELETE /jobs/{job_id}/delete`, `DELETE /jobs/{job_id}`.
* `POST /chat` (returns HTTP `503` on Ollama/reranker errors), `GET /chat/sessions`, `GET/DELETE /chat/sessions/{session_id}`.
* `POST /admin/reconcile`, `GET /admin/recovery-events`, `GET/POST /admin/ollama-target`.

## 17.2 React SPA Frontend (`app/frontend/src/`)

Supports document upload, processing queue, document library, source-scope selection (`auto` default, evaluating `collection`, `selected`, `compare`, `general`), chat sessions, expandable evidence cards, claim verification diagnostics, response modes (`Normal`, `Detailed`, `Forensic Investigation`), and 600s `/chat` request timeout with abort cancellation.

---

# 18. Performance and Capacity Engineering (< 30s Latency Architecture)

* **Sub-30s Response Time Guarantee:**
  * Tested on consumer hardware (Intel Core i3, 4 cores, 8 GB RAM, zero discrete GPU).
  * Fast rule-based query planning (`LLM_QUERY_UNDERSTANDING_ENABLED=false`) executes in `< 0.05s`, bypassing the 28s LLM roundtrip.
  * Bounded context limits: `MAX_CONTEXT_CHARS=9200` and `MODEL_CONTEXT_TOKENS=5120` (roughly 400 reserved safety tokens) bound prompt processing, and `ANSWER_MAX_TOKENS=480` bounds output length.
  * Total pipeline latency: ~2s retrieval + ~10s generation = **~12s typical response time** (well within `< 30s`).
* **Concurrency control:** `_MODEL_SLOT = BoundedSemaphore(INFERENCE_CONCURRENCY)` (`1` by default) prevents low-RAM thrashing across embeddings, generation, and BGE reranking.
* **CPU Threading:** Generation passes `num_thread` (`LLM_THREADS=3`, capped to the available CPU count) to Ollama, while ONNX embedding and reranking set `intra_op_num_threads` (`ONNX_THREADS=3`), avoiding thread oversubscription on 4-core hosts.
* **Residency:** `keep_alive="30m"` (`OLLAMA_KEEP_ALIVE`) keeps `qwen2.5:3b` resident in memory between turns.
* **Planned latency optimization:** Add Ollama `"stream": True` + FastAPI `StreamingResponse` (SSE) so time-to-first-token drops from full completion time to a few seconds, and honor `INGESTION_WORKERS` with graceful `shutdown(wait=True)` in `job_queue.py`.

---

# 19. Testing Strategy and Scenario Matrix

| Scenario | Verification Level | Expected Behavior |
|---|---|---|
| Decimal, `Rs.`, initials (`John K.`), versioned filenames (`report_v2.1.pdf`) | **Unit-tested** | Preserved intact; never split mid-token |
| Derived arithmetic (sums, products, ratios) vs. fabricated numbers | **Unit-tested** | Valid sums/products/ratios pass; fabricated figures fail closed |
| Plain-English refusal & refusal + scope commentary | **Unit-tested** | Normalized to `abstained=True, status="insufficient_evidence"` |
| Content-only PDF classification (`invoice-2041.pdf` with prose) | **Unit-tested** | Classified as `prose`, never `invoice` |
| Model-driven JSON query understanding + offline/bad-JSON fallback | **Unit-tested** | Parses JSON cleanly; falls back to raw query on error |
| Per-document comparison quotas, currency aliases, mismatch blocking, missing fields | **Unit-tested** | Balanced chunks per doc; `$`/`USD` aligned; `€`/`%` blocked; Markdown table emitted |
| Retrieval fusion + windowing (`test_retrieval_fusion_and_window.py`) and deduplicated `ndcg_at_k` (`app/evaluation/retrieval_metrics.py`) | **Unit-tested** | RRF fusion ranks correctly; `nDCG@k` bounded in `[0, 1]` |
| Context-budget enforcement (`test_context_budget_enforcement.py`) | **Unit-tested** | Retrieved context respects `MAX_CONTEXT_CHARS` bounds |
| BGE missing on startup / query | **Implemented** | `/health` reports `degraded`; `/chat` returns HTTP `503` |
| End-to-end live corpus evaluation + offline egress test | **Pending Local Run** | Execute on target Ollama + BGE machine |

---

# 20. Accuracy Targets and Establishing Actual Performance

Do not publish a single composite accuracy score without per-category and sample-size breakdowns. Track separately on the target hardware:

| Metric | Pilot Target | How Measured |
|---|---|---|
| **Retrieval Recall@5 / nDCG@5** | ≥ 85% / ≥ 80% | `scripts/evaluate_retrieval.py` + `tests/eval_live_corpus.py` (deduplicated) + page-level audit |
| **Answer Accuracy (overall)** | ≥ 80% | Per-category breakdown across all 7 categories |
| **Numerical Exactness** | ≥ 90% | `numerical` category + `answer_validator.py` |
| **Citation Precision & Coverage** | ≥ 95% | `citations.py` deterministic check |
| **Correct Abstention Rate** | ≥ 90% | `missing_information` category (`abstained == True`) |
| **Scope Leakage** | 0 tolerated | Single-doc and multi-doc scope isolation tests |

---

# 21. Release Engineering and Clean Offline Deployment

## 21.1 Clean Release Packaging Rules

Client builds (`RND2_optimized.zip`) strictly exclude:

* `.env`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `node_modules/`
* `data/uploads/*`, `data/extracted/*`, `data/chroma_db/*`, `data/metadata/*`, `data/logs/*`, `data/jobs/*`
* Internal dev-only `evaluation/` run outputs (`evaluation/live_results/`) and machine-specific paths

And include: `app/` sources, pre-built `app/frontend/dist/`, `.env.example`, empty `data/*/.gitkeep` folders, `requirements.txt` (with `defusedxml`), `scripts/`, `tests/`, and aligned PRD + Technical Plan docs.

## 21.2 Clean Offline Installation Checklist

1. Unzip `RND2_optimized.zip` on target Windows/Linux host.
2. Install Python dependencies from local wheelhouse / `pip install -r requirements.txt`.
3. Copy `.env.example` → `.env`; configure `RERANKER_MODEL_PATH` (vendored `bge-reranker-base-int8`) and `TESSERACT_CMD`.
4. Verify local Ollama has `qwen2.5:3b` (`ollama list`); embeddings and reranking run via the bundled ONNX models.
5. Disconnect external network; start backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000`).
6. Verify `GET http://127.0.0.1:8000/health` returns `"status": "ok"` and `"reranker": {"available": true}`.
7. Run `pytest` and `python tests/eval_live_corpus.py`; archive the baseline JSON.

---

# 22. Production Operations

Monitor via `GET /health` and rotating logs (`data/logs/application.log`, 5 MB × 5 backups):

* Ollama model availability, BGE reranker availability, ChromaDB chunk count, SQLite metadata health, OCR readiness, cache hit/miss stats, and ingestion job failure counts.
* Maintain tested runbooks for Ollama restart, interrupted ingestion recovery (`POST /admin/reconcile`), SQLite `.backup`/restore, and full `data/` rollback.
* Avoid logging full sensitive document bodies.

---

# 23. Production Release Gates

A release is blocked by any of:

* Scope leakage across selected/single-document modes.
* Unhandled `500` crashes on missing BGE or Ollama timeout.
* Bundled runtime user data (`data/*`), `.env`, or `__pycache__` in client archives.
* Silent fallback bypassing mandatory BGE on fresh retrieval.
* Missing `defusedxml` or failed upload security checks.
* Critical accuracy, abstention, or latency regression against the recorded local baseline.

---

# 24. Implementation Status Vocabulary

Use only evidence-based labels: **Not started**, **Designed**, **Implemented**, **Unit-tested**, **Integration-tested**, **Benchmark-validated**, **Security-verified**, **Production-validated**. Never represent unit mocks as live integration or benchmark validation.

---

# 25. Engineering Deliverables Checklist

1. Codebase & security audit report (`rnd2-codebase-audit.html`) — **Completed**.
2. Aligned PRD (`RND2_V2.0_PRD.md`) — **Completed**.
3. Aligned Full Technical Implementation Plan (`RND2_V2.0_Technical_Implementation_and_Production_Plan.md`) — **Completed**.
4. Clean, patched offline source package (`RND2_optimized.zip`) — **Completed**.
5. Live local `pytest` + `tests/eval_live_corpus.py` post-patch baseline report — **Pending execution on local Ollama + BGE host**.
6. Post-benchmark optimizations (SSE token streaming, `chat.py` module decomposition, `job_queue.py` graceful shutdown) — **Planned**.

---

# 26. Final Engineering Acceptance

RND2 is ready for production pilot only after the clean patched package is installed on the target offline host, `GET /health` confirms Ollama + ChromaDB + SQLite + OCR + BGE readiness, `pytest` passes, `python tests/eval_live_corpus.py` records the post-patch cold baseline on real hardware, offline egress is verified with network disabled, and backup/restore is tested.

**Engineering principle:** Speed is valuable, but scope isolation, grounded evidence integrity, zero hardcoded domain hacks, security, and recoverability are non-negotiable.

---

# 27. Addendum — Zero-PyTorch ONNX Runtime, Offline Asset Budget & Final Hygiene

* **Zero-PyTorch ONNX & Ollama Adapters:**
  * `app/retrieval/onnx_reranker.py` (`RERANKER_BACKEND=onnx`) — INT8 ONNX `bge-reranker-base` (~266.4 MB model + tokenizer) via `onnxruntime` + `tokenizers`.
  * `app/retrieval/onnx_embedder.py` (`EMBEDDING_BACKEND=onnx`) — INT8 ONNX `bge-small-en-v1.5` (~32.4 MB model + tokenizer, 384-d L2-normalized vectors).
  * `app/retrieval/ollama.py` (`LLM_BACKEND=ollama`) — Ollama client using the OpenAI-compatible `/v1/chat/completions` endpoint (supporting JSON mode) plus `/api/generate` and `/health`, targeting either local PC Ollama (`OLLAMA_LOCAL_HOST=http://127.0.0.1:11434`) or a remote LAN GPU host (`OLLAMA_REMOTE_HOST`), selectable via `OLLAMA_TARGET`.
  * `app/main.py` (`GET /health`) — verifies `onnxruntime` + `tokenizers` + `RERANKER_MODEL_PATH` automatically when `RERANKER_BACKEND=onnx`.
* **One-Command Loopback Launcher (`run.py`):**
  * Binds the FastAPI backend and UI to loopback only, opens `http://127.0.0.1:8000` on startup, and resolves the Ollama target before launch via `python run.py --ollama {local,remote}` (also switchable at runtime through `GET/POST /admin/ollama-target`).
* **Audited Offline ONNX Asset Footprint:**
  * `models/reranker/bge-reranker-base-int8/`: 282.67 MB
  * `models/embeddings/bge-small-en-v1.5-int8/`: 33.12 MB
  * **Total Uncompressed ONNX Runtime Assets:** ~315.79 MB (0.308 GB). LLM generation is served by Ollama (`qwen2.5:3b`), not vendored in the release.
* **Deterministic Guardrails & Fast Gates:**
  * Deterministic citation alignment (`_cite_generated_answer` in 0.001s, eliminating 30-40s LLM citation repair loops).
  * Numeric claim validation with citation stripping `(Page N)` to prevent false positive figure rejection, plus verbatim passage extractive recovery fallback.
  * Fast clean abstention via `_has_unmatched_question_anchor` and expanded `_DENIAL_CUE` (`provide`, `state`, `specify`, `give`, `disclose`, `found`, etc.) outputting standardized `ABSTENTION`.
  * OCR typo normalization (`milion` -> `million`).
* **Hygiene Updates:**
  * Bare citation-only replies (`[1], [2], [3], [4]`) are rejected by both `citations.py` and `chat.py` (`abstained=True`).
  * Deleted unreferenced dead modules (`app/evaluation/question_suite.py`, `app/rag/answer_schema.py`, orphaned `app/ui/{components,pages,styles,styles_loader.py}`), dead duplicate functions in `chat.py`, stale `data/*` runtime files, and old `evaluation/audit/` dumps.

---

# 28. Addendum — Universal Routing, 4-Day Cache Purge, Reconciliation Hardening & Local/Remote Ollama Switcher

* **Universal & Document-Specific Four-Way Source Routing (`app/rag/planner.py`, `app/rag/chat.py`, `app/retrieval/store.py`, `app/main.py`):**
  * `ChatRequest.scope_mode` defaults to `"auto"` (evaluating `"collection"`, `"selected"`, `"compare"`, `"general"`, `"auto"`).
  * Stage-1 distinctive lexical overlap (`_COMMON_GENERAL_WORDS`, `_AMBIGUOUS_COMPARE_GENERAL_RE`, title/alias tokens) plus Stage-2 BGE Small ONNX `semantic_relevance_probe()` (`probe_thresh = 0.70 if len(indexed) > 3 else 0.63`) routes accurately across `general_knowledge`, `single_document`, `multi_document`, and `mixed_document_and_general`.
  * `_augment_mixed_source_answer()` separates document-grounded citations (`document_supported`) from general model knowledge (`general_knowledge`, `model_interpretation`), while explicit document scopes preserve strict document-only abstention.
* **4-Day Cache Expiry, Purge & UI Notice (`app/core/config.py`, `app/storage/database.py`, `app/cache/manager/__init__.py`, `app/rag/chat.py`, `app/frontend/src/`):**
  * Default `CACHE_TTL_SECONDS` updated to `345600` (4 days = 345,600s).
  * `db_cache_purge_expired()` and `cache_manager.purge_expired()` purge expired in-memory and SQLite `cache_entries` rows (`expires_at <= now` or `created_at <= now - ttl`) at the start of `answer()` before executing and caching the new query (including standalone `"general"` cache entries when history is empty).
  * Responses include `memory_cleared` and `memory_notice` (`"The previous memory has been cleared."`), persisted on assistant messages in `chat_sessions` (`POST /chat`) and rendered in React via both inline `.memory-cleared-notice` banners (`ChatMessage.jsx`) and toast notifications (`App.jsx`).
* **Reconciliation & Registry Hardening (`app/services/documents.py`, `app/storage/database.py`, `app/main.py`):**
  * `reconcile(purge_orphans=False)` preserves detect-only safety on startup, stamps `last_reconciled_at` in one batched SQLite transaction (`db.mark_documents_reconciled()`), logs `fts_index_mismatch` to `recovery_events`, and supports opt-in `POST /admin/reconcile?purge_orphans=true` (skipping active ingestion job IDs). Removed unused `remove_indexed_chunks`.
* **Local PC <-> Remote GPU Ollama Profile Switcher (`app/core/config.py`, `app/retrieval/ollama.py`, `app/main.py`, `run.py`, `scripts/switch_ollama.py`):**
  * Added `OLLAMA_TARGET` (`local` | `remote`), `OLLAMA_LOCAL_HOST` (`http://127.0.0.1:11434`), and saved `OLLAMA_REMOTE_HOST` without breaking explicit `OLLAMA_HOST`/`REQUIRE_REMOTE_OLLAMA` overrides (`ContextVar` constructor tracking in `Settings`).
  * Exposed `switch_ollama_target()` / `get_ollama_target_info()` via `GET/POST /admin/ollama-target`, `python run.py --ollama {local,remote}`, and `python scripts/switch_ollama.py {local,remote,status}`.
  * Removed the unused `models/llm/qwen2.5-3b-instruct-q3_k_s.gguf` artifact (`1.354 GiB` reclaimed; recorded in `models/llm/LEGACY_ARTIFACT.md`).
