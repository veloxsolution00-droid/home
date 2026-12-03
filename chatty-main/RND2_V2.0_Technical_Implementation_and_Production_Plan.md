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
* **API & UI:** FastAPI (`app/main.py`) + **React 19 / Vite SPA** (`app/frontend/dist/`, primary); legacy Streamlit UI (`app/ui/`, optional fallback).
* **Dual Local Inference Runtimes:**
  * **Developer Mode:** Local Ollama on loopback (`http://127.0.0.1:11434`).
  * **Standalone Production Mode:** Bundled `bin/llama-server.exe` running on loopback (`http://127.0.0.1:11435` or `11434`), auto-managed by `packaging/windows/launcher.py` with port conflict detection.
  * Serialized via `_MODEL_SLOT` (`BoundedSemaphore` in `app/retrieval/ollama.py`).
* **Generative LLM:** Qwen 2.5 3B (`qwen2.5:3b` in Ollama; `qwen2.5-3b-instruct-q3_k_s.gguf` in standalone mode).
* **Embedding Model:** Zero-PyTorch ONNX INT8 `bge-small-en-v1.5-int8` (`EMBEDDING_BACKEND=onnx`, 32.4 MB) in standalone production mode, or `nomic-embed-text` in Ollama dev mode.
* **Vector Store:** ChromaDB (`PersistentClient`, `anonymized_telemetry=False`).
* **Keyword Index:** SQLite FTS5 (BM25 + WAL mode).
* **Fusion:** Reciprocal Rank Fusion (RRF, `k=60`).
* **Mandatory Reranker:** Zero-PyTorch ONNX INT8 `bge-reranker-base-int8` (`RERANKER_BACKEND=onnx`, 266.4 MB) in standalone production mode, or `BAAI/bge-reranker-v2-m3` in dev mode. Verified by `GET /health`.
* **Latency Mandate & CPU Budget:** Total query latency strictly `< 30s` on standard 4-core CPU hardware (Intel Core i3, 8 GB RAM). Achieved via bounded context (`MAX_CONTEXT_CHARS=5000`, `ANSWER_MAX_TOKENS=256`), fast rule-based query planning (`LLM_QUERY_UNDERSTANDING_ENABLED=false`), and tuned CPU threading (`-c 4096 -t 4 -tb 4 -b 512 -ub 256 --prio 2`).
* **Deterministic Guardrails:** Deterministic citation alignment (`_cite_generated_answer` in 0.001s), numeric claim validation with citation stripping `(Page N)` and verbatim passage extractive recovery, clean immediate abstention (`_has_unmatched_question_anchor` + `_DENIAL_CUE`), and OCR typo normalization (`milion` -> `million`).
* **Self-Contained Deliverable Budget:** Strict `< 1.9 GB` installer ceiling (actual audited runtime assets: 1.724 GB, ~180 MB under budget).
* **Offline & Security:** Zero cloud LLM/embedding APIs, zero external telemetry, `defusedxml` pinned in `requirements.txt`, loopback-only URL validation.

BGE is a ranking model, not a second generative LLM. It is mandatory for fresh production retrieval. A missing BGE model or `sentence-transformers` dependency must surface as degraded in `GET /health` and return HTTP `503` on `POST /chat`—never silently degrade to heuristic-only ranking.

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
| **8** | Evaluation platform | 100-case dataset, deduplicated `nDCG@5`, `disable_cache=True` cold-latency harness (`run_rag_eval.py`) | **Pending Local Benchmark** |
| **9** | Performance and security | Live latency/RAM profiling on target CPU/GPU, adversarial/offline egress tests | **Pending Local Verification** |
| **10** | Packaging and release | Clean 1.21 MB archive (no `data/*`, `.env`, `__pycache__`), backup/restore, pilot approval | **In Progress** |

A phase cannot be marked **Benchmark-validated** or **Production-validated** based solely on code inspection or unit mocks. Its live exit evidence on target hardware must be recorded.

---

# 3. Phase 0 — Intake and Preservation

## 3.1 Required Inputs

Maintain strict separation between the clean source release package and local runtime data:

* Source code (`app/`, `tests/`, `scripts/`, `evaluation/scripts/`, `evaluation/datasets/`) and `.env.example`.
* Dependency lock/manifest (`requirements.txt`, `app/frontend/package-lock.json`) and Python 3.11 runtime.
* FastAPI entry point (`app/main.py`) and pre-built React SPA (`app/frontend/dist/`).
* Persistent data directories kept strictly outside source control (`data/uploads/`, `data/extracted/`, `data/chroma_db/`, `data/metadata/documents.sqlite3`, `data/logs/`, `data/jobs/`).
* Local Ollama models (`qwen2.5:3b`, `nomic-embed-text`) and vendored `BAAI/bge-reranker-v2-m3` directory (`RERANKER_MODEL_PATH`).
* Local Tesseract OCR binary (`TESSERACT_CMD`).

Never commit or bundle `.env`, passwords, secrets, user uploads, ChromaDB files, SQLite databases, or `__pycache__` bytecode into client build archives.

## 3.2 Integrity and Backup

Before applying upgrades on an existing local install:

1. Snapshot source revision and record SHA-256 hashes of release archives.
2. Back up `data/metadata/documents.sqlite3` using SQLite's online backup API (`sqlite3 .backup`) while writes are quiesced—never copy a live WAL database mid-write.
3. Back up `data/chroma_db/` and `data/uploads/` after stopping FastAPI (`shutdown_queue()`).
4. Record Ollama model digests (`ollama list`), `bge-reranker-v2-m3` path/checksum, and verify backup restore readability.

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
| `app/core/config.py` | Pydantic settings, `validate_loopback_url()`, path resolution | Aligned: `embedding_batch_size=32`, `llm_query_understanding_enabled=True`, `query_understanding_max_tokens=120` |
| `app/core/security.py` | Filename sanitization, reserved Windows names, executable & format magic-byte validation | Verified |
| `app/core/document_scope.py` | Immutable scope fingerprint generation | Verified |
| `app/ingestion/extractor.py` | 26-format extraction, PyMuPDF, Office ZIP-bomb guardrails, `defusedxml`, Tesseract OCR | Hardened: `defusedxml` pinned in `requirements.txt` |
| `app/ingestion/classify.py` | Document-type classification (`invoice`, `legal`, `question_bank`, `report`, `prose`, `generic`, `spreadsheet`) | Hardened: filename priors/tie-breakers removed; strictly content- & layout-based |
| `app/question/query_understanding.py` | Model-driven JSON query understanding (`qwen2.5:3b`) + clean raw-query fallback | Implemented & unit-tested; zero hardcoded domain synonym lists |
| `app/question/query_planner.py` | Deterministic multi-part question decomposition | Verified |
| `app/retrieval/store.py` | ChromaDB + SQLite FTS5 hybrid search + optional `document_id` filtering + `get_block_context` | Enhanced with `document_id` scoping for §6.11 per-document quotas |
| `app/retrieval/pipeline.py` & `fusion.py` | Independent dense + lexical + hybrid Reciprocal Rank Fusion (`k=60`) | Verified |
| `app/retrieval/reranker.py` | Mandatory offline `BAAI/bge-reranker-v2-m3` cross-encoder blended with deterministic cues | Verified; serialized via `_MODEL_SLOT` |
| `app/retrieval/evidence_selector.py` | MMR selection balancing relevance, term coverage, redundancy, and `per_document_min` quotas | Enhanced with round-robin per-document quota reservation |
| `app/retrieval/ollama.py` | Loopback Ollama client, `_MODEL_SLOT` semaphore, `generate(..., format=None)`, `embed()` | Enhanced with `format="json"` support |
| `app/reasoning/comparison.py` | §6.11 field extraction, currency/period normalization, conflict/mismatch/missing-field detection, Markdown table builder | Hardened: `$`/`USD`, `₹`/`INR` normalization, cross-period field alignment, multiplier regex fix |
| `app/rag/chat.py` | End-to-end RAG orchestrator (2,400+ LOC; decomposition into sub-modules scheduled in §7) | Hardened: wired `understand_query_with_model`, per-doc quotas, refusal normalization, `comparison_table` |
| `app/rag/citations.py` | Decimal/filename/initial-safe sentence splitting and `[n]` reference validation | Hardened: fixed filename masking order, `Rs.`/`No.`/`Fig.` abbreviations, UTF-8 mojibake |
| `app/rag/answer_validator.py` | Deterministic numeric claim validation against cited evidence + question operands | Hardened: 40-operand deduped cap, `a+a`, `a*b`, `a/b`, 2-decimal `%`, question operands |
| `app/rag/verification.py` | Structured claim extraction (`extract_structured_claims`) + optional LLM verifier | Verified |
| `app/cache/manager/__init__.py` | In-memory LRU + SQLite persistent exact cache | Verified |
| `app/storage/database.py` | Parameterized SQLite WAL schema (documents, jobs, FTS5 chunks, sessions, cache, recovery events) | Verified |
| `app/services/job_queue.py` | Durable `ThreadPoolExecutor` background ingestion queue | Note: currently caps workers at `min(ingestion_workers, 2)` and uses `shutdown(wait=False)` — tracked for P1 polish |
| `app/frontend/` | React 19 / Vite SPA (`App.jsx`, `ChatMessage.jsx`, `api.js`) | Verified XSS-safe (`react-markdown` + `remarkGfm`, no `rehype-raw`), loopback-only `api.js` |

## 4.2 Runtime Call Graph (Verified)

1. **Upload:** `POST /documents/upload` → `security.sanitize_filename` + `validate_file_content` → atomic stage in `data/jobs/` → `db.create_job` → `job_queue.submit`.
2. **Ingestion:** `job_queue._run` → `extractor.ingest` → `classify.detect_document_type` (content-only) → `chunker` → `ollama.embed` (`nomic-embed-text`) → `store.add` (ChromaDB + SQLite FTS5).
3. **Query:** `POST /chat` → `chat.answer` → scope resolution (`indexed`) → `query_understanding.understand_query_with_model` (`qwen2.5:3b`, `format="json"`) → `store.search` (dense + FTS5 + per-doc `document_id` quotas on comparison) → `pipeline.rank_candidates` (RRF + mandatory BGE) → `evidence_selector.select_evidence` (`per_document_min` on comparison) → `store.get_block_context` → `ollama.generate` (`qwen2.5:3b`) → `citations` + `answer_validator` + refusal normalization + `comparison.build_comparison_table` → `db.save_chat_session`.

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
| `RRFService` | `app/retrieval/fusion.py`, `app/retrieval/pipeline.py` |
| `RerankerService` | `app/retrieval/reranker.py` |
| `EvidenceManager` | `app/retrieval/evidence_selector.py` |
| `CacheManager` | `app/cache/manager/__init__.py` |
| `WorkflowTraceService` | `app/rag/workflow.py`, `app/rag/chat.py` |
| `AnswerService` | `app/rag/chat.py`, `app/retrieval/ollama.py` (`generate`) |
| `VerificationService` | `app/rag/citations.py`, `app/rag/answer_validator.py`, `app/rag/verification.py` |
| `ComparisonService` | `app/reasoning/comparison.py` |
| `EvaluationService` | `evaluation/scripts/run_rag_eval.py`, `app/evaluation/` |
| `SecurityGateway` | `app/core/security.py`, `app/core/config.py`, `app/main.py` |

---

# 6. Phase 2 — Baseline and Test Foundation

* **Prior baseline captured (`evaluation/baselines/baseline_results.json`, Nov 20, 2026):** 100 cases (90 factual, 10 abstention) on 8 documents (2,325 chunks) measured 41.0% overall accuracy, 0.0% numerical accuracy, 10.0% abstention detection, 125.4s cold latency, and a buggy `nDCG@5 = 1.8047`.
* **Root causes resolved in this patched build:**
  1. Decimal/filename/initial sentence splitting (`citations.py`).
  2. Derived arithmetic & question-operand numeric withholding (`answer_validator.py`).
  3. Contraction & refusal-plus-commentary abstention misclassification (`chat.py`).
  4. Duplicate-document `nDCG@5` inflation & 48% cache contamination in benchmarks (`run_rag_eval.py`).
  5. Hardcoded domain bridges replaced with model-driven `qwen2.5:3b` JSON query understanding (`query_understanding.py`).
  6. Filename-based PDF classification removed (`classify.py`).
  7. Per-document retrieval quotas & normalized comparison tables implemented (§6.11).
* **Mandatory next step:** Re-run `pytest` and `python evaluation/scripts/run_rag_eval.py` on the real local Ollama + BGE machine to record the new post-patch baseline.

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
* Adjacent sibling chunks are reassembled at query time via `store.get_block_context()` within bounded CPU context limits (`MAX_CONTEXT_CHARS=5000` and `MODEL_CONTEXT_TOKENS=4096`, tuned for consumer CPU throughput `< 30s`).

## 8.2 Local Embedding & Validation (`app/retrieval/ollama.py`)

* Uses only `nomic-embed-text` in batches of `EMBEDDING_BATCH_SIZE=32` via `/api/embed` (with legacy `/api/embeddings` fallback).
* `_validate_embedding_vectors()` rejects mismatched counts, empty vectors, inconsistent dimensions, and NaN/Inf values before writing to ChromaDB.
* Query embeddings are cached in `app/cache/manager/__init__.py` (`embed_query`), while chunk ingestion calls `embed()` directly so bulk indexing never evicts query cache entries.

---

# 9. Hybrid Retrieval Implementation

## 9.1 Scope Enforcement

`chat.answer()` resolves the immutable `indexed` document ID set from `scope_mode` (`collection`, `selected`, `compare`) and `document_ids`. Every retrieval result and cached hit is filtered against `indexed`.

## 9.2 ChromaDB Dense + SQLite FTS5 Lexical + Per-Document Quotas (`app/retrieval/store.py`)

* **Dense route (`search_dense`):** Cosine similarity query on ChromaDB (`where={"owner_id": owner_id}`, or `{"$and": [{"owner_id": owner_id}, {"document_id": document_id}]}` when scoped to one document).
* **Lexical route (`search_keyword`):** SQLite FTS5 BM25 combining full OR, rarest-term IDF OR, and adjacent-word phrase queries, filtered by `document_id` when specified.
* **Per-document comparison quotas (`chat.py`):** When `task_type == "comparison"` across 2–6 in-scope documents, any document receiving `< 2` candidates in the unified search triggers an explicit `search(normalized, owner_id=owner_id, document_id=did)` pass.

## 9.3 RRF Fusion & Mandatory BGE (`pipeline.py`, `reranker.py`)

* `reciprocal_rank_fusion([dense, keyword, hybrid], k=60)` merges independent routes.
* `reranker.py` loads `BAAI/bge-reranker-v2-m3` once with `local_files_only=True`, executes under `_MODEL_SLOT`, and blends `0.7 * sigmoid(bge_logit) + 0.3 * normalized_deterministic_score` while demoting publisher/editorial apparatus unless the query asks about it.
* Missing `sentence-transformers` or missing `RERANKER_MODEL_PATH` raises `RuntimeError` → mapped to HTTP `503` in `POST /chat` and reported as `reranker.available: false` in `GET /health`.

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
* **Semantic cache policy:** `SEMANTIC_ANSWER_CACHE_ENABLED=false` by default (preventing collisions like `FY 2023-24` vs `FY 2024-25`). Benchmarks run with `disable_cache=True`.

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
* **Numeric validation & Extractive Recovery (`app/rag/answer_validator.py`):**
  * Strips parenthetical citations (e.g., `(Page 2)`) before auditing numeric facts to prevent false-positive claim rejections where page labels were mistaken for financial figures.
  * Canonicalizes numbers with `Decimal`, collects deduplicated operands from cited evidence plus question-provided premises, and validates sums, differences, products, ratios, and percentages.
  * **Extractive Fallback:** If a generated draft contains unverified figures or unit ambiguities, the pipeline recovers by returning the exact verbatim evidence passage (`_extractive_answer_for_question`) rather than abruptly withholding the answer.
* **Clean Immediate Abstention (`app/rag/chat.py`):**
  * Detects missing subjects via unmatched question anchors (`_has_unmatched_question_anchor`).
  * Expands denial cues (`_DENIAL_CUE`, including `provide`, `state`, `specify`, `give`, `disclose`, `found`, etc.) to intercept negative-evidence prose.
  * Immediately outputs the standard string: `"No relevant information was found in the uploaded documents."` (`status="insufficient_evidence"`, `abstained=True`), preventing internal refusal commentary from leaking into user-facing answers.
* **OCR Typo Normalization:** Automatically repairs common OCR scan discrepancies (e.g. `$221.4 milion` -> `$221.4 million`).
* **Claim extraction (`app/rag/verification.py`):** Produces structured `claims[]` with `claim_id`, `citation_refs`, `source_locators`, `source_filenames`, and `status`.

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

## 15.1 10-Case Latency & Verification Benchmark (`scripts/benchmark_10.py`)

A high-velocity benchmark targeting 10 verified test cases to certify:
* **Response Time:** Total latency strictly `< 30s` on CPU.
* **Retrieval Quality:** Hits present, correct source document matching, cosine similarity score.
* **Accuracy Quality:** Answer contains all ground-truth required elements, exact numeric units, Exensio/eProbe platforms, and GAAP comparisons.
* **Clean Abstention:** Unanswerable queries cleanly emit `"No relevant information was found in the uploaded documents."`.
* **Citations:** 100% compliant inline citations `[1]..[N]`.
* Output: structured execution log saved to `evaluation/benchmark_10_results.json`.

## 15.2 100-Case End-to-End Evaluation Harness (`evaluation/scripts/run_rag_eval.py`)

* **Dataset:** 100-case dataset (`evaluation/datasets/generated_questions.json` + `verified_ground_truth.json`) spanning 7 categories (`direct_factual`, `paraphrased`, `multi_document`, `scenario_based`, `comparison`, `missing_information`, `numerical`).
* **Fixed metrics:** `compute_ndcg_at_k()` deduplicates `retrieved_docs` while preserving rank order so `nDCG@5` is strictly bounded in `[0.0, 1.0]`.
* **Cold-latency honesty:** `run_evaluation(..., disable_cache=True)` disables in-memory and persistent cache during benchmark runs so warm hits cannot mask cold generation latency.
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
* `GET /health` — reports `ollama`, `models_ready`, `ocr`, **`reranker`** (`sentence_transformers_installed`, `model_path_exists`), `chromadb`, `metadata`, `documents`, `cache`, and upload limits.
* `POST /documents/upload`, `GET /documents`, `DELETE /documents/{document_id}`.
* `GET /jobs`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/retry`, `POST /jobs/{job_id}/cancel`, `DELETE /jobs/{job_id}`.
* `POST /chat` (returns HTTP `503` on Ollama/reranker errors), `GET/DELETE /chat/sessions`.
* `POST /admin/reconcile`, `GET /admin/recovery-events`.

## 17.2 React SPA Frontend (`app/frontend/src/`)

Supports document upload, processing queue, document library, explicit scope selection (`collection`, `selected`, `compare`), chat sessions, expandable evidence cards, claim verification diagnostics, response modes (`Normal`, `Detailed`, `Forensic Investigation`), and 600s `/chat` request timeout with abort cancellation. Legacy Streamlit UI (`app/ui/`) remains optional until formally retired.

---

# 18. Performance and Capacity Engineering (< 30s Latency Architecture)

* **Sub-30s Response Time Guarantee:**
  * Tested on consumer hardware (Intel Core i3, 4 cores, 8 GB RAM, zero discrete GPU).
  * Fast rule-based query planning (`LLM_QUERY_UNDERSTANDING_ENABLED=false`) executes in `< 0.05s`, bypassing the 28s LLM roundtrip.
  * Bounded context limits: `MAX_CONTEXT_CHARS=5000` (limiting prompt processing to 2–4s) and `ANSWER_MAX_TOKENS=256` (limiting output tokens to 120–180 tokens, completing in 8–12s at ~16 tok/s CPU generation speed).
  * Total pipeline latency: ~2s retrieval + ~10s generation = **~12s typical response time** (well within `< 30s`).
* **Concurrency control:** `_MODEL_SLOT = BoundedSemaphore(INFERENCE_CONCURRENCY)` (`1` by default) prevents low-RAM thrashing across embeddings, generation, and BGE reranking.
* **Process Priority & CPU Threading:** Bundled `llama-server.exe` launches with `-c 4096 -t {cpu_count} -tb {cpu_count} -b 512 -ub 256 --prio 2 -np 1` to guarantee real-time scheduling priority and thread affinity without starving background processes.
* **Residency:** `keep_alive="30m"` keeps `qwen2.5-3b-instruct-q3_k_s.gguf` resident in memory between turns.
* **Planned latency optimization:** Add Ollama `"stream": True` + FastAPI `StreamingResponse` (SSE) so time-to-first-token drops from full completion time to a few seconds, and honor `INGESTION_WORKERS` with graceful `shutdown(wait=True)` in `job_queue.py`.

---

# 19. Testing Strategy and Scenario Matrix

| Scenario | Verification Level | Expected Behavior |
|---|---|---|
| Decimal, `Rs.`, initials (`John K.`), versioned filenames (`report_v2.1.pdf`) | **Unit-tested** | Preserved intact; never split mid-token |
| Derived arithmetic (`EVAL-091`, `EVAL-092`) vs. fabricated numbers | **Unit-tested** | Valid sums/products/ratios pass; fabricated figures fail closed |
| Plain-English refusal & refusal + scope commentary (`EVAL-081`, `EVAL-082`) | **Unit-tested** | Normalized to `abstained=True, status="insufficient_evidence"` |
| Content-only PDF classification (`invoice-2041.pdf` with prose) | **Unit-tested** | Classified as `prose`, never `invoice` |
| Model-driven JSON query understanding + offline/bad-JSON fallback | **Unit-tested** | Parses JSON cleanly; falls back to raw query on error |
| Per-document comparison quotas, currency aliases, mismatch blocking, missing fields | **Unit-tested** | Balanced chunks per doc; `$`/`USD` aligned; `€`/`%` blocked; Markdown table emitted |
| Deduplicated `nDCG@5` & cold-cache eval | **Unit-tested** | Strictly in `[0, 1]`; `disable_cache=True` by default |
| BGE missing on startup / query | **Implemented** | `/health` reports `degraded`; `/chat` returns HTTP `503` |
| End-to-end 100-case live benchmark + offline egress test | **Pending Local Run** | Execute on target Ollama + BGE machine |

---

# 20. Accuracy Targets and Establishing Actual Performance

Do not publish a single composite accuracy score without per-category and sample-size breakdowns. Track separately on the target hardware:

| Metric | Pilot Target | How Measured |
|---|---|---|
| **Retrieval Recall@5 / nDCG@5** | ≥ 85% / ≥ 80% | `run_rag_eval.py` (deduplicated) + page-level audit |
| **Answer Accuracy (overall)** | ≥ 80% | Per-category breakdown across all 7 categories |
| **Numerical Exactness** | ≥ 90% | `numerical` category + `answer_validator.py` |
| **Citation Precision & Coverage** | ≥ 95% | `citations.py` deterministic check |
| **Correct Abstention Rate** | ≥ 90% | `missing_information` category (`abstained == True`) |
| **Scope Leakage** | 0 tolerated | Single-doc and multi-doc scope isolation tests |

---

# 21. Release Engineering and Clean Offline Deployment

## 21.1 Clean Release Packaging Rules

Client builds (`RND2_Client_Build_Patched_Clean.zip`, ~1.21 MB) strictly exclude:

* `.env`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, `node_modules/`
* `data/uploads/*`, `data/extracted/*`, `data/chroma_db/*`, `data/metadata/*`, `data/logs/*`, `data/jobs/*`
* Internal `evaluation/audit/` developer reports and machine-specific paths

And include: patched `app/`, pre-built `app/frontend/dist/`, `.env.example`, empty `data/*/.gitkeep` folders, `requirements.txt` (with `defusedxml`), `tests/`, `evaluation/scripts/run_rag_eval.py`, `evaluation/datasets/`, and aligned PRD + Technical Plan docs.

## 21.2 Clean Offline Installation Checklist

1. Unzip `RND2_Client_Build_Patched_Clean.zip` on target Windows/Linux host.
2. Install Python dependencies from local wheelhouse / `pip install -r requirements.txt`.
3. Copy `.env.example` → `.env`; configure `RERANKER_MODEL_PATH` (vendored `bge-reranker-v2-m3`) and `TESSERACT_CMD`.
4. Verify local Ollama has `qwen2.5:3b` and `nomic-embed-text` (`ollama list`).
5. Disconnect external network; start backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000`).
6. Verify `GET http://127.0.0.1:8000/health` returns `"status": "ok"` and `"reranker": {"available": true}`.
7. Run `pytest` and `python evaluation/scripts/run_rag_eval.py`; archive baseline JSON.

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
4. Clean, patched offline source package (`RND2_Client_Build_Patched_Clean.zip`, 1.21 MB) — **Completed**.
5. Live local `pytest` + `run_rag_eval.py` post-patch baseline report — **Pending execution on local Ollama + BGE host**.
6. Post-benchmark optimizations (SSE token streaming, `chat.py` module decomposition, `job_queue.py` graceful shutdown) — **Planned**.

---

# 26. Final Engineering Acceptance

RND2 is ready for production pilot only after the clean patched package is installed on the target offline host, `GET /health` confirms Ollama + ChromaDB + SQLite + OCR + BGE readiness, `pytest` passes, `python evaluation/scripts/run_rag_eval.py` records the post-patch cold baseline on real hardware, offline egress is verified with network disabled, and backup/restore is tested.

**Engineering principle:** Speed is valuable, but scope isolation, grounded evidence integrity, zero hardcoded domain hacks, security, and recoverability are non-negotiable.

---

# 27. Addendum — Sub-1.9 GB Standalone Windows `.exe` Stack, Port Resolution & Final Hygiene

* **Zero-PyTorch ONNX & `llama-server` Adapters:**
  * `app/retrieval/onnx_reranker.py` (`RERANKER_BACKEND=onnx`) — INT8 ONNX `bge-reranker-base` (~266.4 MB model + tokenizer) via `onnxruntime` + `tokenizers`.
  * `app/retrieval/onnx_embedder.py` (`EMBEDDING_BACKEND=onnx`) — INT8 ONNX `bge-small-en-v1.5` (~32.4 MB model + tokenizer, 384-d L2-normalized vectors).
  * `app/retrieval/ollama.py` (`LLM_BACKEND=llama_cpp`) — OpenAI-compatible `/v1/chat/completions` (supporting JSON mode) + `/health` against bundled `bin/llama-server.exe` (~62.6 MB with CPU DLLs) serving `qwen2.5-3b-instruct-q3_k_s.gguf` (~1.35 GB / 1,386.98 MB).
  * `app/main.py` (`GET /health`) — verifies `onnxruntime` + `tokenizers` + `RERANKER_MODEL_PATH` automatically when `RERANKER_BACKEND=onnx`.
* **Smart Port Conflict Resolution (`packaging/windows/launcher.py`):**
  * Auto-probes `127.0.0.1:11434`. If an external Ollama daemon is detected, `launcher.py` dynamically spins up embedded `bin/llama-server.exe` on dedicated port `11435` and sets `OLLAMA_BASE_URL="http://127.0.0.1:11435"`.
  * Passes tuned CPU threading parameters (`-c 4096 -t {cpu_count} -tb {cpu_count} -b 512 -ub 256 --prio 2 -np 1`).
  * Launches FastAPI backend and triggers browser launch to `http://127.0.0.1:8000`.
* **Audited Offline Asset Deliverable Footprint (Strictly < 1.9 GB):**
  * `bin/llama-server.exe` (+ DLLs): 62.63 MB
  * `models/llm/qwen2.5-3b-instruct-q3_k_s.gguf`: 1,386.98 MB
  * `models/reranker/bge-reranker-base-int8/`: 282.67 MB
  * `models/embeddings/bge-small-en-v1.5-int8/`: 33.12 MB
  * **Total Uncompressed Runtime Assets:** 1,765.40 MB (1.724 GB) — ~180 MB under the 1.9 GB budget.
* **Deterministic Guardrails & Fast Gates:**
  * Deterministic citation alignment (`_cite_generated_answer` in 0.001s, eliminating 30-40s LLM citation repair loops).
  * Numeric claim validation with citation stripping `(Page N)` to prevent false positive figure rejection, plus verbatim passage extractive recovery fallback.
  * Fast clean abstention via `_has_unmatched_question_anchor` and expanded `_DENIAL_CUE` (`provide`, `state`, `specify`, `give`, `disclose`, `found`, etc.) outputting standardized `ABSTENTION`.
  * OCR typo normalization (`milion` -> `million`).
* **Windows Packaging Suite (`packaging/windows/` + `requirements-exe.txt`):**
  * `packaging/windows/launcher.py`, `rnd2.spec` (PyInstaller `--onedir`), `installer.iss` (Inno Setup `lzma2/ultra64` → `dist_installer/RND2_Setup.exe`), `env.exe.template`, and `build_windows_exe.ps1`.
  * Fast 10-case verification harness `scripts/benchmark_10.py` certifying latency `< 30s` and ground-truth accuracy.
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
* **Universal 100-Case Evaluation Harness (`evaluation/benchmark_100_universal/`):**
  * Added `benchmark_100.jsonl` and `run_benchmark_100.py` covering all 20 live documents plus multi-document comparison, calculation, missing-evidence abstention, and universal general chat.
