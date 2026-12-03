# RND2 V2.0 — Product Requirements Document (PRD)

**Document version:** 2.1 (Aligned to Live Verified Build)

**Status:** Reflects current offline implementation, 287 passing unit tests, live 10-case & 40-case verified benchmarks, deterministic citation re-alignment, and multi-sheet Excel reporting.

**Product:** RND2 — Universal Offline Document Intelligence Platform

**Deployment:** Fully offline, local loopback (`127.0.0.1`)

**Primary language:** Python 3.11 + React 19 / Vite

**Backend:** FastAPI (`app/main.py`)

**Frontend:** React 19 + Vite SPA (`app/frontend/`, primary); legacy Streamlit UI (`app/ui/`, optional)

**Generative model:** Qwen 2.5 3B (local Ollama `qwen2.5:3b` in dev; bundled `bin/llama-server.exe` with `qwen2.5-3b-instruct-q3_k_s.gguf` in standalone mode, `n_ctx=4096`)

**Embedding model:** Zero-PyTorch ONNX INT8 `bge-small-en-v1.5` (`EMBEDDING_BACKEND=onnx`, primary) or `nomic-embed-text` through local Ollama

**Vector store:** ChromaDB (`PersistentClient`, telemetry disabled)

**Keyword index:** SQLite FTS5 (BM25 + WAL mode)

**Fusion:** Reciprocal Rank Fusion (RRF, `k=60`)

**Mandatory reranker:** Zero-PyTorch ONNX INT8 `bge-reranker-base` (`RERANKER_BACKEND=onnx`, primary) or `BAAI/bge-reranker-v2-m3` (`sentence-transformers`, dev)

**Workflow orchestration:** Modular Python RAG pipeline with dual-mode query understanding (fast rule-based planner for CPU < 30s latency, or model-driven JSON via `app/question/query_understanding.py`), structured execution tracing (`app/rag/workflow.py`), and deterministic citation re-alignment (`app/rag/citations.py`)

## 1. Executive Summary

RND2 is a universal, fully offline, evidence-driven document intelligence platform for ingesting, searching, comparing, and reasoning over local documents and collections without any external network calls.

Users can ask factual, descriptive, analytical, numerical, comparative, multi-part, cross-period, follow-up, and missing-information questions in natural language. Every answer is grounded strictly in retrieved source passages from the uploaded documents, preserves document scope, and exposes traceable inline citations (`[1]`, `[2]`).

The implemented platform combines:

* Multi-format document ingestion with content- and layout-only classification (never filename-based).

* Structure-aware extraction, OCR (local Tesseract), and chunking with parent-block context.

* Model-driven, domain-agnostic JSON query understanding via `qwen2.5:3b` before retrieval.

* Hybrid retrieval across ChromaDB dense vectors and SQLite FTS5 BM25 keyword search.

* Reciprocal Rank Fusion (RRF) and mandatory offline `BAAI/bge-reranker-v2-m3` cross-encoder reranking.

* Guaranteed per-document retrieval quotas and normalized source-attributed comparison tables for multi-document analysis.

* Document scope isolation with generic filename stem protection (`_GENERIC_TITLE_WORDS`), preventing questions naming common nouns like "document" or "report" from falsely isolating generic filenames.

* Multi-layer exact caching with corpus- and config-version invalidation, plus explicit cache purging utilities (`db_cache_clear`).

* Deterministic citation alignment and bidirectional citation re-alignment (`realign_numeric_citations`) resolving small-model passage misattributions without false-positive claim withholding.

* Fail-closed numeric claim verification (`validate_numeric_claims`) with derived arithmetic support, percentage normalization, diagnostic `found_in_passages` tracking, and plain-English refusal/abstention normalization.

* Expanded 4096-token model context window (`MODEL_CONTEXT_TOKENS=4096`), eliminating context overflow on long evidence sets.

* Multi-tier offline evaluation harness: 100-case automated test suite (`evaluation/scripts/run_rag_eval.py`), fast 10-case verification benchmark (`scripts/benchmark_10.py`), 40-case comprehensive benchmark (`scripts/benchmark_40.py`), and automated 7-tab Excel evaluation reporting (`scripts/generate_benchmark_excel.py`).

* Defense-in-depth local security (loopback-only enforcement, upload magic-byte & zip-bomb checks, `defusedxml` XXE protection, parameterized SQLite).

## 2. Vision, Goals, and Non-Goals

### 2.1 Vision

Provide a domain-agnostic, offline document intelligence engine that understands arbitrary user queries using the local LLM, retrieves balanced evidence strictly from in-scope documents, validates citations and numbers deterministically, and abstains cleanly when evidence is absent.

### 2.2 Product Goals

1. Support 26 common document, tabular, structured, image, and email formats offline.

2. Classify document types strictly from extracted text and layout—never by filename.

3. Understand user queries dynamically via rule-based planning (default fast path) or `qwen2.5:3b` JSON analysis (deep path) with zero hardcoded domain synonym lists.

4. Retrieve relevant evidence using ChromaDB + SQLite FTS5, fused via RRF and reranked by mandatory BGE cross-encoder (pure ONNX INT8).

5. Guarantee balanced per-document evidence coverage on multi-document comparison queries.

6. Verify citations, numbers, derived arithmetic, and abstentions deterministically without expensive multi-turn LLM regeneration loops, including bidirectional citation re-alignment (`realign_numeric_citations`) to automatically correct small-model passage misattributions.

7. Operate 100% offline on `127.0.0.1` with zero runtime downloads, zero external telemetry, and automated port conflict resolution (ports `11434` / `11435`).

8. Maintain reproducible, cache-free offline benchmarks (100-case automated test suite, 10-case fast benchmark, 40-case comprehensive benchmark) with automated multi-sheet Excel evaluation reporting.

9. Guarantee sub-30-second total query response times on modest consumer CPU hardware (Intel Core i3, 4 physical cores, 8 GB RAM).

10. Package the entire offline deliverable strictly under a 1.9 GB installer ceiling (achieving ~1.724 GB uncompressed assets).

11. Support a full 4096-token model context window (`MODEL_CONTEXT_TOKENS=4096`, `n_ctx=4096`) to eliminate context truncation errors on dense multi-passage evidence sets.

### 2.3 Non-Goals

* Replacing professional legal, medical, financial, or regulatory judgement.

* Uploading user documents or telemetry to any external cloud service.

* Relying on hardcoded domain-specific keyword or synonym hacks to simulate understanding.

* Treating uncalibrated LLM confidence or unit-test pass rates as proof of end-to-end accuracy.

## 3. Users and Use Cases

Target users include corporate investigation teams, auditors, financial analysts, legal/compliance teams, engineers, researchers, and operations teams working with sensitive local files.

Representative use cases:

* Query a single selected document (`scope_mode="selected"`).

* Compare two or more explicitly selected reports or contracts (`scope_mode="compare"`), with guaranteed per-document retrieval and normalized comparison tables.

* Search across an entire local collection (`scope_mode="collection"`).

* Compare financial or operational figures across reporting periods with automatic unit/currency mismatch blocking.

* Ask multi-turn follow-up questions with automatic standalone query resolution.

* Inspect retrieved evidence passages, structured claims, and query-understanding diagnostics in the UI.

## 4. Supported Domains and Document Formats

### 4.1 Domain-Agnostic Operation

RND2 is domain-agnostic across finance, legal, healthcare, education, engineering, operations, compliance, HR, logistics, IT, and general literature. Query understanding (`app/question/query_understanding.py`) relies on `qwen2.5:3b` JSON analysis rather than hardcoded domain word lists.

### 4.2 Supported Formats (`app/ingestion/extractor.py`)

| Format Category | Implemented Extensions (`SUPPORTED`) | 
| ----- | ----- | 
| **PDF** | `.pdf` (text layer via PyMuPDF + scanned/visual fallback via local Tesseract OCR) | 
| **Word & OpenDocument** | `.docx`, `.odt` | 
| **Spreadsheets & Tabular** | `.xlsx`, `.xlsm`, `.ods`, `.csv` | 
| **Presentations** | `.pptx` | 
| **Structured & Markup** | `.xml`, `.json`, `.yaml`, `.yml`, `.html`, `.htm` | 
| **Text, Logs & Email** | `.txt`, `.md`, `.rtf`, `.log`, `.eml` | 
| **Images (Local OCR)** | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tiff`, `.tif` | 

Legacy binary formats (`.doc`, `.xls`, `.ppt`, `.epub`, `.odp`) are not directly parsed and require offline conversion to modern formats prior to upload. Unsupported, malformed, or executable-disguised uploads are rejected with explicit HTTP `415` / `413` responses.

## 5. Core Analysis Modes and Scope Isolation

RND2 enforces three explicit scope modes server-side in `app/rag/chat.py` and `app/core/document_scope.py`:

* **Single-document mode:** `scope_mode="selected"` with one `document_id`. All retrieval, retries, reranking, sibling expansion, and cache keys remain strictly within that document.

* **Multi-document / Comparison mode:** `scope_mode="selected"` or `scope_mode="compare"` with multiple `document_ids`. Retrieval enforces per-document quotas and never pulls unselected files.

* **Collection-wide mode:** `scope_mode="collection"` across all indexed documents owned by `LOCAL_OWNER_ID`.

Scope invariants:

* Scope is resolved and enforced in backend services (`indexed` set filtering + `document_id` query scoping), never by prompt alone.

* Cache fingerprints (`scope_fingerprint`, `corpus_fingerprint`) include active document IDs, content hashes/versions, and retrieval configuration.

* Changing selected documents produces a new scope fingerprint.

* **Generic document title safeguard:** `_named_document_scope()` filters out generic filename stems (`_GENERIC_TITLE_WORDS`: "document", "documents", "report", "reports", "scan", "paper", "chapter", etc.) so that general questions like "What does the document say?" or "Summarise the report" never falsely isolate generic filenames like `document.pdf` or `report.pdf`.

## 6. Product Requirements (Implemented Behavior)

### 6.1 Ingestion, Registry, and Content-Only Classification

* Uploads are staged atomically under `data/jobs/`, validated via `app/core/security.py`, persisted in SQLite (`data/metadata/documents.sqlite3`, WAL mode), and processed asynchronously by `app/services/job_queue.py`.

* **Content-only classification (`app/ingestion/classify.py`):** PDFs and text documents are classified (`invoice`, `legal`, `question_bank`, `report`, `prose`, `generic`) strictly from extracted text patterns, currency/tabular ratios, and sentence structure—**never by filename**. Native spreadsheet containers (`.xlsx`, `.xlsm`, `.ods`, `.csv`) map directly to `spreadsheet`.

### 6.2 Extraction and Structure Preservation

* Preserves PDF page references, DOCX paragraphs/tables, spreadsheet sheets/headers/batched rows, PPTX slide order, XML/JSON text paths, and OCR source unit annotations.

* Enforces configurable guardrails: `MAX_FILE_MB`, `MAX_BATCH_MB`, `MAX_PDF_PAGES`, `MAX_IMAGE_PIXELS`, `OCR_TIMEOUT_SECONDS`, and archive decompression limits (`MAX_ARCHIVE_UNCOMPRESSED_MB`, `MAX_ARCHIVE_COMPRESSION_RATIO`, `MAX_ARCHIVE_ENTRIES`).

### 6.3 Chunking and Context Management

* Structure-aware chunking (`CHUNK_SIZE=1200`, `CHUNK_OVERLAP=180` characters) preserves document ID, filename, `source_location`, `block_index`, and `chunk_ordinal`.

* Bounded adjacent-chunk context expansion (`get_block_context`) prevents splitting tables or paragraphs at chunk boundaries while respecting `MAX_CONTEXT_CHARS` and `MODEL_CONTEXT_TOKENS`.

### 6.4 End-to-End Hybrid Retrieval Pipeline

The implemented retrieval flow runs in fixed order:

1. **Model-driven query understanding (`qwen2.5:3b`, `format="json"`, `num_predict=120`)** → extracts `standalone_query`, `intent`, `search_queries`, and `target_entities` (with clean raw-query fallback if Ollama is unavailable or returns non-JSON).

2. **Hybrid retrieval** → ChromaDB dense cosine search (`nomic-embed-text`) + SQLite FTS5 BM25 keyword search (full OR, rare-term, and phrase routes) across `search_queries`, plus per-document retrieval (`document_id=...`) for multi-document comparisons.

3. **Reciprocal Rank Fusion (RRF, `k=60`)** → fuses dense, keyword, and hybrid ranks.

4. **Mandatory BGE cross-encoder (`BAAI/bge-reranker-v2-m3`, `local_files_only=True`)** → rescores top candidates (blended `0.7` BGE + `0.3` deterministic cues). Missing model or dependency fails loudly (`GET /health` reports degraded; `POST /chat` returns HTTP `503`) rather than silently degrading.

5. **Evidence selection (`app/retrieval/evidence_selector.py`)** → balances relevance, query-term coverage, redundancy penalty, and guaranteed `per_document_min` quotas on comparison queries.

### 6.5 Multi-Layer Caching

Implemented in `app/cache/manager/__init__.py` with SQLite persistence:

* Exact-match **embedding cache**, **retrieval-result cache**, and **validated-answer cache** keyed by owner, corpus version, config fingerprint, normalized query, and question type.

* `SEMANTIC_ANSWER_CACHE_ENABLED=false` by default to prevent false reuse across subtly different questions.

* `evaluation/scripts/run_rag_eval.py` defaults to `disable_cache=True` so benchmark runs measure true cold performance.

* **Explicit cache purging:** Complete in-memory (`clear()`) and SQLite cache clearing (`db_cache_clear()`) APIs allow deterministic test and benchmark resets without database re-initialization.

### 6.6 Grounded Generation, Deterministic Verification, and Latency Optimization

* **Grounded generation:** `qwen2.5:3b` receives only the numbered retrieved passages `[1]..[N]` and must cite them inline. Rule 12 strictly instructs the model to return `"No relevant information was found in the uploaded documents."` when evidence is missing.

* **Deterministic Citation Alignment (`_cite_generated_answer`):** If a generated draft omits citation brackets but matches evidence sentences, citations are aligned deterministically in `0.001s` against retrieved passages. This completely eliminates expensive secondary LLM citation-repair passes (saving 30–40s on CPU).

* **Deterministic Citation Re-Alignment (`realign_numeric_citations` in `app/rag/citations.py`):** Small local LLMs (`qwen2.5:3b`) frequently extract correct numerical data from retrieved evidence but misattribute the citation marker (e.g. citing `[4]` when the figure appeared in passage `[1]`, or citing the last passage index). The pipeline runs bidirectional citation re-alignment during draft refinement (`_refine_generated_draft`) and as an active recovery step before validation in `_answer_one()`. It scans substantive numbers in each sentence, searches candidate retrieved passages with number matching and lexical term overlap, and deterministically re-aligns the citation to the exact evidence passage (`[1]`) that truthfully grounds the claim.

* **Fail-Closed Numeric Claim Validation & Diagnostic Recovery (`app/rag/answer_validator.py`):**
  * Strips parenthetical citations (e.g. `(Page 2)`, `(p. 5)`) so page numbers are not mistakenly treated as unsupported financial figures.
  * Canonicalizes numbers, decimals, percentages, commas, and currencies; normalizes `%` and `percent` syntax.
  * Verifies numeric values and table units against cited passages and question-supplied premises.
  * Verifies derived arithmetic (sums, differences, margins, product ratios, growth percentages) when arithmetic is requested.
  * Rich diagnostic reporting: when a number is missing from cited passages, scans other evidence passages and reports `"found_in_passages": [p_idx, ...]`.
  * Verbatim recovery & controlled withholding: if an ambiguity is detected, attempts verbatim passage extraction (`_extractive_answer_for_question`), and only withholds the answer if the figure is completely unverified across all evidence.

* **Clean Immediate Abstention (`app/rag/chat.py`):** Unmatched question anchor detection (`_has_unmatched_question_anchor`) paired with expanded refusal cues (`_DENIAL_CUE`, including `provide`, `state`, `specify`, `give`, `disclose`) intercepts model denial drafts and immediately returns `ABSTENTION` (`"No relevant information was found in the uploaded documents."`, `status="insufficient_evidence"`, `abstained=True`), preventing internal refusal boilerplate leaks.

* **Expanded Context Budget:** Configured with `MODEL_CONTEXT_TOKENS=4096` and `n_ctx=4096` in `llama-server.exe`, eliminating context-length overflow errors (`400 Bad Request: request exceeds n_ctx`) on large evidence contexts.

* **OCR Typo Normalization:** Automatically normalizes common OCR scanning discrepancies (such as `milion` -> `million`) in financial and numeric statements.

* **Optional LLM verification:** `VERIFY_ANSWERS=false` by default to avoid doubling 3B CPU latency; programmatic claim extraction (`extract_structured_claims`) runs on every answer.

### 6.7 Multi-Document Comparison (PRD §6.11)

Implemented across `app/retrieval/store.py`, `app/retrieval/evidence_selector.py`, `app/reasoning/comparison.py`, and `app/rag/chat.py`:

* Comparison queries raise `top_k` to `max(6, settings.top_k)`, run per-document retrieval for any in-scope document with `< 2` candidates, and enforce `per_document_min` round-robin selection.

* `comparison.py` normalizes currency aliases (`$`/`USD`, `₹`/`Rs.`/`INR`, `€`/`EUR`, `£`/`GBP`), reporting periods (`FY 2024` → `FY2024`), and strips period prefixes from field names for cross-period alignment.

* Strictly blocks incomparable currency or unit pairs (`comparable=False`), flags same-document/same-period conflicts, detects missing fields across selected documents (`detect_missing_fields`), and outputs source-attributed `comparison_table` rows and `comparison_markdown` in `/chat` responses.

## 7. Fixed Technology and Model Constraints

| Layer | Implemented Technology | 
| ----- | ----- | 
| **Language** | Python 3.11 + JavaScript/React 19 | 
| **API** | FastAPI + Uvicorn (bound to `127.0.0.1`) | 
| **Primary UI** | React 19 + Vite SPA (`app/frontend/`, served at `/`) | 
| **Legacy UI (Optional)** | Streamlit (`app/ui/streamlit_app.py`) | 
| **Local inference runtime** | Ollama (dev default) or bundled `llama-server.exe` (`LLM_BACKEND=llama_cpp`, `<1.9 GB` `.exe` mode), serialized via `_MODEL_SLOT` | 
| **Only generative LLM** | `qwen2.5:3b` (used for both JSON query understanding and grounded answer generation) | 
| **Embedding model** | `nomic-embed-text` (Ollama mode) or INT8 ONNX `bge-small-en-v1.5` (`EMBEDDING_BACKEND=onnx`, `app/retrieval/onnx_embedder.py`) | 
| **Vector database** | ChromaDB (`PersistentClient`, `anonymized_telemetry=False`) | 
| **Keyword retrieval** | SQLite FTS5 | 
| **Fusion** | Reciprocal Rank Fusion (`k=60`) | 
| **Mandatory reranker** | `BAAI/bge-reranker-v2-m3` (`sentence-transformers`, dev) or INT8 ONNX `bge-reranker-base` (`RERANKER_BACKEND=onnx`, `app/retrieval/onnx_reranker.py`, zero PyTorch) | 
| **Metadata & cache** | SQLite3 (WAL mode, foreign keys, 30s `busy_timeout`) | 
| **XML safety** | `defusedxml` (pinned in `requirements.txt`) | 

*Note on workflow orchestration:* The current build uses a lightweight, dependency-free Python pipeline with `WorkflowExecutionTrace` (`app/rag/workflow.py`) rather than LangGraph/LangChain, minimizing offline footprint and CPU overhead. Adopting a thin `LangGraph` `StateGraph` wrapper remains an optional future step if cyclic multi-agent workflows or human-in-the-loop pause/resume are added.

## 8. Evaluation Requirements

* **Offline evaluation harness (`evaluation/scripts/run_rag_eval.py`):** Runs against the 100-case dataset (`evaluation/datasets/generated_questions.json` & `verified_ground_truth.json`), computes deduplicated `nDCG@5` (strictly bounded in `[0, 1]`), `P@K`, `R@K`, `MRR`, answer accuracy, completeness, citation accuracy, abstention rate, and cold latency (`disable_cache=True` by default).

* **Fast 10-Case Verification Benchmark (`scripts/benchmark_10.py`):** Verifies 10 core ground-truth scenarios (executive officers, acquisitions, numerical revenue figures, platform names, gross margins, and precision unanswerables), reporting retrieval hit rate (100%), accuracy rate, citation compliance (100%), and latency.

* **Comprehensive 40-Question Benchmark Suite (`scripts/benchmark_40.py`):** Evaluates 40 verified cases across 4 distinct functional batches:
  * **Batch 1 (Financial & Corporate Extractions):** Annual report facts, executive officers, yearend backlog, analytics portions, comparisons, and negative controls.
  * **Batch 2 (Invoices, Literature & Structured Extensions):** Seller entities, GST registration numbers, HSN codes, Carfax estate locations, Demeter arrival details, tax rate comparisons, and missing passport number abstentions.
  * **Batch 3 (Complex Numerical Scenarios & Calculations):** Gross settlement charges, pre-tax sales values, Maharashtra tax breakdowns, Whitby arrival narratives, warranty support durations, and promotional discount code abstentions.
  * **Batch 4 (Multi-Hop Cross-Period Comparisons & Negative Constraints):** Year-over-year revenue differences, backlog growth calculations, EPS differences, and corporate secretary severance abstentions.

* **Automated Multi-Sheet Excel Evaluation Reporting (`scripts/generate_benchmark_excel.py`):** Generates publication-ready `RAG_Benchmark_40_Questions_Evaluation_Report.xlsx` with 7 styled sheets:
  1. *Executive Summary*: High-level metrics, overall hit rate, citation compliance, accuracy, and batch breakdowns.
  2. *Master Table*: All 40 test cases with questions, expected answers, actual answers, citations, and evaluation status.
  3. *Batch 1–4 Tabs*: Dedicated sheets for each test batch.
  4. *Response Time Analysis*: Granular per-question latency metrics separating retrieval time, generation time, and total latency.

* **Re-validation requirement:** Any code or model change must be re-benchmarked locally on the target Ollama + BGE machine before client sign-off; unit tests alone do not certify end-to-end RAG accuracy.

## 9. Performance and Resource Controls (< 30s Target)

* **Sub-30s Total Response Time Mandate:** On standard 4-core consumer CPU hardware (Intel Core i3, 8 GB RAM), total query response time must remain strictly `< 30s` across factual, numerical, comparative, and unanswerable questions.

* **CPU Inference Optimization:** Embedded `llama-server.exe` runs with tuned threading, priority, and 4096 context tokens:
  `-c 4096 -t {cpu_count} -tb {cpu_count} -b 512 -ub 256 --prio 1 -np 1`

* **Dynamic Port Conflict Resolution:** Inference clients automatically detect and reuse active `llama-server` or `Ollama` instances on port `11434` or dedicated port `11435`.

* **Bounded Context Budget:** Prompt context is strictly budgeted (`MAX_CONTEXT_CHARS=5000`, `ANSWER_MAX_TOKENS=256`, `MODEL_CONTEXT_TOKENS=4096`) to keep prompt processing within 2–4s and generation within 8–14s on CPU while preventing context overflow.

* **Fast Rule-Based Query Planning:** `LLM_QUERY_UNDERSTANDING_ENABLED=false` by default activates deterministic vocabulary-assisted query planning, eliminating a 28s LLM pre-retrieval roundtrip.

* `INFERENCE_CONCURRENCY=1` (`_MODEL_SLOT` `BoundedSemaphore` in `app/retrieval/ollama.py`) serializes embeddings, generation, and reranking to protect low-RAM hosts.

* `INFERENCE_QUEUE_TIMEOUT_SECONDS=30` prevents indefinite request hangs; `keep_alive="30m"` keeps the model resident in RAM between requests.

## 10. Security, Privacy, and Offline Packaging

* **Loopback-only execution:** `validate_loopback_url()` (`app/core/config.py`) enforces plain HTTP loopback for Ollama and blocks privileged daemon ports (`21, 22, 23, 25, 53, 110, 143, 445`). Frontend `api.js` enforces loopback-only `VITE_API_BASE`.

* **Upload & parser defense-in-depth:** `app/core/security.py` sanitizes filenames, neutralizes Windows reserved names (`CON`, `NUL`, `AUX`, etc.), rejects executable magic headers (PE/ELF/Mach-O), validates binary format headers, and enforces zip-bomb limits. `defusedxml` protects XML/Office parsing against XXE/entity expansion.

* **SQL & UI safety:** All SQLite queries are parameterized with column allow-listing; React renders Markdown via `react-markdown` + `remark-gfm` without raw HTML injection; CORS restricts origins to local loopback ports with explicit methods (`GET, POST, DELETE, OPTIONS`) and headers.

* **Clean client packaging:** Client release archives must exclude `.env`, `__pycache__/`, `data/uploads/*`, `data/chroma_db/*`, `data/metadata/*`, `data/extracted/*`, `data/logs/*`, and internal `evaluation/audit/` dumps, shipping only `.env.example` and `.gitkeep` directory placeholders.

## 11. User Interface and API Requirements

* **React SPA (`app/frontend/`):** Supports document upload, processing queue monitoring, document library management, explicit scope selection (`collection`, `selected`, `compare`), chat sessions, expandable evidence cards, claim verification diagnostics, and response modes (`Normal`, `Detailed`, `Forensic Investigation`).

* **FastAPI Endpoints (`app/main.py`):**

  * `GET /health` — reports Ollama, ChromaDB, SQLite metadata, local OCR, and **BGE reranker** readiness.

  * `POST /documents/upload`, `GET /documents`, `DELETE /documents/{document_id}` — atomic staged ingestion and document lifecycle.

  * `GET /jobs`, `GET /jobs/{job_id}`, `POST /jobs/{job_id}/retry`, `POST /jobs/{job_id}/cancel`, `DELETE /jobs/{job_id}` — durable job queue management.

  * `POST /chat`, `GET/DELETE /chat/sessions` — grounded Q&A returning structured `sources`, `claims`, `retrieval` (including `query_understanding`), `field_observations`, `field_comparisons`, `comparison_table`, and `comparison_markdown`, returning HTTP `503` on Ollama or reranker unavailability.

## 12. Implementation Status Matrix (Honest Traceability)

| Capability | Status Label | Notes | 
| ----- | ----- | ----- | 
| Multi-format ingestion, zip-bomb & `defusedxml` checks | **Implemented / Unit-tested** | 26 extensions supported; 287 unit tests passing; `.doc/.xls/.ppt/.epub/.odp` out of scope | 
| Content-only document classification (`classify.py`) | **Implemented / Unit-tested** | Filename bias removed; layout and text heuristics verified | 
| Model-driven JSON query understanding (`qwen2.5:3b`) | **Implemented / Unit-tested** | Fast rule-based planner active by default; deep model path unit-tested | 
| Hybrid retrieval (Chroma + FTS5 + RRF + mandatory BGE) | **Implemented / Unit-tested** | `/health` verifies BGE; `/chat` returns HTTP `503` on outage; 100% retrieval hit rate on benchmarks | 
| Multi-doc comparison quotas & normalized tables (§6.11) | **Implemented / Unit-tested** | Round-robin per-document quotas & currency/period alignment verified | 
| Citation, numeric, and abstention guardrails | **Implemented / Unit-tested / Verified Live** | Decimal/initial/filename splitting, derived arithmetic, `%`/`percent` normalization, and refusal classification verified | 
| Deterministic citation re-alignment (`realign_numeric_citations`) | **Implemented / Unit-tested / Verified Live** | Automatically corrects small-model citation misattributions (e.g. `[4]` -> `[1]`) before fail-closed validation | 
| React 19 / Vite SPA + FastAPI backend | **Implemented** | Legacy Streamlit UI remains optional under `app/ui/` | 
| 100-case evaluation harness (`run_rag_eval.py`) | **Implemented / Unit-tested** | Deduplicated `nDCG@5` + `disable_cache=True` default | 
| 10-case fast benchmark (`benchmark_10.py`) | **Implemented / Verified Live** | 100% retrieval hit rate, 100% citation compliance, zero RAM leakage | 
| 40-case comprehensive benchmark (`benchmark_40.py`) | **Implemented / Verified Live** | 4 balanced batches across financial, invoices, complex scenarios, and comparisons | 
| Automated 7-sheet Excel evaluation reporter | **Implemented / Verified Live** | Produces `RAG_Benchmark_40_Questions_Evaluation_Report.xlsx` with latency & accuracy breakdowns | 
| SSE token streaming & `chat.py` module split | **Planned** | Next optimization for perceived latency & maintainability | 
| Optional LangGraph wrapper & offline DeepEval suite | **Planned** | Only if multi-agent loops or DeepEval reporting are required |

### 12.1 Standalone `< 1.9 GB` Windows Installer (`packaging/windows/`)

* **Single offline installer (`RND2_Setup.exe`, ~1.76–1.85 GB):** Built via `packaging/windows/build_windows_exe.ps1` using `requirements-exe.txt` (zero PyTorch/Streamlit), PyInstaller `--onedir` (`packaging/windows/rnd2.spec`, `launcher.py`), and Inno Setup (`packaging/windows/installer.iss`, `lzma2/ultra64`).
* **Smart Port Conflict Resolution & Context Sizing (`packaging/windows/launcher.py`):** Automatically tests whether port `11434` is bound by Ollama. If busy, dynamically launches `bin/llama-server.exe` on dedicated port `11435` with `n_ctx=4096` and sets `OLLAMA_BASE_URL="http://127.0.0.1:11435"`, preventing connection drops, model-not-found errors, or context truncation.
* **Audited Offline Asset Footprint (Strictly < 1.9 GB):**
  * `bin/llama-server.exe` (+ CPU DLLs): 62.63 MB
  * `models/llm/qwen2.5-3b-instruct-q3_k_s.gguf`: 1,386.98 MB
  * `models/reranker/bge-reranker-base-int8/`: 282.67 MB
  * `models/embeddings/bge-small-en-v1.5-int8/`: 33.12 MB
  * **Total Uncompressed Runtime Assets:** 1,765.40 MB (1.724 GB) — ~180 MB under the 1.9 GB budget.
* **Fast Verification & Comprehensive Latency Benchmarks:** Includes `scripts/benchmark_10.py` and `scripts/benchmark_40.py` verifying core ground-truth cases across accuracy, retrieval hits, numeric claim validation, and execution times, paired with `scripts/generate_benchmark_excel.py` for client reporting.
* **Hygiene & Guardrail Updates:** Bare citation-only replies (`[1], [2], [3], [4]`) are rejected (`abstained=True`); dead/unreferenced modules and stale artifacts have been removed.

### 12.2 Phase 2–2.2 Implemented Addendum (Universal Intelligence, 4-Day Cache Purge & Dual Ollama Switcher)

* **Four-Way Source Routing (`scope_mode="auto"` Default):**
  * `ChatRequest.scope_mode` defaults to `"auto"` ([main.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/main.py#L43)) and classifies every turn into `general_knowledge`, `single_document`, `multi_document`, or `mixed_document_and_general` ([planner.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/rag/planner.py)), backed by Stage-2 BGE `semantic_relevance_probe` ([store.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/retrieval/store.py#L317-L368)).
  * Prevents common/stray vocabulary false positives on general questions while recovering paraphrased document-relevant questions, preserving explicit scope (`general`, `selected`, `compare`, `collection`), follow-up inheritance, and ambiguity clarification.
* **Mixed-Source Answering & Claim Provenance:**
  * Supports general-knowledge chat with 0 or unrelated documents without retrieval, plus blended `mixed_document_and_general` answers separating `document_supported`, `general_knowledge`, and `model_interpretation` claim provenance tags ([chat.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/rag/chat.py)).
* **4-Day Persistent Cache Lifecycle & UI Memory Notice:**
  * Configured `CACHE_TTL_SECONDS=345600` (4 days) across `config.py`, `database.py`, `.env`, and `.env.example`.
  * `db_cache_purge_expired` / `cache_manager.purge_expired` deletes SQLite `cache_entries` exceeding 4 days (`expires_at <= now` or `created_at` older than 4 days) before running and caching the new query (including standalone general queries), returning `memory_cleared: true` and `memory_notice: "The previous memory has been cleared."` rendered both inline in the chat stream ([ChatMessage.jsx](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/frontend/src/components/ChatMessage.jsx)) and as a toast alert ([App.jsx](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/frontend/src/App.jsx)) while preserving `chat_sessions`.
* **Document Reconciliation Hardening ([documents.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/services/documents.py)):**
  * Added batched `last_reconciled_at` stamping (`db.mark_documents_reconciled`), FTS mismatch `recovery_events` logging, opt-in `POST /admin/reconcile?purge_orphans=true` (sparing active ingestion jobs), and removed unused `remove_indexed_chunks`.
* **Switchable Local PC <-> Remote GPU Ollama Profiles & Legacy GGUF Removal:**
  * Added `OLLAMA_TARGET` (`local` | `remote`), `OLLAMA_LOCAL_HOST`, `OLLAMA_REMOTE_HOST`, `scripts/switch_ollama.py`, `run.py --ollama`, and `GET/POST /admin/ollama-target` ([ollama.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/retrieval/ollama.py), [main.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/app/main.py)).
  * Removed unused `models/llm/qwen2.5-3b-instruct-q3_k_s.gguf` (`1.354 GiB` reclaimed).
* **Universal Benchmark Suite (`evaluation/benchmark_100_universal/`):**
  * Added [benchmark_100.jsonl](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/evaluation/benchmark_100_universal/benchmark_100.jsonl) and [run_benchmark_100.py](file:///c:/Users/Admin/Downloads/chatty-main/chatty-main/evaluation/benchmark_100_universal/run_benchmark_100.py) covering all 20 indexed corpus documents plus comparison, calculation, missing-evidence abstention, and universal general chat.
