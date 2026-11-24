# RND2 Offline Evaluation Suite

This directory contains the offline RAG evaluation harness and datasets for benchmarking retrieval, answer accuracy, citation validity, abstention, and cold latency on local hardware.

## 1. 10-Case Latency & Accuracy Benchmark (`scripts/benchmark_10.py`)

A fast, high-signal benchmark testing 10 verified core test cases from `evaluation/datasets/verified_ground_truth.json` across direct factual, paraphrased, comparative, numerical, and unanswerable/abstention categories.

```bash
python scripts/benchmark_10.py
```

* **Target Constraints:**
  * Total query response time strictly `< 30s` on 4-core CPU hardware.
  * Verified retrieval hit rate and top cosine similarity score.
  * Numeric claim verification with exact table unit compliance.
  * Clean, prompt abstention on unanswerable questions (`"No relevant information was found in the uploaded documents."`).
  * 100% compliant source passage citations (`[1]`, `[2]`).
* **Output:** Saves full test execution diagnostics to `evaluation/benchmark_10_results.json`.

## 2. 100-Case End-to-End Benchmark (`evaluation/scripts/run_rag_eval.py`)

Runs the full local RAG pipeline against `evaluation/datasets/generated_questions.json` and `evaluation/datasets/verified_ground_truth.json` across 7 categories (`direct_factual`, `paraphrased`, `multi_document`, `scenario_based`, `comparison`, `missing_information`, `numerical`):

```bash
python evaluation/scripts/run_rag_eval.py
```

* **`disable_cache=True` by default:** Disables in-memory and persistent cache during evaluation runs so P50/P95 latency reflects honest cold execution.
* **Deduplicated `nDCG@5`:** `compute_ndcg_at_k` deduplicates retrieved filenames while preserving rank order so `nDCG@5` is strictly bounded in `[0.0, 1.0]`.
* Outputs structured JSON results to `evaluation/baselines/baseline_results.json`.

## 3. Retrieval-Only JSONL Benchmark (`scripts/evaluate_retrieval.py`)

Use a manually labelled JSONL dataset where each line specifies `question` and `relevant_chunk_ids` (`<document_id>:<chunk_index>`):

```bash
python scripts/evaluate_retrieval.py evaluation.jsonl local 10
```

## 4. Live API Corpus Coverage Check (`tests/eval_live_corpus.py`)

Start the local FastAPI server (`http://127.0.0.1:8000`) and run:

```powershell
python tests/eval_live_corpus.py --api http://127.0.0.1:8000 --strict-document-coverage
```

Keep datasets versioned and stable across builds so before/after comparisons of Recall@K, Precision@K, MRR, nDCG@5, abstention, and latency remain reproducible.
