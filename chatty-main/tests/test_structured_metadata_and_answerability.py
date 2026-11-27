"""Tests for structured chunk/table metadata (Finding 4), 4 answerability states (Finding 5), and 20-category evaluation metrics (Finding 6)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.ingestion.chunk_metadata import (
    CONTENT_TYPES,
    chroma_safe_metadata,
    classify_content_type,
    derive_section_heading,
    extract_table_metadata,
    normalize_hit_metadata,
)
from app.rag.ambiguity import AMBIGUOUS, ANSWERED, PARTIALLY_ANSWERED, UNANSWERABLE, detect_question_ambiguity
import app.rag.chat as chat
from app.evaluation.taxonomy import QUESTION_CATEGORIES, compute_taxonomy_coverage, infer_item_categories
from tests.test_persistence import configure_test_storage


def test_structured_metadata_extraction_and_content_types():
    assert "paragraph" in CONTENT_TYPES and "table" in CONTENT_TYPES and "ocr_text" in CONTENT_TYPES

    assert derive_section_heading("## Installation\nRun setup.exe", prior_heading=None) == "Installation"
    assert derive_section_heading("Just ordinary prose without any header.", prior_heading=None) is None

    table_txt = (
        "Columns: Parameter | Value | Unit\n"
        "First source row (header candidate): Parameter | Value | Unit\n"
        "Row 2: Maximum Capacity | 100 | GB\n"
        "Row 3: Latency | 12 | ms"
    )
    tmeta = extract_table_metadata(table_txt, "Sheet Specs", document_id="doc1234567890")
    assert tmeta is not None
    assert tmeta["columns"] == ["Parameter", "Value", "Unit"]
    assert tmeta["rows"][0]["Parameter"] == "Maximum Capacity"
    assert tmeta["rows"][0]["Unit"] == "GB"

    assert classify_content_type(table_txt, extraction_method="table_extraction", table_metadata=tmeta) == "table"
    assert classify_content_type("Scanned receipt", extraction_method="pdf_visual_ocr", source_location="Page 2 visual OCR") == "ocr_text"
    assert classify_content_type("- Feature A\n- Feature B\n- Feature C") == "list"
    assert classify_content_type("## Overview") == "heading"
    assert classify_content_type("Table 1: Performance summary across runs.") == "caption"
    assert classify_content_type("```python\ndef foo():\n    return 1\n```") == "code"

    # Legacy chunk hydration preserves safe defaults without missing keys
    legacy = normalize_hit_metadata({"document_id": "d1", "filename": "old.pdf", "source_location": "Page 4"})
    assert legacy["content_type"] == "paragraph"
    assert legacy["page_number"] == 4
    assert legacy["section_heading"] is None
    assert legacy["table_metadata"] is None

    # Chroma metadata converts nested table_metadata cleanly into JSON string + table_id
    safe = chroma_safe_metadata({
        "document_id": "d1",
        "section_heading": "Specifications",
        "content_type": "table",
        "table_metadata": tmeta,
    })
    assert isinstance(safe["table_metadata_json"], str)
    assert safe["table_id"] == tmeta["table_id"]
    rehydrated = normalize_hit_metadata(safe)
    assert rehydrated["table_metadata"]["columns"] == ["Parameter", "Value", "Unit"]


def test_structured_metadata_end_to_end_ingestion_storage_retrieval_and_citations(monkeypatch, tmp_path):
    from app.ingestion.extractor import ingest
    import app.retrieval.store as store
    import app.storage.database as db

    configure_test_storage(monkeypatch, tmp_path)
    monkeypatch.setattr(store, "_client", None)
    monkeypatch.setattr(store, "_collection", None)
    monkeypatch.setattr(store, "embed", lambda texts: [[0.5] * 4 for _ in texts])
    monkeypatch.setattr(store, "embed_query", lambda q: [0.5] * 4)
    monkeypatch.setattr(chat, "embed_query", lambda q: [0.5] * 4)
    monkeypatch.setattr(chat.settings, "verify_answers", False)

    csv_file = tmp_path / "specs.csv"
    csv_file.write_text("Parameter,Value,Unit\nMax Capacity,250,TB\nTimeout,30,sec\n", encoding="utf-8")
    res = ingest(str(csv_file), owner_id="local")
    assert res["status"] == "indexed"

    # SQLite FTS5 & chunk_tables store structured metadata
    kw_hits = store.search_keyword("Max Capacity", owner_id="local", content_type="table")
    assert len(kw_hits) >= 1
    assert kw_hits[0]["metadata"]["content_type"] == "table"
    assert kw_hits[0]["metadata"]["table_metadata"]["rows"][0]["Value"] == "250"

    # Dense search & hybrid search preserve and filter metadata
    dense_hits = store.search_dense("Max Capacity", owner_id="local", content_type="table")
    assert len(dense_hits) >= 1
    assert dense_hits[0]["metadata"]["content_type"] == "table"

    with db.connect() as conn:
        tbl_rows = conn.execute("SELECT table_title, columns_json, rows_json FROM chunk_tables WHERE document_id=?", (res["document_id"],)).fetchall()
        assert len(tbl_rows) >= 1
        assert "Max Capacity" in tbl_rows[0]["rows_json"]

    # Citations carry section_heading / content_type / table_metadata
    monkeypatch.setattr(chat, "generate", lambda prompt, **kwargs: "The Max Capacity is 250 TB [1].")
    ans = chat.answer("What is the Max Capacity value and unit?", owner_id="local")
    assert ans["answerability"] == ANSWERED
    assert ans["citations"][0]["content_type"] == "table"
    assert ans["citations"][0]["table_metadata"]["columns"] == ["Parameter", "Value", "Unit"]


def test_four_answerability_outcomes_and_api_serialization(monkeypatch, tmp_path):
    from tests.test_evidence_aware_recovery import _setup

    assert chat.ABSTENTION == "I couldn't find sufficient supporting information in the uploaded document to answer this question."

    # 1. Answered
    chunks_ok = [
        {"id": "c1", "text": "The default port is 8080 for the web service.", "metadata": {"document_id": "d1", "filename": "guide.pdf", "source_location": "Page 3", "section_heading": "Configuration", "content_type": "paragraph"}, "similarity": 0.85}
    ]
    c_mod, state = _setup(monkeypatch, chunks=chunks_ok)
    state["drafts"] = ["The default port is 8080 [1]."]
    r_ans = c_mod.answer("What is the default port?", owner_id="local")
    assert r_ans["status"] == "success"
    assert r_ans["answerability"] == ANSWERED
    assert r_ans["clarification_question"] is None
    assert r_ans["citations"] and r_ans["evidence"]

    # 2. Partially Answered
    c_mod, state = _setup(monkeypatch, chunks=chunks_ok)
    state["drafts"] = ["The default port is 8080 [1], while the SSL key algorithm is not specified in the document."]
    r_part = c_mod.answer("What is the default port and the SSL key algorithm?", owner_id="local")
    assert r_part["answerability"] == PARTIALLY_ANSWERED
    assert r_part["citations"]

    # 3. Unanswerable — canonical abstention phrasing (not ambiguous!)
    c_mod, _ = _setup(monkeypatch, chunks=[
        {"id": "c2", "text": "Software installation takes 10 minutes on Windows.", "metadata": {"document_id": "d1", "filename": "guide.pdf", "source_location": "Page 1"}, "similarity": 0.15}
    ])
    r_unans = c_mod.answer("What is the weather in Mumbai today?", owner_id="local")
    assert r_unans["status"] == "insufficient_evidence"
    assert r_unans["answerability"] == UNANSWERABLE
    assert r_unans["answer"] == "I couldn't find sufficient supporting information in the uploaded document to answer this question."
    assert r_unans["abstained"] is True

    # 4. Ambiguous comparisons, section references, and entity references
    amb_chunks = [
        {"id": "a1", "text": "Model Alpha uses 4B weights.", "metadata": {"document_id": "d1", "filename": "a.pdf", "source_location": "Page 1", "section_heading": "Model Alpha"}, "similarity": 0.72},
        {"id": "a2", "text": "Model Beta uses 7B weights.", "metadata": {"document_id": "d2", "filename": "b.pdf", "source_location": "Page 2", "section_heading": "Model Beta"}, "similarity": 0.70},
        {"id": "a3", "text": "Model Gamma uses 14B weights.", "metadata": {"document_id": "d3", "filename": "c.pdf", "source_location": "Page 3", "section_heading": "Model Gamma"}, "similarity": 0.68},
    ]
    assert detect_question_ambiguity("Compare the two models.", amb_chunks)["ambiguity_type"] == "comparison_target"
    assert detect_question_ambiguity("Explain that section.", amb_chunks)["ambiguity_type"] == "section_reference"
    assert detect_question_ambiguity("Tell me about it.", amb_chunks, has_history=False, scope_doc_count=3)["ambiguity_type"] == "entity_reference"
    # Specific comparison or out-of-context question must NOT trigger ambiguity
    assert detect_question_ambiguity("Compare Model Alpha and Model Beta.", amb_chunks) is None
    assert detect_question_ambiguity("What is the weather in Mumbai today?", []) is None

    c_mod, _ = _setup(monkeypatch, chunks=amb_chunks)
    monkeypatch.setattr(c_mod, "list_docs", lambda owner_id: [
        {"document_id": "d1", "filename": "a.pdf", "processing_status": "indexed", "indexing_status": "complete"},
        {"document_id": "d2", "filename": "b.pdf", "processing_status": "indexed", "indexing_status": "complete"},
        {"document_id": "d3", "filename": "c.pdf", "processing_status": "indexed", "indexing_status": "complete"},
    ])
    r_amb = c_mod.answer("Compare the two models.", owner_id="local")
    assert r_amb["status"] == AMBIGUOUS
    assert r_amb["answerability"] == AMBIGUOUS
    assert r_amb["answer"] is None
    assert "model" in r_amb["clarification_question"].lower()
    assert r_amb["citations"] == [] and r_amb["evidence"] == []

    # FastAPI /chat serialization test
    import app.main as main_mod
    monkeypatch.setattr(main_mod, "answer", lambda *a, **kw: r_amb)
    client = TestClient(main_mod.app)
    resp = client.post("/chat", json={"question": "Compare the two models."})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ambiguous"
    assert body["answer"] is None
    assert body["clarification_question"]


def test_20_category_benchmark_coverage_and_metrics():
    repo_root = Path(__file__).resolve().parents[1]
    ds_path = repo_root / "evaluation" / "benchmark_100" / "benchmark_dataset.jsonl"
    dataset = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(QUESTION_CATEGORIES) == 20
    cov = compute_taxonomy_coverage(dataset, [])
    assert cov["covered_category_count"] == 20
    assert cov["missing_categories"] == []
    assert cov["unanswerable_test_coverage"]["dataset"] >= 5
    assert cov["ambiguous_test_coverage"]["dataset"] >= 2
    assert cov["partial_answer_test_coverage"]["dataset"] >= 1

    # Verify multi-label overlap works cleanly
    assert "comparison" in infer_item_categories({"question": "Compare revenue across Page 2 and Page 5.", "expected_source_page": ["Page 2", "Page 5"], "expected_outcome": "ANSWER"})
    assert "cross_section_cross_page" in infer_item_categories({"question": "Compare revenue across Page 2 and Page 5.", "expected_source_page": ["Page 2", "Page 5"], "expected_outcome": "ANSWER"})

    # Verify compute_summary calculates Recall@1, component latencies, and partial_answer_accuracy cleanly
    sys.path.insert(0, str(repo_root / "evaluation" / "benchmark_100"))
    import run_benchmark as rb
    sample_results = [
        {
            "test_id": "BM-001", "category": "direct_factual", "categories": ["simple_factual", "direct_lookup"],
            "expected_outcome": "ANSWER", "expected_answerability": "answered", "actual_answerability": "answered",
            "abstained": False, "accuracy_passed": True, "partial_correct": False,
            "partial_answer_passed": None, "ambiguity_passed": None,
            "fact_recall": 1.0, "claim_precision": 1.0, "claims_total": 1, "claims_supported": 1, "claims_cited": 1,
            "hallucinated": False, "citation_accurate": True, "citation_complete": True, "doc_accurate": True, "page_accurate": True,
            "retrieval_metrics": {"precision_at_1": 1.0, "precision_at_3": 0.5, "precision_at_5": 0.4, "doc_precision_at_1": 1.0, "doc_precision_at_3": 1.0, "doc_precision_at_5": 1.0, "chunk_hit_at_1": 1.0, "chunk_hit_at_3": 1.0, "chunk_hit_at_5": 1.0, "recall_at_1": 0.5, "recall_at_5": 1.0, "recall_at_10": 1.0, "recall_at_20": 1.0, "mrr": 1.0, "relevant_doc_retrieved": True, "relevant_chunk_retrieved": True, "context_relevance": 1.0},
            "timings": {"total_seconds": 1.2, "embedding_seconds": 0.05, "lexical_retrieval_seconds": 0.02, "vector_retrieval_seconds": 0.03, "fusion_seconds": 0.01, "reranking_seconds": 0.04, "selection_seconds": 0.01, "retrieval_seconds": 0.16, "generation_seconds": 1.0, "verification_seconds": 0.0},
            "llm_generations": 1, "cpu_percent": 15.0, "memory_mb": 210.0, "system_memory_used_mb": 4200.0, "error": None, "status": "success",
        },
        {
            "test_id": "BM-104", "category": "partially_answered", "categories": ["simple_factual"],
            "expected_outcome": "PARTIAL", "expected_answerability": "partially_answered", "actual_answerability": "partially_answered",
            "abstained": False, "accuracy_passed": True, "partial_correct": False,
            "partial_answer_passed": True, "ambiguity_passed": None,
            "fact_recall": 1.0, "claim_precision": 1.0, "claims_total": 1, "claims_supported": 1, "claims_cited": 1,
            "hallucinated": False, "citation_accurate": True, "citation_complete": True, "doc_accurate": True, "page_accurate": True,
            "retrieval_metrics": {"precision_at_1": 1.0, "precision_at_3": 1.0, "precision_at_5": 1.0, "doc_precision_at_1": 1.0, "doc_precision_at_3": 1.0, "doc_precision_at_5": 1.0, "chunk_hit_at_1": 1.0, "chunk_hit_at_3": 1.0, "chunk_hit_at_5": 1.0, "recall_at_1": 1.0, "recall_at_5": 1.0, "recall_at_10": 1.0, "recall_at_20": 1.0, "mrr": 1.0, "relevant_doc_retrieved": True, "relevant_chunk_retrieved": True, "context_relevance": 1.0},
            "timings": {"total_seconds": 0.8, "embedding_seconds": 0.03, "lexical_retrieval_seconds": 0.01, "vector_retrieval_seconds": 0.02, "fusion_seconds": 0.01, "reranking_seconds": 0.03, "selection_seconds": 0.01, "retrieval_seconds": 0.11, "generation_seconds": 0.65, "verification_seconds": 0.0},
            "llm_generations": 1, "cpu_percent": 10.0, "memory_mb": 212.0, "system_memory_used_mb": 4205.0, "error": None, "status": "success",
        },
    ]
    summary = rb.compute_summary(sample_results, [], 0.5, "unit", dataset=sample_results)
    assert summary["retrieval_quality"]["recall_at_1_pct"] == 75.0
    assert summary["retrieval_quality"]["chunk_hit_at_1_pct"] == 100.0
    assert summary["answer_quality"]["partial_answer_accuracy_pct"] == 100.0
    assert "embedding_latency_s" in summary["performance"]["component_latencies"]
    assert "reranking_latency_s" in summary["performance"]["component_latencies"]
