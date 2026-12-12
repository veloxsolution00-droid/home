"""Comprehensive regression tests for RND2 FIX 1-9 and Production Security."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.reasoning.comparison import (
    STATUS_CONFLICTING_EVIDENCE,
    STATUS_FOUND,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_MISSING_IN_SOURCE,
    STATUS_NOT_FOUND_IN_RETRIEVED,
    STATUS_VERIFICATION_PENDING,
    build_comparison_table,
    compare_fields,
    detect_missing_fields,
    extract_field_observations,
    verify_missing_fields_against_documents,
)
from app.reasoning.normalization import check_comparability, parse_numeric_value
from app.rag.verification import enforce_claim_grounding, extract_structured_claims
from app.retrieval.chunker import chunk_text
from app.retrieval.reranker import rerank


# ---------------------------------------------------------------------------
# FIX 1: Source-completeness verification
# ---------------------------------------------------------------------------

def test_fix1_retrieved_absence_never_claims_missing_in_source():
    obs = extract_field_observations(
        "Total Revenue: $5.2M in FY2024.",
        document_id="doc_a",
        document_name="Report_A.pdf",
        source_location="Page 2",
    )
    gaps = detect_missing_fields(obs, expected_documents=["Report_A.pdf", "Report_B.pdf"])
    assert len(gaps) == 1
    assert gaps[0]["status"] == STATUS_NOT_FOUND_IN_RETRIEVED
    assert gaps[0]["verified_complete"] is False

    table = build_comparison_table(obs, [], expected_documents=["Report_A.pdf", "Report_B.pdf"])
    assert table["rows"][0]["status"] == STATUS_NOT_FOUND_IN_RETRIEVED


def test_fix1_complete_document_verification_recovers_unretrieved_disclosure():
    obs = extract_field_observations(
        "Total Revenue: $5.2M in FY2024.",
        document_id="doc_a",
        document_name="Report_A.pdf",
        source_location="Page 2",
    )

    def verifier(doc_name, doc_id, field):
        assert doc_name == "Report_B.pdf"
        return {
            "verified_complete": True,
            "found": True,
            "hits": [
                {
                    "id": "doc_b:14",
                    "text": "Total Revenue: $6.1M in FY2024.",
                    "metadata": {
                        "document_id": "doc_b",
                        "filename": "Report_B.pdf",
                        "source_location": "Page 18",
                        "page_number": 18,
                    },
                }
            ],
        }

    verified = verify_missing_fields_against_documents(
        obs,
        ["Report_A.pdf", "Report_B.pdf"],
        document_verifier=verifier,
        document_ids_by_name={"Report_A.pdf": "doc_a", "Report_B.pdf": "doc_b"},
    )
    assert verified["completeness_entries"][0]["status"] == STATUS_FOUND
    assert verified["completeness_entries"][0]["verification_evidence"][0]["page_number"] == 18
    assert verified["completeness_entries"][0]["verification_evidence"][0]["chunk_id"] == "doc_b:14"
    assert len(verified["comparisons"]) == 1
    assert verified["comparisons"][0]["comparable"] is True
    assert verified["comparisons"][0]["delta"] == 900_000.0


def test_fix1_missing_in_source_only_after_complete_verification_or_insufficient_if_incomplete():
    obs = extract_field_observations("Backlog: $221.4M in FY2024.", document_id="doc_a", document_name="A.pdf")

    # Incomplete verification -> insufficient_evidence, never missing_in_source
    incomplete = verify_missing_fields_against_documents(
        obs,
        ["A.pdf", "B.pdf"],
        document_verifier=lambda _n, _i, _f: {"verified_complete": False, "found": False, "hits": []},
    )
    assert incomplete["completeness_entries"][0]["status"] == STATUS_INSUFFICIENT_EVIDENCE

    # Complete verification confirming absence -> missing_in_source
    complete_absent = verify_missing_fields_against_documents(
        obs,
        ["A.pdf", "B.pdf"],
        document_verifier=lambda _n, _i, _f: {"verified_complete": True, "found": False, "hits": [], "chunks_checked": 12},
    )
    assert complete_absent["completeness_entries"][0]["status"] == STATUS_MISSING_IN_SOURCE

    # Pending verifier -> document_verification_pending
    pending = verify_missing_fields_against_documents(obs, ["A.pdf", "B.pdf"], document_verifier=None)
    assert pending["completeness_entries"][0]["status"] == STATUS_VERIFICATION_PENDING


# ---------------------------------------------------------------------------
# FIX 2 & FIX 4: Numerical normalization, unit inheritance, and annual reports
# ---------------------------------------------------------------------------

def test_fix2_scale_equivalence_header_inheritance_and_parentheses_negatives():
    text_a = (
        "Consolidated Statements of Operations\n"
        "($ in thousands, except per share data)\n"
        "Total Revenue: $3,700 in FY2024\n"
        "Net Loss: ($400) in FY2024\n"
        "Diluted EPS: $1.25 in FY2024\n"
    )
    text_b = (
        "Summary Financial Results\n"
        "Total Revenue: $3.7 million in FY2024\n"
        "Net Loss: -$400,000 in FY2024\n"
    )
    obs_a = extract_field_observations(text_a, document_id="d1", document_name="2024_Annual_Report.pdf")
    obs_b = extract_field_observations(text_b, document_id="d2", document_name="2024_Press_Release.pdf")

    by_a = {o["field_name"]: o for o in obs_a}
    by_b = {o["field_name"]: o for o in obs_b}

    assert by_a["total revenue"]["numeric_value"] == 3_700_000.0
    assert by_b["total revenue"]["numeric_value"] == 3_700_000.0
    assert by_a["total revenue"]["display_value"] == "$3,700"
    assert by_b["total revenue"]["display_value"] == "$3.7 million"
    assert by_a["net loss"]["numeric_value"] == -400_000.0
    assert by_b["net loss"]["numeric_value"] == -400_000.0
    # Per share data excluded from thousands scaling
    assert by_a["diluted eps"]["numeric_value"] == 1.25
    assert by_a["diluted eps"]["unit"] == "per_share"

    comps = compare_fields(obs_a + obs_b)
    rev_comp = next(c for c in comps if c["field"] == "total revenue")
    assert rev_comp["comparable"] is True
    assert rev_comp["delta"] == 0.0
    assert rev_comp["trend"] == "constant"


def test_fix2_unknown_unit_not_classified_as_unit_mismatch():
    res = check_comparability(
        {"numeric_value": 3_700_000.0, "currency": None, "unit": None},
        {"numeric_value": 400_000.0, "currency": None, "unit": "units"},
    )
    assert res["comparable"] is False
    assert res["status"] == "unknown_unit"

    res_mismatch = check_comparability(
        {"numeric_value": 100.0, "currency": "USD", "unit": None},
        {"numeric_value": 25.0, "currency": None, "unit": "%"},
    )
    assert res_mismatch["comparable"] is False
    assert res_mismatch["status"] == "unit_mismatch"

    neg = parse_numeric_value("(3.7 million)")
    assert neg is not None and neg["normalized_value"] == -3_700_000.0


def test_fix4_multi_year_tables_gaap_isolation_and_overlapping_periods():
    rep_2024 = (
        "Annual Report 2024\n"
        "($ in thousands)\n"
        "Columns: Metric | 2024 | 2023 | 2022\n"
        "Row 2: Total Revenue | $179,500 | $165,800 | $148,500\n"
        "GAAP Gross Margin: 70.0% in FY2024\n"
    )
    rep_2025 = (
        "Annual Report 2025\n"
        "($ in thousands)\n"
        "Columns: Metric | 2025 | 2024 | 2023\n"
        "Row 2: Total Revenue | $190,000 | $180,100 | $165,800\n"
        "Non-GAAP Gross Margin: 75.0% in FY2024\n"
    )
    obs_24 = extract_field_observations(rep_2024, document_id="r24", document_name="Annual_Report_2024.pdf")
    obs_25 = extract_field_observations(rep_2025, document_id="r25", document_name="Annual_Report_2025.pdf")

    rev_24 = [o for o in obs_24 if o["field_name"] == "total revenue"]
    assert {o["period"] for o in rev_24} >= {"2024", "2023", "2022"}

    comps = compare_fields(obs_24 + obs_25)
    fy24_rev_overlap = [
        c for c in comps
        if c["field"] == "total revenue" and c.get("period_a") == "2024" and c.get("period_b") == "2024"
    ]
    assert fy24_rev_overlap
    assert fy24_rev_overlap[0]["overlapping_period_update"] is True
    assert fy24_rev_overlap[0]["newer_report"] == "Annual_Report_2025.pdf"

    # A qualified figure ("Non-GAAP ...") must never be silently compared with
    # the differently-qualified one: either they are kept as distinct fields or
    # any pairing is flagged incomparable. No accounting vocabulary is assumed.
    gm_comps = [c for c in comps if "gross margin" in c["field"]]
    assert not any(
        c.get("comparable") and c.get("doc_a") != c.get("doc_b") for c in gm_comps
    )


# ---------------------------------------------------------------------------
# FIX 3: Claim-level citation validation
# ---------------------------------------------------------------------------

def test_fix3_rejects_wrong_page_wrong_period_and_unsupported_interpretation():
    sources = [
        {
            "evidence_id": "c1",
            "filename": "annual_2024.pdf",
            "source_location": "Page 4",
            "page_number": 4,
            "supporting_text": "In 2024, total revenue was $179.5 million and analytics accounted for 94%.",
        }
    ]
    draft = (
        "Total revenue reached $179.5 million in 2024 [1]. "
        "On page 19, revenue reached $179.5 million [1]. "
        "Revenue declined sharply in 2021 due to sanctions [1]. "
        "Therefore, management deliberately understated inventory across Asia [1]."
    )
    claims = extract_structured_claims("What was 2024 revenue?", "", draft, sources=sources)
    assert len(claims) == 4
    assert claims[0]["status"] == "supported"
    assert claims[1]["status"] == "unsupported"
    assert claims[1]["reason"] == "page_number_mismatch"
    assert claims[2]["status"] == "unsupported"
    assert claims[2]["reason"] == "reporting_period_mismatch"
    assert claims[3]["claim_type"] == "interpretation"
    assert claims[3]["status"] == "unsupported"
    assert claims[3]["reason"] == "unsupported_interpretation"

    enforced = enforce_claim_grounding("What was 2024 revenue?", "", draft, sources=sources)
    assert enforced["filtered"] is True
    assert "Total revenue reached $179.5 million in 2024 [1]." in enforced["answer"]
    assert "deliberately understated" not in enforced["answer"]


# ---------------------------------------------------------------------------
# FIX 5 & FIX 6: Table-aware chunking + Scoped FTS5 + Reranker period/GAAP
# ---------------------------------------------------------------------------

def test_fix5_chunker_retains_table_header_and_scale_note_across_splits():
    table_text = (
        "FINANCIAL SUMMARY\n"
        "($ in thousands)\n"
        "Columns: Line Item | 2024 | 2023\n"
        + "\n".join(f"Row {i}: Operating segment revenue item {i} | ${100 + i},000 | ${90 + i},000" for i in range(2, 26))
    )
    chunks = chunk_text(table_text, chunk_size=420, overlap=60)
    assert len(chunks) >= 2
    for ch in chunks:
        assert "Columns: Line Item | 2024 | 2023" in ch
        assert "($ in thousands)" in ch


def test_fix6_scoped_keyword_search_avoids_cross_doc_starvation(monkeypatch, tmp_path):
    from app.core import config
    from app.storage import database as db
    from app.retrieval import store

    data = tmp_path / "data"
    for name in ("uploads", "extracted", "metadata", "logs", "jobs"):
        monkeypatch.setattr(config.settings, f"{name}_path", data / name)
    monkeypatch.setattr(config.settings, "chroma_path", data / "chroma_db")
    monkeypatch.setattr(config.settings, "data_path", data)
    monkeypatch.setattr(config.settings, "sqlite_path", data / "metadata" / "documents.sqlite3")
    db.initialize()

    noise = [
        {
            "id": f"doc_other:{i}",
            "text": f"Consolidated revenue summary record {i} annual disclosures",
            "metadata": {"document_id": "doc_other", "owner_id": "local", "filename": "other.pdf", "source_location": f"Page {i+1}"},
        }
        for i in range(15)
    ]
    target = {
        "id": "doc_target:0",
        "text": "Consolidated revenue was $42.5 million in FY2024",
        "metadata": {"document_id": "doc_target", "owner_id": "local", "filename": "target.pdf", "source_location": "Page 3"},
    }
    db.index_chunks(noise + [target])

    hits = store.search_keyword("Consolidated revenue", owner_id="local", limit=5, document_id="doc_target")
    assert len(hits) == 1
    assert hits[0]["metadata"]["document_id"] == "doc_target"


def test_fix6_reranker_prefers_matching_period_and_gaap_basis(monkeypatch):
    monkeypatch.setattr("app.retrieval.reranker._bge_pair_scores", lambda q, items: [0.5] * len(items))
    hits = [
        {"id": "c_gaap", "text": "GAAP gross margin was 70% in 2024.", "similarity": 0.70, "metadata": {"document_id": "d1", "source_location": "Page 1"}},
        {"id": "c_nongaap", "text": "Non-GAAP gross margin was 75% in 2024.", "similarity": 0.70, "metadata": {"document_id": "d1", "source_location": "Page 2"}},
    ]
    ranked = rerank("What was Non-GAAP gross margin in 2024?", hits)
    assert ranked[0]["id"] == "c_nongaap"


# ---------------------------------------------------------------------------
# FIX 7, FIX 8 & Section 5 Security
# ---------------------------------------------------------------------------

def test_fix7_ollama_keep_alive_uses_configured_int_minus_one(monkeypatch):
    from app.retrieval import ollama

    captured = {}
    monkeypatch.setattr(ollama.settings, "ollama_keep_alive", "-1")
    monkeypatch.setattr(ollama.settings, "require_remote_ollama", True)
    monkeypatch.setattr(ollama.settings, "ollama_host", "http://192.168.1.50:11434")
    monkeypatch.setattr(ollama.settings, "ollama_base_url", "http://192.168.1.50:11434")
    monkeypatch.setattr(ollama.settings, "llm_backend", "ollama")

    def fake_request(model, path, payload, timeout):
        captured["payload"] = payload
        return {"response": "ok"}

    monkeypatch.setattr(ollama, "_request_model", fake_request)
    out = ollama.generate("ping")
    assert out == "ok"
    assert captured["payload"]["keep_alive"] == -1


def test_fix8_requirements_and_docs_match_onnx_remote_ollama():
    root = Path(__file__).resolve().parents[1]
    reqs = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "onnxruntime" in reqs
    assert "tokenizers" in reqs
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "LLM_BACKEND=llama_cpp" not in readme
    assert "REQUIRE_REMOTE_OLLAMA" in readme


def test_section5_optional_api_token_and_rate_limiting(monkeypatch):
    import app.main as main

    monkeypatch.setattr(main, "list_docs", lambda *_args: [])
    monkeypatch.setattr(main, "collection", lambda: types.SimpleNamespace(count=lambda: 0))
    monkeypatch.setattr(main, "status", lambda: {"available": True, "generation_model_available": True, "embedding_model_available": True})
    monkeypatch.setattr(main, "cache_stats", lambda: {"enabled": True, "entries": 0})
    monkeypatch.setattr(main.settings, "api_access_token", "secret-lan-token-123")
    monkeypatch.setattr(main.settings, "rate_limit_requests_per_minute", 2)
    main._RATE_BUCKETS.clear()

    client = TestClient(main.app)
    assert client.get("/health").status_code == 200
    assert client.get("/documents").status_code == 401
    assert client.get("/documents", headers={"Authorization": "Bearer secret-lan-token-123"}).status_code == 200
    assert client.get("/documents", headers={"X-API-Key": "secret-lan-token-123"}).status_code == 200

    # Rate limit enforcement on /admin/recovery-events
    monkeypatch.setattr(main.db, "recovery_events", lambda: [])
    hdr = {"X-API-Key": "secret-lan-token-123"}
    assert client.get("/admin/recovery-events", headers=hdr).status_code == 200
    assert client.get("/admin/recovery-events", headers=hdr).status_code == 200
    r3 = client.get("/admin/recovery-events", headers=hdr)
    assert r3.status_code == 429
    assert r3.headers.get("retry-after") == "60"
