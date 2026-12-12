"""Tests for universal, non-hardcoded document intelligence across formats and domains."""
from __future__ import annotations

import pytest

from app.ingestion.classify import detect_document_type
from app.ingestion.doc_aliases import extract_document_aliases
from app.ingestion.extractor import iter_extract
from app.rag.planner import query_variants
from app.rag.verification import extract_structured_claims
from app.reasoning.comparison import (
    build_comparison_table,
    compare_fields,
    extract_field_observations,
)
from app.reasoning.normalization import check_comparability, parse_numeric_value
from app.retrieval.evidence_selector import matching_acronym_tokens
from app.retrieval.reranker import rerank


def test_generic_doc_aliases_extract_arbitrary_entities_initialisms_and_codes():
    ecb = extract_document_aliases(
        "European Central Bank ANNUAL REPORT 2026 Financial Stability Review",
        "opaque-file-id-991.pdf",
    )
    assert "european central bank" in ecb["aliases"]
    assert "ECB" in ecb["upper_acronyms"]
    assert "ecb 2026" in ecb["aliases"]

    corp = extract_document_aliases(
        "2026 Telemetry Handbook ANNUAL REPORT HYPERION ROBOTICS, INC. For the fiscal year ended December 31, 2026",
        "draft-export.pdf",
    )
    assert "hyperion robotics" in corp["aliases"]
    assert "hyperion robotics 2026" in corp["aliases"]

    spec = extract_document_aliases(
        "Core Protocol Specification RFC-9110 Overview\nDepartment of Network Architecture (DNA)",
        "rfc.txt",
    )
    assert "rfc-9110" in spec["aliases"]
    assert "DNA" in spec["upper_acronyms"]


def test_adaptive_classifier_covers_research_technical_and_manual_documents():
    paper = (
        "Abstract: We evaluate transformer baselines on the GLUE dataset. "
        "Section 1 Introduction. Section 2 Related Work. Section 3 Experimental Setup and Ablation Results. "
        "Theorem 1 and Lemma 2 hold under bounded variance (Smith et al., arXiv, DOI: 10.1000/xyz). References."
    )
    # Layout-only typing: subject matter never decides the type.
    assert detect_document_type(paper, "paper.pdf")["type"] in {"generic", "prose"}

    tech = (
        "REST API Reference\nEndpoint: POST /v1/tokens\nAuthentication via Bearer HTTP header. "
        "JSON request payload schema and required configuration parameters with response code 200. "
        "SDK environment variables guide."
    )
    assert detect_document_type(tech, "api.md")["type"] in {"generic", "prose"}

    manual = (
        "Operator Handbook & User Guide\nPrerequisites: isolate power before maintenance.\n"
        "Installation Setup Procedure:\nStep 1: Verify voltage.\nStep 2: Run diagnostics.\n"
        "WARNING: High temperature surface. See Troubleshooting for error recovery."
    )
    assert detect_document_type(manual, "guide.txt")["type"] in {"generic", "prose"}


def test_html_and_docx_preserve_headings_and_tables(tmp_path):
    html_path = tmp_path / "spec.html"
    html_path.write_text(
        "<html><body>"
        "<h1>System Limits</h1><script>ignored()</script>"
        "<p>Maximum throughput is 500 MB/s.</p>"
        "<h2>Benchmark Table</h2>"
        "<table><tr><th>Region</th><th>Latency</th></tr><tr><td>EU-West</td><td>12 ms</td></tr></table>"
        "</body></html>",
        encoding="utf-8",
    )
    html_blocks = list(iter_extract(html_path))
    combined_html = "\n".join(txt for _loc, txt in html_blocks)
    assert "# System Limits" in combined_html
    assert "## Benchmark Table" in combined_html
    assert "Region | Latency" in combined_html
    assert "EU-West | 12 ms" in combined_html
    assert "ignored()" not in combined_html

    docx = pytest.importorskip("docx")
    docx_path = tmp_path / "architecture.docx"
    doc = docx.Document()
    doc.add_heading("Deployment Architecture", level=1)
    doc.add_paragraph("Services run in isolated worker pools.")
    doc.save(docx_path)
    docx_blocks = list(iter_extract(docx_path))
    assert any("# Deployment Architecture" in txt for _loc, txt in docx_blocks)


def test_rtf_and_yaml_extraction(tmp_path):
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text("service: ingest\ntimeout_ms: 250\n", encoding="utf-8")
    y_blocks = list(iter_extract(yaml_path))
    assert any("timeout_ms: 250" in txt for _loc, txt in y_blocks)

    rtf_path = tmp_path / "note.rtf"
    rtf_path.write_text(r"{\rtf1\ansi Thermal ceiling is 85 W under load.}", encoding="utf-8")
    r_blocks = list(iter_extract(rtf_path))
    assert any("Thermal ceiling is 85 W under load." in txt for _loc, txt in r_blocks)


def test_si_and_computing_unit_normalization_and_comparison():
    obs_kg = parse_numeric_value("2 kg", field_name="Payload Mass")
    obs_g = parse_numeric_value("500 g", field_name="Payload Mass")
    obs_m = parse_numeric_value("500 m", field_name="Cable Length")
    obs_fin = parse_numeric_value("$3.7M", field_name="Revenue")

    assert obs_kg["unit_family"] == "mass"
    assert obs_kg["canonical_unit"] == "g"
    assert obs_kg["canonical_value"] == 2000.0
    assert obs_g["canonical_value"] == 500.0
    assert obs_m["unit_family"] == "length"
    assert obs_fin["currency"] == "USD"
    assert obs_fin["normalized_value"] == 3_700_000.0

    assert check_comparability(obs_kg, obs_g)["comparable"] is True
    assert check_comparability(obs_kg, obs_m)["status"] == "unit_mismatch"
    assert check_comparability(obs_fin, obs_g)["status"] == "unit_mismatch"

    obs_a = extract_field_observations("Payload mass: 2 kg", document_id="d1", document_name="spec_a.txt")
    obs_b = extract_field_observations("Payload mass: 500 g", document_id="d2", document_name="spec_b.txt")
    comps = compare_fields(obs_a + obs_b)
    assert len(comps) == 1
    assert comps[0]["comparable"] is True
    assert comps[0]["delta"] == -1500.0


def test_qualitative_comparison_table_and_inline_acronyms():
    sources = [
        {"filename": "spec_a.md", "source_location": "Section 2", "section_heading": "Auth Flow", "supporting_text": "Uses short-lived JWT tokens with RS256 verification."},
        {"filename": "spec_b.md", "source_location": "Section 4", "section_heading": "Auth Flow", "supporting_text": "Uses opaque session tokens backed by Redis store."},
    ]
    tbl = build_comparison_table([], [], sources=sources)
    assert len(tbl["rows"]) == 2
    assert "Document | Location | Topic / Section | Key Evidence Excerpt" in tbl["markdown"]
    assert "spec_a.md" in tbl["markdown"] and "spec_b.md" in tbl["markdown"]

    assert "fda" in matching_acronym_tokens("Approved by the Food and Drug Administration (FDA) in 2025.")


def test_historical_year_verification_and_generic_role_pin_boost():
    claims = extract_structured_claims(
        "When was the charter signed?",
        "[1] history.txt (Page 2):\nThe charter was drafted and signed in 1789.",
        "The charter was signed in 1776 [1].",
        sources=[{"filename": "history.txt", "source_location": "Page 2", "supporting_text": "The charter was drafted and signed in 1789."}],
    )
    assert claims[0]["status"] == "unsupported"
    assert claims[0]["reason"] == "reporting_period_mismatch"

    hits = [
        {"id": "1", "text": "General background discussion of chief architect operations and planning across departments.", "similarity": 0.78, "semantic_similarity": 0.78, "lexical_similarity": 0.3, "metadata": {"document_id": "d1"}},
        {"id": "2", "text": "CHIEF ARCHITECT: Elena Vance\nSYSTEM LEAD: Marcus Chen\nTechnical leadership roster for the platform.", "similarity": 0.65, "semantic_similarity": 0.65, "lexical_similarity": 0.3, "metadata": {"document_id": "d1"}},
    ]
    ranked = rerank("Who is the Chief Architect?", hits)
    assert ranked[0]["id"] == "2"
    assert ranked[0]["rerank_score"] > ranked[1]["rerank_score"]


def test_query_variants_have_no_corpus_specific_branches():
    v1 = query_variants("What is SLA?")
    assert "SLA definition meaning" in v1
    # No topic-specific synonym branches: variants only reuse the question's own words.
    v2 = query_variants("What club did organizations establish?")
    assert not any("association" in x for x in v2)
