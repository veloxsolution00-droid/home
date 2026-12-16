from __future__ import annotations

from app.rag.sufficiency import INSUFFICIENT, SUFFICIENT, _salient_anchors, assess_evidence_sufficiency


def test_salient_anchors_ignores_sentence_initial_ordinary_words():
    assert "how" not in _salient_anchors("How can we avoid manual triage?")
    assert "our" not in _salient_anchors("Our database keeps breaking in production.")
    assert "passwords" not in _salient_anchors("Passwords were leaked on underground sites.")

    # Uppercase acronyms and multi-word proper nouns at sentence start remain preserved
    assert "dbsm" in _salient_anchors("DBSM manages schema drift.")
    assert {"reserve", "bank"} <= _salient_anchors("Reserve Bank published the circular.")


def test_sufficiency_does_not_abstain_on_layman_sentence_openers():
    hits = [
        {
            "id": "c1",
            "text": (
                "Dark web monitoring detects leaked employee and customer credentials "
                "across underground dark web sites and forums."
            ),
            "similarity": 0.81,
            "metadata": {"document_id": "d1", "filename": "monitoring.pdf"},
        }
    ]
    verdict = assess_evidence_sufficiency(
        "How can we detect if employee or customer passwords were leaked on underground dark web sites?",
        hits,
    )
    assert verdict["abstain"] is False
    assert verdict["state"] in (SUFFICIENT, "partially_sufficient")

    # Unanswerable query naming an absent organization still abstains
    absent = assess_evidence_sufficiency(
        "How much revenue did AcmeCorp report in 2025?",
        hits,
    )
    assert absent["abstain"] is True
    assert absent["state"] == INSUFFICIENT


def test_named_documents_ignores_single_generic_word_of_multi_word_title():
    from app.rag.chat import _named_documents_in_corpus

    docs = [
        {
            "document_id": "nips",
            "filename": "30_Network Intrusion Prevention System (NIPS).pdf",
            "source_metadata": {"document_aliases": {"aliases": ["network intrusion prevention system"], "upper_acronyms": ["NIPS"], "primary_years": []}},
        },
        {
            "document_id": "anti_apt",
            "filename": "16_Anti-APT.pdf",
            "source_metadata": {"document_aliases": {"aliases": [], "upper_acronyms": ["APT"], "primary_years": []}},
        },
        {
            "document_id": "dam",
            "filename": "24_Database Activity Monitoring (DAM) Datasheet.pdf",
            "source_metadata": {"document_aliases": {"aliases": ["database activity monitoring"], "upper_acronyms": ["DAM"], "primary_years": []}},
        },
    ]

    # Single topic word ("network", "database") inside multi-word titles must not lock scope
    assert _named_documents_in_corpus("How do attackers hide inside our network for months?", docs) == []
    assert _named_documents_in_corpus("Our database keeps breaking during direct production changes.", docs) == []

    # Explicit acronyms or multi-word titles still resolve
    assert _named_documents_in_corpus("What does NIPS provide?", docs) == ["nips"]
    assert _named_documents_in_corpus("How does Database Activity Monitoring work?", docs) == ["dam"]

    # Generic nouns like "management" in "23_Log Management.pdf" must not lock collection search
    log_docs = [
        {"document_id": "log", "filename": "23_Log Management.pdf", "source_metadata": {"document_aliases": {"aliases": [], "upper_acronyms": [], "primary_years": []}}},
    ]
    assert _named_documents_in_corpus("Compare IT Operations Management and Observability.", log_docs) == []


def test_aggregate_citation_validation_and_boilerplate_helpers():
    from app.rag.chat import (
        _aggregate_citation_validation,
        _format_evidence_blocks,
        _shared_boilerplate_tie,
    )

    agg = _aggregate_citation_validation([
        {"citation_validation": {"valid": True, "references_valid": True, "fully_cited": True, "citation_coverage": 1.0}},
        {"citation_validation": {"valid": True, "references_valid": True, "fully_cited": False, "citation_coverage": 0.5}},
    ])
    assert agg["valid"] is True
    assert agg["references_valid"] is True
    assert agg["fully_cited"] is False

    shared_line = "Standard support add-on provides 15-minute SLA 24x7x365 coverage across regions."
    hits = [
        {"text": f"Unique point A.\n{shared_line}", "metadata": {"document_id": "d1", "filename": "a.pdf", "source_location": "Page 1"}},
        {"text": f"Unique point B.\n{shared_line}", "metadata": {"document_id": "d2", "filename": "b.pdf", "source_location": "Page 1"}},
        {"text": f"Unique point C.\n{shared_line}", "metadata": {"document_id": "d3", "filename": "c.pdf", "source_location": "Page 1"}},
        {"text": f"Unique point D.\n{shared_line}", "metadata": {"document_id": "d4", "filename": "d.pdf", "source_location": "Page 1"}},
    ]
    formatted = _format_evidence_blocks(hits)
    assert formatted.count(shared_line) == 1
    assert _shared_boilerplate_tie(hits) is True

    distinct_hits = [
        {"text": "Alpha clause specifies annual retention audit policies.", "metadata": {}},
        {"text": "Beta contract establishes quarterly vendor security onboarding.", "metadata": {}},
        {"text": "Gamma standard defines encrypted backup recovery intervals.", "metadata": {}},
        {"text": "Delta policy mandates multi-factor admin authentication rules.", "metadata": {}},
    ]
    assert _shared_boilerplate_tie(distinct_hits) is False


def test_reranker_pool_cap_and_single_conditional_not_split(monkeypatch):
    from app.retrieval import pipeline
    from app.question.query_planner import plan_question

    seen = {}

    def fake_rerank(query, candidates, limit=None):
        seen["count"] = len(candidates)
        return candidates[: (limit or len(candidates))]

    monkeypatch.setattr(pipeline, "rerank", fake_rerank)
    many = [
        {"id": f"c{i}", "text": f"Passage {i} text", "similarity": 0.9 - i * 0.005, "metadata": {}}
        for i in range(60)
    ]
    pipeline.rank_candidates_with_diagnostics("test query", many, limit=6)
    assert seen["count"] == 28

    plan = plan_question(
        "Suppose an engineering team ships containers with open-source dependencies without an SBOM; what visibility risk occurs?"
    )
    assert plan["decomposed"] is False
    assert plan["planned_parts"] == 1


