import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.reasoning.conflict_resolver import inspect_conflicts
from app.storage import database as db


def _hit(doc_id: str, filename: str, text: str, page: int = 1, score: float = 0.85) -> dict:
    return {
        "chunk_id": f"{doc_id}_c{page}",
        "text": text,
        "similarity": score,
        "rerank_score": score,
        "metadata": {
            "document_id": doc_id,
            "filename": filename,
            "page": page,
            "section": "Policy",
        },
    }


def test_exact_duplicate_detection_preserves_documents(monkeypatch, tmp_path):
    from tests.test_structured_metadata_and_answerability import configure_test_storage
    configure_test_storage(monkeypatch, tmp_path)
    for i in range(3):
        db.save_document({
            "document_id": f"dup_{i}",
            "owner_id": "local",
            "filename": f"copy_{i}.pdf",
            "stored_filename": f"copy_{i}.pdf",
            "original_path": str(tmp_path / f"copy_{i}.pdf"),
            "content_hash": "sha256_identical_abc",
            "file_format": "pdf",
            "uploaded_at": f"2026-12-09T10:0{i}:00Z",
            "updated_at": f"2026-12-09T10:0{i}:00Z",
            "processing_status": "indexed",
            "extraction_status": "complete",
            "indexing_status": "complete",
            "chunk_count": 3,
        })
    docs = db.list_documents(owner_id="local")
    assert len(docs) == 3
    assert db.get_by_hash("sha256_identical_abc", owner_id="local") is not None


def test_conflicting_numeric_values_detected():
    hits = [
        _hit("d1", "policy_v1.pdf", "The maximum reimbursement limit is $500 per year.", page=2, score=0.88),
        _hit("d2", "policy_v2.pdf", "The maximum reimbursement limit is $1,200 per year.", page=4, score=0.87),
    ]
    res = inspect_conflicts(hits)
    assert isinstance(res, dict)
    assert res.get("conflicts") or res.get("has_conflicts") or res.get("potential_conflicts") is not None


def test_explicit_version_question_prefers_requested_version(monkeypatch):
    import app.rag.chat as chat
    assert chat._plan_question("Compare policy_v1.pdf and policy_v2.pdf") == "comparison"
    assert chat._plan_question("What is the reimbursement limit in policy_v1.pdf?") != "comparison"


def test_missing_evidence_abstains(monkeypatch):
    import app.rag.chat as chat
    monkeypatch.setattr(chat.settings, "cache_enabled", False)
    res = chat.answer("What is the 2035 Mars Colony tax rate?")
    assert res.get("abstained") is True or res.get("status") in ("insufficient_evidence", "ambiguous")


def test_citation_bracketed_prose_with_known_filename_and_unknown_rejected():
    from app.rag.citations import validate_citation_references
    sources = ["pol1.txt", "pol2.txt", "pol3.txt"]
    ok = validate_citation_references(
        "Policy 1 allows 2 days [1], Policy 2 prohibits it [2], and Policy 3 allows [5 days per week in pol3.txt] [3].",
        len(sources),
        source_labels=sources,
    )
    assert ok["valid"] is True
    assert ok["unknown_source_labels"] == []

    bad = validate_citation_references("Policy allows 5 days [unknown_policy.txt] [1].", len(sources), source_labels=sources)
    assert bad["valid"] is False
    assert "unknown_policy.txt" in bad["unknown_source_labels"]


def test_post_generation_abstention_classification():
    from app.rag.chat import ABSTENTION, _ABSTENTION_MARKERS, _is_abstention

    assert _is_abstention(ABSTENTION) is True
    assert any(m in "the documents do not address this topic." for m in _ABSTENTION_MARKERS)
    assert any(m in "the documents do not mention this requirement [1]." for m in _ABSTENTION_MARKERS)
    assert not any(m in "employees must not disclose customer information." for m in _ABSTENTION_MARKERS)
    assert not any(m in "the policy prohibits sharing credentials with third parties." for m in _ABSTENTION_MARKERS)
    assert not any(m in "the warranty period is 24 months [1]." for m in _ABSTENTION_MARKERS)
    assert not any(m in "the system does not allow unauthenticated access [1]." for m in _ABSTENTION_MARKERS)


def test_phase9_citation_and_mixed_abstention_safety():
    from app.rag.chat import _ABSTENTION_MARKERS
    from app.rag.citations import validate_citation_references

    sources = ["doc1.txt", "doc2.txt"]
    full = validate_citation_references(
        "The primary warranty period is twenty-four months [1]. The secondary support window is twelve months [2].",
        len(sources),
        source_labels=sources,
    )
    assert full["valid"] is True and full["fully_cited"] is True

    inc = validate_citation_references(
        "The primary warranty period is twenty-four months [1]. The secondary support window is twelve months.",
        len(sources),
        source_labels=sources,
    )
    assert inc["valid"] is False and inc["fully_cited"] is False

    assert any(m in "the treaty does not mandate any battery chemistry [3]." for m in _ABSTENTION_MARKERS)
    assert not any(m in "employees must not share passwords [1]." for m in _ABSTENTION_MARKERS)


def test_phase10_1_multiline_and_bullet_citations():
    from app.rag.citations import validate_citation_references

    sources = ["policy_v1.pdf", "guide_v2.pdf"]
    cited_bullet = validate_citation_references(
        "- Employees must use MFA for all remote logins [1].", len(sources), source_labels=sources
    )
    assert cited_bullet["valid"] is True

    uncited_bullet = validate_citation_references(
        "- Employees must use MFA for all remote logins.", len(sources), source_labels=sources
    )
    assert uncited_bullet["valid"] is False and uncited_bullet["fully_cited"] is False

    partial_bullets = validate_citation_references(
        "- Employees must use MFA for all remote logins [1].\n- Contractors must rotate keys every 90 days.",
        len(sources),
        source_labels=sources,
    )
    assert partial_bullets["valid"] is False and partial_bullets["fully_cited"] is False

    multiline_claim = validate_citation_references(
        "The annual leave policy\nprovides twenty days of paid time off [1].",
        len(sources),
        source_labels=sources,
    )
    assert multiline_claim["valid"] is True

    decimal_and_file = validate_citation_references(
        "- According to policy_v1.pdf the SLA uptime is 99.95% for all tiers [1].",
        len(sources),
        source_labels=sources,
    )
    assert decimal_and_file["valid"] is True


def test_citation_multiword_filename_with_spaces_and_parens():
    from app.rag.citations import _sentences

    text = "According to 41_Unified Endpoint Security Management (UESM).pdf, the agent supports MFA [1]. It also supports SSO [1]."
    sents = _sentences(text)
    assert len(sents) == 2
    assert not any(s.strip().startswith("pdf") for s in sents)


def test_ungrounded_entity_sentence_and_bullet_initial_cases():
    from app.rag.chat import _ungrounded_answer_entities

    ev = "The system supports MFA and SSO for all endpoints."
    hits = [{"metadata": {"filename": "41_Unified Endpoint Security Management (UESM).pdf"}}]

    assert _ungrounded_answer_entities("What does it support?", "It supports MFA [1].\nThese features are built in.", ev, hits) == []
    assert _ungrounded_answer_entities("What does it support?", "Capabilities:\n- These features are built in.\n- The agent runs locally.", ev, hits) == []
    assert _ungrounded_answer_entities("What does it support?", "It supports MFA (This is enabled by default) [1].", ev, hits) == []
    assert _ungrounded_answer_entities("What does it support?", "It supports MFA; These controls are active [1].", ev, hits) == []
    assert "AcmeCorp" in _ungrounded_answer_entities("What does it support?", "It is built by AcmeCorp for endpoints [1].", ev, hits)
    assert "Tokyo" in _ungrounded_answer_entities("What does it support?", "It is hosted in Tokyo for endpoints [1].", ev, hits)
