from __future__ import annotations

import pytest

from app.core.config import settings
from app.rag.chat import _fit_evidence_hits_to_prompt
import app.retrieval.ollama as ollama


def _hit(doc_id: str, text: str, rank: int) -> dict:
    return {
        "id": f"{doc_id}:{rank}",
        "text": text,
        "metadata": {"document_id": doc_id, "filename": f"{doc_id}.pdf", "source_location": f"Page {rank}"},
    }


def test_context_budget_includes_safety_reserve(monkeypatch):
    monkeypatch.setattr(settings, "model_context_tokens", 500)
    monkeypatch.setattr(settings, "context_chars_per_token", 1.0)
    monkeypatch.setattr(settings, "context_safety_tokens", 100)

    result = ollama.validate_prompt_context_budget("x" * 350, "", max_output_tokens=100)

    assert result["estimated_total_tokens"] == 550
    assert result["within_budget"] is False


def test_prompt_fitting_drops_low_rank_chunks_but_keeps_citation_alignment(monkeypatch):
    monkeypatch.setattr(settings, "model_context_tokens", 640)
    monkeypatch.setattr(settings, "context_chars_per_token", 2.0)
    monkeypatch.setattr(settings, "context_safety_tokens", 50)
    hits = [
        _hit("doc-a", "A" * 300, 1),
        _hit("doc-a", "B" * 300, 2),
        _hit("doc-a", "C" * 300, 3),
    ]

    result = _fit_evidence_hits_to_prompt(
        hits,
        lambda evidence, _hits: "Q: what?\n<EVIDENCE>\n" + evidence + "\n</EVIDENCE>",
        max_tokens=100,
    )

    assert result["fits"] is True
    assert result["dropped_chunks"] == 1
    assert [hit["id"] for hit in result["hits"]] == ["doc-a:1", "doc-a:2"]
    assert "[1] doc-a.pdf (Page 1)" in result["evidence"]
    assert "[2] doc-a.pdf (Page 2)" in result["evidence"]
    assert "[3] doc-a.pdf (Page 3)" not in result["evidence"]


def test_prompt_fitting_preserves_every_document_in_comparison_or_fails_closed(monkeypatch):
    monkeypatch.setattr(settings, "model_context_tokens", 650)
    monkeypatch.setattr(settings, "context_chars_per_token", 2.0)
    monkeypatch.setattr(settings, "context_safety_tokens", 50)
    hits = [
        _hit("doc-a", "A" * 300, 1),
        _hit("doc-a", "B" * 300, 2),
        _hit("doc-b", "C" * 300, 1),
    ]
    build = lambda evidence, _hits: "Compare both documents.\n<EVIDENCE>\n" + evidence + "\n</EVIDENCE>"

    fitted = _fit_evidence_hits_to_prompt(
        hits, build, max_tokens=100, preserve_document_coverage=True
    )
    assert fitted["fits"] is True
    assert {hit["metadata"]["document_id"] for hit in fitted["hits"]} == {"doc-a", "doc-b"}
    assert fitted["dropped_chunks"] == 1

    monkeypatch.setattr(settings, "model_context_tokens", 500)
    impossible = _fit_evidence_hits_to_prompt(
        [_hit("doc-a", "A" * 1200, 1), _hit("doc-b", "B" * 1200, 1)],
        build, max_tokens=100, preserve_document_coverage=True,
    )
    assert impossible["fits"] is False
    assert impossible["dropped_chunks"] == 0
    assert len(impossible["hits"]) == 2


def test_generate_rejects_over_budget_prompt_before_model_request(monkeypatch):
    monkeypatch.setattr(settings, "model_context_tokens", 500)
    monkeypatch.setattr(settings, "context_chars_per_token", 1.0)
    monkeypatch.setattr(settings, "context_safety_tokens", 50)
    monkeypatch.setattr(ollama, "_resolve_ollama_base_url", lambda: "http://127.0.0.1:11434")

    with pytest.raises(ollama.OllamaUnavailableError, match="exceeds the configured model context"):
        ollama.generate("x" * 500, num_predict=100)
