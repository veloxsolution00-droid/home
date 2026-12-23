"""Comprehensive smoke & regression suite covering core RAG, verification, timeout, and API paths."""
from __future__ import annotations

import os
import time

from app.core.config import Settings, resolve_verification_mode
from app.ingestion.extractor import SUPPORTED
from app.rag import chat
from app.rag.answer_validator import validate_answer
from app.rag.planner import _is_morphological_variant
from app.rag.verification import (
    VERDICT_FAIL,
    VERDICT_INCONCLUSIVE,
    VERDICT_PASS,
    _format_claim_pairs_within_budget,
    _is_structural_unit,
    verify_claims,
)
from app.reasoning.answer_planner import analyze_output_budget
from app.retrieval import ollama as ollama_mod


def test_config_cpu_thread_limits_and_defaults():
    cpu_cap = max(2, int(os.cpu_count() or 4))
    s_default = Settings(_env_file=None, require_remote_ollama=False, ollama_host="http://127.0.0.1:11434")
    assert s_default.llm_threads == min(4, cpu_cap)
    assert s_default.max_query_latency_seconds == 150.0

    s_clamped = Settings(
        _env_file=None,
        require_remote_ollama=False,
        ollama_host="http://127.0.0.1:11434",
        llm_threads=99,
        onnx_threads=99,
        ingestion_workers=99,
    )
    assert 1 <= s_clamped.llm_threads <= cpu_cap
    assert 1 <= s_clamped.onnx_threads <= cpu_cap
    assert 1 <= s_clamped.ingestion_workers <= max(2, cpu_cap // 2)
    assert resolve_verification_mode(s_default) in {"off", "selective", "always"}


def test_supported_document_formats_are_universal():
    for ext in (".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx", ".pptx", ".html", ".json", ".png", ".jpg"):
        assert ext in SUPPORTED


def test_dynamic_output_token_budgets():
    s = Settings(
        _env_file=None,
        require_remote_ollama=False,
        ollama_host="http://127.0.0.1:11434",
        dynamic_output_budget_enabled=True,
    )
    factual = analyze_output_budget("What is EDR?", config=s)
    assert factual["output_token_budget"] == 128

    defn = analyze_output_budget("Define endpoint detection.", config=s)
    assert defn["output_token_budget"] == 128

    comp = analyze_output_budget("Compare Mina Murray and Lucy Westenra.", config=s)
    assert comp["output_token_budget"] == s.budget_comparison_tokens

    expl = analyze_output_budget("Explain how continuous monitoring works.", config=s)
    assert expl["output_token_budget"] == -1


def test_morphological_variants_not_treated_as_typos():
    assert _is_morphological_variant("compare", "compared")
    assert _is_morphological_variant("explain", "explained")
    assert _is_morphological_variant("describe", "described")
    assert _is_morphological_variant("analyze", "analyzed")
    assert not _is_morphological_variant("proces", "process")


def test_timeout_classification_and_remaining_budget(monkeypatch):
    assert chat._is_generation_timeout("Local Ollama timed out after 110.4 seconds.")
    assert chat._is_generation_timeout("ReadTimeout: HTTPConnectionPool read timed out")
    assert not chat._is_generation_timeout("Ollama returned an empty generation.")
    assert not chat._is_generation_timeout(None)

    monkeypatch.setattr(chat.settings, "max_query_latency_seconds", 120.0)
    rem = chat._remaining_latency_budget(time.perf_counter() - 117.0)
    assert rem is not None and 0.0 < rem <= 5.0

    monkeypatch.setattr(chat.settings, "max_query_latency_seconds", 0.0)
    assert chat._remaining_latency_budget(time.perf_counter()) is None


def test_extractive_fallback_skips_headers_and_keeps_numeric_facts():
    hits = [
        {"text": "Letter, Lucy Westenra to Mina Murray.", "metadata": {"filename": "novel.pdf"}},
        {"text": "Mina Murray organizes the journals while Lucy Westenra is gentle.", "metadata": {"filename": "novel.pdf"}},
    ]
    extracted = chat._extractive_answer_for_question("Compare Mina Murray and Lucy Westenra.", hits)
    assert extracted is not None
    assert "Letter, Lucy Westenra to Mina Murray" not in extracted

    header_only = [{"text": "Letter, Lucy Westenra to Mina Murray.", "metadata": {"filename": "novel.pdf"}}]
    assert chat._extractive_answer_for_question("Compare Mina Murray and Lucy Westenra.", header_only) is None

    numeric = [{"text": "Total revenue reached 42 million.", "metadata": {"filename": "report.pdf"}}]
    assert "42 million" in (chat._extractive_answer_for_question("What was the total revenue?", numeric) or "")


def test_generation_timeout_returns_processing_error_not_fake_success(monkeypatch):
    hits = [
        {
            "id": "h1",
            "text": "Letter, Lucy Westenra to Mina Murray.",
            "similarity": 0.9,
            "metadata": {"filename": "novel.pdf", "document_id": "doc-1", "source_location": "page 1"},
        },
        {
            "id": "h2",
            "text": "Mina Murray wrote carefully in her journal while Lucy Westenra awaited her suitors.",
            "similarity": 0.85,
            "metadata": {"filename": "novel.pdf", "document_id": "doc-1", "source_location": "page 2"},
        },
    ]

    def _raise_timeout(*_args, **_kwargs):
        raise ollama_mod.OllamaUnavailableError(
            "Local Ollama at http://127.0.0.1:11434 timed out while using model 'qwen2.5:3b' after 110.3 seconds."
        )

    monkeypatch.setattr(chat.settings, "cache_enabled", False)
    monkeypatch.setattr(chat.settings, "min_similarity", 0.25)
    monkeypatch.setattr(chat.settings, "top_k", 5)
    monkeypatch.setattr(chat.settings, "max_query_latency_seconds", 120.0)
    monkeypatch.setattr(chat, "search", lambda *a, **kw: hits)
    monkeypatch.setattr(chat, "generate", _raise_timeout)

    result = chat._answer_one("Compare Mina Murray and Lucy Westenra.", {"doc-1"}, "local", scope_mode="selected", target_document_ids=["doc-1"])
    assert result["status"] == "processing_error"
    assert result["abstained"] is True
    assert result["retrieval"]["failure_stage"] == "generation_timeout"
    assert "timed out" in result["answer"].lower()
    assert len(result["sources"]) >= 1


def test_verification_three_state_and_structural_handling():
    # Structural lines vs factual lines
    assert _is_structural_unit("## Summary")
    assert _is_structural_unit("**Overview:**")
    assert _is_structural_unit("Here are the key findings:")
    assert not _is_structural_unit("Revenue increased by 25% compared to last year:")
    assert not _is_structural_unit("The total cost is $500:")

    evidence = "[1] a.pdf (Page 1):\nMina Murray wrote five entries.\n\n[2] b.pdf (Page 2):\nBackground note."
    # Uncited heading/intro skipped -> PASS
    diag_pass = {}
    assert verify_claims(
        "How many entries?",
        evidence,
        "## Summary\nHere are the key findings:\nMina wrote 5 entries [1, 2].",
        diag_pass,
        generate_fn=lambda *a, **kw: "YES",
        enabled=True,
    ) is True
    assert diag_pass["status"] == VERDICT_PASS

    # Ambiguous/empty -> INCONCLUSIVE (never auto-PASS)
    for raw, reason in [("", "empty_verifier_response"), ("PARTIALLY", "unparseable_verifier_response")]:
        diag_inc = {}
        assert verify_claims(
            "How many entries?",
            evidence,
            "Mina wrote 5 entries [1].",
            diag_inc,
            generate_fn=lambda *a, r=raw, **kw: r,
            enabled=True,
        ) is False
        assert diag_inc["status"] == VERDICT_INCONCLUSIVE
        assert diag_inc["inconclusive_reason"] == reason

    # Invalid citation / uncited factual sentence / NO verdict -> FAIL
    diag_bad = {}
    assert verify_claims(
        "How many entries?",
        evidence,
        "Mina wrote 5 entries [99].",
        diag_bad,
        generate_fn=lambda *a, **kw: "YES",
        enabled=True,
    ) is False
    assert diag_bad["status"] == VERDICT_FAIL

    diag_uncited = {}
    assert verify_claims(
        "How many entries?",
        evidence,
        "Mina wrote 5 entries.",
        diag_uncited,
        generate_fn=lambda *a, **kw: "YES",
        enabled=True,
    ) is False
    assert diag_uncited["status"] == VERDICT_FAIL


def test_verification_water_filling_preserves_tail_evidence():
    filler = "Unrelated administrative boilerplate text. " * 100
    long_block = f"[1] contract.pdf (Page 9):\n{filler}The approved payout ceiling is 42 million dollars."
    short_block = "[2] note.pdf (Page 1):\nPolicy is active."
    formatted = _format_claim_pairs_within_budget(
        [
            ("The payout ceiling is 42 million dollars [1].", [long_block]),
            ("Policy is active [2].", [short_block]),
        ],
        total_budget=1200,
    )
    assert "42 million dollars" in formatted[0]
    assert "Policy is active." in formatted[1]


def test_citation_validation_accepts_valid_and_rejects_phantom():
    ok = validate_answer("Revenue was 10 million [1]. Margin was 20% [2].", 2, ["a.pdf", "b.pdf"])
    assert ok["valid"] is True
    assert ok["references_valid"] is True

    bad = validate_answer("Revenue was 10 million [5].", 2, ["a.pdf", "b.pdf"])
    assert bad["references_valid"] is False


def test_chat_stream_endpoint_emits_sse_status_tokens_and_done(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_mod

    def _fake_answer(question, **_kwargs):
        from app.rag.chat import _STREAM_STATUS_CALLBACK, _STREAM_TOKEN_CALLBACK

        st = _STREAM_STATUS_CALLBACK.get()
        tk = _STREAM_TOKEN_CALLBACK.get()
        if callable(st):
            st("generating")
        if callable(tk):
            tk("Hello ")
            tk("world")
        return {
            "question": question,
            "status": "success",
            "answer": "Hello world [1].",
            "sources": [],
            "abstained": False,
        }

    monkeypatch.setattr(main_mod, "answer", _fake_answer)
    client = TestClient(main_mod.app)
    resp = client.post("/chat/stream", json={"question": "Say hello", "scope_mode": "general"})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers.get("content-type", "")
    body = resp.text
    assert "event: status" in body
    assert "event: token" in body
    assert '"delta": "Hello "' in body
    assert '"delta": "world"' in body
    assert "event: done" in body
    assert '"answer": "Hello world [1]."' in body


def test_ungrounded_entities_skips_markdown_headings_but_catches_real_hallucinations():
    ev = "[1] rdm.pdf (Page 1):\nRDM provides remote troubleshooting and configuration updates."
    hits = [{"metadata": {"filename": "rdm.pdf"}}]
    # Generic Markdown heading / bold label should not cause false rejection.
    ans_ok = (
        "### Explicit Assumptions\n"
        "**Summary:** The solution provides remote troubleshooting and updates [1]."
    )
    assert chat._ungrounded_answer_entities("What does RDM provide?", ans_ok, ev, hits) == []
    # Real ungrounded proper noun inside body prose must still be caught.
    ans_bad = "### Summary\nThe solution is built by Microsoft for remote troubleshooting [1]."
    assert "Microsoft" in chat._ungrounded_answer_entities("What does RDM provide?", ans_bad, ev, hits)
