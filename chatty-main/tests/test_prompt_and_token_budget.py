from __future__ import annotations

from app.core.config import settings
from app.rag.chat import (
    RESPONSE_MODES,
    _compute_output_token_budget,
    _has_multiple_query_clauses,
)
from app.rag.prompts import answer_instructions


def test_answer_instructions_preserves_safeguards_without_duplication():
    comp = answer_instructions("comparison")
    assert "same criteria" in comp
    assert "Cite evidence" in comp or "cite evidence" in comp
    assert "never transfer a relation" in comp
    assert "not found in the supplied documents" in comp
    assert comp.lower().count("same criteria") == 1

    scen = answer_instructions("scenario")
    assert "explicit document facts with citations" in scen
    assert "assumptions supplied by the user" in scen
    assert "Never infer permission from silence" in scen
    assert scen.lower().count("silence") == 1

    summ = answer_instructions("summary")
    assert "exceptions" in summ
    assert "cite each factual claim" in summ
    assert summ.lower().count("synthesize") == 1

    fact = answer_instructions("factual")
    assert "original meaning" in fact


def test_compute_output_token_budget_scales_by_complexity(monkeypatch):
    monkeypatch.setattr(settings, "answer_max_tokens", 480)
    mode_cfg = RESPONSE_MODES["normal"]
    ctx_cap = 2560

    simple = _compute_output_token_budget(
        mode_key="normal",
        mode_cfg=mode_cfg,
        ctx_cap=ctx_cap,
        task_type="factual",
        question="What is DBSM?",
        scope_mode="selected",
        distinct_doc_count=1,
        subquestion_count=1,
        has_multiple_clauses=False,
    )
    multipart = _compute_output_token_budget(
        mode_key="normal",
        mode_cfg=mode_cfg,
        ctx_cap=ctx_cap,
        task_type="explanation",
        question="How does Patch Management prioritize vulnerabilities and handle automated deployment?",
        scope_mode="collection",
        distinct_doc_count=1,
        subquestion_count=2,
        has_multiple_clauses=True,
    )
    compare = _compute_output_token_budget(
        mode_key="normal",
        mode_cfg=mode_cfg,
        ctx_cap=ctx_cap,
        task_type="comparison",
        question="Compare SIEM and SOAR.",
        scope_mode="compare",
        distinct_doc_count=2,
        subquestion_count=1,
        has_multiple_clauses=False,
    )

    assert simple < multipart < compare
    assert compare == 480

    # Non-comparison query spanning multiple hits stays in moderate tier rather than comparison tier
    multi_hit_factual = _compute_output_token_budget(
        mode_key="normal",
        mode_cfg=mode_cfg,
        ctx_cap=ctx_cap,
        task_type="factual",
        question="What does 10_DBSM Datasheet.pdf state about governance?",
        scope_mode="collection",
        distinct_doc_count=3,
        subquestion_count=1,
        has_multiple_clauses=False,
    )
    assert simple < multi_hit_factual < compare

    # Tiers scale proportionally when ANSWER_MAX_TOKENS is raised (no fixed ceiling clamp)
    monkeypatch.setattr(settings, "answer_max_tokens", 1000)
    scaled_simple = _compute_output_token_budget(
        mode_key="normal", mode_cfg=mode_cfg, ctx_cap=ctx_cap,
        task_type="factual", question="What is the policy?",
    )
    scaled_multipart = _compute_output_token_budget(
        mode_key="normal", mode_cfg=mode_cfg, ctx_cap=ctx_cap,
        task_type="explanation", question="How does it work?",
    )
    assert scaled_simple == 550
    assert scaled_multipart == 800

    # Explicit override and non-normal modes retain their ceilings
    assert _compute_output_token_budget(
        mode_key="normal",
        mode_cfg=mode_cfg,
        ctx_cap=ctx_cap,
        explicit_max_tokens=150,
    ) == 150
    assert _compute_output_token_budget(
        mode_key="detailed",
        mode_cfg=RESPONSE_MODES["detailed"],
        ctx_cap=ctx_cap,
    ) == RESPONSE_MODES["detailed"]["max_tokens"]


def test_has_multiple_query_clauses_detection():
    assert _has_multiple_query_clauses("What is SIEM?") is False
    assert _has_multiple_query_clauses("What is SIEM? And how does it alert?", {"question_markers": 2}) is True
    assert _has_multiple_query_clauses("What is SIEM and how does it correlate alerts?") is True


def test_single_doc_string_id_prompt_and_num_predict(monkeypatch):
    from app.rag import chat

    captured = {}

    monkeypatch.setattr(settings, "cache_enabled", False)
    monkeypatch.setattr(settings, "verify_answers", False)
    monkeypatch.setattr(settings, "answer_max_tokens", 480)
    monkeypatch.setattr(chat, "indexed_vocabulary", lambda: [])
    monkeypatch.setattr(chat, "list_docs", lambda _owner="local": [{"document_id": "doc1", "filename": "10_DBSM Datasheet.pdf", "chunk_count": 8}])
    monkeypatch.setattr(
        chat,
        "search",
        lambda *_args, **_kwargs: [
            {
                "id": "doc1:0",
                "text": "Database Security Management (DBSM) monitors and secures database access and activity.",
                "similarity": 0.92,
                "semantic_similarity": 0.92,
                "lexical_similarity": 0.85,
                "rerank_score": 0.92,
                "metadata": {"document_id": "doc1", "filename": "10_DBSM Datasheet.pdf", "source_location": "Page 1", "chunk_index": 0},
            }
        ],
    )
    monkeypatch.setattr(chat, "_attach_adjacent_chunk_context", lambda *_args, **_kwargs: 0)

    def fake_generate(prompt, num_predict=None, system_prompt=None):
        captured["prompt"] = prompt
        captured["num_predict"] = num_predict
        captured["system_prompt"] = system_prompt
        return "DBSM monitors and secures database access and activity [1]."

    monkeypatch.setattr(chat, "_safe_generate", fake_generate)

    res = chat._answer_one_impl("What is DBSM?", {"doc1"}, "local", scope_mode="selected")

    assert res["status"] == "success"
    assert res["abstained"] is False
    assert captured["num_predict"] < 480
    # Verify safeguards remain present in system_prompt while duplicated footer was removed
    sys_p = captured["system_prompt"]
    assert "ONLY <EVIDENCE>" in sys_p
    assert "never invent unsupported facts" in sys_p
    assert "answer only supported parts and state plainly what is missing" in sys_p
    assert "passage number in brackets (e.g. [1])" in sys_p
    assert "never using placeholders like $XX" not in captured["prompt"]
