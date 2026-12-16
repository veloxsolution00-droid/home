from __future__ import annotations

from app.core.config import settings
from app.rag.chat import (
    RESPONSE_MODES,
    _compute_output_token_budget,
    _has_multiple_query_clauses,
    _named_documents_in_corpus,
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


def test_single_doc_comparison_and_multi_clause_keep_full_budget_and_pool(monkeypatch):
    from app.rag import chat
    from app.retrieval import pipeline

    monkeypatch.setattr(settings, "cache_enabled", False)
    monkeypatch.setattr(settings, "verify_answers", False)
    monkeypatch.setattr(settings, "answer_max_tokens", 480)
    monkeypatch.setattr(settings, "top_k", 6)
    monkeypatch.setattr(chat, "indexed_vocabulary", lambda: [])
    monkeypatch.setattr(
        chat,
        "list_docs",
        lambda _owner="local": [{
            "document_id": "doc1",
            "filename": "10_Product Datasheet.pdf",
            "chunk_count": 8,
            "processing_status": "indexed",
            "indexing_status": "complete",
        }],
    )
    monkeypatch.setattr(chat, "_attach_adjacent_chunk_context", lambda *_args, **_kwargs: 0)

    chunks = [
        {
            "id": f"doc1:{idx}",
            "text": (
                f"Standard tier feature {idx} supports manual alerts on local servers."
                if idx % 2 == 0
                else f"Enterprise tier feature {idx} adds automated orchestration and cluster failover."
            ),
            "similarity": 0.90 - idx * 0.02,
            "semantic_similarity": 0.90 - idx * 0.02,
            "lexical_similarity": 0.75,
            "metadata": {
                "document_id": "doc1",
                "filename": "10_Product Datasheet.pdf",
                "source_location": f"Page {idx + 1}",
                "chunk_index": idx,
            },
        }
        for idx in range(6)
    ]

    seen_search_queries = []
    def fake_search(q, **_kwargs):
        seen_search_queries.append(q)
        return list(chunks)

    monkeypatch.setattr(chat, "search", fake_search)

    pool_calls = []
    orig_rank = pipeline.rank_candidates_with_diagnostics

    def wrapped_rank(query, candidates, limit=None, pool_limit=None):
        pool_calls.append({"query": query, "pool_limit": pool_limit})
        for cand in candidates:
            cand["rerank_score"] = cand.get("similarity", 0.5)
        return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True), {"reranking_seconds": 0.01}

    monkeypatch.setattr(pipeline, "rank_candidates_with_diagnostics", wrapped_rank)

    gen_calls = []
    def fake_generate(prompt, num_predict=None, system_prompt=None):
        gen_calls.append({"prompt": prompt, "num_predict": num_predict})
        return (
            "Standard tier supports manual alerts on local servers [1], "
            "while Enterprise tier adds automated orchestration and cluster failover [2]."
        )

    monkeypatch.setattr(chat, "_safe_generate", fake_generate)

    # 1. Narrow simple factual on small doc -> pool_limit=6 (<=12 chunks), <= 2 chunks, compact num_predict
    res_simple = chat._answer_one_impl("What alerts does Standard tier support?", {"doc1"}, "local", scope_mode="selected")
    assert res_simple["status"] == "success"
    assert pool_calls[-1]["pool_limit"] == 6
    assert res_simple["retrieval"]["selected_chunks"] <= 2
    assert gen_calls[-1]["num_predict"] == 264
    assert gen_calls[-1]["prompt"].index("QUESTION TYPE:") < gen_calls[-1]["prompt"].index("<EVIDENCE>")

    # 2. Concise comparison on a single document -> full rerank pool (None), > 3 chunks, full comparison num_predict (480)
    seen_search_queries.clear()
    res_comp = chat._answer_one_impl("Compare Standard vs Enterprise tier", {"doc1"}, "local", scope_mode="selected")
    assert res_comp["status"] == "success"
    assert pool_calls[-1]["pool_limit"] is None
    assert res_comp["retrieval"]["selected_chunks"] >= 4
    assert gen_calls[-1]["num_predict"] == 480
    assert any("enterprise" in q.lower() and "standard" not in q.lower() for q in seen_search_queries)

    # 3. Single-sentence multi-clause / list query on a single document -> full pool, > 3 chunks, moderate num_predict
    res_multi = chat._answer_one_impl(
        "What are the manual alerts and also how does automated orchestration work in Enterprise tier?",
        {"doc1"},
        "local",
        scope_mode="selected",
    )
    assert res_multi["status"] == "success"
    assert pool_calls[-1]["pool_limit"] is None
    assert res_multi["retrieval"]["selected_chunks"] >= 4
    assert gen_calls[-1]["num_predict"] > 264

    # 4. Multi-question on a single document via answer() -> decomposes & answers both parts cleanly
    multi_q = chat.answer(
        "What does Standard tier support? And what does Enterprise tier add?",
        scope_mode="selected",
        document_ids=["doc1"],
    )
    assert multi_q["status"] == "success"
    assert len(multi_q.get("answers") or []) == 2
    assert multi_q["question_type"] == "multi_question"
    assert "Standard tier" in multi_q["answer"]
    assert "Enterprise tier" in multi_q["answer"]
    assert orig_rank is not None


def test_layman_sufficiency_acronym_grounding_and_pronoun_ambiguity():
    from app.rag.ambiguity import detect_question_ambiguity
    from app.rag.chat import _refine_generated_draft, _ungrounded_answer_entities
    from app.rag.sufficiency import INSUFFICIENT, PARTIALLY_SUFFICIENT, SUFFICIENT, assess_evidence_sufficiency

    hits = [
        {
            "id": "h1",
            "text": "Platform Alpha automates alerts for SOC teams and monitors network endpoints.",
            "similarity": 0.62,
            "metadata": {"document_id": "d1", "filename": "alpha.pdf", "source_location": "Page 1"},
        },
        {
            "id": "h2",
            "text": "Platform Beta provides encrypted archive replication for compliance.",
            "similarity": 0.59,
            "metadata": {"document_id": "d2", "filename": "beta.pdf", "source_location": "Page 1"},
        },
    ]

    # 1. Conversational phrasing ("plain words", "actually") must not drop term_coverage into abstention
    v_layman = assess_evidence_sufficiency("In plain words, what does Platform Alpha actually do?", hits[:1])
    assert v_layman["abstain"] is False
    assert v_layman["state"] in (SUFFICIENT, PARTIALLY_SUFFICIENT)

    # 2. "compared to" must be treated as multi-doc comparison rather than requiring single-doc intersection
    v_cmp = assess_evidence_sufficiency("Are there limitations for Alpha compared to Beta?", hits)
    assert v_cmp["abstain"] is False

    # 3. Non-contact email compound ("email spam filtering") on a premise-check must not trigger email/contact abstention
    v_premise = assess_evidence_sufficiency(
        "Does alpha.pdf claim Platform Alpha is only used for email spam filtering?",
        hits[:1],
    )
    assert v_premise["abstain"] is False

    # 4. Bidirectional acronym grounding: evidence has "SOC", answer writes "Security Operations Center"
    ungrounded = _ungrounded_answer_entities(
        "When should teams deploy Platform Alpha?",
        "Teams deploy Platform Alpha in Security Operations Center monitoring workflows [1].",
        "[1] Platform Alpha automates alerts for SOC teams.",
        hits[:1],
    )
    assert ungrounded == []
    # Genuine fabricated entity still rejected
    assert "AcmeCorp" in _ungrounded_answer_entities(
        "When should teams deploy Platform Alpha?",
        "Teams deploy Platform Alpha for AcmeCorp workflows [1].",
        "[1] Platform Alpha automates alerts for SOC teams.",
        hits[:1],
    )

    # 5. Bare pronoun question without history across multiple documents requests clarification
    amb = detect_question_ambiguity("How does it handle alerts?", hits, has_history=False, scope_doc_count=2)
    assert amb is not None and amb["ambiguity_type"] == "entity_reference"
    assert detect_question_ambiguity("How does Platform Alpha handle alerts?", hits, has_history=False, scope_doc_count=2) is None
    assert detect_question_ambiguity("How does it handle alerts?", hits, has_history=True, scope_doc_count=2) is None

    # 6. Echoed prompt negative-meta sentence is stripped during draft refinement
    refined = _refine_generated_draft(
        "Are there limitations?",
        "The evidence does not provide limitations [1]. Therefore, no relevant figures, years, entities, conditions, or sub-parts can be listed from the provided documents.",
        hits[:1],
    )
    assert "no relevant figures" not in refined.lower()
    assert "[1]" in refined


def test_exact_filename_match_does_not_leak_overlapping_corpus_titles():
    docs = [
        {"document_id": "d_rdm", "filename": "2_Remote Device Management (RDM) Datasheet.pdf"},
        {"document_id": "d_mdm", "filename": "32_Mobile Device Management (MDM) .pdf"},
        {"document_id": "d_uesm", "filename": "41_Unified Endpoint Security Management (UESM).pdf"},
    ]
    assert _named_documents_in_corpus(
        "What does 2_Remote Device Management (RDM) Datasheet.pdf state about THE CHALLENGE?",
        docs,
    ) == ["d_rdm"]
    # Whitespace normalization catches double/missing spaces before .pdf
    assert _named_documents_in_corpus(
        "What does 32_Mobile Device Management (MDM).pdf state?",
        docs,
    ) == ["d_mdm"]
    # Multiple exact filenames still return all explicitly named documents for comparison
    assert _named_documents_in_corpus(
        "Compare 2_Remote Device Management (RDM) Datasheet.pdf and 32_Mobile Device Management (MDM) .pdf",
        docs,
    ) == ["d_rdm", "d_mdm"]
    # Without an exact filename, title/token matching continues to work normally
    assert "d_rdm" in _named_documents_in_corpus("What are the Remote Device Management features?", docs)
