"""Comprehensive tests for Universal General Chat, 4-Way Source Routing, Isolation, Mixed-Source Provenance, and Failure Handling."""
from __future__ import annotations

import pytest


def _fake_hit(doc_id: str, filename: str, loc: str, text: str, sim: float = 0.85, page: int = 1):
    return {
        "id": f"{doc_id}:{loc}:{page}",
        "text": text,
        "similarity": sim,
        "semantic_similarity": sim,
        "lexical_similarity": 0.65,
        "metadata": {
            "document_id": doc_id,
            "filename": filename,
            "source_location": loc,
            "page_number": page,
            "block_index": page - 1,
        },
    }


def _patch_minimal_env(monkeypatch, chat_mod, docs, hits_by_doc):
    monkeypatch.setattr(chat_mod, "list_docs", lambda owner_id="local": docs)
    monkeypatch.setattr(chat_mod, "indexed_vocabulary", lambda: [
        w.lower()
        for doc_hits in hits_by_doc.values()
        for h in doc_hits
        for w in h["text"].split()
        if w.isalpha() and len(w) >= 4
    ])
    monkeypatch.setattr(chat_mod, "embed_query", lambda q: [0.1] * 8)
    monkeypatch.setattr(chat_mod.cache_manager, "lookup_result", lambda *a, **kw: None)
    monkeypatch.setattr(chat_mod.cache_manager, "put_result", lambda *a, **kw: None)

    search_calls = []

    def fake_search(q, owner_id="local", document_id=None):
        search_calls.append({"query": q, "document_id": document_id})
        if document_id is not None:
            return list(hits_by_doc.get(document_id, []))
        return [h for hs in hits_by_doc.values() for h in hs]

    monkeypatch.setattr(chat_mod, "search", fake_search)
    monkeypatch.setattr(chat_mod, "rank_candidates", lambda q, candidates, limit=None: list(candidates)[: (limit or len(candidates))])
    return search_calls


def test_source_mode_router_four_ways_and_priority():
    from app.rag.planner import (
        SOURCE_MODE_GENERAL,
        SOURCE_MODE_MIXED,
        SOURCE_MODE_MULTI,
        SOURCE_MODE_SINGLE,
        classify_source_mode,
    )

    docs = [
        {"document_id": "d1", "filename": "rag_paper.pdf"},
        {"document_id": "d2", "filename": "security_spec.docx"},
    ]

    # 1. Explicit user general overrides everything
    r_gen = classify_source_mode("Summarize rag_paper.pdf", scope_mode="general", indexed_documents=docs, named_document_ids=["d1"])
    assert r_gen["source_mode"] == SOURCE_MODE_GENERAL
    assert r_gen["requires_retrieval"] is False

    # 2. Explicit selected locks document_only even if mixed language appears
    r_lock = classify_source_mode(
        "Explain this document's architecture and compare it with modern best practices",
        scope_mode="selected",
        selected_document_ids=["d1"],
        indexed_documents=docs,
    )
    assert r_lock["source_mode"] == SOURCE_MODE_SINGLE
    assert r_lock["document_only"] is True

    # 3. Auto mixed-source detection
    r_mix = classify_source_mode(
        "This document explains RAG. Explain its architecture and tell me how it compares with modern RAG practices.",
        scope_mode="auto",
        indexed_documents=docs,
        named_document_ids=["d1"],
    )
    assert r_mix["source_mode"] == SOURCE_MODE_MIXED
    assert r_mix["document_only"] is False

    # 4. Auto multi-document
    r_multi = classify_source_mode("Compare rag_paper.pdf and security_spec.docx", scope_mode="auto", indexed_documents=docs, named_document_ids=["d1", "d2"])
    assert r_multi["source_mode"] == SOURCE_MODE_MULTI


def test_1_and_2_general_chat_without_docs_or_with_unrelated_docs(monkeypatch):
    import app.rag.chat as chat

    called = {"search": 0, "gen": 0}
    monkeypatch.setattr(chat, "list_docs", lambda owner_id="local": [])
    monkeypatch.setattr(chat, "search", lambda *a, **kw: called.__setitem__("search", called["search"] + 1) or [])
    monkeypatch.setattr(chat, "generate", lambda prompt, **kw: called.__setitem__("gen", called["gen"] + 1) or "Photosynthesis converts light energy into chemical energy.")

    res_empty = chat.answer("What is photosynthesis?", scope_mode="auto")
    assert res_empty["status"] == "success"
    assert res_empty["abstained"] is False
    assert res_empty["source_mode"] == "general_knowledge"
    assert res_empty["sources"] == []
    assert res_empty["retrieval"]["retrieval_skipped"] is True
    assert called["search"] == 0
    assert called["gen"] == 1
    assert all(c["provenance"] == "general_knowledge" and c["citation_refs"] == [] for c in res_empty["claims"])

    # Now upload an unrelated technical CSV and ask general history in auto mode
    docs = [{"document_id": "d_csv", "filename": "inventory.csv", "processing_status": "indexed", "indexing_status": "complete"}]
    monkeypatch.setattr(chat, "list_docs", lambda owner_id="local": docs)
    monkeypatch.setattr(chat, "indexed_vocabulary", lambda: ["sku", "widget", "warehouse", "quantity"])

    res_unrel = chat.answer("Explain how rainbows form in physics.", scope_mode="auto")
    assert res_unrel["status"] == "success"
    assert res_unrel["source_mode"] == "general_knowledge"
    assert res_unrel["retrieval"]["retrieval_skipped"] is True
    assert called["search"] == 0  # Zero ChromaDB / FTS5 retrieval executed!


def test_3_4_11_and_12_single_doc_pre_isolation_page_citations_and_cross_doc_rejection(monkeypatch):
    import app.rag.chat as chat

    docs = [
        {"document_id": "d_a", "filename": "manual_alpha.md", "processing_status": "indexed", "indexing_status": "complete"},
        {"document_id": "d_b", "filename": "manual_beta.html", "processing_status": "indexed", "indexing_status": "complete"},
    ]
    hits_by_doc = {
        "d_a": [_fake_hit("d_a", "manual_alpha.md", "Page 4", "On Page 4, the API timeout is configured to 45 seconds for batch sync.", sim=0.88, page=4)],
        "d_b": [_fake_hit("d_b", "manual_beta.html", "Page 2", "The API timeout is configured to 90 seconds in beta.", sim=0.92, page=2)],
    }
    search_calls = _patch_minimal_env(monkeypatch, chat, docs, hits_by_doc)
    monkeypatch.setattr(chat, "generate", lambda prompt, **kw: "The API timeout in manual_alpha.md is 45 seconds [1].")
    monkeypatch.setattr(chat.settings, "verify_answers", False)

    # Even in collection mode, naming manual_alpha.md must lock Chroma/FTS search to d_a ONLY
    res = chat.answer("On Page 4 of manual_alpha.md, what is the API timeout?", scope_mode="collection")
    assert res["status"] == "success"
    assert res["source_mode"] == "single_document"
    assert all(c["document_id"] == "d_a" for c in search_calls)
    assert len(res["sources"]) == 1
    assert res["sources"][0]["filename"] == "manual_alpha.md"
    assert "45 seconds" in res["answer"]
    assert res["claims"][0]["provenance"] == "document_supported"
    assert res["claims"][0]["citation_refs"] == [1]

    # Phase 7 #12: Injecting a rogue d_b hit during search when d_a is scoped must still be rejected
    monkeypatch.setattr(chat, "search", lambda *a, **kw: list(hits_by_doc["d_b"]))
    res_cross = chat.answer("What is the API timeout?", scope_mode="selected", document_ids=["d_a"])
    assert res_cross["abstained"] is True
    assert all(s["filename"] != "manual_beta.html" for s in res_cross["sources"])


def test_5_multi_document_comparison(monkeypatch):
    import app.rag.chat as chat

    docs = [
        {"document_id": "d1", "filename": "clinic_trial_a.pdf", "processing_status": "indexed", "indexing_status": "complete"},
        {"document_id": "d2", "filename": "clinic_trial_b.docx", "processing_status": "indexed", "indexing_status": "complete"},
    ]
    hits_by_doc = {
        "d1": [_fake_hit("d1", "clinic_trial_a.pdf", "Page 2", "Dose limit: 250 mg in Trial A with 92% remission.", page=2)],
        "d2": [_fake_hit("d2", "clinic_trial_b.docx", "Page 3", "Dose limit: 500 mg in Trial B with 88% remission.", page=3)],
    }
    _patch_minimal_env(monkeypatch, chat, docs, hits_by_doc)
    monkeypatch.setattr(chat.settings, "verify_answers", False)
    monkeypatch.setattr(
        chat,
        "generate",
        lambda prompt, **kw: "Trial A specifies a 250 mg dose limit with 92% remission [1], whereas Trial B specifies 500 mg with 88% remission [2].",
    )

    res = chat.answer("Compare Trial A and Trial B dose limits.", scope_mode="compare", document_ids=["d1", "d2"])
    assert res["status"] == "success"
    assert res["source_mode"] == "multi_document"
    assert {s["filename"] for s in res["sources"]} == {"clinic_trial_a.pdf", "clinic_trial_b.docx"}
    assert res.get("comparison_markdown")


def test_6_mixed_source_and_10_claim_provenance_tiers(monkeypatch):
    import app.rag.chat as chat

    docs = [{"document_id": "d_rag", "filename": "custom_rag_architecture.pdf", "processing_status": "indexed", "indexing_status": "complete"}]
    hits_by_doc = {
        "d_rag": [_fake_hit("d_rag", "custom_rag_architecture.pdf", "Page 1", "The uploaded RAG system uses ChromaDB vectors, FTS5 keyword search, RRF fusion, and BGE cross-encoder reranking.")]
    }
    _patch_minimal_env(monkeypatch, chat, docs, hits_by_doc)
    monkeypatch.setattr(chat.settings, "verify_answers", False)

    def fake_gen(prompt, **kw):
        if "extending a document-grounded answer" in (kw.get("system_prompt") or ""):
            return (
                "**General Knowledge Context:**\n"
                "Modern RAG pipelines often pair hybrid search with semantic chunking and contextual embeddings.\n\n"
                "**Synthesis & Interpretation:**\n"
                "Therefore, the uploaded architecture already implements standard hybrid retrieval practices."
            )
        return "The uploaded architecture uses ChromaDB vectors, FTS5 keyword search, and RRF fusion [1]."

    monkeypatch.setattr(chat, "generate", fake_gen)

    res = chat.answer(
        "This document explains RAG. Explain its architecture and tell me how it compares with modern RAG practices.",
        scope_mode="auto",
    )
    assert res["status"] == "success"
    assert res["source_mode"] == "mixed_document_and_general"
    assert "**From the Uploaded Document(s):**" in res["answer"]
    assert "**General Knowledge Context:**" in res["answer"]
    provs = {c["provenance"] for c in res["claims"]}
    assert "document_supported" in provs
    assert "general_knowledge" in provs
    assert "model_interpretation" in provs
    for c in res["claims"]:
        if c["provenance"] == "general_knowledge":
            assert c["citation_refs"] == []
            assert c["status"] == "supported"
        elif c["provenance"] == "document_supported":
            assert c["citation_refs"] == [1]

    # When explicit document-only ('selected') is requested, mixed general supplementation MUST be disabled
    res_doc_only = chat.answer(
        "This document explains RAG. Explain its architecture and compare it with modern RAG practices.",
        scope_mode="selected",
        document_ids=["d_rag"],
    )
    assert res_doc_only["document_only"] is True
    assert "**General Knowledge Context:**" not in res_doc_only["answer"]


def test_7_and_8_document_only_abstention_and_ambiguous_doc_clarification(monkeypatch):
    import app.rag.chat as chat

    docs = [
        {"document_id": "d1", "filename": "alpha_policy.pdf", "processing_status": "indexed", "indexing_status": "complete"},
        {"document_id": "d2", "filename": "beta_policy.pdf", "processing_status": "indexed", "indexing_status": "complete"},
    ]
    _patch_minimal_env(monkeypatch, chat, docs, {"d1": [], "d2": []})

    # #7: Document-only request with empty/insufficient evidence never falls back to general chat
    res_insuff = chat.answer("What is the quantum encryption key?", scope_mode="selected", document_ids=["d1"])
    assert res_insuff["abstained"] is True
    assert res_insuff["status"] == "insufficient_evidence"

    # Also with 0 documents uploaded, explicit doc question refuses rather than answering from general knowledge
    monkeypatch.setattr(chat, "list_docs", lambda owner_id="local": [])
    res_no_doc = chat.answer("What is inside my uploaded document on page 3?", scope_mode="auto")
    assert res_no_doc["abstained"] is True

    # #8: Ambiguous document reference across 2+ indexed documents triggers clarification
    monkeypatch.setattr(chat, "list_docs", lambda owner_id="local": docs)
    res_amb = chat.answer("Summarize this document.", scope_mode="auto")
    assert res_amb["answerability"] == "ambiguous"
    assert res_amb["clarification_question"]


def test_9_followup_questions_in_general_and_document_modes(monkeypatch):
    import app.rag.chat as chat

    # Follow-up in general mode stays retrieval-free
    called = {"search": 0}
    monkeypatch.setattr(chat, "list_docs", lambda owner_id="local": [
        {"document_id": "d1", "filename": "manual.txt", "processing_status": "indexed", "indexing_status": "complete"}
    ])
    monkeypatch.setattr(chat, "indexed_vocabulary", lambda: ["manual", "switch", "reset"])
    monkeypatch.setattr(chat, "search", lambda *a, **kw: called.__setitem__("search", called["search"] + 1) or [])
    monkeypatch.setattr(chat, "generate", lambda p, **kw: "Chlorophyll reflects green light wavelengths.")

    res_gen_fu = chat.answer(
        "Why is it green?",
        scope_mode="auto",
        history=[
            {"role": "user", "content": "What is photosynthesis?"},
            {"role": "assistant", "content": "Plants convert sunlight using chlorophyll.", "source_mode": "general_knowledge"},
        ],
    )
    assert res_gen_fu["source_mode"] == "general_knowledge"
    assert called["search"] == 0

    # Follow-up in document mode inherits prior turn's document
    docs = [
        {"document_id": "d1", "filename": "manual_alpha.txt", "processing_status": "indexed", "indexing_status": "complete"},
        {"document_id": "d2", "filename": "manual_beta.txt", "processing_status": "indexed", "indexing_status": "complete"},
    ]
    hits = {"d1": [_fake_hit("d1", "manual_alpha.txt", "Page 1", "The reset interval is 10 seconds.")]}
    search_calls = _patch_minimal_env(monkeypatch, chat, docs, hits)
    monkeypatch.setattr(chat.settings, "verify_answers", False)
    monkeypatch.setattr(chat, "generate", lambda p, **kw: "The reset interval is 10 seconds [1].")

    res_doc_fu = chat.answer(
        "What about its interval?",
        scope_mode="auto",
        history=[
            {"role": "user", "content": "What does manual_alpha.txt do?"},
            {"role": "assistant", "content": "It resets sensors [1].", "source_mode": "single_document", "sources": [{"document_id": "d1", "filename": "manual_alpha.txt"}]},
        ],
    )
    assert res_doc_fu["source_mode"] == "single_document"
    assert all(c["document_id"] == "d1" for c in search_calls)


def test_13_ollama_network_and_timeout_failures(monkeypatch):
    import app.rag.chat as chat

    monkeypatch.setattr(chat, "list_docs", lambda owner_id="local": [])
    monkeypatch.setattr(chat, "generate", lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("Ollama request timed out")))

    res_fail = chat.answer("Explain gravity.", scope_mode="general")
    assert res_fail["status"] == "processing_error"
    assert res_fail["abstained"] is True
    assert "Ollama" in res_fail["answer"]


def test_task1_common_word_false_positives_and_semantic_false_negatives(monkeypatch):
    import app.rag.chat as chat
    import app.retrieval.store as store
    from app.rag.planner import SOURCE_MODE_GENERAL, SOURCE_MODE_SINGLE, classify_source_mode

    docs = [{"document_id": "d_eng", "filename": "fab_operations_2026.pdf", "processing_status": "indexed", "indexing_status": "complete"}]
    # Corpus has common everyday words ("solar", "energy", "water", "inflation", "price", "power") alongside niche ones
    vocab = ["solar", "energy", "powers", "water", "inflation", "price", "photolithography", "wafer", "cryogenic"]

    r_fp1 = classify_source_mode(
        "Explain how solar energy powers water desalination.",
        scope_mode="auto",
        indexed_documents=docs,
        vocabulary=vocab,
        lexical_stats=(20, {"solar": 9, "energy": 12, "powers": 8, "water": 10}),
    )
    assert r_fp1["source_mode"] == SOURCE_MODE_GENERAL
    assert r_fp1["requires_retrieval"] is False

    r_fp2 = classify_source_mode(
        "What causes economic price inflation?",
        scope_mode="auto",
        indexed_documents=docs,
        vocabulary=vocab,
    )
    assert r_fp2["source_mode"] == SOURCE_MODE_GENERAL

    # Stray single-term incidental match (1 of 2 distinctive terms) in large corpus must not false-trigger retrieval
    r_fp3 = classify_source_mode(
        "What is the boiling point of water at sea level in Celsius?",
        scope_mode="auto",
        indexed_documents=docs,
        vocabulary=vocab + ["boiling", "water", "level", "point"],
        lexical_stats=(14223, {"boiling": 10, "level": 481, "point": 588, "water": 342}),
    )
    assert r_fp3["source_mode"] == SOURCE_MODE_GENERAL
    assert r_fp3["requires_retrieval"] is False

    # Document-relevance false negative caught via semantic probe (paraphrased holiday/leave -> paid time off)
    hr_docs = [{"document_id": "d_hr", "filename": "benefits.docx", "processing_status": "indexed", "indexing_status": "complete"}]
    hr_hits = {"d_hr": [_fake_hit("d_hr", "benefits.docx", "Page 1", "Full-time staff accrue 20 days of paid time off annually.")]}
    search_calls = _patch_minimal_env(monkeypatch, chat, hr_docs, hr_hits)
    monkeypatch.setattr(chat, "indexed_vocabulary", lambda: ["accrue", "annual", "benefits"])
    monkeypatch.setattr(store, "semantic_relevance_probe", lambda *a, **kw: {
        "checked": True, "matched": True, "max_similarity": 0.75, "matched_document_ids": ["d_hr"]
    })
    monkeypatch.setattr(chat.settings, "verify_answers", False)
    monkeypatch.setattr(chat, "generate", lambda *a, **kw: "Full-time staff accrue 20 days of paid time off annually [1].")

    res_fn = chat.answer("How much holiday leave do workers get?", scope_mode="auto")
    assert res_fn["source_mode"] == SOURCE_MODE_SINGLE
    assert res_fn["routing"]["reason"] == "semantic_probe_matched"
    assert len(search_calls) >= 1
    assert "20 days" in res_fn["answer"]


def test_task2_api_chat_request_defaults_to_auto_and_preserves_explicit(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main_mod

    req = main_mod.ChatRequest(question="Explain gravity.")
    assert req.scope_mode == "auto"

    seen_calls = []

    def fake_answer(q, **kwargs):
        seen_calls.append({"question": q, **kwargs})
        return {
            "question": q,
            "status": "success",
            "answer": "Gravity attracts mass.",
            "sources": [],
            "abstained": False,
            "source_mode": "general_knowledge" if kwargs.get("scope_mode") != "collection" else "single_document",
        }

    monkeypatch.setattr(main_mod, "answer", fake_answer)
    client = TestClient(main_mod.app)

    r_default = client.post("/chat", json={"question": "Explain gravity."})
    assert r_default.status_code == 200
    assert seen_calls[-1]["scope_mode"] == "auto"

    r_col = client.post("/chat", json={"question": "Check revenue.", "scope_mode": "collection"})
    assert r_col.status_code == 200
    assert seen_calls[-1]["scope_mode"] == "collection"


def test_meta_comparison_focus_question_not_rejected_by_sufficiency():
    from app.rag.sufficiency import SUFFICIENT, assess_evidence_sufficiency

    hits = [
        {
            "id": "c1",
            "text": "Cold chain vaccines and biological reagents must be kept between 2 C and 8 C.",
            "similarity": 0.48,
            "metadata": {"document_id": "doc_lab", "filename": "lab_protocol.txt", "source_location": "Page 1"},
        },
        {
            "id": "c2",
            "text": "Consolidated revenues increased 12 percent year over year across enterprise cloud subscriptions.",
            "similarity": 0.46,
            "metadata": {"document_id": "doc_fin", "filename": "form10-k.pdf", "source_location": "Page 4"},
        },
    ]
    verdict = assess_evidence_sufficiency("Compare the main focus of these documents.", hits)
    assert verdict["state"] == SUFFICIENT
    assert verdict["abstain"] is False


def test_ollama_http_helpers_bypass_env_proxy(monkeypatch):
    from app.retrieval import ollama

    observed = {}

    class _FakeSess:
        def __init__(self):
            self.trust_env = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, **kwargs):
            observed["get_trust_env"] = self.trust_env
            observed["get_url"] = url
            return "ok_get"

        def post(self, url, **kwargs):
            observed["post_trust_env"] = self.trust_env
            observed["post_url"] = url
            return "ok_post"

    monkeypatch.setattr(ollama.requests, "Session", _FakeSess)
    assert ollama._ollama_get("http://192.168.0.199:11434/api/tags", timeout=(2.0, 5.0)) == "ok_get"
    assert observed["get_trust_env"] is False
    assert ollama._ollama_post("http://192.168.0.199:11434/api/generate", json={}, timeout=(2.0, 5.0)) == "ok_post"
    assert observed["post_trust_env"] is False


