"""Complex, multi-part and logical questions, plus cross-page chunk continuity.

Everything here is domain-neutral: the fixtures use made-up documents from
several fields so no rule can depend on one kind of document.
"""
import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", sys.modules.get("chromadb") or types.ModuleType("chromadb"))
    from app.core.config import settings
    from app.cache import manager as cache_manager
    monkeypatch.setattr(settings, "metadata_path", tmp_path)
    monkeypatch.setattr(settings, "cache_enabled", False)
    cache_manager.clear()


# --------------------------------------------------------------------------
# Reasoning-mode decision
# --------------------------------------------------------------------------

@pytest.mark.parametrize("question,parts,signal", [
    ("Which pump has the higher flow rate, P-100 or P-200?",
     ["What is the flow rate of P-100", "What is the flow rate of P-200"], "comparison"),
    ("What is the combined weight of the frame and the motor?",
     ["What is the weight of the frame", "What is the weight of the motor"], "aggregation"),
    ("If the tenant leaves early, what notice is required and who keeps the deposit?",
     ["If the tenant leaves early, what notice is required", "who keeps the deposit"], "conditional"),
    ("Who wrote the second chapter? When was it first published?",
     ["Who wrote the second chapter", "When was it first published"], "multi_hop"),
    ("Why did the trial stop and what did it lead to?",
     ["Why did the trial stop", "what did it lead to"], "causal"),
])
def test_dependent_parts_are_answered_jointly(question, parts, signal):
    from app.question.reasoning_mode import requires_joint_reasoning
    joint, signals = requires_joint_reasoning(question, parts)
    assert joint
    assert signal in signals


@pytest.mark.parametrize("question,parts", [
    ("What is the warranty period? Who is the vendor?",
     ["What is the warranty period", "Who is the vendor"]),
    ("Where is the conference held? What is the registration fee?",
     ["Where is the conference held", "What is the registration fee"]),
])
def test_unrelated_parts_stay_independent(question, parts):
    from app.question.reasoning_mode import requires_joint_reasoning
    joint, signals = requires_joint_reasoning(question, parts)
    assert not joint, signals


def test_single_part_question_is_never_joint():
    from app.question.reasoning_mode import requires_joint_reasoning
    assert requires_joint_reasoning("Compare A and B", ["Compare A and B"]) == (False, [])


# --------------------------------------------------------------------------
# Evidence coverage for every part
# --------------------------------------------------------------------------

def _hit(hid, doc="d1", sim=0.8):
    return {"id": hid, "text": f"text {hid}", "metadata": {"document_id": doc}, "similarity": sim}


def test_each_part_gets_at_least_one_passage():
    from app.rag.chat import _ensure_subquery_coverage
    selected = [_hit("a1"), _hit("a2")]
    ranked = selected + [_hit("b1", sim=0.5), _hit("b2", sim=0.45)]
    out = _ensure_subquery_coverage(
        selected, ranked, {"part a": ["a1", "a3"], "part b": ["b2", "b1"]})
    ids = [h["id"] for h in out["hits"]]
    assert out["added"] == 1
    assert ids[:2] == ["a1", "a2"]
    assert ids[2] == "b2"  # first (best) key of the part's own search
    assert out["coverage"] == {"part a": True, "part b": True}


def test_coverage_respects_document_scope_and_reports_gaps():
    from app.rag.chat import _ensure_subquery_coverage
    selected = [_hit("a1")]
    ranked = selected + [_hit("x1", doc="other")]
    out = _ensure_subquery_coverage(
        selected, ranked, {"part a": ["a1"], "part b": ["x1"]}, document_scope={"d1"})
    assert out["added"] == 0
    assert out["coverage"]["part b"] is False


# --------------------------------------------------------------------------
# Routing inside answer()
# --------------------------------------------------------------------------

def _patch_corpus(monkeypatch, chat):
    monkeypatch.setattr(chat, "list_docs", lambda owner_id: [
        {"document_id": "d1", "processing_status": "indexed", "indexing_status": "complete"}
    ])


def _fake_answer_recorder(calls):
    def fake_answer_one(question, indexed, owner_id, doc_types=None, **kwargs):
        calls.append({"question": question, "sub_queries": kwargs.get("sub_queries")})
        return {"question": question, "status": "success", "answer": f"Answer to {question} [1].",
                "sources": [{"rank": 1, "filename": "f.pdf", "source_location": "page 1",
                             "supporting_text": question}],
                "abstained": False}
    return fake_answer_one


def test_comparison_question_is_answered_once_from_pooled_evidence(monkeypatch):
    import app.rag.chat as chat
    _patch_corpus(monkeypatch, chat)
    calls = []
    monkeypatch.setattr(chat, "_answer_one", _fake_answer_recorder(calls))
    result = chat.answer("What is the flow rate of P-100? Is it higher than the flow rate of P-200?")
    assert len(calls) == 1
    assert calls[0]["sub_queries"] and len(calls[0]["sub_queries"]) == 2
    assert result["reasoning_mode"] == "joint"
    assert "comparison" in result["joint_signals"]


def test_unrelated_questions_are_answered_separately(monkeypatch):
    import app.rag.chat as chat
    _patch_corpus(monkeypatch, chat)
    calls = []
    monkeypatch.setattr(chat, "_answer_one", _fake_answer_recorder(calls))
    result = chat.answer("What is the warranty period? Who is the vendor?")
    assert len(calls) == 2
    assert all(c["sub_queries"] is None for c in calls)
    assert result["reasoning_mode"] == "independent"


def test_long_requirement_lists_keep_per_part_answering(monkeypatch):
    import app.rag.chat as chat
    _patch_corpus(monkeypatch, chat)
    monkeypatch.setattr(chat.settings, "max_joint_question_parts", 3)
    calls = []
    monkeypatch.setattr(chat, "_answer_one", _fake_answer_recorder(calls))
    chat.answer("Compare the setup steps:\n1. What is step one\n2. What is step two\n"
                "3. What is step three\n4. What is step four")
    assert len(calls) >= 4


def test_joint_prompt_lists_every_part_and_retrieves_each(monkeypatch):
    import app.rag.chat as chat
    searched, captured = [], {}
    corpus = {
        "p-100": {"id": "c1", "text": "Pump P-100 delivers a flow rate of 40 litres per minute.",
                  "metadata": {"document_id": "d1", "filename": "pumps.pdf", "source_location": "page 1"},
                  "similarity": 0.9},
        "p-200": {"id": "c2", "text": "Pump P-200 delivers a flow rate of 55 litres per minute.",
                  "metadata": {"document_id": "d1", "filename": "pumps.pdf", "source_location": "page 7"},
                  "similarity": 0.9},
    }

    def fake_search(question, owner_id, **_kwargs):
        searched.append(question)
        q = question.lower()
        return [hit for key, hit in corpus.items() if key in q] or list(corpus.values())[:1]

    def fake_generate(prompt, **_kwargs):
        if "<EVIDENCE>" in prompt:
            captured.setdefault("prompt", prompt)
        elif "JSON" in prompt:
            return "{}"
        return ("P-100 delivers 40 litres per minute [1]. P-200 delivers 55 litres per minute [2]. "
                "P-200 has the higher flow rate [2].")

    monkeypatch.setattr(chat, "search", fake_search)
    monkeypatch.setattr(chat, "generate", fake_generate)
    monkeypatch.setattr(chat.settings, "min_similarity", 0.25)
    monkeypatch.setattr(chat.settings, "verify_answers", False)
    parts = ["What is the flow rate of P-100", "What is the flow rate of P-200"]
    result = chat._answer_one("Which pump has the higher flow rate, P-100 or P-200?", {"d1"}, "local",
                              sub_queries=parts)
    assert any("p-100" in s.lower() and "p-200" not in s.lower() for s in searched)
    assert any("p-200" in s.lower() and "p-100" not in s.lower() for s in searched)
    prompt = captured["prompt"]
    assert "parts that depend on each other" in prompt
    assert "1. What is the flow rate of P-100" in prompt
    assert "2. What is the flow rate of P-200" in prompt
    supporting = " ".join(s.get("supporting_text", "") for s in result["sources"])
    assert "40 litres" in supporting and "55 litres" in supporting


# --------------------------------------------------------------------------
# Cross-page continuity
# --------------------------------------------------------------------------

def test_last_chunk_ending_mid_sentence_gets_next_page_start(monkeypatch):
    from app.retrieval import store
    pages = {4: [(0, "[Document: m.pdf | Page 5]\nwith a torque of 12 Nm. Then attach the cover.")]}
    monkeypatch.setattr(store, "_block_chunks", lambda doc, block: pages.get(int(block), []))
    out = store.get_cross_block_continuation(
        "d1", 3, 1, 2, "[Document: m.pdf | Page 4]\nTighten the four bolts in a cross pattern")
    assert out["after"] == "with a torque of 12 Nm."
    assert out["before"] == ""


def test_first_chunk_starting_mid_sentence_gets_previous_page_tail(monkeypatch):
    from app.retrieval import store
    pages = {2: [(0, "Intro text."), (1, "Payment is due monthly. Late payments incur a fee of")]}
    monkeypatch.setattr(store, "_block_chunks", lambda doc, block: pages.get(int(block), []))
    out = store.get_cross_block_continuation("d1", 3, 0, 3, "five percent of the balance.")
    assert out["before"] == "Late payments incur a fee of"
    assert out["after"] == ""


def test_complete_chunks_need_no_bridge(monkeypatch):
    from app.retrieval import store
    monkeypatch.setattr(store, "_block_chunks",
                        lambda *_: (_ for _ in ()).throw(AssertionError("should not load neighbours")))
    out = store.get_cross_block_continuation("d1", 3, 0, 1, "A complete sentence.")
    assert out == {"before": "", "after": ""}
