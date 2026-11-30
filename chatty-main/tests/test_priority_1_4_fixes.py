"""Regression tests for document-title alias resolution, multi-doc balancing, abstention cleanup, and reranker optimizations."""
from __future__ import annotations

import sys
import types


def test_document_aliases_resolve_opaque_rbi_and_disambiguate_annual_reports(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.rag.chat as chat
    from app.ingestion.doc_aliases import extract_document_aliases

    rbi_alias = extract_document_aliases(
        "Report of the Central Board of Directors of the Reserve Bank of India ANNUAL REPORT 2025-26",
        "0AR29052026F5B979AF274E445ABB1593EB226906335.pdf",
    )
    pdf25_alias = extract_document_aliases(
        "2025 Driving Smart Solutions ANNUAL REPORT PDF SOLUTIONS, INC. For the fiscal year ended December 31, 2025",
        "FINAL Annual Report.pdf",
    )
    pdf24_alias = extract_document_aliases(
        "PDF SOLUTIONS 2024 ANNUAL REPORT For the fiscal year ended December 31, 2024",
        "PDF Solutions 2024 Annual Report.pdf",
    )
    who_alias = extract_document_aliases(
        "World health statistics 2024 Monitoring health for the SDGs © World Health Organization 2024",
        "9789240094703-eng.pdf",
    )

    docs = [
        {"document_id": "rbi", "filename": "0AR29052026F5B979AF274E445ABB1593EB226906335.pdf", "source_metadata": {"document_aliases": rbi_alias}},
        {"document_id": "p25", "filename": "FINAL Annual Report.pdf", "source_metadata": {"document_aliases": pdf25_alias}},
        {"document_id": "p24", "filename": "PDF Solutions 2024 Annual Report.pdf", "source_metadata": {"document_aliases": pdf24_alias}},
        {"document_id": "who", "filename": "9789240094703-eng.pdf", "source_metadata": {"document_aliases": who_alias}},
    ]

    assert chat._named_documents_in_corpus("Who is the Governor in the RBI Annual Report 2025-26?", docs) == ["rbi"]
    assert chat._named_documents_in_corpus("What were revenues in PDF Solutions' 2025 Annual Report?", docs) == ["p25"]
    assert set(chat._named_documents_in_corpus("Compare PDF Solutions' 2024 and 2025 Annual Reports.", docs)) == {"p24", "p25"}
    # Event dates like "announced February 2025" must NOT exclude PDF Solutions 2024 Annual Report.
    assert set(chat._named_documents_in_corpus(
        "How does PDF Solutions' planned SecureWise LLC acquisition (announced February 2025) combine cash and debt?",
        docs,
    )) == {"p25", "p24"}
    # Lowercase "who" pronoun must NOT resolve to the WHO report!
    assert chat._named_documents_in_corpus("Who is listed as CEO?", docs) == []
    assert chat._named_documents_in_corpus("According to WHO World Health Statistics 2024, what was HIV prevalence?", docs) == ["who"]

    lit_docs = [
        {"document_id": "dq", "filename": "don-quixote-miguel-de-cervantes.pdf", "source_metadata": {"document_aliases": {"aliases": ["don quixote"], "upper_acronyms": [], "primary_years": []}}},
        {"document_id": "dr", "filename": "dracula-bram-stoker.pdf", "source_metadata": {"document_aliases": {"aliases": ["dracula"], "upper_acronyms": [], "primary_years": []}}},
        {"document_id": "sc", "filename": "the-science-of-getting-rich.pdf", "source_metadata": {"document_aliases": {"aliases": ["the science of getting rich"], "upper_acronyms": [], "primary_years": []}}},
    ]
    assert set(chat._named_documents_in_corpus(
        "In what years were Don Quixote, Dracula, and The Science of Getting Rich published?", lit_docs
    )) == {"dq", "dr", "sc"}


def test_abstention_classifier_recognizes_refusal_plus_closest_data_commentary(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.rag.chat as chat

    refusal_with_closest = (
        "PDF Solutions' quarterly revenue breakdown for Q1 2025 is not provided in the evidence [4]. "
        "The closest available data is from the consolidated statements of operations [4]."
    )
    assert chat._classify_draft(refusal_with_closest) == "refusal"
    assert chat._is_abstention(refusal_with_closest) is True

    refusal_three_sentence = (
        "PDF Solutions' quarterly revenue breakdown for Q1 2025 was not provided in the evidence [6]. "
        "The available data only shows the total revenues for Year Ended December 31 of 2024, which were $179,465 thousand [1]. "
        "There is no specific information given about the distribution between Platform and Volume-based revenue for Q1 2025 [1]."
    )
    assert chat._classify_draft(refusal_three_sentence) == "refusal"
    assert chat._is_abstention(refusal_three_sentence) is True

    refusal_sls = "The NASA Systems Engineering Handbook does not list the launch vehicle fuel mass and nozzle exit diameter of the Space Launch System (SLS) core stage [1]."
    assert chat._classify_draft(refusal_sls) == "refusal"
    assert chat._is_abstention(refusal_sls) is True

    refusal_q1_q2 = (
        "The individual quarterly net revenues of PDF Solutions for Q1 2025 and Q2 2025 are not provided in the evidence [2]. "
        "The available data only shows total annual net income (loss) for 2025, which is $(640) thousand [2]. "
        "Quarterly breakdowns or specific year quarter values are missing from the given information [6, 8]."
    )
    assert chat._classify_draft(refusal_q1_q2) == "refusal"
    assert chat._is_abstention(refusal_q1_q2) is True

    genuine_partial = (
        "The CEO of PDF Solutions is John K. Kibarian [1]. "
        "However, the company's Q1 2025 dividend per share is not specified in the evidence [1]."
    )
    assert chat._classify_draft(genuine_partial) == "partial"
    assert chat._is_abstention(genuine_partial) is False


def test_reranker_balances_multi_doc_candidates_into_bge_pool(monkeypatch):
    from app.retrieval import reranker as rr

    scored_ids = []

    def _capture_bge(query, ranked):
        scored_ids.extend(h["id"] for h in ranked)

    monkeypatch.setattr(rr, "_apply_bge", _capture_bge)
    # 20 high-score chunks from docA followed by 4 slightly lower-score chunks from docB
    hits = [
        {"id": f"a{i}", "text": f"Alpha metrics row {i}", "similarity": 0.90 - i * 0.01, "metadata": {"document_id": "docA", "filename": "a.pdf"}}
        for i in range(20)
    ] + [
        {"id": f"b{i}", "text": f"Beta metrics row {i}", "similarity": 0.55 - i * 0.01, "metadata": {"document_id": "docB", "filename": "b.pdf"}}
        for i in range(4)
    ]
    rr.rerank("Compare Alpha and Beta metrics", hits)
    assert any(cid.startswith("b") for cid in scored_ids)
    assert len(scored_ids) == 18


def test_onnx_reranker_length_sorted_batching_preserves_order(monkeypatch, tmp_path):
    from app.retrieval import onnx_reranker

    model_dir = tmp_path / "r"
    model_dir.mkdir()

    class _Enc:
        def __init__(self, n, pad_to):
            self.ids = list(range(1, n + 1)) + [0] * (pad_to - n)
            self.attention_mask = [1] * n + [0] * (pad_to - n)
            self.type_ids = [0] * pad_to

    class _Tok:
        def encode_batch(self, pairs):
            lens = [len(t) + 2 for _, t in pairs]
            mx = max(lens)
            return [_Enc(n, mx) for n in lens]

    class _Inp:
        def __init__(self, name):
            self.name = name

    class _Sess:
        def get_inputs(self):
            return [_Inp("input_ids"), _Inp("attention_mask")]

        def run(self, _, feeds):
            import numpy as np
            lengths = feeds["attention_mask"].sum(axis=1)
            # Logit proportional to text length so sorting bugs would scramble output order
            return [np.asarray(lengths, dtype=np.float32)[:, None]]

    monkeypatch.setattr(onnx_reranker, "_load_onnx_reranker", lambda _: (_Sess(), _Tok()))
    texts = ["longest text here" * 4, "hi", "medium length"]
    scores = onnx_reranker.score_pairs("q", texts, model_dir, batch_size=2)
    assert len(scores) == 3
    assert scores[0] > scores[2] > scores[1]


def test_reranker_pre_bge_page_deduplication_prefers_distinct_pages(monkeypatch):
    from app.retrieval import reranker as rr

    scored_ids = []
    monkeypatch.setattr(rr, "_apply_bge", lambda q, ranked: scored_ids.extend(h["id"] for h in ranked))

    # 5 overlapping chunks on Page 104 followed by distinct pages 1..17
    hits = [
        {"id": f"dup_{i}", "text": f"Duplicate topic note on page 104 chunk {i}", "similarity": 0.90 - i * 0.01, "metadata": {"document_id": "d1", "source_location": "Page 104"}}
        for i in range(5)
    ] + [
        {"id": f"uniq_{p}", "text": f"Topic note on page {p}", "similarity": 0.70 - p * 0.005, "metadata": {"document_id": "d1", "source_location": f"Page {p}"}}
        for p in range(1, 18)
    ]
    rr.rerank("What is the topic note?", hits)
    assert len(scored_ids) == 18
    assert scored_ids.count("dup_0") == 1
    assert all(f"dup_{i}" not in scored_ids for i in range(1, 5))
    assert "uniq_17" in scored_ids


def test_acronym_title_equivalence_in_sufficiency_selector_and_lexical_store():
    from app.rag.sufficiency import SUFFICIENT, assess_evidence_sufficiency
    from app.retrieval.evidence_selector import select_evidence
    from app.retrieval import store

    question = "Who is the CEO and who is the CFO?"
    hits = [
        {
            "id": "sig_1",
            "text": (
                "John K. Kibarian, President and Chief Executive Officer. "
                "Adnan Raza, Executive Vice President, Finance and Chief Financial Officer."
            ),
            "similarity": 0.43,
            "metadata": {"document_id": "d1", "source_location": "Page 93"},
        }
    ]
    sel = select_evidence(question, hits, max_chunks=5)
    assert sel["term_coverage"] == 1.0
    assert sel["missing_terms"] == []

    verdict = assess_evidence_sufficiency(question, hits)
    assert verdict["abstain"] is False
    assert verdict["state"] == SUFFICIENT
    assert verdict["term_coverage"] == 1.0
    assert verdict["anchor_coverage"] == 1.0

    doc_terms = store._document_terms(hits[0]["text"])
    assert {"ceo", "cfo"} <= doc_terms
    # Unanswerable check: acronyms not triggered unless spelled-out titles actually appear
    absent_hits = [{"id": "x1", "text": "The company sells semiconductor analytics software.", "similarity": 0.40, "metadata": {"document_id": "d1"}}]
    assert assess_evidence_sufficiency(question, absent_hits)["abstain"] is True

