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
    assert len(scored_ids) == 24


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
    # Two chunks per page are allowed into the cross-encoder window so a split
    # answer's sibling chunk is not discarded before it can be scored.
    assert len(scored_ids) == 22
    assert scored_ids.count("dup_0") == 1
    assert scored_ids[:2] == ["dup_0", "dup_1"]
    # Distinct pages remain represented before same-page overflow.
    assert "uniq_17" in scored_ids
    assert scored_ids.index("uniq_17") < scored_ids.index("dup_2")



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


def test_eval300_refusal_classification_and_percentage_routing_fixes(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.rag.chat as chat
    from app.rag.planner import classify_question

    assert classify_question(
        "According to NVIDIA's 2026 Annual Report, what percentage of FY2026 Data Center revenue from Taiwan-headquartered customers was attributed to end customers based outside Taiwan?"
    ) == "factual"
    assert classify_question("Calculate the percentage increase between 2024 and 2025 revenue.") == "calculation"

    for sample in (
        "The evidence does not provide the quarterly net revenues for PDF Solutions in Q1 2025 and Q2 2025 [2]. The provided financial statements do not contain specific information about these quarters' revenue figures [5, 6]. Therefore, no answer can be derived from the given data.",
        "The total COVID-19 vaccination boosters uptake percentage in Peru in January 2024 according to WHO World Health Statistics 2024 is not directly stated or supported by the provided evidence [1].",
        "The evidence provided does not contain the postal street address and telephone number of Mr. Briggs in London [1]. The details about Mr. Rochester's solicitor Mr. Briggs are only mentioned that he is located in London but no specific address or phone number is given [3].",
        "According to World Bank GEP June 2026, the projected 2026 GDP growth rate of Antarctica is not provided in the evidence [2]. The document does provide GDP growth projections for various countries and regions but does not specify a projection for Antarctica. Therefore, there are no values available from the evidence to determine the 2026 GDP growth rate of Antarctica or its sovereign Eurobond yield [1].",
        "The evidence does not provide the required Q3 2026 quarterly revenues and Q4 2026 EPS guidance. Therefore, no information can be provided for these specific details based on the given documents [4].",
    ):
        assert chat._classify_draft(sample) == "refusal", sample
        assert chat._is_abstention(sample) is True, sample

    # Year & pipe-table guard prevents 2024 option tables from substituting for 2026 stock price queries
    hits = [{"text": "Granted | Exercised | 15.26 Outstanding, December 31, 2024 | 30 | $16.09. Closing stock price December 31, 2024 was $27.08.", "metadata": {"document_id": "d1", "filename": "report.pdf"}}]
    assert chat._extractive_recovery_from_evidence(
        "What was the exact closing stock price of PDF Solutions on December 31, 2026?",
        "The closing stock price on December 31, 2026 is not provided.",
        hits,
    ) is None


def test_sufficiency_abstains_on_out_of_corpus_person_and_zero_coverage():
    from app.rag.sufficiency import INSUFFICIENT, SUFFICIENT, assess_evidence_sufficiency

    rbi_hits = [
        {
            "text": "Vivek Srivastava is Officers-in-Charge in Kohima. Reserve Bank of India Annual Report.",
            "similarity": 0.65,
            "metadata": {"document_id": "d_rbi"},
        }
    ]
    for query in (
        "who is virat kohli",
        "Who is Virat Kohli?",
        "who is virat kohli in India",
    ):
        verdict = assess_evidence_sufficiency(query, rbi_hits)
        assert verdict["state"] == INSUFFICIENT, query
        assert verdict["abstain"] is True, query

    # Valid person & role queries present in evidence must still pass
    v_present = assess_evidence_sufficiency("Who is Vivek Srivastava?", rbi_hits)
    assert v_present["abstain"] is False
    assert v_present["state"] == SUFFICIENT

    v_role = assess_evidence_sufficiency("Who is the Officers-in-Charge in Kohima?", rbi_hits)
    assert v_role["abstain"] is False
    assert v_role["state"] == SUFFICIENT


def test_sufficiency_abstains_on_absent_entities_and_cross_doc_splits():
    from app.rag.sufficiency import INSUFFICIENT, assess_evidence_sufficiency
    import app.rag.chat as chat

    mixed_hits = [
        {
            "text": "PDF Solutions total revenues were $179.5 million in 2024. Net loss was reported.",
            "similarity": 0.65,
            "metadata": {"document_id": "d_pdfs", "filename": "PDF Solutions 2024 Annual Report.pdf"},
        },
        {
            "text": "NVIDIA executive compensation and salary details for Timothy S. Teter in 2026.",
            "similarity": 0.55,
            "metadata": {"document_id": "d_nvda", "filename": "2026-Annual-Report-Web.pdf"},
        },
        {
            "text": "After a capital dinner Stepan Arkadyevitch left.",
            "similarity": 0.50,
            "metadata": {"document_id": "d_anna", "filename": "anna-karenina.pdf"},
        },
        {
            "text": "Ill did ye fare, ye men of France.",
            "similarity": 0.57,
            "metadata": {"document_id": "d_dq", "filename": "don-quixote.pdf"},
        },
    ]
    for query in (
        "What is Microsoft revenue in 2024?",
        "What is Google's revenue and net loss in 2024?",
        "what is elon musk salary",
        "What is the capital of France?",
        "According to Tesla, what were total revenues in 2024?",
    ):
        verdict = assess_evidence_sufficiency(query, mixed_hits)
        assert verdict["state"] == INSUFFICIENT, f"{query} -> {verdict}"
        assert verdict["abstain"] is True, f"{query} -> {verdict}"

    # Refusal opening followed by scope description listing unrelated person must still classify as refusal
    sample = (
        "The evidence does not provide Elon Musk's salary directly. "
        "The provided documents list Timothy S. Teter's compensation details for Fiscal 2026 [1]."
    )
    assert chat._classify_draft(sample) == "refusal"
    assert chat._is_abstention(sample) is True

    # Post-generation ungrounded answer entity guard blocks parametric hallucinations like Paris
    hits = [{"text": "PDF Solutions discusses human capital and offices in France.", "metadata": {"document_id": "d1", "filename": "report.pdf"}}]
    assert chat._ungrounded_answer_entities(
        "What is the capital of France?",
        "The capital of France is Paris [1].",
        hits[0]["text"],
        hits,
    ) == ["Paris"]


def test_unique_100_edge_cases_dta_filename_digits_surname_transition_ambiguity_and_toc(monkeypatch):
    from app.rag.sufficiency import INSUFFICIENT, assess_evidence_sufficiency
    from app.rag.ambiguity import detect_question_ambiguity
    from app.retrieval import reranker

    # 1. DTA acronym matches 'deferred tax assets (DTAs)' without false missing-entity abstention
    dta_hits = [
        {
            "text": "The valuation allowance for U.S. federal and state net deferred tax assets (DTAs) was $67.9 million as of December 31, 2024.",
            "similarity": 0.72,
            "metadata": {"document_id": "d1", "filename": "FINAL Annual Report.pdf"},
        }
    ]
    # The passage never repeats the company name; it inherits it from its
    # document's ingestion-time identity (cover-page aliases), as in production.
    v_dta = assess_evidence_sufficiency(
        "How do both PDF Solutions 2024 Annual Report.pdf and FINAL Annual Report.pdf report PDF Solutions' December 31, 2024 DTA valuation allowance?",
        dta_hits,
        document_identity={"d1": "FINAL Annual Report.pdf pdf solutions driving smart solutions 2025"},
    )
    assert v_dta["abstain"] is False, v_dta

    # 2. Digits inside filenames (invoice_2.pdf -> '2') must not become absent numeric anchors
    inv_hits = [
        {
            "text": "Payment Transaction ID: TQhuL82RjAzHn6aioxz4CNqVllPm5BnMZQg Invoice Value: 279.00 Mode of Payment: UPI",
            "similarity": 0.61,
            "metadata": {"document_id": "d_inv", "filename": "invoice_2.pdf"},
        }
    ]
    v_inv = assess_evidence_sufficiency(
        "What payment method and transaction ID appear on invoice_2.pdf?",
        inv_hits,
    )
    assert v_inv["abstain"] is False, v_inv

    # 3. Surname mismatch ('sachin tendulkar' vs 'Sachin Chaturvedi') and single-word role transition premise must abstain
    rbi_sachin = [{"text": "Sachin Chaturvedi is a Director on the RBI Central Board.", "similarity": 0.60, "metadata": {"document_id": "d_rbi"}}]
    assert assess_evidence_sufficiency("who is sachin tendulkar", rbi_sachin)["state"] == INSUFFICIENT

    nvda_hits = [{"text": "Jen-Hsun Huang founded NVIDIA in 1993. In Fiscal 2024 NVIDIA competed with AMD.", "similarity": 0.68, "metadata": {"document_id": "d_nvda", "filename": "2026-Annual-Report-Web.pdf"}}]
    assert assess_evidence_sufficiency(
        "Why did Jen-Hsun Huang resign from NVIDIA in 2024 to join AMD as Chairman?",
        nvda_hits,
    )["state"] == INSUFFICIENT

    # 4. Ambiguity catches modified plural nouns ('two annual reports')
    amb_hits = [
        {"text": "PDF Solutions revenue $179.5M", "similarity": 0.55, "metadata": {"document_id": "d1", "filename": "PDF Solutions 2024 Annual Report.pdf"}},
        {"text": "FINAL revenue $219M", "similarity": 0.52, "metadata": {"document_id": "d2", "filename": "FINAL Annual Report.pdf"}},
        {"text": "RBI revenue", "similarity": 0.45, "metadata": {"document_id": "d3", "filename": "rbi.pdf"}},
    ]
    amb = detect_question_ambiguity("Compare the two annual reports' revenue numbers.", amb_hits)
    assert amb is not None and amb["ambiguity_type"] == "comparison_target"

    # 5. Reranker demotes dotted TOC entries and boosts exact Table 1.1 matches
    monkeypatch.setattr(reranker, "_apply_bge", lambda q, items: None)
    toc_hit = {"id": "toc", "text": "Table 1.1 Real GDP ...... 4\nBox 1.1 AI growth ...... 8\nChapter 2 ...... 17", "similarity": 0.78, "metadata": {"document_id": "d_gep"}}
    tbl_hit = {"id": "tbl", "text": "TABLE 1.1 Real GDP (Percent change)\nIndia 6.6 7.2 7.0\nWorld 2.5 2.8", "similarity": 0.70, "metadata": {"document_id": "d_gep", "content_type": "table"}}
    ranked = reranker.rerank("In World Bank GEP June 2026 Table 1.1, what are the real GDP growth forecasts for India?", [toc_hit, tbl_hit])
    assert ranked[0]["id"] == "tbl"





