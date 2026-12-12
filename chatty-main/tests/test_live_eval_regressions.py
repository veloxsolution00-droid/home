"""Regressions found by the live multi-domain evaluation (scripts/universal_eval.py)."""
import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _chromadb_stub(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", sys.modules.get("chromadb") or types.ModuleType("chromadb"))


# "How many ..." / "How long ..." questions were refused: the capitalised
# opener "How" was treated as a name the evidence had to contain.
@pytest.mark.parametrize("question", [
    "How many participants took part in the trial?",
    "How long must I wait before opening the housing?",
    "Is the deposit refundable?",
])
def test_question_openers_are_never_salient_anchors(question):
    from app.rag.sufficiency import _salient_anchors
    assert _salient_anchors(question) == set()


def test_real_names_are_still_anchors():
    from app.rag.sufficiency import _salient_anchors
    assert _salient_anchors("How did Edwin Marlowe rescue the crew?") == {"edwin", "marlowe"}


# The recovery guard demanded literal question words in the evidence:
# "isolating" never matched "isolate", and "after"/"must"/"how long" counted.
def test_unmatched_anchor_check_uses_word_stems_and_ignores_scaffolding():
    from app.rag.chat import _has_unmatched_question_anchor as unmatched
    evidence = "Before opening the motor housing, isolate the pump from the mains and wait ten minutes."
    assert not unmatched("How long must I wait after isolating the pump before opening the housing?", evidence)
    assert not unmatched("Which studies were cited?", "The study was cited twice.")
    assert unmatched("How long must I wait after isolating the compressor?", evidence)


# A figure written in words is a figure: quantity recovery must not replace
# "ten minutes" with a raw extract.
def test_quantity_recovery_accepts_number_words():
    from app.rag.chat import _complete_requested_quantity
    hits = [{"text": "Wait 10 minutes before opening the housing.", "metadata": {}}]
    assert _complete_requested_quantity("How long must I wait before opening the housing?",
                                        "Wait at least ten minutes [1].", hits) is None


def test_quantity_recovery_quotes_document_text_without_markers():
    from app.rag.chat import _complete_requested_quantity
    hits = [{"text": "[Document: m.pdf | Page 2]\n(continued from previous page) Wait 10 minutes before opening the housing.",
             "metadata": {}}]
    out = _complete_requested_quantity("How long must I wait before opening the housing?", "Please wait [1].", hits)
    assert out == "Wait 10 minutes before opening the housing [1]."


# Tables are shown to the model as labelled records, so it cannot read a
# value from the wrong column ("750 metres" instead of 31 m).
def test_tables_render_as_labelled_records():
    from app.rag.table_render import render_tables_as_records
    text = ("Model | Flow rate (L/min) | Power (W) | Max head (m)\n"
            "P-300 | 72 | 750 | 31\n"
            "All models run on 230 V.")
    out = render_tables_as_records(text).splitlines()
    assert out[0] == "Model | Flow rate (L/min) | Power (W) | Max head (m)"
    assert out[1] == "Model: P-300 | Flow rate (L/min): 72 | Power (W): 750 | Max head (m): 31"
    assert out[2] == "All models run on 230 V."


def test_spreadsheet_rows_keep_their_row_label():
    from app.rag.table_render import render_tables_as_records
    text = ("Columns: Month | Department | Appointments\n"
            "First source row (header candidate): Month | Department | Appointments\n"
            "Row 2: July | Cardiology | 412")
    out = render_tables_as_records(text).splitlines()
    assert out[1].startswith("First source row")
    assert out[2] == "Row 2: Month: July | Department: Cardiology | Appointments: 412"


def test_year_columns_count_as_a_header():
    from app.rag.table_render import render_tables_as_records
    out = render_tables_as_records("Metric | 2023 | 2024\nUnits sold | 1,200 | 1,450").splitlines()
    assert out[1] == "Metric: Units sold | 2023: 1,200 | 2024: 1,450"


def test_prose_and_headerless_rows_are_untouched():
    from app.rag.table_render import render_tables_as_records
    text = "P-100 | 40 | 370\nP-200 | 55 | 550"
    assert render_tables_as_records(text) == text
    assert render_tables_as_records("No tables here.") == "No tables here."


def test_evidence_block_uses_record_rendering():
    from app.rag.chat import _format_evidence_block
    block = _format_evidence_block(1, {"text": "Model | Power (W)\nP-300 | 750", "metadata": {"filename": "m.pdf"}})
    assert "Model: P-300 | Power (W): 750" in block


# "Why did X ...?" assumes X; the assumption is extracted for the NLI premise check.
@pytest.mark.parametrize("question,statement", [
    ("Why did the nap group perform worse on the test?", "The nap group perform worse on the test."),
    ("Why does the warranty cover the seals?", "The warranty cover the seals."),
    ("Why is the sky blue?", None),
    ("Why did it fail in 2020?", None),
])
def test_question_presupposition(question, statement):
    from app.rag.nli import question_presupposition
    assert question_presupposition(question) == statement


def test_premise_check_flags_contradicted_assumption(monkeypatch):
    from app.core.config import settings
    import app.rag.nli as nli
    monkeypatch.setattr(settings, "nli_enabled", True)
    monkeypatch.setattr(nli, "_load", lambda: {"ok": True})
    monkeypatch.setattr(nli, "score_pairs", lambda pairs: [
        {"entailment": 0.0, "contradiction": 0.99, "neutral": 0.01} for _ in pairs])
    out = nli.check_question_premise("Why did the nap group perform worse on the test?",
                                     [{"text": "The nap group recalled 23% more words."}])
    assert out["contradicted"] and out["passage"] == 1


def test_premise_check_ignores_supported_or_neutral_assumption(monkeypatch):
    from app.core.config import settings
    import app.rag.nli as nli
    monkeypatch.setattr(settings, "nli_enabled", True)
    monkeypatch.setattr(nli, "_load", lambda: {"ok": True})
    monkeypatch.setattr(nli, "score_pairs", lambda pairs: [
        {"entailment": 0.1, "contradiction": 0.6, "neutral": 0.3} for _ in pairs])
    out = nli.check_question_premise("Why did the pump stop working?", [{"text": "Something unrelated."}])
    assert out["checked"] and not out["contradicted"]


# A PDF header row of labels above numeric rows keeps its column boundaries.
def test_pdf_header_row_above_table_keeps_pipes(tmp_path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    from app.ingestion.extractor import _extract_pdf_page_table_rows
    path = tmp_path / "t.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(50, 50, 560, 400),
                        "Model    Flow rate (L/min)    Power (W)\n"
                        "P-100    40                   370\n"
                        "P-200    55                   550\n"
                        "P-300    72                   750\n", fontsize=10, fontname="cour")
    doc.save(path)
    page = fitz.open(path)[0]
    lines = _extract_pdf_page_table_rows(page, page.get_text()).splitlines()
    assert "Model | Flow rate (L/min) | Power (W)" in lines
    assert "P-300 | 72 | 750" in lines


# --- Found in the end-to-end demo run -----------------------------------------

# "What is its power rating?" after a question about pumps was routed to
# general knowledge: a mid-question possessive was not seen as a follow-up.
@pytest.mark.parametrize("question,expected", [
    ("What is its power rating?", True),
    ("When did they sign the contract?", True),
    ("How heavy is it?", True),
    ("What is the maximum head of the P-300 pump?", False),
    ("Who is Mara Ellison and what is her rent?", False),
    ("What is the deposit?", False),
])
def test_follow_up_detection(question, expected):
    from app.rag.chat import _needs_context_resolution
    assert _needs_context_resolution(question) is expected


_PUMPS = [{"text": "Model | Flow rate (L/min) | Power (W) | Weight (kg)\n"
                   "P-100 | 40 | 370 | 7.5\nP-200 | 55 | 550 | 9.8\nP-300 | 72 | 750 | 12.4"}]


def test_table_comparison_reads_named_rows_and_matching_column():
    from app.rag.table_render import compare_table_values, format_table_comparison
    facts = compare_table_values("Which pump has the higher flow rate, the P-100 or the P-200, and by how much?", _PUMPS)
    assert facts["column"] == "Flow rate (L/min)"
    assert facts["rows"] == [("P-100", "40"), ("P-200", "55")]
    assert format_table_comparison(facts) == (
        "From the table: P-100 Flow rate (L/min) = 40; P-200 Flow rate (L/min) = 55 [1]. "
        "Difference: 55 - 40 = 15 (P-200 is higher).")


def test_table_comparison_total():
    from app.rag.table_render import compare_table_values, format_table_comparison
    facts = compare_table_values("What is the combined weight of the P-100 and the P-300?", _PUMPS)
    assert format_table_comparison(facts, wants_total=True).endswith("Total: 7.5 + 12.4 = 19.9.")


@pytest.mark.parametrize("question", [
    "Which pump is the best?",                       # no rows named
    "Compare the P-100, P-200 and P-300 flow rate",  # three rows: not a pair
    "Is the P-100 cheaper than the P-200?",          # no matching numeric column
])
def test_table_comparison_declines_when_not_unambiguous(question):
    from app.rag.table_render import compare_table_values
    assert compare_table_values(question, _PUMPS) is None
