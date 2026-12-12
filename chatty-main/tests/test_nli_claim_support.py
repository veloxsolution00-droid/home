"""Meaning-level claim-support verification (offline ONNX NLI)."""
from pathlib import Path

import pytest

import app.rag.nli as nli
from app.core.config import settings


def _hits(*texts):
    return [{"text": t, "metadata": {"document_id": "d1", "filename": "f.pdf"}} for t in texts]


@pytest.fixture
def fake_model(monkeypatch):
    """Score pairs by a table keyed on the hypothesis, so the policy is tested without the model."""
    table = {}
    monkeypatch.setattr(settings, "nli_enabled", True)
    monkeypatch.setattr(nli, "_load", lambda: {"ok": True})

    def fake_scores(pairs):
        out = []
        for _premise, hypothesis in pairs:
            out.append(table.get(hypothesis, {"entailment": 0.1, "contradiction": 0.1, "neutral": 0.8}))
        return out

    monkeypatch.setattr(nli, "score_pairs", fake_scores)
    return table


def test_contradicted_sentence_is_removed_and_supported_kept(fake_model):
    fake_model["Batteries are covered by the warranty."] = {"entailment": 0.0, "contradiction": 0.99, "neutral": 0.01}
    fake_model["Payment is due monthly."] = {"entailment": 0.93, "contradiction": 0.01, "neutral": 0.06}
    out = nli.verify_answer_claims(
        "Payment is due monthly [1]. Batteries are covered by the warranty [1].",
        _hits("Payment is due monthly. Batteries are excluded from the warranty."))
    assert out["available"]
    assert out["removed"] == ["Batteries are covered by the warranty [1]."]
    assert out["answer"] == "Payment is due monthly [1]."
    verdicts = {c["sentence"]: c["verdict"] for c in out["claims"]}
    assert verdicts["Payment is due monthly [1]."] == "supported"


def test_numeric_sentences_are_reported_but_never_removed(fake_model):
    # The NLI model is unreliable on values ("2900" vs "2,900"); numbers are
    # validated deterministically, so a numeric sentence is only flagged.
    fake_model["The fee is 50 dollars."] = {"entailment": 0.02, "contradiction": 0.95, "neutral": 0.03}
    out = nli.verify_answer_claims("The fee is 50 dollars [1].", _hits("The fee is 40 dollars."))
    assert out["removed"] == []
    assert out["claims"][0]["verdict"] == "unverified"
    assert out["claims"][0]["numeric"] is True


def test_thousands_separators_are_normalised_before_scoring(monkeypatch, fake_model):
    seen = []
    monkeypatch.setattr(nli, "score_pairs", lambda pairs: seen.extend(pairs) or
                        [{"entailment": 0.9, "contradiction": 0.0, "neutral": 0.1}] * len(pairs))
    nli.verify_answer_claims("The deposit is 2,900 [1].", _hits("The Tenant pays a deposit of 2 900."))
    assert all("2900" in p and "2900" in h for p, h in seen)


def test_neutral_synthesis_is_kept_as_unverified(fake_model):
    out = nli.verify_answer_claims("So P-200 has the higher flow rate [2].", _hits("a", "P-200 delivers 55."))
    assert out["removed"] == []
    assert out["claims"][0]["verdict"] == "unverified"
    assert out["answer"] == "So P-200 has the higher flow rate [2]."


def test_sentence_supported_by_any_cited_passage_survives(fake_model, monkeypatch):
    calls = []

    def scores(pairs):
        calls.extend(pairs)
        return [{"entailment": 0.0, "contradiction": 0.97, "neutral": 0.03},
                {"entailment": 0.9, "contradiction": 0.02, "neutral": 0.08}]

    monkeypatch.setattr(nli, "score_pairs", scores)
    out = nli.verify_answer_claims("The limit is ten days [1, 2].", _hits("The limit was five days in 2020.",
                                                                          "The limit is ten days."))
    assert len(calls) == 2
    assert out["removed"] == []
    assert out["claims"][0]["verdict"] == "supported"


def test_absence_statements_and_uncited_text_are_not_scored(fake_model):
    out = nli.verify_answer_claims(
        "Here is what the documents say. The warranty length is not stated in the documents [1].",
        _hits("Some unrelated text."))
    assert out["claims"] == []
    assert out["answer"].startswith("Here is what")


def test_removal_keeps_list_formatting(fake_model):
    fake_model["Second item is wrong."] = {"entailment": 0.0, "contradiction": 0.99, "neutral": 0.01}
    answer = "- First item is right [1].\n- Second item is wrong [1].\n- Third item is right [1]."
    out = nli.verify_answer_claims(answer, _hits("First item is right. Third item is right."))
    assert out["answer"] == "- First item is right [1].\n- Third item is right [1]."


def test_missing_model_passes_answer_through(monkeypatch):
    monkeypatch.setattr(nli, "_load", lambda: None)
    out = nli.verify_answer_claims("Anything at all [1].", _hits("x"))
    assert out == {"available": False, "answer": "Anything at all [1].", "removed": [], "claims": []}


def test_disabled_setting_skips_check(monkeypatch):
    monkeypatch.setattr(settings, "nli_enabled", False)
    monkeypatch.setattr(nli, "_load", lambda: (_ for _ in ()).throw(AssertionError("must not load")))
    assert nli.verify_answer_claims("A claim here [1].", _hits("x"))["available"] is False


def test_premise_window_focuses_on_the_claim():
    passage = " ".join(f"Filler sentence number {i} about nothing." for i in range(80))
    passage += " The boiler pressure limit is 3 bar. " + passage
    window = nli._premise_window(passage, "The boiler pressure limit is 3 bar", 300)
    assert "boiler pressure limit is 3 bar" in window
    assert len(window) <= 300


_MODEL_DIR = Path(settings.nli_model_path)


@pytest.mark.skipif(not (_MODEL_DIR / "model_quantized.onnx").exists(), reason="NLI model not staged")
def test_real_model_separates_entailment_from_contradiction(monkeypatch):
    monkeypatch.setattr(settings, "nli_enabled", True)
    premise = "The standard warranty covers parts and labour for 24 months from the date of purchase."
    scores = nli.score_pairs([
        (premise, "The warranty lasts 24 months."),
        (premise, "The warranty lasts 6 months."),
    ])
    assert scores[0]["entailment"] > 0.5
    assert scores[1]["contradiction"] > scores[1]["entailment"]
