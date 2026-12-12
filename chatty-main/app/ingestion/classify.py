"""Cheap, deterministic, domain-agnostic document *structure* detection.

The answer stage only needs to know how a document is laid out, never what it
is about. Classification therefore uses layout signals alone -- the share of
tabular lines, the share of sentences that are questions, and sentence length --
and never a list of subject-matter words. An invoice, a contract, a lab report
or a novel is classified the same way as any other text with the same shape.

Types:
    spreadsheet    tabular source (spreadsheet file or mostly table rows)
    question_bank  text that is mostly questions (it cannot answer them itself)
    prose          long-form running text
    generic        anything else (short, mixed or list-like text)
"""
from __future__ import annotations

import re
from pathlib import Path

_SPREADSHEET_EXT = {".xlsx", ".xlsm", ".ods", ".csv"}
_SENTENCE_SPLIT = re.compile(r"[.!?]+")


def _question_ratio(text: str) -> tuple[float, int]:
    """Share of sentence terminators that are question marks."""
    sentences = [s for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    if not sentences:
        return 0.0, 0
    markers = re.findall(r"[.!?]+", text)
    if not markers:
        return 0.0, len(sentences)
    questions = sum(1 for marker in markers if "?" in marker)
    return questions / len(markers), len(sentences)


def _tabular_ratio(text: str) -> float:
    non_empty = [line for line in text.splitlines() if line.strip()]
    if not non_empty:
        return 0.0
    tabular = [line for line in non_empty
               if line.count(" | ") >= 2 or len(re.findall(r"\S\s{2,}\S", line)) >= 2]
    return len(tabular) / len(non_empty)


def detect_document_type(text: str, filename: str = "") -> dict:
    """Return {"type", "confidence", "signals"} from layout alone, without raising on odd input."""
    sample = (text or "")[:60000]
    suffix = Path(Path(filename or "").name).suffix.lower()

    if suffix in _SPREADSHEET_EXT:
        return {"type": "spreadsheet", "confidence": 0.99,
                "signals": {"reason": "spreadsheet file format"}}

    question_ratio, sentence_count = _question_ratio(sample)
    if question_ratio >= 0.6 and sentence_count >= 4:
        return {"type": "question_bank", "confidence": round(min(0.99, question_ratio), 3),
                "signals": {"question_ratio": round(question_ratio, 3), "sentences": sentence_count}}

    tabular_ratio = _tabular_ratio(sample)
    if tabular_ratio >= 0.5:
        return {"type": "spreadsheet", "confidence": 0.7,
                "signals": {"reason": "tabular layout", "tabular_ratio": round(tabular_ratio, 3)}}

    words = re.findall(r"[^\W\d_][\w'’-]*", sample, flags=re.UNICODE)
    words_per_sentence = len(words) / max(1, sentence_count) if sentence_count else 0.0
    signals = {"words": len(words), "sentences": sentence_count,
               "words_per_sentence": round(words_per_sentence, 2),
               "tabular_ratio": round(tabular_ratio, 3)}
    if len(words) >= 200 and words_per_sentence >= 8 and tabular_ratio < 0.3:
        return {"type": "prose", "confidence": 0.6, "signals": signals}
    return {"type": "generic", "confidence": 0.4, "signals": signals}
