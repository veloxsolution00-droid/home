"""Query rewriting for retrieval without inventing facts.

The production chat planner already builds several variants, but the low-level
``search`` path used by the retrieval benchmark did not. These rewrites only
remove document-reference scaffolding (``according to X``, ``named in the X
report``) and split multi-period comparison questions, so the content-bearing
terms dominate the embedding and FTS routes.

Every variant is a subsequence of the original question; no new entity, number
or relation is introduced.
"""
from __future__ import annotations

import re

# "according to <source>, ..." / "as reported in <source>, ..."
_LEADING_ATTRIBUTION = re.compile(
    r"^\s*(?:according\s+to|as\s+(?:reported|stated|described|mentioned|shown)\s+in|"
    r"per)\s+[^,?]{2,140},\s*(.+)$",
    re.I,
)

# An inline document-reference clause: "in the 2024 report", "according to the
# uploaded file", "as stated in the policy document". Only generic document-form
# nouns are recognised; specific titles are matched against the corpus elsewhere.
_DOCUMENT_CLAUSE = re.compile(
    r"\b(?:in|from|per|named\s+in|mentioned\s+in|stated\s+in|reported\s+in|"
    r"described\s+in|disclosed\s+in|as\s+per|according\s+to)\s+"
    r"(?:the\s+|its\s+|their\s+|this\s+|that\s+)?"
    r"[^,?.;]{0,90}?"
    r"(?:reports?|documents?|files?|papers?|texts?|sources?|pdfs?|"
    r"statements?|memorand(?:um|a)|guidelines?|polic(?:y|ies)|manuals?|"
    r"handbooks?|books?|articles?|slides?|spreadsheets?|sheets?)"
    r"(?:\s+\d{4}(?:[-\u2013]\d{2,4})?)?",
    re.I,
)

_COMPARE = re.compile(
    r"\b(?:compare|comparison|contrast|versus|vs\.?|between|difference|change)\b",
    re.I,
)


def _clean(value: str) -> str:
    text = re.sub(r"\s+", " ", value or "").strip()
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    # Collapse punctuation left behind by removed clauses ("counts , . 2024").
    text = re.sub(r"([,.;:?!])\s*(?=[,.;:?!])", "", text)
    return text.strip(" \t,;:-.")


def retrieval_query_variants(question: str) -> list[str]:
    """Return a small, ordered list of retrieval-only rewrites of ``question``."""
    raw = _clean(question)
    if not raw:
        return []

    out: list[str] = []

    def add(value: str) -> None:
        value = _clean(value)
        if (
            value
            and len(value.split()) >= 3
            and value.lower() != raw.lower()
            and value.lower() not in {item.lower() for item in out}
        ):
            out.append(value)

    attributed = _LEADING_ATTRIBUTION.match(raw)
    if attributed:
        add(attributed.group(1))

    without_doc = _DOCUMENT_CLAUSE.sub(" ", raw)
    add(without_doc)
    # A leading attribution can still leave a trailing document clause.
    trailing = _LEADING_ATTRIBUTION.match(_clean(without_doc))
    if trailing:
        add(trailing.group(1))

    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", raw)))
    if len(years) >= 2 and _COMPARE.search(raw):
        subject = _DOCUMENT_CLAUSE.sub(" ", raw)
        subject = _LEADING_ATTRIBUTION.sub(r"\1", subject)
        subject = re.sub(r"\b(?:19|20)\d{2}\b", " ", subject)
        subject = re.sub(
            r"\b(?:compare|comparison|contrast|versus|vs\.?|between|difference|change|"
            r"and|or|the|of|at|as|for|include|state|report|reported|ends?)\b",
            " ",
            subject,
            flags=re.I,
        )
        subject = _clean(subject)
        if subject:
            for year in years:
                add(f"{subject} {year}")

    # Keep the extra retrieval work bounded.
    return out[:2]
