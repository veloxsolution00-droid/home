"""Targeted question-ambiguity detection and clarification prompt generation.

Distinguishes genuinely underspecified queries (e.g. 'Compare the two models.'
or bare pronominal references across multiple candidates) from difficult or
unanswerable questions so the pipeline never guesses and never misclassifies
out-of-context queries as ambiguous.
"""
from __future__ import annotations

import re
from typing import Any

ANSWERED = "answered"
PARTIALLY_ANSWERED = "partially_answered"
UNANSWERABLE = "unanswerable"
AMBIGUOUS = "ambiguous"

_AMBIGUOUS_COMPARE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:compare|contrast|what(?:'s| is) the difference between)\s+"
    r"(?:the\s+)?(?:two|both|these|those)\s+"
    r"(?:(?:annual|financial|quarterly|technical|uploaded|latest|recent|fiscal)\s+)?"
    r"(models?|versions?|options?|plans?|reports?|documents?|files?|sections?|approaches?|products?|systems?|configs?|configurations?)"
    r"(?:\b.*)?$",
    re.I,
)
_AMBIGUOUS_SECTION_RE = re.compile(
    r"^\s*(?:please\s+)?(?:explain|summari[sz]e|describe|what does|what is in)\s+"
    r"(?:the|that|this)\s+(section|chapter|clause|table|appendix|part)\b[.? ]*$",
    re.I,
)
_AMBIGUOUS_NUMBERED_SECTION_RE = re.compile(
    r"^\s*(?:please\s+)?(?:explain|summari[sz]e|describe|what does)\s+"
    r"(section|chapter|clause|table)\s+(\d+)\b[.? ]*$",
    re.I,
)
_AMBIGUOUS_PRONOUN_RE = re.compile(
    r"^\s*(?:tell me about|explain|summari[sz]e|what is|what are|how does|what happens to)\s+"
    r"(?:it|they|them|this|that|its\s+\w+|their\s+\w+|the\s+(?:model|product|document|report|option|section))\b[.? ]*$",
    re.I,
)
_EXPLICIT_PAIR_RE = re.compile(r"\b[A-Z0-9][A-Za-z0-9._-]{1,}\s+(?:and|vs\.?|versus)\s+[A-Z0-9][A-Za-z0-9._-]{1,}\b")


def _extract_candidate_entities(hits: list[dict[str, Any]], documents: list[dict[str, Any]] | None = None) -> list[str]:
    """Collect distinct candidate entities/headings/filenames from retrieved hits cleanly."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        clean = re.sub(r"\s+", " ", str(label or "")).strip(" .,:;-")
        key = clean.casefold()
        if clean and len(clean) >= 2 and key not in seen:
            seen.add(key)
            candidates.append(clean)

    for h in hits or []:
        meta = h.get("metadata") or {}
        if meta.get("section_heading"):
            _add(str(meta["section_heading"]))
        txt = str(h.get("text") or "")
        for m in re.finditer(r"\b(?:Model|Version|Option|Plan|Product)\s+([A-Za-z0-9._-]+)\b", txt):
            _add(f"{m.group(0)}")
    if len(candidates) < 2 and documents:
        for d in documents:
            if d.get("filename"):
                _add(str(d["filename"]))
    return candidates[:6]


def _extract_section_headings(hits: list[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for h in hits or []:
        meta = h.get("metadata") or {}
        sec = str(meta.get("section_heading") or "").strip()
        if sec and sec.casefold() not in seen:
            seen.add(sec.casefold())
            out.append(sec)
        txt = str(h.get("text") or "")
        for ln in txt.splitlines()[:3]:
            s = ln.strip()
            if re.match(r"^(?:#{1,4}\s+|(?:\d+(?:\.\d+)*[.)]\s+|Section\s+\d+[:.\s-]+))[A-Z]", s):
                key = s.casefold()
                if key not in seen:
                    seen.add(key)
                    out.append(s)
    return out[:6]


def detect_question_ambiguity(
    question: str,
    hits: list[dict[str, Any]],
    *,
    has_history: bool = False,
    documents: list[dict[str, Any]] | None = None,
    scope_doc_count: int = 0,
    min_relevance: float = 0.25,
) -> dict[str, Any] | None:
    """Return clarification payload when `question` is genuinely ambiguous, else None."""
    raw = re.sub(r"\s+", " ", str(question or "")).strip()
    if not raw:
        return None
    if not hits:
        return None
    best_sim = max((float(h.get("similarity") or 0.0) for h in hits), default=0.0)
    if best_sim < float(min_relevance):
        return None
    if _EXPLICIT_PAIR_RE.search(raw):
        return None

    distinct_hit_docs = {
        str((h.get("metadata") or {}).get("document_id") or (h.get("metadata") or {}).get("filename") or "")
        for h in hits
        if (h.get("metadata") or {}).get("document_id") or (h.get("metadata") or {}).get("filename")
    }

    m_comp = _AMBIGUOUS_COMPARE_RE.match(raw)
    if m_comp:
        noun = m_comp.group(1).lower()
        singular = noun.rstrip("s") if noun.endswith("s") else noun
        candidates = _extract_candidate_entities(hits, documents)
        if len(candidates) >= 3 or len(distinct_hit_docs) >= 3 or (noun.startswith("model") and len(candidates) >= 2):
            hint = f" (e.g. {', '.join(candidates[:3])})" if len(candidates) >= 2 else ""
            clarification = f"Which two {singular}s would you like me to compare?{hint}"
            return {
                "ambiguity_type": "comparison_target",
                "clarification_question": clarification,
                "candidates": candidates,
            }
        # Also trigger when user says "Compare the two models." and 0 named models are given while hits span multiple models
        model_mentions = {
            m.group(0).strip()
            for h in hits
            for m in re.finditer(r"\b[A-Z][a-zA-Z0-9-]*(?:\s+\d+(?:\.\d+)?|\s+[A-Z0-9-]{2,})\b", str(h.get("text") or ""))
        }
        if len(model_mentions) > 2:
            cands = sorted(model_mentions)[:3]
            return {
                "ambiguity_type": "comparison_target",
                "clarification_question": f"Which two {singular}s would you like me to compare? ({', '.join(cands)})",
                "candidates": cands,
            }

    m_sec = _AMBIGUOUS_SECTION_RE.match(raw)
    if m_sec:
        unit = m_sec.group(1).lower()
        headings = _extract_section_headings(hits)
        if len(headings) >= 2 or len(distinct_hit_docs) >= 2:
            opts = f" ({', '.join(headings[:3])})" if headings else ""
            return {
                "ambiguity_type": "section_reference",
                "clarification_question": f"Which specific {unit} would you like me to explain?{opts}",
                "candidates": headings,
            }


    m_num_sec = _AMBIGUOUS_NUMBERED_SECTION_RE.match(raw)
    if m_num_sec and len(distinct_hit_docs) >= 2:
        unit, num = m_num_sec.group(1), m_num_sec.group(2)
        doc_names = sorted({
            str((h.get("metadata") or {}).get("filename") or "")
            for h in hits
            if (h.get("metadata") or {}).get("filename")
        })
        if len(doc_names) >= 2:
            return {
                "ambiguity_type": "section_reference",
                "clarification_question": f"Multiple documents contain {unit} {num} ({', '.join(doc_names[:3])}). Which document's {unit} {num} do you mean?",
                "candidates": doc_names[:4],
            }

    if not has_history and _AMBIGUOUS_PRONOUN_RE.match(raw):
        candidates = _extract_candidate_entities(hits, documents)
        if len(candidates) >= 2 or len(distinct_hit_docs) >= 2 or scope_doc_count >= 2:
            hint = f" ({', '.join(candidates[:3])})" if candidates else ""
            return {
                "ambiguity_type": "entity_reference",
                "clarification_question": f"Could you clarify which item, topic, or document you are referring to?{hint}",
                "candidates": candidates,
            }

    return None
