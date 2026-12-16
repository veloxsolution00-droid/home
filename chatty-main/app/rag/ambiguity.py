"""Targeted question-ambiguity detection and clarification prompt generation.

Distinguishes genuinely underspecified queries (e.g. 'Compare the two models.'
or bare pronominal references across multiple candidates) from difficult or
unanswerable questions so the pipeline never guesses and never misclassifies
out-of-context queries as ambiguous.
"""
from __future__ import annotations

from difflib import get_close_matches
import re
from typing import Any

ANSWERED = "answered"
PARTIALLY_ANSWERED = "partially_answered"
UNANSWERABLE = "unanswerable"
AMBIGUOUS = "ambiguous"

_GENERAL_MODES = frozenset({"general", "general_knowledge", "universal", "chat"})
_CASUAL_ACKS_AND_GREETINGS = frozenset({
    "hi", "hello", "hey", "greetings", "thanks", "thank", "bye", "goodbye",
    "goodmorning", "goodnight", "morning", "evening",
})
_SIMPLE_MATH_RE = re.compile(r"^\s*[-+()0-9.\s*/%^]+\s*$")
_MATH_OP_RE = re.compile(r"\d\s*[-+*/%^]\s*\d")
_ACTION_OR_WH_WORDS = frozenset({
    "who", "what", "when", "where", "why", "how", "which", "whom", "whose",
    "explain", "summarize", "summarise", "summary", "describe", "compare",
    "contrast", "analyze", "analyse", "list", "show", "tell", "find", "check",
    "calculate", "compute", "define", "details", "detail", "info", "information",
    "help", "more", "context", "clarify", "elaborate",
})
_VAGUE_FILLER_WORDS = frozenset({
    "a", "an", "the", "it", "this", "that", "these", "those", "them", "they",
    "he", "she", "his", "her", "their", "its", "is", "are", "was", "were",
    "be", "been", "do", "does", "did", "can", "could", "would", "should",
    "about", "of", "in", "on", "for", "with", "to", "from", "by", "at", "and",
    "or", "me", "my", "you", "your", "please", "tell", "show", "give", "get",
    "explain", "summarize", "summarise", "describe", "compare", "check",
    "find", "what", "which", "who", "when", "where", "why", "how", "more",
    "details", "detail", "part", "section", "thing", "stuff", "something",
    "anything", "info", "information", "numbers", "data", "value", "values",
})
_COMMON_NON_VOWEL_ABBREVS = frozenset({
    "gmbh", "sqft", "html", "xlsx", "pptx", "docx", "jsonl", "http", "https",
})
_DANGLING_FRAGMENT_RE = re.compile(
    r"^\s*(?:"
    r"(?:what|who|which|where|when|how)\s+(?:is|are|was|were|did|does|do)(?:\s+(?:the|a|an|this|that|these|those))?|"
    r"(?:tell\s+me|talk|ask)\s+(?:more\s+)?about(?:\s+(?:the|a|an))?|"
    r"(?:explain|summari[sz]e|describe|compare|contrast|list|show\s+me|give\s+me|find)\s*(?:the|a|an|this|that|both)?|"
    r"according\s+to(?:\s+(?:the|this|that))?"
    r")\s*[?.!,:;]*$",
)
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
    r"^\s*(?:please\s+)?(?:tell me about|explain|summari[sz]e|describe|give me|show me|what is|what are|what does|how does|what happens to)\s+"
    r"(?:it|they|them|this|that|these|those|this\s+(?:part|section)|that\s+(?:part|section)|"
    r"(?:the\s+)?(?:details|numbers|data|rest|same)|its\s+\w+|their\s+\w+|"
    r"the\s+(?:model|product|document|report|option|section))\s*(?:say|mean)?\b[.? ]*$",
    re.I,
)
_AMBIGUOUS_PRONOUN_SUBJECT_RE = re.compile(
    r"^\s*(?:how|what|when|where|why|can|could|does|do|did|is|are|will|would)\s+"
    r"(?:does|do|did|is|are|can|could|will|would)?\s*(?:it|they|this|that)\b",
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

    has_explicit_entity = bool(
        re.search(r"\b[A-Z]{2,}\b", raw)
        or re.search(r"(?<!^)\b[A-Z][a-z]{2,}\b", raw)
        or re.search(r"\.[A-Za-z]{2,5}\b", raw)
    )
    if not has_history and (
        _AMBIGUOUS_PRONOUN_RE.match(raw)
        or (_AMBIGUOUS_PRONOUN_SUBJECT_RE.match(raw) and not has_explicit_entity)
    ):
        candidates = _extract_candidate_entities(hits, documents)
        if len(candidates) >= 2 or len(distinct_hit_docs) >= 2 or scope_doc_count >= 2:
            hint = f" ({', '.join(candidates[:3])})" if candidates else ""
            return {
                "ambiguity_type": "entity_reference",
                "clarification_question": f"Could you clarify which item, topic, or document you are referring to?{hint}",
                "candidates": candidates,
            }

    return None


def _looks_like_gibberish_token(tok: str, vocab_set: set[str]) -> bool:
    """Heuristically identify keyboard-mash or unintelligible tokens safely."""
    clean = tok.strip(".,;:!?\"'()[]{}")
    if not clean:
        return False
    low = clean.lower()
    if low in vocab_set or low in _COMMON_NON_VOWEL_ABBREVS or (clean.isupper() and 2 <= len(clean) <= 6):
        return False
    if any(ch.isdigit() for ch in clean) or "." in clean or "-" in clean or "/" in clean:
        return False
    if not clean.isalpha():
        return True
    if re.search(r"(?:asdf|qwer|zxcv|xzq|qwrt)", low):
        return True
    if len(low) >= 5 and not re.search(r"[aeiouy]", low):
        return True
    if re.search(r"(.)\1{2,}", low):
        return True
    if len(low) >= 5 and re.search(r"[bcdfghjklmnpqrstvwxz]{5,}", low):
        return True
    return False


def detect_unclear_query(
    question: str,
    *,
    has_history: bool = False,
    documents: list[dict[str, Any]] | None = None,
    named_document_ids: list[str] | tuple[str, ...] | None = None,
    selected_document_ids: list[str] | tuple[str, ...] | None = None,
    vocabulary: list[str] | set[str] | None = None,
    scope_mode: str = "auto",
) -> dict[str, Any] | None:
    """Detect single-word, incomplete, or unintelligible queries except in general chat mode."""
    scope_norm = (scope_mode or "auto").strip().lower()
    if scope_norm in _GENERAL_MODES:
        return None

    raw = re.sub(r"\s+", " ", str(question or "")).strip()
    if not raw:
        return {
            "ambiguity_type": "unclear_input",
            "clarification_question": "I didn't receive a question. Could you describe what you'd like to know or clarify the context?",
            "candidates": [],
        }

    # Allow arithmetic expressions (e.g. "2+2", "10 * 5") to flow to calculation handling.
    if _SIMPLE_MATH_RE.match(raw) and _MATH_OP_RE.search(raw):
        return None

    words = re.findall(r"[A-Za-z0-9]+(?:['._/-][A-Za-z0-9]+)*", raw)
    alpha_words = re.findall(r"[A-Za-z]+", raw)
    if not words or not alpha_words:
        return {
            "ambiguity_type": "unclear_input",
            "clarification_question": (
                f"I didn't understand \"{raw}\" without context. Could you share a complete question "
                "or tell me what topic or document you'd like help with?"
            ),
            "candidates": [],
        }

    vocab_set = {str(v).strip().lower() for v in (vocabulary or []) if str(v).strip()}
    docs = list(documents or [])
    doc_names_by_id = {
        str(d.get("document_id")): str(d.get("filename") or d.get("document_id"))
        for d in docs
        if d.get("document_id")
    }
    matched_names = [doc_names_by_id[str(did)] for did in (named_document_ids or []) if str(did) in doc_names_by_id]
    selected_names = [doc_names_by_id[str(did)] for did in (selected_document_ids or []) if str(did) in doc_names_by_id]
    scope_label = f" for `{selected_names[0]}`" if len(selected_names) == 1 else ""

    # Single-word inputs: in explicit document modes ("selected", "collection", "compare", "single")
    # every single-word query asks for context/clarity; in "auto" mode allow casual greetings cleanly.
    if len(words) == 1:
        token = words[0]
        low = token.lower()
        if scope_norm == "auto" and low in _CASUAL_ACKS_AND_GREETINGS:
            return None

        if len(matched_names) == 1:
            return {
                "ambiguity_type": "single_word_document",
                "clarification_question": (
                    f"You only entered \"{token}\", which matches `{matched_names[0]}`. "
                    "What would you like to know about it (for example, a summary, a specific section, or a particular fact)?"
                ),
                "candidates": matched_names,
            }
        if len(matched_names) >= 2:
            preview = ", ".join(matched_names[:4])
            return {
                "ambiguity_type": "single_word_document",
                "clarification_question": (
                    f"You entered \"{token}\", which matches multiple documents ({preview}). "
                    "Which document should I check, and what would you like to know?"
                ),
                "candidates": matched_names[:6],
            }

        if low in _ACTION_OR_WH_WORDS or low in _VAGUE_FILLER_WORDS:
            if scope_norm == "auto" and has_history and low in {"yes", "no", "ok", "okay"}:
                return None
            return {
                "ambiguity_type": "single_word_unclear",
                "clarification_question": (
                    f"You only entered \"{token}\"{scope_label} without enough context. "
                    "Could you clarify what specific topic, section, or question you are asking about?"
                ),
                "candidates": selected_names or [doc_names_by_id[k] for k in list(doc_names_by_id)[:4]],
            }

        close_vocab = get_close_matches(low, sorted(vocab_set), n=3, cutoff=0.78) if (vocab_set and low not in vocab_set and len(low) >= 4) else []
        if close_vocab:
            suggestions = ", ".join(f"`{c}`" for c in close_vocab[:2])
            return {
                "ambiguity_type": "unclear_term",
                "clarification_question": (
                    f"I didn't understand \"{token}\"{scope_label} on its own. Did you mean {suggestions}? "
                    "Could you also clarify what specific question or context you have about it?"
                ),
                "candidates": close_vocab[:3],
            }

        if _looks_like_gibberish_token(token, vocab_set) or len(low) <= 2:
            return {
                "ambiguity_type": "unclear_input",
                "clarification_question": (
                    f"I didn't understand \"{token}\"{scope_label}. Could you rephrase it or provide a complete question with context?"
                ),
                "candidates": selected_names,
            }

        return {
            "ambiguity_type": "single_word_topic",
            "clarification_question": (
                f"You only entered \"{token}\"{scope_label}. Could you share a bit more context—such as what specific question, "
                f"metric, section, or detail you'd like me to check regarding \"{token}\"?"
            ),
            "candidates": selected_names or [doc_names_by_id[k] for k in list(doc_names_by_id)[:4]],
        }

    # Multi-word incomplete / dangling fragments or pronoun-only queries with no prior context
    if _DANGLING_FRAGMENT_RE.match(raw):
        return {
            "ambiguity_type": "incomplete_query",
            "clarification_question": (
                f"Your message (\"{raw}\"){scope_label} looks incomplete. Could you clarify what specific topic, item, or document you mean?"
            ),
            "candidates": selected_names or matched_names[:4],
        }

    low_words = [w.lower() for w in words]
    if not has_history and len(words) <= 4 and all(w in _VAGUE_FILLER_WORDS for w in low_words):
        return {
            "ambiguity_type": "vague_query",
            "clarification_question": (
                f"Could you clarify what specific topic, entity, or detail{scope_label} you are referring to?"
            ),
            "candidates": selected_names or [doc_names_by_id[k] for k in list(doc_names_by_id)[:4]],
        }

    # Unintelligible / gibberish multi-word inputs
    gibberish_count = sum(1 for w in words if _looks_like_gibberish_token(w, vocab_set))
    if gibberish_count >= 2 or (len(words) <= 3 and gibberish_count >= 1 and all(w.lower() in _VAGUE_FILLER_WORDS or _looks_like_gibberish_token(w, vocab_set) for w in words)):
        return {
            "ambiguity_type": "unclear_input",
            "clarification_question": (
                f"I didn't understand part of your query (\"{raw}\"){scope_label}. Could you rephrase it or clarify what context you're asking about?"
            ),
            "candidates": selected_names,
        }

    return None
