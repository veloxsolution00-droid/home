"""Deterministic question planning helpers for document-grounded workflows.

The planner routes work; it is not a source of facts. Keep it deterministic so
classification and retrieval fallbacks can be unit-tested without Ollama.
"""
from __future__ import annotations
import re
from difflib import get_close_matches

INTENT_TERMS = {
    "scenario": ("what if", "what happens if", "what happens when", "suppose", "scenario", "assume", "if i ", "if we ", "if they ", "would happen", "under the condition", "in the event", "in case of", "troubleshooting"),
    "comparison": ("compare", "comparison", "difference between", "versus", " vs ", "which is better", "contrast"),
    "summary": ("summarize", "summarise", "summary", "overview", "key points", "main points", "tl;dr"),
    # "How many/how much" are common document questions (chapter counts, dates,
    # prices), not arithmetic expressions. Only explicit computation cues route
    # here; bare quantities continue through retrieval as factual questions.
    "calculation": ("calculate", "calculation", "compute", "average", "sum of", "multiply", "divide", "subtract"),
    "explanation": ("why", "how does", "how do", "how to", "how are", "how is", "how can", "explain", "reason", "mechanism", "step by step", "step-by-step", "steps to", "procedure", "interact", "connected", "relationship"),
    "followup_phrases": ("what about", "and what about", "how about", "what then", "why is that", "how so"),
    "followup_pronouns": ("it", "they", "them", "that"),
}


SOURCE_MODE_GENERAL = "general_knowledge"
SOURCE_MODE_SINGLE = "single_document"
SOURCE_MODE_MULTI = "multi_document"
SOURCE_MODE_MIXED = "mixed_document_and_general"

_DOC_FILENAME_RE = re.compile(
    r"\b[A-Za-z0-9_.-]+\.(?:pdf|docx?|txt|md|xlsx?|xlsm|pptx?|csv|html?|xml|json|ya?ml|rtf|odt|eml)\b",
    re.I,
)
_DOC_LOCATOR_RE = re.compile(
    r"\b(?:page|chapter|section|clause|table|figure|appendix|row|column|slide|sheet)\s+[A-Za-z0-9IVX]+\b",
    re.I,
)
_DOC_DEICTIC_SINGULAR_RE = re.compile(
    r"\b(?:this|that)\s+(?:uploaded\s+)?(?:document|file|pdf|report|paper|manual|handbook|contract|agreement|spreadsheet|presentation|article|book)\b",
    re.I,
)
_DOC_EXPLICIT_NOUN_RE = re.compile(
    r"\b(?:the\s+uploaded\s+\w+|uploaded\s+(?:documents?|files?|pdfs?|reports?)|attached\s+(?:document|file|pdf)|in\s+(?:the|this|that)\s+(?:document|file|pdf|report|paper|manual|contract|text|passage|source)|based\s+on\s+the\s+(?:document|file|pdf|report|text)|according\s+to\s+the\s+(?:document|file|pdf|report|paper|manual|contract|text|source)|summarize\s+(?:the|this)\s+(?:document|file|pdf|report|paper|manual|contract)|what\s+does\s+(?:the|this)\s+(?:document|file|pdf|report|paper|manual|contract)\s+say)\b",
    re.I,
)
_MULTI_DOC_CUE_RE = re.compile(
    r"\b(?:across\s+(?:all\s+|the\s+)?documents?|all\s+(?:uploaded\s+)?(?:documents?|files?|reports?)|both\s+(?:documents?|files?|reports?|papers?)|compare\s+(?:these|the|all)\s+(?:documents?|files?|reports?)|every\s+document|between\s+the\s+(?:two\s+)?(?:documents?|files?|reports?))\b",
    re.I,
)
_MIXED_GENERAL_CUE_RE = re.compile(
    r"(?:\b(?:compar(?:e|es|ed|ing)|contrast(?:s|ed|ing)?|relat(?:e|es|ed)|differ(?:s|ed)?|how\s+does\s+(?:it|this|that)\s+compare)\b.{0,120}\b(?:modern|industry\s+standard|best\s+practices?|general\s+knowledge|state\s+of\s+the\s+art|current\s+practices?|conventional|traditional|broader|standard\s+\w*\s*practices?|today'?s)\b)"
    r"|(?:\b(?:combin(?:e|es|ed|ing)|along\s+with|plus|supplement\s+with)\b.{0,60}\b(?:general\s+knowledge|outside\s+knowledge|background\s+knowledge|broader\s+context)\b)",
    re.I,
)
_GENERAL_KNOWLEDGE_STOP = frozenset({
    "what", "where", "when", "who", "whom", "whose", "which", "how", "why",
    "explain", "define", "describe", "tell", "give", "compare", "contrast",
    "difference", "between", "does", "did", "do", "is", "was", "are", "were",
    "can", "could", "would", "should", "will", "the", "and", "for", "with",
    "from", "that", "this", "about", "into", "your", "there", "their", "have",
})

# High-frequency everyday English words that often occur incidentally inside uploaded
# documents and must not trigger document retrieval alone in automatic mode.
_COMMON_GENERAL_WORDS = frozenset({
    "area", "areas", "background", "base", "basic", "basis", "benefit", "benefits",
    "broad", "capital", "case", "cases", "cause", "causes", "change", "changes",
    "city", "cities", "clear", "common", "company", "concept", "condition", "conditions",
    "context", "control", "cost", "costs", "country", "countries", "current",
    "data", "detail", "details", "development", "different", "earth", "economic",
    "economics", "effect", "effects", "energy", "example", "examples", "explain",
    "factor", "factors", "feature", "features", "flow", "form", "forms", "future",
    "general", "global", "group", "groups", "growth", "health", "heat", "high",
    "history", "human", "impact", "important", "include", "includes", "including",
    "increase", "industry", "inflation", "information", "issue", "issues", "large",
    "level", "levels", "life", "light", "line", "lines", "list", "local", "long",
    "main", "major", "make", "makes", "making", "market", "markets", "means",
    "method", "methods", "modern", "month", "months", "name", "natural", "nature",
    "need", "number", "numbers", "object", "open", "order", "part", "parts",
    "people", "period", "physics", "place", "plan", "plans", "point", "points",
    "policy", "power", "powers", "practice", "practices", "price", "prices",
    "principle", "principles", "problem", "problems", "process", "processes",
    "product", "products", "provide", "purpose", "question", "rate", "rates",
    "real", "reason", "reasons", "related", "relationship", "result", "results",
    "risk", "risks", "role", "science", "service", "services", "short", "show",
    "shows", "simple", "size", "small", "social", "solar", "source", "sources",
    "standard", "state", "states", "step", "steps", "structure", "study",
    "support", "system", "systems", "term", "terms", "theory", "thing", "things",
    "time", "times", "total", "type", "types", "understand", "used", "using",
    "value", "values", "water", "ways", "work", "works", "world", "year", "years",
})

_AMBIGUOUS_COMPARE_GENERAL_RE = re.compile(
    r"^\s*(?:please\s+)?(?:compare|contrast|what(?:'s| is) the difference between)\s+"
    r"(?:the\s+)?(?:two|both|these|those)\s+"
    r"(?:(?:annual|financial|quarterly|technical|uploaded|latest|recent|fiscal)\s+)?"
    r"(?:models?|versions?|options?|plans?|reports?|documents?|files?|sections?|approaches?|products?|systems?|configs?|configurations?)\b",
    re.I,
)


def classify_source_mode(
    question: str,
    *,
    scope_mode: str = "collection",
    selected_document_ids: list[str] | tuple[str, ...] | None = None,
    indexed_documents: list[dict] | None = None,
    named_document_ids: list[str] | tuple[str, ...] | None = None,
    history: list[dict] | None = None,
    history_document_ids: list[str] | tuple[str, ...] | None = None,
    vocabulary: list[str] | set[str] | None = None,
    lexical_stats: tuple[int, dict[str, int]] | None = None,
    is_followup_question: bool | None = None,
) -> dict:
    """Route a request across general_knowledge, single_document, multi_document, or mixed_document_and_general.

    Question intent (e.g. comparison, summary, factual) is kept separate from source mode.
    Explicit user scope locks ('general', 'selected', 'single', 'compare') always take priority.
    """
    raw = (question or "").strip()
    low = raw.lower()
    scope_norm = (scope_mode or "collection").strip().lower()
    selected_ids = [str(d) for d in (selected_document_ids or []) if d]
    indexed_docs = list(indexed_documents or [])
    indexed_ids = [str(d.get("document_id")) for d in indexed_docs if d.get("document_id")]
    named_ids = [str(d) for d in (named_document_ids or []) if d and (not indexed_ids or str(d) in indexed_ids)]
    hist_doc_ids = [str(d) for d in (history_document_ids or []) if d and (not indexed_ids or str(d) in indexed_ids)]

    last_assistant_mode = None
    if isinstance(history, list):
        for item in reversed(history):
            if isinstance(item, dict) and item.get("role") == "assistant" and item.get("source_mode"):
                last_assistant_mode = str(item["source_mode"])
                break

    # 1. Explicit user scope overrides automatic routing
    if scope_norm in ("general", "general_knowledge", "universal", "chat"):
        return {
            "source_mode": SOURCE_MODE_GENERAL,
            "document_only": False,
            "explicit_user_scope": True,
            "requires_retrieval": False,
            "target_document_ids": [],
            "ambiguous": False,
            "clarification_question": None,
            "reason": "explicit_general_scope",
        }

    if scope_norm in ("selected", "single", "single_document", "single-document"):
        targets = selected_ids or (named_ids[:1] if len(named_ids) == 1 else [])
        mode = SOURCE_MODE_MULTI if len(targets) >= 2 else SOURCE_MODE_SINGLE
        return {
            "source_mode": mode,
            "document_only": True,
            "explicit_user_scope": True,
            "requires_retrieval": True,
            "target_document_ids": targets,
            "ambiguous": False,
            "clarification_question": None,
            "reason": "explicit_selected_scope",
        }

    if scope_norm in ("compare", "comparison", "compare_selected"):
        return {
            "source_mode": SOURCE_MODE_MULTI,
            "document_only": True,
            "explicit_user_scope": True,
            "requires_retrieval": True,
            "target_document_ids": selected_ids,
            "ambiguous": False,
            "clarification_question": None,
            "reason": "explicit_compare_scope",
        }

    has_filename = bool(_DOC_FILENAME_RE.search(raw))
    has_locator = bool(_DOC_LOCATOR_RE.search(raw))
    has_deictic_singular = bool(_DOC_DEICTIC_SINGULAR_RE.search(raw))
    has_explicit_doc_noun = bool(_DOC_EXPLICIT_NOUN_RE.search(raw))
    has_multi_cue = bool(_MULTI_DOC_CUE_RE.search(raw))
    is_mixed_cue = bool(_MIXED_GENERAL_CUE_RE.search(raw))
    is_followup = bool(is_followup_question) or _is_elliptical_followup(low)
    has_ambig_compare = bool(len(indexed_docs) >= 2 and _AMBIGUOUS_COMPARE_GENERAL_RE.match(raw))
    has_doc_signal = bool(named_ids or has_filename or has_locator or has_deictic_singular or has_explicit_doc_noun or has_multi_cue or has_ambig_compare)

    # 2. Ambiguous singular document reference check when >= 2 indexed docs exist without explicit name/history anchor
    ambiguous_singular = (
        len(indexed_docs) >= 2
        and not named_ids
        and not has_multi_cue
        and len(hist_doc_ids) != 1
        and (
            has_deictic_singular
            or (scope_norm == "auto" and has_explicit_doc_noun and not re.search(r"\b(?:all|both|every|documents|files)\b", low))
        )
    )
    if ambiguous_singular:
        names = [str(d.get("filename") or d.get("document_id")) for d in indexed_docs[:4]]
        options_str = ", ".join(names) + (f", and {len(indexed_docs) - 4} more" if len(indexed_docs) > 4 else "")
        return {
            "source_mode": SOURCE_MODE_SINGLE,
            "document_only": scope_norm != "auto",
            "explicit_user_scope": False,
            "requires_retrieval": False,
            "target_document_ids": [],
            "ambiguous": True,
            "clarification_question": (
                f"Your question refers to a specific document, and you have {len(indexed_docs)} documents indexed "
                f"({options_str}). Which document should I check?"
            ),
            "reason": "ambiguous_document_reference",
        }

    # Resolve implied single document from follow-up conversation context if unambiguous
    effective_named = list(named_ids)
    if not effective_named and is_followup and len(hist_doc_ids) == 1 and not has_multi_cue:
        effective_named = [hist_doc_ids[0]]

    # 3. Empty corpus handling
    if not indexed_docs:
        if has_doc_signal:
            return {
                "source_mode": SOURCE_MODE_SINGLE,
                "document_only": True,
                "explicit_user_scope": False,
                "requires_retrieval": True,
                "target_document_ids": [],
                "ambiguous": False,
                "clarification_question": None,
                "reason": "document_requested_none_indexed",
            }
        if scope_norm in ("auto", "collection"):
            return {
                "source_mode": SOURCE_MODE_GENERAL,
                "document_only": False,
                "explicit_user_scope": False,
                "requires_retrieval": False,
                "target_document_ids": [],
                "ambiguous": False,
                "clarification_question": None,
                "reason": "no_documents_general_fallback",
            }

    # 4. Mixed document + general knowledge (never allowed if explicit document_only)
    if is_mixed_cue and (has_doc_signal or len(indexed_docs) == 1 or len(hist_doc_ids) >= 1):
        targets = effective_named if effective_named else (indexed_ids[:1] if len(indexed_ids) == 1 else [])
        return {
            "source_mode": SOURCE_MODE_MIXED,
            "document_only": False,
            "explicit_user_scope": False,
            "requires_retrieval": True,
            "target_document_ids": targets,
            "ambiguous": False,
            "clarification_question": None,
            "reason": "mixed_document_and_general_cue",
        }

    # 5. Multi-document vs single-document
    if len(effective_named) >= 2 or (has_multi_cue and len(indexed_docs) >= 2):
        targets = effective_named if len(effective_named) >= 2 else indexed_ids
        return {
            "source_mode": SOURCE_MODE_MULTI,
            "document_only": scope_norm != "auto",
            "explicit_user_scope": False,
            "requires_retrieval": True,
            "target_document_ids": targets,
            "ambiguous": False,
            "clarification_question": None,
            "reason": "multi_document_targets",
        }

    if len(effective_named) == 1:
        return {
            "source_mode": SOURCE_MODE_SINGLE,
            "document_only": scope_norm != "auto",
            "explicit_user_scope": False,
            "requires_retrieval": True,
            "target_document_ids": effective_named,
            "ambiguous": False,
            "clarification_question": None,
            "reason": "named_single_document",
        }

    # 6. Automatic mode: distinguish general knowledge from collection retrieval using distinctive corpus terms + history
    if scope_norm == "auto":
        if is_followup and last_assistant_mode == SOURCE_MODE_GENERAL and not has_doc_signal:
            return {
                "source_mode": SOURCE_MODE_GENERAL,
                "document_only": False,
                "explicit_user_scope": False,
                "requires_retrieval": False,
                "target_document_ids": [],
                "ambiguous": False,
                "clarification_question": None,
                "reason": "followup_general_history",
            }
        if not has_doc_signal:
            q_terms = {
                t for t in re.findall(r"[a-z]{4,}", low)
                if t not in _GENERAL_KNOWLEDGE_STOP
            }
            distinctive_q = {t for t in q_terms if t not in _COMMON_GENERAL_WORDS}

            # Match against distinctive document title/alias tokens first
            title_tokens: set[str] = set()
            for d in indexed_docs:
                fn = str(d.get("filename") or "").lower()
                stem = fn.rsplit(".", 1)[0]
                for tok in re.findall(r"[a-z]{4,}", stem.replace("-", " ").replace("_", " ")):
                    if tok not in _GENERAL_KNOWLEDGE_STOP and tok not in _COMMON_GENERAL_WORDS:
                        title_tokens.add(tok)
                for al in ((d.get("source_metadata") or {}).get("document_aliases") or {}).get("aliases") or []:
                    for tok in re.findall(r"[a-z]{4,}", str(al).lower()):
                        if tok not in _GENERAL_KNOWLEDGE_STOP and tok not in _COMMON_GENERAL_WORDS:
                            title_tokens.add(tok)

            has_title_hit = bool(distinctive_q & title_tokens)
            vocab_set = {str(v).lower() for v in (vocabulary or ())} if vocabulary is not None else None
            distinctive_hits: set[str] = set()
            if vocab_set is not None and distinctive_q:
                raw_hits = distinctive_q & vocab_set
                if lexical_stats and lexical_stats[0] >= 8 and lexical_stats[1]:
                    total_chunks, df_map = lexical_stats
                    distinctive_hits = {
                        t for t in raw_hits
                        if 0 < df_map.get(t, 0) <= max(2, int(total_chunks * 0.35))
                    }
                else:
                    distinctive_hits = raw_hits

            has_distinctive_overlap = bool(
                has_title_hit
                or (
                    len(distinctive_hits) >= 2
                    and len(distinctive_hits) >= max(2, int(len(distinctive_q) * 0.75 + 0.5))
                )
                or (len(distinctive_q) == 1 and len(distinctive_hits) == 1)
            )
            if not has_distinctive_overlap and not is_followup:
                return {
                    "source_mode": SOURCE_MODE_GENERAL,
                    "document_only": False,
                    "explicit_user_scope": False,
                    "requires_retrieval": False,
                    "target_document_ids": [],
                    "ambiguous": False,
                    "clarification_question": None,
                    "reason": "no_distinctive_corpus_overlap",
                }

    # 7. Default grounded document routing (collection or auto-matched corpus query)
    q_intent = classify_question(raw)
    if len(indexed_ids) == 1:
        mode = SOURCE_MODE_SINGLE
        targets = indexed_ids
    elif q_intent == "comparison" or has_multi_cue:
        mode = SOURCE_MODE_MULTI
        targets = indexed_ids
    else:
        mode = SOURCE_MODE_MULTI if len(indexed_ids) >= 2 else SOURCE_MODE_SINGLE
        targets = indexed_ids
    return {
        "source_mode": mode,
        "document_only": scope_norm != "auto",
        "explicit_user_scope": False,
        "requires_retrieval": True,
        "target_document_ids": targets,
        "ambiguous": False,
        "clarification_question": None,
        "reason": "collection_or_corpus_matched",
    }


def _contains_term(text: str, term: str) -> bool:
    needle = (term or "").strip()
    if not needle:
        return False
    return bool(re.search(r"\b" + re.escape(needle) + r"\b", text))


def _is_elliptical_followup(text: str) -> bool:
    if any(_contains_term(text, phrase) for phrase in INTENT_TERMS["followup_phrases"]):
        return True
    words = text.split()
    if len(words) <= 7 and any(_contains_term(text, p) for p in INTENT_TERMS["followup_pronouns"]):
        if not re.match(r"^(?:who|what|when|where|which)\s+[a-z0-9-]+\s+[a-z0-9-]+", text):
            return True
    return False


def classify_question(question: str) -> str:
    text = (question or "").strip().lower()
    if not text:
        return "factual"

    # Explicit explanation / disambiguation questions ("why is 9% charged...",
    # "was it 70% or 74%?") cite percentages as context, not arithmetic tasks.
    is_why_or_choice = bool(
        re.match(r"^\s*(?:why|explain|how\s+does|how\s+do)\b", text)
        or (re.search(r"\b(?:or|versus|vs\.?)\b", text) and not re.search(r"\b(?:calculate|compute|sum|difference|multiply|divide|subtract|average)\b", text))
    )

    # Calculation check: explicit arithmetic or 'X% of Y', excluding explanatory/disambiguation questions
    if not is_why_or_choice and (
        re.search(r"\b\d+(?:\.\d+)?\s*%\s+of\s+", text)
        or (
            re.search(r"\b\d+\s*%\b", text)
            and re.search(r"\b(?:calculate|compute|sum|total|add|plus|minus|difference|percent(?:age)?)\b", text)
        )
    ):
        return "calculation"

    # Comparison check: explicit terms or 'each' across multiple entities
    if any(_contains_term(text, term) for term in INTENT_TERMS["comparison"]):
        return "comparison"
    if re.search(r"\beach\b", text) and (" and " in text or " or " in text):
        return "comparison"

    # Calculation terms (without bare 'how many/much' factual count questions),
    # while comparative delta prompts ('how much lower/higher/more/less...') do need arithmetic.
    if re.search(r"\bhow\s+(?:much|many)\s+(?:lower|higher|more|less|greater|smaller|larger|fewer)\b", text):
        return "calculation"
    # Explicit percentage/share arithmetic only when computation is requested (never "what percentage of X was reported...")
    if not is_why_or_choice and re.search(r"\bpercent(?:age)?\b", text):
        if re.search(r"\b(?:calculate|compute|determine|ratio|what\s+percentage\s+is\s+\d|increase|decrease|growth|change|margin)\b", text) and not re.match(r"^\s*(?:according\s+to\b[^,]{0,60},\s*)?what\s+percent(?:age)?\s+of\b", text):
            return "calculation"
    if not is_why_or_choice and not re.match(r"^\s*how\s+(?:many|much)\b", text):
        if any(_contains_term(text, term) for term in INTENT_TERMS["calculation"]):
            return "calculation"

    # Scenario / conditional check (runs after explicit arithmetic delta checks)
    if any(_contains_term(text, term) for term in INTENT_TERMS["scenario"]) or re.match(r"^\s*if\b", text):
        return "scenario"

    # Summary
    if any(_contains_term(text, term) for term in INTENT_TERMS["summary"]):
        return "summary"

    # Followup: match whole phrases/pronouns, never substrings like "it" inside "connectivity"
    if _is_elliptical_followup(text):
        return "followup"

    # Explanation
    if any(_contains_term(text, term) for term in INTENT_TERMS["explanation"]):
        return "explanation"

    return "factual"


def query_variants(question: str) -> list[str]:
    """Return token- and entity-grounded retrieval variants without inventing facts."""
    raw = (question or "").strip()
    if not raw:
        return []
    variants = [raw]
    low = raw.lower()

    # 1. Definition variant: 'What is X?', 'Define X', or 'What does X mean?' -> 'X definition meaning'
    def_match = re.match(
        r"^\s*(?:(?:what\s+(?:is|are)|define)\s+(?:an?\s+|the\s+)?([a-zA-Z0-9_\s-]+?)|what\s+(?:does|do)\s+([a-zA-Z0-9_\s-]+?)\s+mean)\s*\??\s*$",
        raw,
        re.I,
    )
    if def_match:
        term = (def_match.group(1) or def_match.group(2) or "").strip()
        if term and len(term.split()) <= 3 and not re.search(r"\b\d+\s*%", term):
            variants.append(f"{term} definition meaning")

    # 2. 'What does the [document/policy/...] say about X?' -> 'X'
    about_match = re.search(
        r"\b(?:what\s+does\s+(?:the\s+)?(?:document|policy|records?|text|file)\s+say\s+about|say\s+about)\s+([^?]+)",
        low,
    )
    if about_match:
        target = about_match.group(1).strip()
        if target and target not in variants:
            variants.append(target)

    # 3. Generic form / narrative-structure synonym expansion
    if "record" in low and ("narrative" in low or "make up" in low or "account" in low):
        v = f"{raw.rstrip('?')} documents accounts entries"
        if v not in variants:
            variants.append(v)

    # 4. Generic organization / group synonym expansion
    if ("club" in low or "alliance" in low or "society" in low) and any(
        w in low for w in ("found", "form", "establish", "creat", "group", "describ")
    ):
        v = f"{raw.rstrip('?')} association organization group"
        if v not in variants:
            variants.append(v)

    # 5. Morphological -ors -> -ion fallback (e.g. 'competitors' -> 'competition')
    if re.search(r"\bcompetitors?\b", low):
        v = re.sub(r"\bcompetitors?\b", "competition competitive", low)
        if v not in variants:
            variants.append(v)

    # 6. Birthplace queries often use phrasing 'was born in <City>' without 'city'
    born_m = re.search(r"\b(?:which|what)\s+(?:city|town|place)\s+was\s+([A-Za-z][A-Za-z\s.'-]{2,40}?)\s+born\b", raw, re.I)
    if born_m:
        v = f"{born_m.group(1).strip()} was born in"
        if v.lower() not in {x.lower() for x in variants}:
            variants.append(v)

    # 7. Generic token fallback if space permits (< 3 variants)
    if len(variants) < 3:
        stop = {
            "what", "where", "when", "who", "whom", "whose", "which", "how", "why",
            "does", "did", "do", "the", "about", "say", "is", "was", "are", "were",
            "been", "being", "have", "has", "had", "a", "an", "and", "or", "to",
            "in", "on", "at", "by", "for", "with", "from", "into", "near", "upon",
            "under", "over", "between", "through", "after", "before",
        }
        tokens = [w for w in re.findall(r"[a-zA-Z0-9_-]+", low) if w not in stop and len(w) > 2]
        compact = " ".join(tokens[:12])
        if compact and compact not in variants and compact.lower() != low:
            variants.append(compact)

    seen = set()
    out = []
    for v in variants:
        v_clean = v.strip()
        if v_clean and v_clean.lower() not in seen:
            seen.add(v_clean.lower())
            out.append(v_clean)
        if len(out) >= 3:
            break
    return out

def task_guidance(intent: str) -> str:
    return {
        "scenario": ("Use a structured scenario analysis: list documented rules with citations; list assumptions supplied by the user; "
                     "apply only rules that actually cover the scenario; identify missing conditions, exceptions, and missing rules; "
                     "state the conclusion and its limits. Do not invent a policy or infer permission from silence. "
                     "If the documents do not cover this scenario, state that clearly."),
        "comparison": ("Compare each requested item using the same criteria. Answer every requested item separately. "
                       "Cite evidence for each side, and bind each claim only to the named entity that its own "
                       "passage supports; never transfer a relation from one person or document to another. "
                       "Explicitly mark criteria with missing evidence. If items are missing from documents, do not invent details."),
        "summary": "Synthesize the important points from all relevant evidence, grouped by theme. Preserve exceptions and cite sources. If no relevant info exists, state that clearly.",
        "calculation": "Prefer deterministic calculation when the question contains a directly evaluable expression. Otherwise identify inputs, formula, units, and assumptions; do not invent missing inputs.",
        "explanation": "Explain only mechanisms and reasons supported by evidence. Label inferences and distinguish them from explicit statements. If the evidence is insufficient to explain, say so.",
        "followup": "Resolve the short follow-up from the supplied conversation context, then answer only from retrieved document evidence. If the evidence doesn't answer it, abstain.",
        "factual": "Answer directly and completely using only the evidence, keeping the evidence's original meaning. "
                   "When the evidence is incomplete for part of the question, say exactly which part is missing. "
                   "Never invent information and never use outside knowledge.",
    }.get(intent, "Answer directly using only the evidence. If not found, say so.")


def _is_morphological_variant(word: str, candidate: str) -> bool:
    """Return True when ``word`` and ``candidate`` differ only by a common inflectional suffix."""
    if not word or not candidate or word == candidate:
        return False
    a, b = (word, candidate) if len(word) <= len(candidate) else (candidate, word)
    if b.startswith(a):
        suffix = b[len(a):]
        # Words ending in "s" form plurals with "-es", not "-s"; a trailing
        # doubled "s" (e.g. "proces" -> "process") is a spelling typo.
        if suffix == "s" and a.endswith("s"):
            return False
        if suffix in ("s", "es", "d", "ed", "ing", "er", "ers", "ly"):
            return True
    # Consonant/e-drop pairs like "analyze"/"analyzed" or "compare"/"comparing"
    if len(a) >= 4 and a.endswith("e") and b.startswith(a[:-1]):
        suffix = b[len(a) - 1:]
        if suffix in ("ed", "ing", "er", "ers", "s"):
            return True
    if len(a) >= 4 and a.endswith("y") and b == a[:-1] + "ies":
        return True
    return False


def correct_query_from_vocabulary(
    question: str,
    vocabulary: list[str],
    cutoff: float = 0.86,
    priority_terms: set[str] | list[str] | None = None,
) -> str:
    """Correct multiple likely typos using terms in the local document index.

    This creates an *additional retrieval query*; callers must also search the
    original question. To avoid corrupting names and identifiers, only alphabetic
    words are eligible; capitalised words need a stricter match and keep their
    capitalisation. Ambiguous fuzzy matches are left unchanged.
    """
    if not isinstance(question, str) or not question or not vocabulary:
        return question
    vocab = {term.lower() for term in vocabulary
             if isinstance(term, str) and term.isalpha() and len(term) >= 3}
    if not vocab:
        return question
    stop = {
        "what", "when", "where", "which", "who", "whom", "whose", "does", "do", "did",
        "have", "has", "had", "with", "from", "that", "this", "there", "their", "about",
        "would", "could", "should", "document", "documents", "please", "tell", "show",
        "your", "you", "into", "than", "then", "them", "they", "were", "will", "shall",
        "must", "can", "may", "might", "not", "and", "the", "for", "are", "was", "but",
        "all", "any", "how", "why", "who", "its", "our", "out", "use", "used", "using",
        "now", "way", "day", "see", "get", "set", "run", "own", "new", "old", "big",
        "top", "end", "yes", "too", "off", "per", "via", "non", "few", "lot", "far",
        "due", "put", "let", "got", "say", "ask", "try", "yet", "nor", "one", "two", "add",
    }
    vocab3 = [v for v in vocab if len(v) == 3 and v not in stop]
    prio3 = {str(t).lower() for t in (priority_terms or ()) if isinstance(t, str) and len(t) == 3}

    def replace(match):
        token = match.group(0)
        low = token.lower()
        # Never fuzz identifiers, numbers, or short/common words. Keep
        # punctuation and original token boundaries.
        if (len(low) < 3 or not token.isalpha()
                or low in stop or low in vocab):
            return token
        capitalised = token[0].isupper() and not token.isupper()
        # Unique 1-char edit for 3-letter OOV acronyms (e.g. "cdd" -> "ccd"); never guess if 2+ match.
        if len(low) == 3:
            one_char_hits = [v for v in vocab3 if sum(a != b for a, b in zip(low, v)) == 1]
            if len(one_char_hits) > 1 and prio3:
                prio_hits = [v for v in one_char_hits if v in prio3]
                if len(prio_hits) == 1:
                    one_char_hits = prio_hits
            if len(one_char_hits) == 1:
                hit = one_char_hits[0]
                return hit.upper() if token.isupper() else (hit.capitalize() if capitalised else hit)
            return token
        # Short 4-letter OOV tokens (e.g. misspelled acronyms like "xder" -> "xdr")
        # allow a single-char edit against 3-4 letter vocabulary terms.
        if len(low) == 4:
            short_vocab = {v for v in vocab if 3 <= len(v) <= 5}
            matches = get_close_matches(low, short_vocab, n=2, cutoff=0.75)
            if not matches or abs(len(low) - len(matches[0])) > 1:
                return token
            if len(matches) > 1 and matches[1] not in matches[0]:
                from difflib import SequenceMatcher
                if SequenceMatcher(None, low, matches[0]).ratio() - SequenceMatcher(None, low, matches[1]).ratio() < 0.04:
                    return token
            return matches[0].capitalize() if capitalised else matches[0]
        # Capitalised tokens are usually proper nouns. Correct them too, allowing
        # 2-char omissions/transpositions on longer words (>= 6 chars).
        capitalised = token[0].isupper() and not token.isupper()
        threshold = max(cutoff - 0.06, 0.78) if (capitalised and len(low) >= 6) else (max(cutoff, 0.84) if capitalised else cutoff)
        matches = get_close_matches(low, vocab, n=2, cutoff=threshold)
        if not matches:
            return token
        candidate = matches[0]
        # Never turn a word into a significantly shorter/longer token
        # (e.g. "topics" -> "tics" where length diff is 2 on a 6-letter word).
        max_allowed_len_diff = 2 if len(low) >= 5 else 1
        if abs(len(low) - len(candidate)) > max_allowed_len_diff:
            return token
        # Never treat a valid morphological variant (e.g. compare/compared,
        # explain/explained, describe/described, analyze/analyzed) as a typo.
        if _is_morphological_variant(low, candidate):
            return token
        # If the two best candidates are too close in spelling distance, avoid a
        # speculative replacement. This is deliberately conservative. A shorter
        # candidate that is contained in the best match is the same word stem
        # (e.g. "hunt" vs "hunter" for "huntr"), not a competing correction, so
        # it must not veto an otherwise confident fix.
        if len(matches) > 1:
            from difflib import SequenceMatcher
            if matches[1] not in matches[0]:
                best = SequenceMatcher(None, low, matches[0]).ratio()
                runner_up = SequenceMatcher(None, low, matches[1]).ratio()
                if best - runner_up < 0.04:
                    return token
        return matches[0].capitalize() if capitalised else matches[0]

    return re.sub(r"\b[\w]+\b", replace, question)
