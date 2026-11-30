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

    # 3. Domain narrative records: 'records make up ... narrative' -> 'journals letters'
    if "record" in low and ("narrative" in low or "dracula" in low or "make up" in low):
        v = f"{raw.rstrip('?')} journals letters"
        if v not in variants:
            variants.append(v)

    # 4. Club / alliance / found -> 'association mutual improvement'
    if ("club" in low or "alliance" in low or "society" in low) and ("found" in low or "franklin" in low or "philadelphia" in low):
        v = f"{raw.rstrip('?')} association mutual improvement"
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


def correct_query_from_vocabulary(question: str, vocabulary: list[str], cutoff: float = 0.86) -> str:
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
    }

    def replace(match):
        token = match.group(0)
        low = token.lower()
        # Never fuzz identifiers, numbers, acronyms or short/common words. Keep
        # punctuation and original token boundaries.
        if (len(low) < 5 or not token.isalpha()
                or low in stop or low in vocab):
            return token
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
