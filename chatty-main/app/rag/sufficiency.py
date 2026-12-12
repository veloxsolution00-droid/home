"""Deterministic, measurable evidence sufficiency (evidence concept D).

The pipeline keeps four evidence concepts separate:

* citation integrity   -> :mod:`app.rag.citations`
* claim-level support  -> :mod:`app.rag.verification`
* completeness         -> :mod:`app.reasoning.answer_planner`
* sufficiency          -> this module

:func:`assess_evidence_sufficiency` answers one pre-generation question: *is the
retrieved evidence strong enough to attempt an answer at all, and how much
qualification does the answer need?*  It is deterministic and model-free, so it
runs on every question inside the fixed 8 GB / CPU / single-concurrency budget
and never adds a generation call.  It returns exactly one state:

``sufficient``
    the evidence covers the question; answer normally.
``partially_sufficient``
    the evidence covers only part of the question; answer the supported part and
    state what is not established.
``insufficient``
    the asked subject is essentially absent from the evidence; abstain before
    generation instead of letting the model guess.
``contradictory``
    usable evidence disagrees; resolve or qualify it.
``irrelevant``
    nothing usable was retrieved; abstain before generation.

Four signals are combined, per the phase plan: maximum hybrid similarity,
salient-entity (anchor) presence, term/requirement coverage and contradiction
detection.  No single signal is decisive on its own.  An unanswerable question
often retrieves topically coherent passages, so a high similarity score alone
cannot license an answer; and a question whose wording differs from the document
(a plural, a past tense) must not be judged absent merely because the surface
form differs, so term matching is stem-aware.
"""
from __future__ import annotations

import re

from app.reasoning.conflict_resolver import inspect_conflicts
from app.retrieval.evidence_selector import (
    _MULTI_DOCUMENT,
    _terms,
    acronym_supported,
    matching_acronym_tokens,
    question_acronyms,
)

# Deterministic thresholds. They are module constants rather than environment
# flags so the behaviour is identical in every deployment and reproducible
# offline from the frozen evaluation results.
_RELEVANCE_FLOOR = 0.32        # below this a hit is not treated as related
_INSUFFICIENT_COVERAGE = 0.20  # the question's content terms are essentially absent
_WEAK_COVERAGE = 0.40          # partial coverage only counts when relevance is weak too
_WEAK_SIMILARITY = 0.45
_PARTIAL_COVERAGE = 0.55       # uncovered asks above this need qualification
_ANCHOR_FLOOR = 0.50           # missing salient anchors need qualification

SUFFICIENT = "sufficient"
PARTIALLY_SUFFICIENT = "partially_sufficient"
INSUFFICIENT = "insufficient"
CONTRADICTORY = "contradictory"
IRRELEVANT = "irrelevant"

# Interrogatives, request verbs and generic scaffolding are not the subject of a
# question. They are removed from the question before coverage is measured, so
# "why" or "many" never has to appear in the evidence, and a capitalised word
# only counts as a salient anchor when it is not one of these.
_GATE_STOP = frozenset({
    "about", "according", "again", "also", "among", "answer", "any", "because",
    "been", "before", "being", "between", "book", "books", "both", "came",
    "cannot", "chapter", "chapters", "could", "describe", "did", "does",
    "doing", "done", "during", "each", "either", "else", "explain", "first",
    "from", "give", "given", "gives", "into", "its", "just", "kind", "kinds",
    "many", "mention", "might", "more", "most", "much", "must", "need",
    "needs", "neither", "next", "once", "only", "other", "others", "please",
    "provide", "rather", "really", "said", "same", "say", "says", "second",
    "shall", "should", "since", "some", "state", "stated", "states", "still",
    "such", "summary", "summarise", "summarize", "tell", "than", "that",
    "their", "them", "then", "there", "these", "they", "thing", "things",
    "third", "this", "those", "though", "thus", "very", "want", "wants",
    "well", "were", "what", "when", "where", "whether", "which", "while",
    "who", "whom", "whose", "why", "will", "with", "within", "without",
    "would", "your",
    # Question scaffolding, comparison keywords, and document-meta words
    "collection", "collections", "document", "documents", "file", "files",
    "page", "pages", "report", "reports", "discuss", "discusses", "discussed",
    "discussing", "discussion", "versus", "vs", "compare", "compares",
    "compared", "comparing", "comparison", "contrast", "contrasts",
    "difference", "differences", "differ", "differs", "identify", "identifies",
    "list", "listed", "listing", "name", "named", "show", "shows", "shown",
    "find", "finds", "found",
    "focus", "focused", "focuses", "main", "mainly", "primary", "primarily",
    "central", "overall", "topic", "topics", "theme", "themes", "purpose",
    "purposes", "overview", "highlights", "highlight", "takeaway", "takeaways",
})

_SPLIT_TERMS = re.compile(r"[A-Za-z][A-Za-z0-9'\-]*")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _stem(token: str) -> str:
    """Light, deterministic suffix normalisation for term matching.

    It only ever makes two surface forms of the same word compare equal (plural,
    past tense, gerund, trailing ``e``); it never merges unrelated words.
    """
    token = token.casefold()
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def _normalise_token(token: str) -> str:
    token = token.strip().strip("'\"\u201c\u201d\u2018\u2019().,;:!?").casefold()
    if token.endswith("'s") or token.endswith("\u2019s"):
        token = token[:-2]
    return token


def _content_terms(question: str) -> set[str]:
    """The question's subject terms: content words, stemming-normalised (excluding filenames/page locators)."""
    scrubbed = re.sub(
        r"\b[A-Za-z0-9_.-]+\.(?:pdf|docx?|txt|csv|xlsx?|pptx?|md|html?|rtf)\b",
        " ",
        question or "",
        flags=re.I,
    )
    scrubbed = re.sub(r"\bpage\s+\d+(?:\s*[-–]\s*\d+)?\b", " ", scrubbed, flags=re.I)
    return {_stem(term) for term in _terms(scrubbed) if term not in _GATE_STOP}


def _salient_anchors(text: str) -> set[str]:
    """Proper nouns, numbers and quoted terms that anchor a question."""
    anchors: set[str] = set()
    # Strip filenames (e.g. report_2025.pdf) and explicit "page N" labels before collecting numeric anchors
    scrubbed = re.sub(r"\b[A-Za-z0-9_-]+\.(?:pdf|docx?|txt|csv|xlsx?|pptx?|rtf)\b", " ", text or "", flags=re.I)
    scrubbed_nums = re.sub(r"\bpage\s+\d+(?:\s*[-–]\s*\d+)?\b", " ", scrubbed, flags=re.I)
    for match in re.findall(r"\b[A-Z][A-Za-z'\u2019\-]{2,}(?:\s+[A-Z][A-Za-z'\u2019\-]{2,})*", scrubbed):
        for token in match.split():
            token = _normalise_token(token)
            # A word capitalised only because it opens the question ("How",
            # "Is", "Under") is grammar, not a name the evidence must contain.
            if token and token not in _GATE_STOP and token not in _QUESTION_OPENERS:
                anchors.add(token)
    for number in re.findall(r"(?<![A-Za-z_])\d[\d,\.]*", scrubbed_nums):
        anchors.add(number.rstrip(".").replace(",", ""))
    for quoted in re.findall(r'"([^"]{3,40})"', text or ""):
        anchors.update(_terms(quoted))
    return anchors


def _contains(term: str, text: str) -> bool:
    """Whole-word match, so a term never matches inside a longer word."""
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def _present(anchor: str, text: str, numbers_only_text: str, acronyms: frozenset[str] | set[str] = frozenset()) -> bool:
    """Whether `anchor` occurs in the evidence.

    Numbers match digit-exactly. A token the question wrote in ALL CAPS also
    matches a phrase in the evidence whose initials spell it ("CEO" ->
    "chief executive officer"); ordinary words never get that fallback, so a
    name cannot be "found" by accident in the initials of unrelated words.
    """
    if _NUMBER.fullmatch(anchor or ""):
        return re.search(rf"(?<!\d){re.escape(anchor)}(?!\d)", numbers_only_text) is not None
    if _contains(anchor, text):
        return True
    if anchor in acronyms:
        return acronym_supported(anchor, text)
    return False


_MONTHS_DAYS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}

# Function words that are capitalised only because they start a question.
# These are English grammar, not document or domain vocabulary.
_QUESTION_OPENERS = frozenset({
    "a", "an", "the", "how", "is", "are", "am", "can", "could", "do", "does",
    "did", "has", "have", "had", "if", "in", "on", "for", "of", "and", "or",
    "was", "were", "will", "would", "should", "may", "might", "based", "as",
    "at", "by", "to", "i", "we", "you", "my", "our", "it", "its", "there",
    "according", "per", "under", "after", "before", "during", "among",
})

_WHO_SUBJECT_RE = re.compile(
    r"^\s*who\s+(?:is|was|are|were)\s+(?:the\s+|an?\s+)?(?P<subject>.+?)(?:\?|$)",
    re.I,
)
_WORD_WITH_POS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9&'’\-]*")


def _question_entity_spans(question: str) -> list[list[str]]:
    """Proper-noun spans the question names, as lists of normalised tokens.

    A span is a run of consecutive Capitalised or ALL-CAPS words. A word that is
    capitalised only because it opens a sentence is ignored when it is a
    question/function word. No subject-matter vocabulary is involved: whatever
    the user capitalises is treated as something the evidence must contain.
    """
    text = question or ""
    spans: list[list[str]] = []
    current: list[str] = []
    prev_end = 0
    sentence_start = True
    matches = list(_WORD_WITH_POS_RE.finditer(text))
    for idx, m in enumerate(matches):
        word = m.group(0)
        gap = text[prev_end:m.start()]
        if current and (any(ch in gap for ch in ".?!,;:()\"") or "\n" in gap):
            spans.append(current)
            current = []
        if any(ch in gap for ch in ".?!\n"):
            sentence_start = True
        prev_end = m.end()
        norm = _normalise_token(word).strip("-")
        if re.fullmatch(r"[A-Z]{2,8}s", word):
            norm = norm[:-1]  # plural acronym: "KPIs" -> "kpi"
        capitalised = word[0].isupper()
        # A sentence-initial capital is ambiguous ("Calculate ...", "Apple's ...").
        # Count it as a name only when it is an acronym, a possessive, or the
        # first word of a multi-word capitalised name ("John Smith ...").
        is_opener = False
        if sentence_start:
            nxt = matches[idx + 1].group(0) if idx + 1 < len(matches) else ""
            name_like = (
                word.isupper() and len(word) >= 2
                or re.match(r"['’]s\b", text[m.end():m.end() + 3] or "") is not None
                or (nxt[:1].isupper() and not re.search(r"[.?!,;:]", text[m.end():matches[idx + 1].start()]))
            )
            is_opener = norm in _QUESTION_OPENERS or norm in _GATE_STOP or not name_like
        sentence_start = False
        if capitalised and not is_opener and norm and norm not in _GATE_STOP and norm not in _MONTHS_DAYS and not norm.isdigit():
            current.append(norm)
            continue
        if current and norm in {"of", "and", "&", "the", "de", "van", "von", "da", "di", "la", "le"}:
            # Connector inside a name ("Bank of X"): keep the span open but do not require it.
            continue
        if current:
            spans.append(current)
            current = []
    if current:
        spans.append(current)
    return [span for span in spans if any(len(tok) > 1 for tok in span)]


def _missing_entity_spans(question: str, haystack: str, digits_only: str, acronyms: set[str]) -> list[str]:
    """Named spans from the question that the evidence does not contain.

    A single-word name must occur in the evidence. For a multi-word name both
    its first and last word must occur, so a different person who only shares
    a first name ("Sachin X" vs "Sachin Y") does not satisfy the question.
    """
    missing: list[str] = []
    for span in _question_entity_spans(question):
        tokens = [tok for tok in span if len(tok) > 1]
        if not tokens:
            continue
        if len(tokens) == 1:
            ok = _present(tokens[0], haystack, digits_only, acronyms)
        else:
            ok = (_present(tokens[0], haystack, digits_only, acronyms)
                  and _present(tokens[-1], haystack, digits_only, acronyms))
        if not ok:
            missing.append(" ".join(span))
    return list(dict.fromkeys(missing))


def _missing_asked_person_subject(question: str, haystack: str, digits_only: str, acronyms: set[str]) -> str | None:
    """'who is/was <subject>' where the subject (any casing) is absent from the evidence."""
    match = _WHO_SUBJECT_RE.match(question or "")
    if not match:
        return None
    head_subject = re.split(
        r"(?:,|\s+(?:in|at|of|for|on|from|to|with|as|regarding|about|according|mentioned|listed|named)\b)",
        match.group("subject").strip(),
        maxsplit=1,
        flags=re.I,
    )[0].strip()
    tokens = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-]*", head_subject):
        norm = _normalise_token(tok).strip("-")
        if not norm or len(norm) < 2 or norm.isdigit():
            continue
        if norm in _GATE_STOP or norm in _MONTHS_DAYS or norm in _QUESTION_OPENERS:
            continue
        tokens.append(norm)
    if not tokens:
        return None
    if len(tokens) >= 2:
        if not (_present(tokens[0], haystack, digits_only, acronyms) and _present(tokens[-1], haystack, digits_only, acronyms)):
            return " ".join(tokens)
        return None
    if not _present(tokens[0], haystack, digits_only, acronyms):
        return tokens[0]
    return None


def _verdict(state, best_similarity, term_coverage, anchor_coverage, conflicts, reasons) -> dict:
    return {
        "state": state,
        "abstain": state in (INSUFFICIENT, IRRELEVANT),
        "qualify": state in (PARTIALLY_SUFFICIENT, CONTRADICTORY),
        "best_similarity": None if best_similarity is None else round(float(best_similarity), 4),
        "term_coverage": None if term_coverage is None else round(float(term_coverage), 4),
        "anchor_coverage": None if anchor_coverage is None else round(float(anchor_coverage), 4),
        "conflicts": int(conflicts or 0),
        "reasons": reasons,
    }


def assess_evidence_sufficiency(
    question: str,
    hits: list[dict] | None,
    document_identity: dict[str, str] | None = None,
) -> dict:
    """Classify retrieved evidence into one deterministic sufficiency state.

    ``hits`` must be the passages actually selected for the answer; they are the
    same records the generator receives. The function performs no retrieval,
    indexing or model call, so it is cheap and exactly reproducible.

    ``document_identity`` maps a document_id to text that identifies the whole
    document (its title, cover-page names and filename, extracted at ingestion).
    A passage inherits its document's identity: a table row from "Acme's annual
    report" answers a question about Acme even when the row never repeats the name.
    """
    # Judge the text the model will read: attached same-page context and
    # page-break continuations count, not only the indexed chunk.
    hits = [
        {**hit, "text": str(hit.get("context_text") or hit.get("text") or "")}
        for hit in (hits or []) if str(hit.get("context_text") or hit.get("text") or "").strip()
    ]
    if not hits:
        return _verdict(IRRELEVANT, None, None, None, 0, ["no retrieved evidence"])

    evidence = " ".join(str(hit.get("text") or "") for hit in hits)
    lowered = evidence.casefold()
    digits_only = lowered.replace(",", "")
    filenames_text = " ".join(str((hit.get("metadata") or {}).get("filename") or "") for hit in hits)
    headings_text = " ".join(str((hit.get("metadata") or {}).get("section_heading") or "") for hit in hits)
    identity_text = ""
    if document_identity:
        hit_doc_ids = {str((hit.get("metadata") or {}).get("document_id") or "") for hit in hits}
        identity_text = " ".join(str(document_identity.get(did) or "") for did in sorted(hit_doc_ids) if did)
    # File extensions are not words of a name ("report.pdf" must not supply "pdf").
    filenames_text = re.sub(r"\.(?:pdf|docx?|txt|md|xlsx?|xlsm|pptx?|csv|html?|rtf|odt|ods|odp)\b", " ", filenames_text, flags=re.I)
    entity_haystack = f"{lowered} {filenames_text.casefold()} {headings_text.casefold()} {identity_text.casefold()}".strip()
    acronyms = question_acronyms(question or "")

    best_similarity = max((_as_float(hit.get("similarity")) for hit in hits), default=0.0)

    def _stems_of(original_text: str) -> set[str]:
        low = original_text.casefold()
        stems = {_stem(token) for token in _SPLIT_TERMS.findall(low)}
        # Case-preserved text so Title-Case expansions count for their acronym.
        stems.update(matching_acronym_tokens(original_text))
        stems.update(acr for acr in acronyms if acronym_supported(acr, original_text))
        # An e-mail address in the evidence satisfies a question about an e-mail (structural, not lexical).
        if re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", original_text):
            stems.update({"email", "mail", "id"})
        return stems

    required = _content_terms(question)
    evidence_stems = _stems_of(evidence)
    covered = {term for term in required if term in evidence_stems}
    uncovered = sorted(required - covered)
    term_coverage = len(covered) / len(required) if required else None

    max_doc_covered = None
    doc_count = 0
    if required and len(required) >= 2 and not _MULTI_DOCUMENT.search(question or ""):
        by_doc: dict[str, list[str]] = {}
        for idx, hit in enumerate(hits):
            meta = hit.get("metadata") or {}
            doc_key = str(meta.get("document_id") or meta.get("filename") or f"hit-{idx}")
            by_doc.setdefault(doc_key, []).append(str(hit.get("text") or ""))
        doc_count = len(by_doc)
        max_doc_covered = 0
        for doc_texts in by_doc.values():
            max_doc_covered = max(max_doc_covered, len(required & _stems_of(" ".join(doc_texts))))

    anchors = _salient_anchors(question or "")
    anchor_coverage = None
    missing_anchors: list[str] = []
    if anchors:
        missing_anchors = sorted(a for a in anchors if not _present(a, entity_haystack, digits_only, acronyms))
        anchor_coverage = (len(anchors) - len(missing_anchors)) / len(anchors)

    # Named things the question asks about (whatever the user capitalised, or the
    # subject of "who is ...") must exist in the evidence. No vocabulary list is used.
    missing_entities = _missing_entity_spans(question or "", entity_haystack, digits_only, acronyms)
    missing_person = _missing_asked_person_subject(question or "", entity_haystack, digits_only, acronyms)
    if missing_person and missing_person not in missing_entities:
        missing_entities.append(missing_person)

    # A missing name is decisive unless the evidence is otherwise a strong, broad
    # match: then it is more likely a naming variant ("Statement of Financial
    # Position" for "Balance Sheet"), so qualify the answer instead of refusing.
    strong_match = (term_coverage is not None and term_coverage >= 0.5 and best_similarity >= 0.75)

    # A multi-part question ("What is X and what is Y?") where some part is fully
    # covered should be answered for that part, with the missing part named,
    # rather than refused as a whole.
    def _part_satisfied(part: str) -> bool:
        part_terms = _content_terms(part)
        if not part_terms or any(term not in evidence_stems for term in part_terms):
            return False
        return not _missing_entity_spans(part, entity_haystack, digits_only, acronyms)

    question_parts = [
        p for p in re.split(r"\b(?:and|also|as well as|plus)\b|[,;?]", question or "", flags=re.I)
        if _content_terms(p)
    ]
    if missing_entities and len(question_parts) > 1 and any(_part_satisfied(p) for p in question_parts):
        strong_match = True
    strict_missing = [] if strong_match else list(missing_entities)
    soft_missing = missing_entities if strong_match else []
    conflicts = len(inspect_conflicts(hits).get("potential_conflicts") or [])

    reasons: list[str] = []
    if strict_missing:
        state = INSUFFICIENT
        reasons.append(f"named subject not present in retrieved evidence: {', '.join(strict_missing)}")
    elif best_similarity < _RELEVANCE_FLOOR and (term_coverage or 0.0) < _INSUFFICIENT_COVERAGE:
        state = IRRELEVANT
        reasons.append("best similarity and question-term coverage are both below the usable floor")
    elif term_coverage is not None and term_coverage == 0.0 and best_similarity < 0.85:
        state = INSUFFICIENT
        reasons.append("none of the question's content terms appear in the retrieved evidence")
    elif anchor_coverage is not None and anchor_coverage == 0.0 and best_similarity < 0.85:
        state = INSUFFICIENT
        reasons.append("none of the question's salient anchors appear in the retrieved evidence")
    elif (max_doc_covered is not None and max_doc_covered <= 1 and len(required) >= 2
          and doc_count >= 2 and len(covered) >= 2):
        state = INSUFFICIENT
        reasons.append("no single document in the retrieved evidence brings the question's subject terms together")
    elif (term_coverage is not None and term_coverage < _WEAK_COVERAGE
          and max_doc_covered is not None and max_doc_covered <= 1
          and best_similarity < 0.75):
        state = INSUFFICIENT
        reasons.append(
            f"only {term_coverage:.0%} term coverage with single-term match ({best_similarity:.2f} similarity)")
    elif (term_coverage is not None and term_coverage < _INSUFFICIENT_COVERAGE
          and best_similarity < _WEAK_SIMILARITY):
        state = INSUFFICIENT
        reasons.append(f"only {term_coverage:.0%} of the question's content terms appear in the evidence")
    elif (term_coverage is not None and term_coverage < _WEAK_COVERAGE
          and best_similarity < _WEAK_SIMILARITY):
        state = INSUFFICIENT
        reasons.append(
            f"weak relevance ({best_similarity:.2f}) with only {term_coverage:.0%} term coverage")
    elif conflicts:
        state = CONTRADICTORY
        reasons.append(f"{conflicts} potential evidence disagreement(s)")
    elif soft_missing:
        state = PARTIALLY_SUFFICIENT
        reasons.append(f"the evidence does not name: {', '.join(soft_missing)}")
    elif ((term_coverage is not None and term_coverage < _PARTIAL_COVERAGE)
          or (anchor_coverage is not None and anchor_coverage < _ANCHOR_FLOOR)
          or missing_anchors):
        state = PARTIALLY_SUFFICIENT
        if term_coverage is not None and term_coverage < _PARTIAL_COVERAGE:
            reasons.append(
                f"{term_coverage:.0%} question-term coverage leaves part of the question open")
        # Name exactly what is missing so the answer can say it is not stated.
        not_mentioned = list(dict.fromkeys([*missing_anchors, *(t for t in uncovered if len(t) >= 4)]))
        if not_mentioned:
            reasons.append(f"the evidence does not mention: {', '.join(not_mentioned)}")
    elif uncovered and len(required) <= 6 and any(len(term) >= 4 for term in uncovered):
        # A focused question whose specific attribute is never mentioned
        # ("... passport number" when no passport appears): answer only what the
        # evidence states and say plainly what it does not.
        state = PARTIALLY_SUFFICIENT
        reasons.append(f"the evidence does not mention: {', '.join(t for t in uncovered if len(t) >= 4)}")
    else:
        state = SUFFICIENT
        reasons.append("evidence covers the question's content terms and salient anchors")

    return _verdict(state, best_similarity, term_coverage, anchor_coverage, conflicts, reasons)
