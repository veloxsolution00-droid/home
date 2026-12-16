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
from app.retrieval.evidence_selector import _ACRONYM_REGEXES, _MULTI_DOCUMENT, _terms, matching_acronym_tokens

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
    "about", "according", "again", "all", "also", "always", "among", "and",
    "answer", "any", "are", "assume", "assuming", "avoid", "because", "been",
    "before", "being", "between", "book", "books", "both", "but", "came",
    "can", "cannot", "chapter", "chapters", "check", "consider", "could",
    "describe", "did", "does", "doing", "done", "during", "each", "either",
    "else", "ensure", "every", "explain", "few", "first", "for", "four",
    "from", "get", "getting", "give", "given", "gives", "got", "had", "has",
    "have", "having", "help", "helps", "her", "here", "hers", "him", "his",
    "how", "imagine", "into", "its", "just", "keep", "keeps", "kind", "kinds",
    "make", "makes", "making", "many", "may", "mention", "might", "more",
    "most", "much", "must", "need", "needs", "neither", "never", "next",
    "none", "nor", "not", "now", "often", "once", "one", "only", "other",
    "others", "our", "ours", "please", "prevent", "provide", "rather",
    "really", "said", "same", "say", "says", "second", "shall", "she",
    "should", "since", "some", "sometimes", "state", "stated", "states",
    "still", "stop", "such", "summary", "summarise", "summarize", "suppose",
    "tell", "than", "that", "their", "them", "then", "there", "these",
    "they", "thing", "things", "third", "this", "those", "though", "three",
    "thus", "today", "two", "use", "used", "using", "usually", "very", "want",
    "wants", "was", "well", "were", "what", "when", "where", "whether",
    "which", "while", "who", "whom", "whose", "why", "will", "with", "within",
    "without", "would", "yet", "you", "your", "yours",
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
    # Conversational layman phrasing / meta-nouns that do not anchor domain meaning
    "actual", "actually", "basic", "basically", "brief", "briefly",
    "clear", "clearly", "exact", "exactly", "general", "generally",
    "mean", "means", "meaning", "plain", "plainly", "product", "products",
    "short", "simple", "simply", "solution", "solutions", "specific",
    "specifically", "system", "systems", "work", "works", "working",
    "word", "words",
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
    mid_sentence_caps: set[str] = set()
    cap_spans = list(re.finditer(r"\b[A-Z][A-Za-z'\u2019\-]{2,}(?:\s+[A-Z][A-Za-z'\u2019\-]{2,})*", scrubbed))
    for match in cap_spans:
        prefix = scrubbed[:match.start()]
        at_sentence_start = not prefix.strip() or bool(re.search(r"(?:[.!?]\s+|\n\s*)$", prefix))
        if not at_sentence_start:
            for tok in match.group(0).split():
                nt = _normalise_token(tok)
                if nt:
                    mid_sentence_caps.add(nt)
    for match in cap_spans:
        span = match.group(0)
        prefix = scrubbed[:match.start()]
        at_sentence_start = not prefix.strip() or bool(re.search(r"(?:[.!?]\s+|\n\s*)$", prefix))
        parts = span.split()
        # A single plain sentence-case word at sentence start (e.g. "How", "Our", "Passwords")
        # is ordinary grammar capitalization unless it is an acronym, CamelCase, or also
        # appears capitalized mid-sentence.
        if (
            at_sentence_start
            and len(parts) == 1
            and not span.isupper()
            and not any(ch.isupper() for ch in span[1:])
            and _normalise_token(span) not in mid_sentence_caps
        ):
            continue
        for token in parts:
            token = _normalise_token(token)
            if token and token not in _GATE_STOP:
                anchors.add(token)
    for number in re.findall(r"(?<![A-Za-z_])\d[\d,\.]*", scrubbed_nums):
        anchors.add(number.rstrip(".").replace(",", ""))
    for quoted in re.findall(r'"([^"]{3,40})"', text or ""):
        anchors.update(_terms(quoted))
    return anchors


def _contains(term: str, text: str) -> bool:
    """Whole-word match, so a term never matches inside a longer word."""
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def _present(anchor: str, text: str, numbers_only_text: str) -> bool:
    if _NUMBER.fullmatch(anchor or ""):
        return re.search(rf"(?<!\d){re.escape(anchor)}(?!\d)", numbers_only_text) is not None
    if _contains(anchor, text):
        return True
    patterns = _ACRONYM_REGEXES.get(anchor)
    return bool(patterns and any(pat.search(text) for pat in patterns))


_MONTHS_DAYS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}
_CORP_SUFFIX = r"(?:Inc|Corp|Corporation|Ltd|LLC|LLP|Plc|Co|Company|Group|Holdings)\.?"
_WHO_SUBJECT_RE = re.compile(
    r"^\s*who\s+(?:is|was|are|were)\s+(?:the\s+|an?\s+)?(?P<subject>.+?)(?:\?|$)",
    re.I,
)
_WHO_ROLE_WORDS = frozenset({
    "ceo", "cfo", "cto", "coo", "cio", "cmo", "cvo", "president", "vice",
    "director", "directors", "manager", "managers", "governor", "deputy",
    "chairman", "chairperson", "chair", "founder", "cofounder", "officer",
    "officers", "executive", "executives", "chief", "head", "lead", "leader",
    "partner", "partners", "auditor", "auditors", "author", "authors",
    "writer", "character", "protagonist", "narrator", "speaker", "person",
    "people", "individual", "candidate", "applicant", "employee", "employees",
    "engineer", "scientist", "adviser", "advisor", "counsel", "secretary",
    "treasurer", "controller", "regulator", "member", "members", "board",
    "committee", "company", "firm", "bank", "organization", "organisation",
    "general", "principal", "senior", "managing", "independent", "former",
    "current", "new", "acting", "charge", "in-charge",
})


_WHO_STOP_WORDS = frozenset({
    "the", "and", "or", "is", "was", "are", "were", "be", "been", "being",
    "of", "in", "on", "at", "for", "to", "by", "with", "as", "an", "a",
})


def _missing_asked_person_subject(question: str, lowered_evidence: str, digits_only: str) -> str | None:
    """Detect out-of-corpus 'who is/was <subject>' queries regardless of casing."""
    match = _WHO_SUBJECT_RE.match(question or "")
    if not match:
        return None
    raw_subject = match.group("subject").strip()
    head_subject = re.split(
        r"(?:,|\s+(?:in|at|of|for|on|from|to|with|as|regarding|about|according|mentioned|listed|named)\b)",
        raw_subject,
        maxsplit=1,
        flags=re.I,
    )[0].strip()
    tokens = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\u2019\-]*", head_subject):
        norm = _normalise_token(tok).strip("-")
        if not norm or len(norm) < 2:
            continue
        if norm in _GATE_STOP or norm in _MONTHS_DAYS or norm in _WHO_ROLE_WORDS or norm in _WHO_STOP_WORDS:
            continue
        parts = [p for p in norm.split("-") if p and p != "in"]
        if parts and all(p in _WHO_ROLE_WORDS for p in parts):
            continue
        if norm.isdigit():
            continue
        tokens.append(norm)
    if not tokens:
        return None
    if len(tokens) >= 2:
        # For a multi-word person name (e.g. "sachin tendulkar"), matching only the first name
        # against another person ("Sachin Chaturvedi") must not satisfy the lookup.
        if not (_present(tokens[0], lowered_evidence, digits_only) and _present(tokens[-1], lowered_evidence, digits_only)):
            return " ".join(tokens)
        return None
    if not any(_present(tok, lowered_evidence, digits_only) for tok in tokens):
        return " ".join(tokens)
    return None


_NON_ENTITY_PROPER_WORDS = frozenset({
    "annual", "report", "table", "figure", "section", "chapter", "part", "exhibit",
    "fiscal", "year", "quarter", "total", "net", "gross", "operating", "cash",
    "flow", "balance", "sheet", "income", "statement", "statements", "revenue",
    "revenues", "margin", "assets", "liabilities", "equity", "profit", "loss",
    "data", "center", "world", "bank", "health", "statistics", "global",
    "economic", "prospects", "autobiography", "novel", "book", "story", "act",
    "title", "consolidated", "financial", "highlights", "notes", "item",
})
_ENTITY_METRIC_NOUNS = (
    r"(?:revenue|revenues|profit|income|earnings|sales|margin|margins|assets|"
    r"liabilities|debt|cash|stock|share|shares|price|salary|compensation|eps|"
    r"ebitda|headcount|employees|ceo|cfo|cto|founder|headquarters|capital|"
    r"population|gdp|guidance|backlog|valuation|market)"
)


def _missing_named_entities(
    question: str,
    lowered_evidence: str,
    entity_haystack: str | None = None,
    digits_only: str | None = None,
) -> list[str]:
    """Detect explicit company/organization/subject entities named in question that are absent."""
    missing = []
    haystack = entity_haystack if entity_haystack is not None else lowered_evidence
    num_text = digits_only if digits_only is not None else lowered_evidence.replace(",", "")
    skip = _GATE_STOP | _MONTHS_DAYS | _WHO_ROLE_WORDS | _NON_ENTITY_PROPER_WORDS

    def _entity_tokens(phrase: str) -> list[str]:
        return [
            _normalise_token(tok).strip("-") for tok in phrase.split()
            if _normalise_token(tok).strip("-") not in skip and len(_normalise_token(tok).strip("-")) > 1
        ]

    # 1. Explicit organization phrases such as 'Apple Inc.' or 'Acme Corp.'
    for m in re.finditer(rf"\b([A-Z][A-Za-z0-9&'\-]+(?:\s+[A-Z][A-Za-z0-9&'\-]+)*)\s+{_CORP_SUFFIX}(?=\W|$)", question or ""):
        core_tokens = [
            _normalise_token(tok) for tok in m.group(1).split()
            if _normalise_token(tok) not in (_GATE_STOP | _MONTHS_DAYS) and len(tok) > 1
        ]
        if core_tokens and not any(_present(tok, haystack, num_text) for tok in core_tokens):
            missing.append(m.group(0).strip())

    # 2. Possessive named entities such as "Microsoft's revenue" or "Elon Musk's salary"
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+)*)(?:'s|\u2019s)\b", question or ""):
        core_tokens = _entity_tokens(m.group(1))
        if core_tokens and not any(_present(tok, haystack, num_text) for tok in core_tokens):
            missing.append(m.group(1).strip())

    # 3. Direct "<Entity> <metric>" or "According to <Entity>" proper-noun subjects
    # Keep [A-Z] case-sensitive (no global re.I) so lowercase words like "what" or "who" never match.
    for m in re.finditer(rf"\b([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){{0,2}})\s+(?i:{_ENTITY_METRIC_NOUNS})\b", question or ""):
        core_tokens = _entity_tokens(m.group(1))
        if not core_tokens:
            continue
        # Skip short uppercase domain acronyms (e.g. DTA/EPS/GDP) when plural or acronym-matched
        if all(len(t) <= 4 and (_present(t, haystack, num_text) or _contains(f"{t}s", haystack)) for t in core_tokens):
            continue
        if not any(_present(tok, haystack, num_text) for tok in core_tokens):
            missing.append(m.group(1).strip())

    for m in re.finditer(r"\b(?i:according\s+to)\s+([A-Z][A-Za-z0-9&\-]+(?:\s+[A-Z][A-Za-z0-9&\-]+){0,3})", question or ""):
        core_tokens = _entity_tokens(m.group(1))
        if core_tokens and not any(_present(tok, haystack, num_text) for tok in core_tokens):
            missing.append(m.group(1).strip())

    # Deduplicate while preserving order
    return list(dict.fromkeys(missing))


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


def assess_evidence_sufficiency(question: str, hits: list[dict] | None) -> dict:
    """Classify retrieved evidence into one deterministic sufficiency state.

    ``hits`` must be the passages actually selected for the answer; they are the
    same records the generator receives. The function performs no retrieval,
    indexing or model call, so it is cheap and exactly reproducible.
    """
    hits = [hit for hit in (hits or []) if str(hit.get("text") or "").strip()]
    if not hits:
        return _verdict(IRRELEVANT, None, None, None, 0, ["no retrieved evidence"])

    evidence = " ".join(str(hit.get("text") or "") for hit in hits)
    lowered = evidence.casefold()
    digits_only = lowered.replace(",", "")
    filenames_text = " ".join(str((hit.get("metadata") or {}).get("filename") or "") for hit in hits).casefold()
    entity_haystack = f"{lowered} {filenames_text}".strip()

    best_similarity = max((_as_float(hit.get("similarity")) for hit in hits), default=0.0)

    required = _content_terms(question)
    evidence_stems = {_stem(token) for token in _SPLIT_TERMS.findall(lowered)}
    evidence_stems.update(matching_acronym_tokens(lowered))
    if re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", lowered):
        evidence_stems.update({"email", "id"})
    covered = {term for term in required if term in evidence_stems}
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
            doc_low = " ".join(doc_texts).casefold()
            doc_stems = {_stem(token) for token in _SPLIT_TERMS.findall(doc_low)}
            doc_stems.update(matching_acronym_tokens(doc_low))
            if re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", doc_low):
                doc_stems.update({"email", "id"})
            max_doc_covered = max(max_doc_covered, len(required & doc_stems))

    anchors = _salient_anchors(question or "")
    anchor_coverage = None
    if anchors:
        anchor_coverage = sum(1 for a in anchors if _present(a, lowered, digits_only)) / len(anchors)

    missing_orgs = _missing_named_entities(question or "", lowered, entity_haystack, digits_only)
    missing_person = _missing_asked_person_subject(question or "", entity_haystack, digits_only)
    if missing_person:
        missing_orgs.append(missing_person)
    # Distinct contact/identifier fields that must not be satisfied by partial substrings like 'mail' or 'number'
    q_low = (question or "").casefold()
    is_premise_check = bool(re.match(
        r"^\s*(?:does|do|did|is|are|was|were|can|could)\b.*\b(?:claim|state|say|mention|only\s+used\s+for|used\s+only\s+for)\b",
        q_low,
    ))
    asks_contact_email = bool(
        re.search(
            r"\b(?:email\s+address|e-?mail\s+id|email\s+id|contact\s+e-?mail)\b"
            r"|(?:what|who|give|provide|share|find|show|list)\b.{0,25}\b(?:e-?mail)\b"
            r"(?!\s+(?:spam|phishing|security|gateway|filtering|alerts?|notifications?|campaigns?|attachments?))",
            q_low,
        )
    )
    if asks_contact_email and not (is_premise_check and (anchor_coverage or 0.0) >= 0.5 and best_similarity >= 0.45):
        if not re.search(r"\b(?:e-?mail)\b|@[a-z0-9.-]+\.[a-z]{2,}", lowered):
            missing_orgs.append("email/contact")
    if re.search(r"\bserial\s+number\b", q_low) and not _contains("serial", lowered):
        missing_orgs.append("serial number")
    if re.search(r"\bpassport\s+number\b", q_low) and not _contains("passport", lowered):
        missing_orgs.append("passport number")
    if re.search(r"\bdate\s+of\s+birth\b", q_low) and not any(_contains(tok, lowered) for tok in ("birth", "dob", "born")):
        missing_orgs.append("date of birth")
    if re.search(r"\b(?:expected\s+)?annual\s+salary\b", q_low) and not _contains("salary", lowered):
        missing_orgs.append("annual salary")
    # False employment/transition premise: "Why did X leave Y in YYYY to join Z as a <Title>?"
    # When the named transition year or multi-word capitalized title is completely absent from
    # hits containing Y and no matching leave/join evidence exists, fail closed before generation.
    if not missing_orgs and re.search(r"\b(?:leave|left|resign(?:ed)?|depart(?:ed)?|join(?:ed)?)\b", q_low):
        premise_years = re.findall(r"\b(?:19|20)\d{2}\b", question or "")
        role_match = re.search(r"\bas\s+(?:an?\s+|the\s+)?([A-Z][A-Za-z0-9-]+(?:\s+[A-Z][A-Za-z0-9-]+){0,3})\b", question or "")
        join_match = re.search(r"\bto\s+join\s+([A-Z][A-Za-z0-9&.\-]+(?:\s+[A-Z][A-Za-z0-9&.\-]+){0,2})\b", question or "")
        # Extract subject/origin entity phrases (person or former employer) before "to join"
        # so chunks from unrelated documents containing the premise year cannot mask an absence.
        pre_join_text = re.split(r"\bto\s+join\b", question or "", maxsplit=1, flags=re.I)[0]
        raw_phrases = re.findall(r"\b[A-Z][A-Za-z0-9&.\-]{1,}(?:\s+[A-Z][A-Za-z0-9&.\-]{1,})+\b", pre_join_text)
        origin_single = re.findall(
            r"\b(?:leave|left|resign(?:ed)?\s+from|depart(?:ed)?(?:\s+from)?)\s+([A-Z][A-Za-z0-9&.\-]{2,})\b",
            pre_join_text,
        )
        subject_phrases = [p.casefold() for p in (raw_phrases + origin_single) if p.strip()]
        subject_tokens = {
            tok for phrase in subject_phrases for tok in re.findall(r"[a-z0-9&.\-]{3,}", phrase)
            if tok not in (_GATE_STOP | _MONTHS_DAYS | {"leave", "left", "resign", "resigned", "depart", "departed", "join", "joined"})
        }

        def _hit_doc_key(hit: dict) -> str | None:
            meta = hit.get("metadata") or {}
            doc_id = str(meta.get("document_id") or "").strip()
            if doc_id:
                return doc_id
            fn = str(meta.get("filename") or "").strip().casefold()
            return fn or None

        def _matches_subject_entity(hit_text_low: str) -> bool:
            if any(_contains(phrase, hit_text_low) for phrase in subject_phrases):
                return True
            if not subject_tokens:
                return False
            matched_cnt = sum(1 for tok in subject_tokens if _contains(tok, hit_text_low))
            return matched_cnt >= min(2, len(subject_tokens))

        matched_hits = [
            h for h in hits
            if _matches_subject_entity(str(h.get("text") or "").casefold())
        ]
        matched_doc_keys = {k for k in (_hit_doc_key(h) for h in matched_hits) if k}
        if matched_doc_keys:
            entity_hits = [
                str(h.get("text") or "").casefold()
                for h in hits
                if _hit_doc_key(h) in matched_doc_keys
            ]
        elif matched_hits:
            entity_hits = [str(h.get("text") or "").casefold() for h in matched_hits]
        else:
            entity_hits = [str(h.get("text") or "").casefold() for h in hits[:2]]

        scoped_text = " ".join(entity_hits) if entity_hits else lowered
        absent_year = any(not _contains(yr, scoped_text) for yr in premise_years)
        absent_role = bool(role_match and not _contains(role_match.group(1).casefold(), scoped_text))
        absent_join = bool(join_match and not _contains(f"join {join_match.group(1).casefold()}", scoped_text))
        absent_action = not re.search(r"\b(?:leave|left|resign(?:ed|ing)?|depart(?:ed|ing)?)\b", scoped_text)
        if (absent_year or absent_action) and (absent_role or absent_join):
            missing_orgs.append("unverified transition premise")

    strict_missing_orgs = [
        org for org in missing_orgs
        if not (
            re.search(r"\b(?:Company|Co|Group)\.?\s*$", org)
            and term_coverage is not None
            and term_coverage >= 0.30
            and best_similarity >= 0.45
        )
    ]
    partial_missing_orgs = [org for org in missing_orgs if org not in strict_missing_orgs]
    conflicts = len(inspect_conflicts(hits).get("potential_conflicts") or [])

    reasons: list[str] = []
    if strict_missing_orgs:
        state = INSUFFICIENT
        reasons.append(f"named organization or subject entity not present in retrieved evidence: {', '.join(strict_missing_orgs)}")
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
    elif partial_missing_orgs:
        state = PARTIALLY_SUFFICIENT
        reasons.append(f"partial entity match (missing: {', '.join(partial_missing_orgs)})")
    elif ((term_coverage is not None and term_coverage < _PARTIAL_COVERAGE)
          or (anchor_coverage is not None and anchor_coverage < _ANCHOR_FLOOR)):
        state = PARTIALLY_SUFFICIENT
        if term_coverage is not None and term_coverage < _PARTIAL_COVERAGE:
            reasons.append(
                f"{term_coverage:.0%} question-term coverage leaves part of the question open")
        if anchor_coverage is not None and anchor_coverage < _ANCHOR_FLOOR:
            reasons.append(
                f"only {anchor_coverage:.0%} of the question's salient anchors appear in the evidence")
    else:
        state = SUFFICIENT
        reasons.append("evidence covers the question's content terms and salient anchors")

    return _verdict(state, best_similarity, term_coverage, anchor_coverage, conflicts, reasons)
