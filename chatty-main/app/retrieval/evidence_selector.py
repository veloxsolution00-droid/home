"""Evidence selection balancing relevance, coverage, redundancy and diversity."""
import re
from difflib import SequenceMatcher

_STOP = {"the", "and", "for", "with", "what", "when", "where", "which", "who",
         "does", "from", "that", "this", "are", "was", "how", "about", "into",
         "you", "document", "documents", "is", "a", "an", "of", "to", "in"}

# Questions that ask to compare, or to cover several documents/entities, benefit
# from spreading the selected evidence across documents instead of taking the
# highest-scoring chunks from a single one.
_MULTI_DOCUMENT = re.compile(
    r"\b(compare|comparison|contrast|differences?|differ|versus|vs\.?|each|"
    r"respectively|both|across|which documents?|every)\b", re.I)

# Acronyms are resolved from the text itself, never from a hand-written table:
#   * an inline definition such as "Gross Domestic Product (GDP)" or "GDP (Gross Domestic Product)";
#   * a word run whose initials spell the acronym ("Chief Executive Officer" -> "ceo").
# Small connector words may be skipped inside an expansion ("Bank of Somewhere" -> "bos").
_ACRONYM_CONNECTORS = frozenset({"of", "and", "for", "the", "&", "to", "in", "on", "at", "by"})
_ACRONYM_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*|&")
_INLINE_DEFINED_ACRONYM_RE = re.compile(r"\b[A-Z][A-Za-z&'-]+(?:\s+(?:of|and|for|the|[A-Z][A-Za-z&'-]+)){1,6}\s*\(([A-Z]{2,8})\)")
_REVERSE_DEFINED_ACRONYM_RE = re.compile(r"\b([A-Z]{2,8})\s*\(([A-Za-z][A-Za-z&' -]{4,80})\)")
_TITLE_RUN_RE = re.compile(
    r"\b[A-Z][a-z][A-Za-z']*(?:\s+(?:(?:of|and|for|the|&|to|in|on|at|by)\s+)?[A-Z][a-z][A-Za-z']*){1,5}\b"
)
_ACRONYM_TOKEN_RE = re.compile(r"\b([A-Z]{2,8})s?\b")


def question_acronyms(text: str) -> set[str]:
    """Lower-cased tokens written in ALL CAPS (2-8 letters) in `text`, e.g. "CEO", "KPIs"."""
    return {m.group(1).lower() for m in _ACRONYM_TOKEN_RE.finditer(text or "")}


def _initials(words: list[str]) -> str:
    return "".join(w[0].lower() for w in words if w and w.lower() not in _ACRONYM_CONNECTORS)


def acronym_expansions(acronym: str, text: str) -> list[str]:
    """Phrases in `text` whose word initials spell `acronym` (case-insensitive).

    Connector words are optional inside the phrase and every spelled word must
    have at least three letters, so short function words cannot fake a match.
    Two-letter acronyms only match Title-Case expansions.
    """
    acr = (acronym or "").lower()
    if len(acr) > 3 and acr.endswith("s"):
        acr = acr[:-1]
    if not (2 <= len(acr) <= 8) or not acr.isalpha():
        return []
    words = _ACRONYM_WORD_RE.findall((text or "").replace("-", " "))
    found: list[str] = []
    seen: set[str] = set()
    n = len(words)
    for i in range(n):
        first = words[i]
        if first.lower() in _ACRONYM_CONNECTORS or len(first) < 3 or first[0].lower() != acr[0]:
            continue
        j, k = i, 0
        while j < n and k < len(acr):
            w = words[j]
            if k > 0 and w.lower() in _ACRONYM_CONNECTORS:
                j += 1
                continue
            if len(w) >= 3 and w[0].lower() == acr[k]:
                k += 1
                j += 1
                continue
            break
        if k != len(acr):
            continue
        span = words[i:j]
        if len(acr) == 2 and not all(w[0].isupper() for w in span if w.lower() not in _ACRONYM_CONNECTORS):
            continue
        phrase = " ".join(span)
        if phrase.lower() not in seen:
            seen.add(phrase.lower())
            found.append(phrase)
    return found


def inline_acronym_definitions(text: str) -> dict[str, list[str]]:
    """Acronym -> expansions defined inline in `text` ("Full Name (ABC)" or "ABC (Full Name)")."""
    defs: dict[str, list[str]] = {}
    normalized = re.sub(r"\s+", " ", text or "")

    def _add(acr: str, phrase: str) -> None:
        bucket = defs.setdefault(acr, [])
        if phrase and phrase not in bucket:
            bucket.append(phrase)

    for m in _INLINE_DEFINED_ACRONYM_RE.finditer(normalized):
        acr = m.group(1).lower()
        words = normalized[m.start():m.end()].rsplit("(", 1)[0].split()
        phrase = ""
        for start in range(len(words)):
            if _initials([w.replace("-", "") for w in words[start:]]) == acr:
                phrase = " ".join(words[start:])
                break
        _add(acr, phrase)
    for m in _REVERSE_DEFINED_ACRONYM_RE.finditer(normalized):
        acr, phrase = m.group(1).lower(), m.group(2).strip()
        if _initials(phrase.replace("-", " ").split()) == acr:
            _add(acr, phrase)
    return defs


def acronym_supported(acronym: str, text: str) -> bool:
    """True when `text` contains the acronym itself or a phrase that expands it."""
    acr = (acronym or "").lower()
    if not acr:
        return False
    if re.search(rf"(?<![a-z0-9]){re.escape(acr)}s?(?![a-z0-9])", (text or "").lower()):
        return True
    return bool(acronym_expansions(acr, text))


def matching_acronym_tokens(text: str) -> set[str]:
    """Acronyms supported by `text`: inline definitions plus initials of Title-Case word runs.

    Pass case-preserved text; Title-Case runs cannot be recognised in lower-cased text.
    """
    normalized = re.sub(r"\s+", " ", text or "")
    if not normalized.strip():
        return set()
    matched = {acr for acr, phrases in inline_acronym_definitions(normalized).items() if phrases}
    for m in _TITLE_RUN_RE.finditer(normalized):
        # Every contiguous sub-run counts: "President and Chief Executive Officer"
        # supports "ceo" as well as "pceo".
        words = [w for w in m.group(0).split() if w.lower() not in _ACRONYM_CONNECTORS]
        for i in range(len(words)):
            for j in range(i + 2, min(len(words), i + 8) + 1):
                matched.add(_initials(words[i:j]))
    return matched


def _terms(text):
    tokens = {t.lower() for t in re.findall(r"[\w-]+", text or "", flags=re.UNICODE)
              if len(t) > 2 and t.lower() not in _STOP}
    tokens.update(matching_acronym_tokens(text))
    return tokens


def _doc_key(item):
    meta = item.get("metadata") or {}
    return str(meta.get("document_id") or meta.get("filename") or "")


def _page_key(item):
    return str((item.get("metadata") or {}).get("source_location") or "")


def _base_page_key(item):
    return re.sub(r"\s+visual\s+ocr$", "", _page_key(item), flags=re.I).strip().lower()


def select_evidence(requirement: str, hits: list[dict], max_chunks: int = 5,
                    max_chars: int = 9000, multi_document: bool | None = None,
                    per_document_min: int = 0) -> dict:
    required = _terms(requirement)
    # Whether the answer must span documents is a property of the question, so
    # the policy is derived here (or supplied by the caller) rather than being a
    # fixed per-document cap.
    if multi_document is None:
        multi_document = bool(_MULTI_DOCUMENT.search(requirement or ""))
    pool = []
    seen = set()
    for hit in hits:
        key = hit.get("id") or ((hit.get("metadata") or {}).get("document_id"), hit.get("text"))
        if key in seen:
            continue
        seen.add(key)
        text = (hit.get("text") or "").strip()
        if not text:
            continue
        item = dict(hit)
        terms = _terms(text)
        item["_terms"] = terms
        item["_sim_prefix"] = text[:600].lower()
        item["_sim_words"] = set(re.findall(r"\w+", item["_sim_prefix"]))
        # Prefer the reranked score, falling back to raw similarity only when
        # the reranker did not run. Test for None explicitly: a legitimate
        # rerank_score of 0.0 must not fall through to a high `similarity` via
        # `or`, which would silently reorder evidence selection.
        base = item.get("rerank_score")
        if base is None:
            base = item.get("similarity")
        item["_base"] = float(base) if base is not None else 0.0
        pool.append(item)

    max_base = max((item["_base"] for item in pool), default=0.0)
    selected, selected_ids, covered, chars = [], set(), set(), 0
    covered_docs, covered_pages = set(), set()
    max_chunks = max(1, int(max_chunks))
    # PRD §6.11: When multi-document comparison requests a per-document quota,
    # reserve up to `per_document_min` top-scoring chunks from each represented
    # document before filling remaining slots by global relevance/coverage.
    quota = max(0, int(per_document_min or 0))
    if multi_document and quota > 0 and pool:
        by_doc: dict[str, list[dict]] = {}
        for item in pool:
            d = _doc_key(item)
            if d:
                by_doc.setdefault(d, []).append(item)
        for d in by_doc:
            by_doc[d].sort(key=lambda x: x["_base"], reverse=True)
        # Round-robin across documents ordered by their best chunk score
        doc_order = sorted(by_doc.keys(), key=lambda d: by_doc[d][0]["_base"], reverse=True)
        for round_idx in range(quota):
            for d in doc_order:
                if len(selected) >= max_chunks:
                    break
                if round_idx >= len(by_doc[d]):
                    continue
                cand = by_doc[d][round_idx]
                text = cand.get("text", "")
                key = cand.get("id") or ((cand.get("metadata") or {}).get("document_id"), text)
                if key in selected_ids or len(text) > max_chars or chars + len(text) > max_chars:
                    continue
                selected.append(cand)
                selected_ids.add(key)
                covered.update(cand["_terms"])
                covered_docs.add(_doc_key(cand))
                covered_pages.add(_page_key(cand))
                chars += len(text)
                if cand in pool:
                    pool.remove(cand)

    about_ocr = bool(re.search(r"\b(?:ocr|visual|scanned|scan)\b", requirement or "", re.I))
    while pool and len(selected) < max_chunks:
        best, best_score = None, float("-inf")
        for item in pool:
            text = item.get("text", "")
            key = item.get("id") or ((item.get("metadata") or {}).get("document_id"), text)
            if key in selected_ids:
                continue
            if len(text) > max_chars or chars + len(text) > max_chars:
                continue
            t_low = item.get("_sim_prefix") or text[:600].lower()
            t_words = item.get("_sim_words") or set()
            redundancy = 0.0
            for old in selected:
                o_words = old.get("_sim_words") or set()
                if t_words and o_words:
                    union_len = len(t_words | o_words)
                    if union_len and (len(t_words & o_words) / union_len) < 0.30:
                        continue
                o_low = old.get("_sim_prefix")
                if o_low is None:
                    o_low = (old.get("text", "") or "")[:600].lower()
                    old["_sim_prefix"] = o_low
                sm = SequenceMatcher(None, t_low, o_low)
                if sm.quick_ratio() >= 0.45:
                    redundancy = max(redundancy, sm.ratio())
            doc = _doc_key(item)
            base_page = _base_page_key(item)
            is_ocr = bool(re.search(r"visual\s+ocr$", _page_key(item), re.I))
            same_page_clean_exists = bool(
                doc and base_page and any(
                    _doc_key(old) == doc and _base_page_key(old) == base_page
                    and not re.search(r"visual\s+ocr$", _page_key(old), re.I)
                    for old in selected
                )
            )
            same_page_count = sum(
                1 for old in selected
                if doc and base_page and _doc_key(old) == doc and _base_page_key(old) == base_page
            )
            same_page_dup = bool(
                same_page_count >= 1
                and (redundancy >= 0.55 or (is_ocr and not about_ocr and same_page_clean_exists) or same_page_count >= 2)
            )
            if same_page_dup and (redundancy >= 0.72 or (is_ocr and not about_ocr and same_page_clean_exists) or same_page_count >= 2) and any(
                c for c in pool
                if c is not item
                and (c.get("id") or ((c.get("metadata") or {}).get("document_id"), c.get("text"))) not in selected_ids
                and len(c.get("text", "")) <= max_chars and chars + len(c.get("text", "")) <= max_chars
                and not (_doc_key(c) == doc and _base_page_key(c) == base_page)
            ):
                continue
            new_terms = (item["_terms"] & required) - covered
            coverage_gain = len(new_terms) / max(1, len(required))
            # Relevance remains dominant; coverage helps select complementary evidence.
            dup_weight = 0.65 if same_page_dup else 0.20
            score = 0.78 * item["_base"] + 0.27 * coverage_gain - dup_weight * redundancy
            # Document diversity: only for comparison / multi-document questions,
            # and scaled by how relevant the candidate is, so an unrelated chunk
            # is never pulled in merely to tick a document off. This is a soft
            # preference, not a per-document cap.
            if multi_document and doc and doc not in covered_docs and max_base > 0:
                score += 0.40 * (item["_base"] / max_base)
            # Page diversity: a mild nudge to cover distinct pages of a
            # multi-page answer without overriding relevance.
            page = _page_key(item)
            if page and page not in covered_pages:
                score += 0.04
            if score > best_score:
                best, best_score = item, score
        if best is None:
            break
        selected.append(best)
        selected_ids.add(best.get("id") or ((best.get("metadata") or {}).get("document_id"), best.get("text")))
        covered.update(best["_terms"])
        covered_docs.add(_doc_key(best))
        covered_pages.add(_page_key(best))
        chars += len(best.get("text", ""))
        pool.remove(best)

    # The selection decides *which* passages are supplied; their presentation
    # order must stay the relevance order the reranker produced. The model cites
    # the small numbers in the order it reads the passages, so returning the
    # greedy coverage order here renumbered the evidence per question and made
    # the same draft's references point at different passages.
    selected.sort(key=lambda item: item["_base"], reverse=True)

    for item in selected:
        item.pop("_terms", None)
        item.pop("_base", None)
    missing = sorted(required - covered)
    return {
        "hits": selected, "required_terms": sorted(required),
        "covered_terms": sorted(required & covered), "missing_terms": missing,
        "term_coverage": round(len(required & covered) / max(1, len(required)), 4),
        "evidence_found": bool(selected), "selected_characters": chars,
        "multi_document": multi_document,
        "selection_strategy": "relevance_coverage_redundancy_diversity",
    }
