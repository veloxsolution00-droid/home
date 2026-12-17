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
    r"\b(compare|compared|comparing|comparison|contrast|differences?|differ|versus|vs\.?|each|"
    r"respectively|both|across|which documents?|every)\b", re.I)

ACRONYM_PHRASES: dict[str, tuple[str, ...]] = {
    "ceo": ("chief executive officer",),
    "cfo": ("chief financial officer",),
    "cto": ("chief technology officer", "chief technical officer"),
    "coo": ("chief operating officer",),
    "cio": ("chief information officer",),
    "evp": ("executive vice president",),
    "svp": ("senior vice president",),
    "vp": ("vice president",),
    "eps": ("earnings per share",),
    "ebitda": (
        "earnings before interest, taxes, depreciation, and amortization",
        "earnings before interest, taxes, depreciation and amortization",
    ),
    "yoy": ("year-over-year", "year over year"),
    "qoq": ("quarter-over-quarter", "quarter over quarter"),
    "gaap": ("generally accepted accounting principles",),
    "sec": ("securities and exchange commission",),
    "roi": ("return on investment",),
    "roe": ("return on equity",),
    "roa": ("return on assets",),
    "dta": ("deferred tax asset", "deferred tax assets"),
    "dtas": ("deferred tax asset", "deferred tax assets"),
    "gdp": ("gross domestic product",),
    "trl": ("technology readiness level", "technical readiness level"),
    "uhc": ("universal health coverage",),
    "cpi": ("consumer price index",),
    "wpi": ("wholesale price index",),
    "api": ("application programming interface",),
    "sdk": ("software development kit",),
    "sla": ("service level agreement",),
    "kpi": ("key performance indicator", "key performance indicators"),
    "soc": ("security operations center", "security operations centers"),
    "siem": ("security information and event management",),
    "soar": (
        "security orchestration automation and response",
        "security orchestration, automation, and response",
        "security orchestration, automation and response",
    ),
    "iam": ("identity and access management",),
    "edr": ("endpoint detection and response",),
    "xdr": ("extended detection and response",),
    "mdm": ("mobile device management",),
    "dlp": ("data loss prevention",),
    "os": ("operating system", "operating systems"),
    "saas": ("software as a service",),
    "paas": ("platform as a service",),
    "iaas": ("infrastructure as a service",),
}
_ACRONYM_REGEXES: dict[str, tuple[re.Pattern[str], ...]] = {
    acr: tuple(re.compile(rf"\b{re.escape(phrase)}\b", re.I) for phrase in phrases)
    for acr, phrases in ACRONYM_PHRASES.items()
}
_INLINE_DEFINED_ACRONYM_RE = re.compile(r"\b[A-Z][A-Za-z&'-]+(?:\s+(?:of|and|for|the|[A-Z][A-Za-z&'-]+)){1,6}\s*\(([A-Z]{2,8})\)")


def matching_acronym_tokens(text: str) -> set[str]:
    """Return canonical and inline-defined acronyms (e.g. 'ceo', 'fda') supported by `text`."""
    normalized = re.sub(r"\s+", " ", text or "")
    if not normalized.strip():
        return set()
    matched = {
        acr
        for acr, patterns in _ACRONYM_REGEXES.items()
        if any(pat.search(normalized) for pat in patterns)
    }
    for m in _INLINE_DEFINED_ACRONYM_RE.finditer(normalized):
        matched.add(m.group(1).lower())
    return matched


def expanded_acronym_words(text: str) -> set[str]:
    """Return expansion words for known acronyms present in `text` (bidirectional acronym grounding)."""
    raw = text or ""
    if not raw.strip():
        return set()
    words: set[str] = set()
    for acr, phrases in ACRONYM_PHRASES.items():
        if re.search(rf"\b{re.escape(acr.upper())}s?\b", raw):
            for phrase in phrases:
                for tok in re.findall(r"[a-z]{2,}", phrase.casefold()):
                    words.add(tok)
                    if not tok.endswith("s"):
                        words.add(tok + "s")
    return words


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
                if (
                    quota >= 2
                    and round_idx == quota - 1
                    and not any(
                        _doc_key(old) == d and int((old.get("metadata") or {}).get("page_number") or 0) == 1
                        for old in selected
                    )
                ):
                    p1_cand = next(
                        (
                            c for c in by_doc[d][round_idx:]
                            if int((c.get("metadata") or {}).get("page_number") or 0) == 1
                            and c["_base"] >= 0.25 * by_doc[d][0]["_base"]
                        ),
                        None,
                    )
                    if p1_cand is not None:
                        cand = p1_cand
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
