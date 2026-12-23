"""Evidence selection balancing relevance, coverage, redundancy and diversity.

All domain acronyms are learned dynamically from inline document definitions
(e.g. "Full Name (ACR)") or supplied via ``settings.custom_acronyms_json``.
All scoring weights and thresholds are read from ``app.core.config.settings``.
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

from app.core.config import settings

# Minimal structural English function-word filter (no domain-specific terms).
_STOP = {
    "the", "and", "for", "with", "what", "when", "where", "which", "who",
    "does", "from", "that", "this", "are", "was", "how", "about", "into",
    "you", "is", "a", "an", "of", "to", "in",
}

# Linguistic cues indicating cross-document / comparative intent.
_MULTI_DOCUMENT = re.compile(
    r"\b(compare|compared|comparing|comparison|contrast|differences?|differ|versus|vs\.?|each|"
    r"respectively|both|across|which documents?|every)\b",
    re.I,
)

# Populated dynamically from inline definitions found in documents (and optional
# ``settings.custom_acronyms_json``). Zero domain acronyms are hardcoded here.
ACRONYM_PHRASES: dict[str, tuple[str, ...]] = {}
_ACRONYM_REGEXES: dict[str, tuple[re.Pattern[str], ...]] = {}
_INLINE_DEFINED_ACRONYM_RE = re.compile(
    r"\b([A-Z][A-Za-z&'-]+(?:\s+(?:of|and|for|the|[A-Z][A-Za-z&'-]+)){1,6})\s*\(([A-Z]{2,8})\)"
)


def _load_configured_acronyms() -> None:
    raw = str(getattr(settings, "custom_acronyms_json", "") or "").strip()
    if not raw:
        return
    try:
        parsed = json.loads(raw)
    except Exception:
        return
    if not isinstance(parsed, dict):
        return
    for key, val in parsed.items():
        acr = str(key or "").strip().lower()
        phrases = tuple(
            str(p).strip().lower()
            for p in (val if isinstance(val, (list, tuple)) else [val])
            if str(p).strip()
        )
        if acr and phrases:
            _register_acronym(acr, phrases)


def _register_acronym(acr: str, phrases: tuple[str, ...]) -> None:
    key = acr.strip().lower()
    if not key:
        return
    existing = list(ACRONYM_PHRASES.get(key, ()))
    changed = False
    for phrase in phrases:
        p = phrase.strip().lower()
        if p and p not in existing:
            existing.append(p)
            changed = True
    if changed or key not in _ACRONYM_REGEXES:
        ACRONYM_PHRASES[key] = tuple(existing)
        _ACRONYM_REGEXES[key] = tuple(re.compile(rf"\b{re.escape(p)}\b", re.I) for p in existing)


_load_configured_acronyms()


_CONNECTORS = {"of", "and", "for", "the", "in", "on", "to", "with", "by"}
_CAP_PHRASE_RE = re.compile(r"\b[A-Z][A-Za-z&'-]+(?:\s+(?:of|and|for|the|[A-Z][A-Za-z&'-]+)){1,7}\b")


def _phrase_initialisms(phrase: str) -> set[str]:
    """Derive pure algorithmic initialisms from a capitalized multi-word phrase."""
    words = re.findall(r"[A-Za-z]+", phrase or "")
    if len(words) < 2:
        return set()
    all_init = "".join(w[0].lower() for w in words)
    content_words = [w for w in words if w.lower() not in _CONNECTORS]
    content_init = "".join(w[0].lower() for w in content_words) if len(content_words) >= 2 else ""
    out = set()
    if 2 <= len(all_init) <= 8:
        out.add(all_init)
    if content_init and 2 <= len(content_init) <= 8:
        out.add(content_init)
    return out


def learn_acronyms_from_pair(text_a: str, text_b: str) -> set[str]:
    """Dynamically match uppercase acronyms in one text to capitalized sub-phrases in either text.

    Zero hardcoded domain acronyms: works universally for any English phrase whose
    word initials match an uppercase acronym actually present (e.g. 'CEO' <->
    'Chief Executive Officer', 'SOC' <-> 'Security Operations Center').
    """
    a = str(text_a or "")
    b = str(text_b or "")
    acronyms = {m.lower() for m in re.findall(r"\b([A-Z]{2,8})s?\b", a + " " + b)}
    if not acronyms:
        return set()
    learned: set[str] = set()
    for m in _CAP_PHRASE_RE.finditer(a + " . " + b):
        tokens = m.group(0).strip().split()
        # Check every contiguous sub-window starting/ending on a capitalized word
        # so "President and Chief Executive Officer" extracts "Chief Executive Officer" -> "ceo".
        for i in range(len(tokens)):
            if tokens[i].lower() in _CONNECTORS:
                continue
            for j in range(i + 2, len(tokens) + 1):
                if tokens[j - 1].lower() in _CONNECTORS:
                    continue
                sub = " ".join(tokens[i:j])
                for init in _phrase_initialisms(sub):
                    if init in acronyms:
                        _register_acronym(init, (sub,))
                        learned.add(init)
    return learned


def learn_acronyms_from_text(text: str) -> set[str]:
    """Dynamically extract inline ``Full Phrase (ACR)`` definitions from document text."""
    normalized = re.sub(r"\s+", " ", text or "")
    if not normalized.strip():
        return set()
    learned: set[str] = set()
    for m in _INLINE_DEFINED_ACRONYM_RE.finditer(normalized):
        phrase = m.group(1).strip()
        acr = m.group(2).strip().lower()
        if acr and phrase:
            _register_acronym(acr, (phrase,))
            learned.add(acr)
    return learned


def matching_acronym_tokens(text: str) -> set[str]:
    """Return inline-defined and dynamically learned/configured acronyms supported by ``text``."""
    normalized = re.sub(r"\s+", " ", text or "")
    if not normalized.strip():
        return set()
    matched = learn_acronyms_from_text(normalized)
    for acr, patterns in list(_ACRONYM_REGEXES.items()):
        if any(pat.search(normalized) for pat in patterns):
            matched.add(acr)
    return matched


def expanded_acronym_words(text: str) -> set[str]:
    """Return expansion words for dynamically learned/configured acronyms present in ``text``."""
    raw = text or ""
    if not raw.strip():
        return set()
    learn_acronyms_from_text(raw)
    words: set[str] = set()
    for acr, phrases in list(ACRONYM_PHRASES.items()):
        if re.search(rf"\b{re.escape(acr.upper())}s?\b", raw):
            for phrase in phrases:
                for tok in re.findall(r"[a-z]{2,}", phrase.casefold()):
                    words.add(tok)
                    if not tok.endswith("s"):
                        words.add(tok + "s")
    return words


def _terms(text: str) -> set[str]:
    tokens = {
        t.lower()
        for t in re.findall(r"[\w-]+", text or "", flags=re.UNICODE)
        if len(t) > 2 and t.lower() not in _STOP
    }
    tokens.update(matching_acronym_tokens(text))
    return tokens


def _doc_key(item: dict) -> str:
    meta = item.get("metadata") or {}
    return str(meta.get("document_id") or meta.get("filename") or "")


def _page_key(item: dict) -> str:
    return str((item.get("metadata") or {}).get("source_location") or "")


def _base_page_key(item: dict) -> str:
    return re.sub(r"\s+visual\s+ocr$", "", _page_key(item), flags=re.I).strip().lower()


def select_evidence(
    requirement: str,
    hits: list[dict],
    max_chunks: int = 5,
    max_chars: int = 9000,
    multi_document: bool | None = None,
    per_document_min: int = 0,
) -> dict:
    rel_weight = float(getattr(settings, "evidence_rel_weight", 0.78))
    cov_weight = float(getattr(settings, "evidence_cov_weight", 0.27))
    dup_penalty = float(getattr(settings, "evidence_dup_penalty", 0.20))
    same_page_dup_penalty = float(getattr(settings, "evidence_same_page_dup_penalty", 0.65))
    doc_div_weight = float(getattr(settings, "evidence_doc_diversity_weight", 0.40))
    page_div_weight = float(getattr(settings, "evidence_page_diversity_weight", 0.04))
    p1_min_ratio = float(getattr(settings, "evidence_page1_min_ratio", 0.25))
    prefix_chars = int(getattr(settings, "evidence_sim_prefix_chars", 600))
    jaccard_min = float(getattr(settings, "evidence_jaccard_min", 0.30))
    quick_ratio_min = float(getattr(settings, "evidence_quick_ratio_min", 0.45))
    same_page_dup_ratio = float(getattr(settings, "evidence_same_page_dup_ratio", 0.55))
    same_page_skip_ratio = float(getattr(settings, "evidence_same_page_skip_ratio", 0.72))

    # Learn inline acronym definitions AND cross-text initialism matches dynamically
    # before tokenizing the query (zero hardcoded domain acronyms).
    all_hit_text = " ".join(str(hit.get("text") or "") for hit in hits)
    for hit in hits:
        learn_acronyms_from_text(str(hit.get("text") or ""))
    learn_acronyms_from_pair(requirement or "", all_hit_text)

    required = _terms(requirement)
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
        item["_sim_prefix"] = text[:prefix_chars].lower()
        item["_sim_words"] = set(re.findall(r"\w+", item["_sim_prefix"]))
        # Test for None explicitly so a legitimate rerank_score of 0.0 does not fall through.
        base = item.get("rerank_score")
        if base is None:
            base = item.get("similarity")
        item["_base"] = float(base) if base is not None else 0.0
        pool.append(item)

    max_base = max((item["_base"] for item in pool), default=0.0)
    selected, selected_ids, covered, chars = [], set(), set(), 0
    covered_docs, covered_pages = set(), set()
    max_chunks = max(1, int(max_chunks))
    quota = max(0, int(per_document_min or 0))
    if multi_document and quota > 0 and pool:
        by_doc: dict[str, list[dict]] = {}
        for item in pool:
            d = _doc_key(item)
            if d:
                by_doc.setdefault(d, []).append(item)
        for d in by_doc:
            by_doc[d].sort(key=lambda x: x["_base"], reverse=True)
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
                            c
                            for c in by_doc[d][round_idx:]
                            if int((c.get("metadata") or {}).get("page_number") or 0) == 1
                            and c["_base"] >= p1_min_ratio * by_doc[d][0]["_base"]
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
            t_low = item.get("_sim_prefix") or text[:prefix_chars].lower()
            t_words = item.get("_sim_words") or set()
            redundancy = 0.0
            for old in selected:
                o_words = old.get("_sim_words") or set()
                if t_words and o_words:
                    union_len = len(t_words | o_words)
                    if union_len and (len(t_words & o_words) / union_len) < jaccard_min:
                        continue
                o_low = old.get("_sim_prefix")
                if o_low is None:
                    o_low = (old.get("text", "") or "")[:prefix_chars].lower()
                    old["_sim_prefix"] = o_low
                sm = SequenceMatcher(None, t_low, o_low)
                if sm.quick_ratio() >= quick_ratio_min:
                    redundancy = max(redundancy, sm.ratio())
            doc = _doc_key(item)
            base_page = _base_page_key(item)
            is_ocr = bool(re.search(r"visual\s+ocr$", _page_key(item), re.I))
            same_page_clean_exists = bool(
                doc
                and base_page
                and any(
                    _doc_key(old) == doc
                    and _base_page_key(old) == base_page
                    and not re.search(r"visual\s+ocr$", _page_key(old), re.I)
                    for old in selected
                )
            )
            same_page_count = sum(
                1
                for old in selected
                if doc and base_page and _doc_key(old) == doc and _base_page_key(old) == base_page
            )
            same_page_dup = bool(
                same_page_count >= 1
                and (
                    redundancy >= same_page_dup_ratio
                    or (is_ocr and not about_ocr and same_page_clean_exists)
                    or same_page_count >= 2
                )
            )
            if (
                same_page_dup
                and (
                    redundancy >= same_page_skip_ratio
                    or (is_ocr and not about_ocr and same_page_clean_exists)
                    or same_page_count >= 2
                )
                and any(
                    c
                    for c in pool
                    if c is not item
                    and (c.get("id") or ((c.get("metadata") or {}).get("document_id"), c.get("text"))) not in selected_ids
                    and len(c.get("text", "")) <= max_chars
                    and chars + len(c.get("text", "")) <= max_chars
                    and not (_doc_key(c) == doc and _base_page_key(c) == base_page)
                )
            ):
                continue
            new_terms = (item["_terms"] & required) - covered
            coverage_gain = len(new_terms) / max(1, len(required))
            dup_weight = same_page_dup_penalty if same_page_dup else dup_penalty
            score = rel_weight * item["_base"] + cov_weight * coverage_gain - dup_weight * redundancy
            if multi_document and doc and doc not in covered_docs and max_base > 0:
                score += doc_div_weight * (item["_base"] / max_base)
            page = _page_key(item)
            if page and page not in covered_pages:
                score += page_div_weight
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

    # Preserve reranker relevance ordering so numeric citations stay stable.
    selected.sort(key=lambda item: item["_base"], reverse=True)

    for item in selected:
        item.pop("_terms", None)
        item.pop("_base", None)
        item.pop("_sim_prefix", None)
        item.pop("_sim_words", None)
    missing = sorted(required - covered)
    return {
        "hits": selected,
        "required_terms": sorted(required),
        "covered_terms": sorted(required & covered),
        "missing_terms": missing,
        "term_coverage": round(len(required & covered) / max(1, len(required)), 4),
        "evidence_found": bool(selected),
        "selected_characters": chars,
        "multi_document": multi_document,
        "selection_strategy": "relevance_coverage_redundancy_diversity",
    }
