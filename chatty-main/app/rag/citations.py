"""Citation reference validation against the exact evidence supplied to the model."""
from __future__ import annotations
import re

_SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+[\"'”’)]*)?")
_NUMERIC_REF = re.compile(r"\[\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\]")
_ANY_BRACKET = re.compile(r"\[([^\]\n]+)\]")
_FILENAME = re.compile(r"\.(?:pdf|docx?|txt|md|xlsx?|pptx?|csv|html?)\b", re.I)
_BRACKET_SEGMENT = re.compile(r"\[[^\]\n]*\]")
_URL = re.compile(
    r"\b(?:https?://|www\.)[^\s<>()]+"
    r"|\b(?:[A-Z0-9-]+\.)+[A-Z]{2,}(?:/[^\s<>()]*)?",
    re.I,
)

_DECIMAL = re.compile(r"(?:\b\d+|\B)(?:\.\d+)+\b")
_FILENAME_EXT = re.compile(
    r"\b[A-Za-z0-9_.-]+\.(?:pdf|docx?|txt|md|xlsx?|xlsm|pptx?|csv|html?|json|jsonl|xml|ya?ml|log|eml|ods|odt|rtf|png|jpe?g|webp|bmp|tiff?)\b",
    re.I,
)
_INITIAL = re.compile(r"\b[A-Za-z]\.")
_ABBREVIATION = re.compile(
    r"\b(?:Mr|Ms|Mrs|Dr|Prof|Ph|Inc|Ltd|Pvt|Corp|Co|vs|Rs|No|Fig|Eq|Sec|Ch|Vol|St|Sr|Jr|etc|al|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|e\.g|i\.e|U\.S|U\.K|U\.S\.A)\.",
    re.I,
)
_LIST_ENUM_DOT = re.compile(r"(?:(?<=^)|(?<=[\s:]))\d{1,2}\.(?=\s+[A-Za-z\"'(])", re.M)

# Bracketed text that is formatting rather than a source claim.
_BRACKET_ALLOW = {
    "sic", "note", "table", "page", "figure", "excerpt", "emphasis added",
    "ed", "ed.", "eds", "eds.", "author", "tr", "trans",
}

# A bare list marker ("1.", "2)", "(3)", "-", "•") carries no claim.
_ENUMERATOR_ONLY = re.compile(r"^\s*(?:[-•*]|\(\d{1,2}\)|\d{1,2}\s*[.)])\s*$")
# A list introduction ends with a colon or dash optionally followed by the first
# enumerator ("These steps are: 1."). The enumerated items that follow are the
# claims that need citations; the lead-in itself asserts nothing.
_LEAD_IN_TAIL = re.compile(
    r"[:\-\u2013\u2014]\s*(?:\(\d{1,2}\)|\d{1,2}\s*[.)]|[a-z]\s*[.)])?\s*$")


def _is_absence_disclaimer(sentence: str) -> bool:
    """True when a sentence purely states that an item is absent from the evidence."""
    s = (sentence or "").strip()
    if not s or _NUMERIC_REF.search(s):
        return False
    return bool(re.search(
        r"(?:\bnot\s+(?:specified|mentioned|provided|stated|included|found|disclosed|available|addressed|covered)\b"
        r"[^.!?\n]{0,90}\b(?:in|from)\s+(?:the\s+)?(?:provided|retrieved|uploaded|given)?\s*(?:evidence|document|documents|passage|passages|text|context|source|sources|data)\b"
        r"|\b(?:evidence|document|documents|passage|passages|context)\s+(?:does|do)\s+not\s+"
        r"(?:specify|mention|provide|state|include|contain|address|cover)\b"
        r"|\bno\s+(?:direct\s+)?(?:answer|comparison|information|details?)\s+(?:can\s+be|are|is)\s+(?:directly\s+)?(?:supported|available|found|provided)\b)",
        s,
        re.I,
    ))


def _norm_filename_token(name: str) -> str:
    return re.sub(r"\s+\.", ".", re.sub(r"\s+", " ", str(name or ""))).strip().lower()


def _is_structural_fragment(sentence: str) -> bool:
    """True when a sentence is a list lead-in or marker, not a factual claim.

    Requiring its own citation discarded otherwise fully sourced answers whose
    only uncited "sentence" was a lead-in such as "These steps are: 1.".
    """
    stripped = _BRACKET_SEGMENT.sub(" ", sentence or "").strip()
    if not stripped or _ENUMERATOR_ONLY.match(stripped):
        return True
    return bool(_LEAD_IN_TAIL.search(stripped))


def _sentences(text: str) -> list[str]:
    """Split into sentences without breaking citations or URLs.

    A filename citation such as "[policy.pdf, page 2]" contains a full stop that
    is not a sentence boundary.
    """
    text = text or ""
    stashed: dict[str, str] = {}

    def stash(match):
        key = f"\x00{len(stashed)}\x00"
        stashed[key] = match.group(0)
        return key

    masked = _BRACKET_SEGMENT.sub(stash, text)
    masked = re.sub(r"(?:^|(?<=[\s\"'(]))[A-Za-z0-9](?:(?!\.\s)[A-Za-z0-9 _().-]){1,120}\.(?:pdf|docx?|txt|csv|xlsx?|md)\b", stash, masked, flags=re.I)

    def stash_url(match):
        value = match.group(0)
        trailing = ""
        while value and value[-1] in ".,;:!?":
            trailing = value[-1] + trailing
            value = value[:-1]
        key = f"\x00{len(stashed)}\x00"
        stashed[key] = value
        return key + trailing

    # Stash filenames before URLs/decimals so versioned names like report_v2.1.pdf stay intact.
    masked = _FILENAME_EXT.sub(stash, masked)
    # Domain periods are part of URLs, not sentence boundaries.
    masked = _URL.sub(stash_url, masked)
    masked = _DECIMAL.sub(stash, masked)
    masked = _INITIAL.sub(stash, masked)
    masked = _ABBREVIATION.sub(stash, masked)
    masked = _LIST_ENUM_DOT.sub(stash, masked)
    parts = [part.strip() for part in _SENTENCE.findall(masked) if part.strip()]
    restored = []
    for part in parts:
        for key, original in stashed.items():
            part = part.replace(key, original)
        restored.append(part)
    return restored or ([text] if text else [])


def _content_words(sentence: str) -> int:
    """Count substantive words, ignoring bracketed citations and digits."""
    stripped = _BRACKET_SEGMENT.sub(" ", sentence or "")
    return len(re.findall(r"[A-Za-z]{2,}", stripped))


def cite_verbatim_urls(answer: str, sources: list[dict]) -> str:
    """Attach evidence refs to URL sentences only when the URL is verbatim evidence."""
    if not answer or not sources:
        return answer or ""
    sentences = _sentences(answer)
    repaired = []
    for sentence in sentences:
        urls = [m.group(0).rstrip(".,;:!?]}").casefold() for m in _URL.finditer(sentence)]
        if urls and not _NUMERIC_REF.search(sentence):
            refs = []
            for index, source in enumerate(sources, 1):
                source_text = (source.get("context_text") or source.get("text") or "").casefold()
                if any(url in source_text for url in urls):
                    refs.append(index)
            if refs:
                citation = "[" + ", ".join(map(str, refs)) + "]"
                sentence = re.sub(r"([.!?])([\"'”’)]*)$", citation + r"\1\2", sentence)
                if not re.search(r"[.!?][\"'”’)]*$", sentence):
                    sentence += " " + citation
        repaired.append(sentence)
    return " ".join(repaired)


_CITATION_MATCH_STOP = {
    "about", "after", "again", "also", "and", "are", "because", "been", "being",
    "between", "both", "but", "can", "could", "does", "each", "for", "from", "had",
    "has", "have", "into", "its", "more", "most", "not", "only", "other", "our",
    "over", "same", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "under", "was", "were",
    "what", "when", "where", "which", "who", "will", "with", "would", "your",
}


def normalize_citation_punctuation(text: str) -> str:
    """Move trailing post-period citations inside the sentence punctuation and drop bare citation lines."""
    if not text:
        return ""
    # "word. [1]" or "word. [1, 2]" -> "word [1]." (avoids splitting "[1]" into an uncited orphan sentence)
    cleaned = re.sub(
        r"([.!?][\"'”’)]*)\s+(\[\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\])(?=\s*(?:$|\n|[A-Z0-9\"'(]))",
        r" \2\1",
        text,
    )
    # Collapse duplicate adjacent identical citations like "[1] [1]"
    cleaned = re.sub(r"(\[\s*\d+\s*\])\s*\1", r"\1", cleaned)
    return cleaned


def cite_supported_uncited_sentences(answer: str, sources: list[dict]) -> str:
    """Attach a source only when an uncited factual sentence matches its text.

    This is a formatting recovery for omitted citations, not a support verdict:
    low lexical matches are left untouched and the normal verifier still has to
    accept the cited claim. It never invents a new claim or a source number.
    """
    if not answer or not sources:
        return answer or ""

    answer = normalize_citation_punctuation(answer)
    repaired = []
    for sentence in _sentences(answer):
        existing_refs = [int(value) for group in re.findall(
            r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]", sentence)
                         for value in group.split(",")]
        invalid_refs = [value for value in existing_refs if value < 1 or value > len(sources)]
        if invalid_refs:
            # Models sometimes copy page numbers as reference IDs. Discard only
            # out-of-range numeric refs; the source is reselected below from
            # sentence-to-passage lexical support.
            sentence = re.sub(r"\[\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\]", "", sentence)
        elif _NUMERIC_REF.search(sentence) or _content_words(sentence) < 3:
            repaired.append(sentence)
            continue
        claim_terms = {
            term.casefold() for term in re.findall(r"[A-Za-z0-9]{3,}",
                                                     _BRACKET_SEGMENT.sub(" ", sentence))
            if term.casefold() not in _CITATION_MATCH_STOP
        }
        if len(claim_terms) < 2:
            repaired.append(sentence)
            continue
        ranked_sources = []
        for index, source in enumerate(sources, 1):
            text = source.get("context_text") or source.get("text") or source.get("supporting_text") or ""
            source_terms = {term.casefold() for term in re.findall(r"[A-Za-z0-9]{3,}", text)}
            overlap = claim_terms & source_terms
            coverage = len(overlap) / len(claim_terms)
            is_ocr = bool(re.search(r"visual\s+ocr$", str((source.get("metadata") or {}).get("source_location") or ""), re.I))
            ranked_sources.append((index, overlap, coverage, 0 if is_ocr else 1))
        remaining = set(claim_terms)
        selected = []
        has_strong_anchor = bool(re.search(r"\b[A-Z]{2,}\b|\d", _BRACKET_SEGMENT.sub(" ", sentence)))
        min_useful = 1 if (len(claim_terms) <= 4 and has_strong_anchor) else 2
        while remaining and len(selected) < 4:
            best = max(ranked_sources,
                       key=lambda item: (len(item[1] & remaining), item[2], item[3]),
                       default=None)
            if best is None:
                break
            source_number, overlap, _, _ = best
            useful = overlap & remaining
            if len(useful) < min_useful:
                break
            selected.append(source_number)
            remaining.difference_update(useful)
            ranked_sources = [item for item in ranked_sources if item[0] != source_number]
            min_useful = 2
            if (len(claim_terms) - len(remaining)) / len(claim_terms) >= 0.7:
                break
        if selected and (len(claim_terms) - len(remaining)) / len(claim_terms) >= 0.25:
            citation = "[" + ", ".join(map(str, selected)) + "]"
            sentence = re.sub(r"([.!?])([\"'”’)]*)$",
                              f" {citation}\\1\\2", sentence)
            if not _NUMERIC_REF.search(sentence):
                sentence += f" {citation}"
        repaired.append(sentence)
    return " ".join(repaired)


def realign_entity_citations(answer: str, sources: list[dict]) -> str:
    """Ensure non-numeric claims also cite the passage with strongest lexical/clean-text support."""
    if not answer or not sources:
        return answer or ""
    repaired = []
    for sentence in _sentences(normalize_citation_punctuation(answer)):
        refs = [int(x) for m in re.finditer(r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]", sentence)
                for x in re.findall(r"\d+", m.group(1))]
        valid_refs = [r for r in refs if 1 <= r <= len(sources)]
        if not valid_refs:
            repaired.append(sentence)
            continue
        clean = _BRACKET_SEGMENT.sub(" ", sentence)
        claim_terms = {
            t.casefold() for t in re.findall(r"[A-Za-z0-9]{3,}", clean)
            if t.casefold() not in _CITATION_MATCH_STOP
        }
        if len(claim_terms) < 2:
            repaired.append(sentence)
            continue
        # Explicit 'page N' hint in sentence (e.g. 'on page 65 [2]') -> align to matching non-OCR source Page N
        page_hint = re.search(r"\bpage\s+(\d+)\b", clean, re.I)
        if page_hint:
            wanted_loc = f"page {page_hint.group(1)}"
            hint_idx = next(
                (
                    i for i, s in enumerate(sources, 1)
                    if str((s.get("metadata") or {}).get("source_location") or "").strip().lower() == wanted_loc
                    and len(claim_terms & {t.casefold() for t in re.findall(r"[A-Za-z0-9]{3,}", str(s.get("context_text") or s.get("text") or ""))}) / len(claim_terms) >= 0.45
                ),
                None,
            )
            if hint_idx is not None and valid_refs != [hint_idx]:
                stripped = _NUMERIC_REF.sub("", sentence)
                stripped = re.sub(r"\s+([.!?])", r"\1", stripped).strip()
                new_sentence = re.sub(r"([.!?][\"'”’)]*)$", f" [{hint_idx}]\\1", stripped)
                if not _NUMERIC_REF.search(new_sentence):
                    new_sentence += f" [{hint_idx}]"
                repaired.append(new_sentence)
                continue

        # Prune spurious cross-document refs from multi-ref brackets [2, 6] when primary ref(s) cover >= 0.50 and extra doc has < 0.20 overlap
        if len(valid_refs) >= 2:
            per_ref = []
            for r in valid_refs:
                s_obj = sources[r - 1]
                s_txt = str(s_obj.get("context_text") or s_obj.get("text") or "")
                s_terms = {t.casefold() for t in re.findall(r"[A-Za-z0-9]{3,}", s_txt)}
                s_cov = len(claim_terms & s_terms) / len(claim_terms)
                s_fn = str((s_obj.get("metadata") or {}).get("filename") or "").lower()
                per_ref.append((r, s_cov, s_fn))
            best_cov = max(c for _, c, _ in per_ref)
            best_fns = {fn for _, c, fn in per_ref if c >= max(0.50, best_cov - 0.10)}
            filtered_refs = [r for r, c, fn in per_ref if fn in best_fns or c >= 0.35]
            if best_fns and filtered_refs and len(filtered_refs) < len(valid_refs):
                cit = "[" + ", ".join(map(str, filtered_refs)) + "]"
                stripped = _NUMERIC_REF.sub("", sentence)
                stripped = re.sub(r"\s+([.!?])", r"\1", stripped).strip()
                sentence = re.sub(r"([.!?][\"'”’)]*)$", f" {cit}\\1", stripped)
                if not _NUMERIC_REF.search(sentence):
                    sentence += f" {cit}"
                valid_refs = filtered_refs

        cited_terms = set()
        for r in valid_refs:
            src_txt = str(sources[r - 1].get("context_text") or sources[r - 1].get("text") or "")
            cited_terms |= {t.casefold() for t in re.findall(r"[A-Za-z0-9]{3,}", src_txt)}
        current_cov = len(claim_terms & cited_terms) / len(claim_terms)
        # If current cited passage(s) already cover >= 80% of terms and aren't superseded by a non-OCR identical page, keep as-is.
        best_idx = None
        best_score = (current_cov, 0)
        for idx, src in enumerate(sources, 1):
            src_txt = str(src.get("context_text") or src.get("text") or "")
            sterms = {t.casefold() for t in re.findall(r"[A-Za-z0-9]{3,}", src_txt)}
            cov = len(claim_terms & sterms) / len(claim_terms)
            is_ocr = bool(re.search(r"visual\s+ocr$", str((src.get("metadata") or {}).get("source_location") or ""), re.I))
            cand_score = (cov, 0 if is_ocr else 1)
            if cov >= current_cov + 0.15 and cand_score > best_score:
                best_score = cand_score
                best_idx = idx
        if best_idx is not None and best_idx not in valid_refs:
            if current_cov < 0.55 and len(valid_refs) == 1:
                new_sentence = re.sub(r"\[\s*" + str(valid_refs[0]) + r"\s*\]", f"[{best_idx}]", sentence, count=1)
            else:
                merged = sorted(set(valid_refs) | {best_idx})
                cit = "[" + ", ".join(map(str, merged)) + "]"
                stripped = _NUMERIC_REF.sub("", sentence)
                stripped = re.sub(r"\s+([.!?])", r"\1", stripped).strip()
                new_sentence = re.sub(r"([.!?][\"'”’)]*)$", f" {cit}\\1", stripped)
                if not _NUMERIC_REF.search(new_sentence):
                    new_sentence += f" {cit}"
            repaired.append(new_sentence)
        else:
            repaired.append(sentence)
    return " ".join(repaired)


def realign_numeric_citations(answer: str, sources: list[dict], question: str = "") -> str:
    """Re-align citations on sentences with numeric claims to the evidence passages
    that actually contain those figures.

    Small local LLMs frequently extract correct numerical data from retrieved
    evidence but misattribute the citation marker (e.g. citing [4] when the
    figure appeared in passage [1], or citing the last passage index).
    If a sentence contains numeric claims that are not present in its cited
    passage(s), this searches the retrieved sources for the passage that
    contains the figures and has matching lexical context, re-aligning the
    citation to the true source.
    """
    if not answer or not sources:
        return answer or ""

    from decimal import Decimal, InvalidOperation
    from app.rag.numeric_utils import _add_scaled_evidence_values

    def canonical(value):
        raw = str(value).replace(",", "").strip()
        try:
            number = Decimal(raw.rstrip("%"))
            normalized = format(number.normalize(), "f")
            return normalized, raw.endswith("%")
        except (InvalidOperation, ValueError):
            return raw.casefold(), raw.endswith("%")

    question_numbers = re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", question or "")
    question_allowed = {canonical(v) for v in question_numbers}

    source_data = []
    for idx, src in enumerate(sources, 1):
        text = str(src.get("context_text") or src.get("text") or "")
        nums = re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", text)
        canon_nums = {canonical(v) for v in nums}
        _add_scaled_evidence_values(text, canon_nums)
        terms = {
            t.casefold() for t in re.findall(r"[A-Za-z]{3,}", text)
            if t.casefold() not in _CITATION_MATCH_STOP
        }
        source_data.append({
            "index": idx,
            "text": text,
            "canon_nums": canon_nums,
            "terms": terms,
        })

    sentences = _sentences(answer)
    repaired = []

    for sentence in sentences:
        existing_refs = [
            int(x)
            for m in re.finditer(r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]", sentence)
            for x in re.findall(r"\d+", m.group(1))
        ]
        valid_refs = [r for r in existing_refs if 1 <= r <= len(sources)]

        from app.rag.numeric_utils import strip_non_claim_numeric_labels
        claim = strip_non_claim_numeric_labels(sentence)
        sentence_numbers = re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", claim)

        if not sentence_numbers:
            repaired.append(sentence)
            continue

        substantive_nums = [
            n for n in sentence_numbers
            if canonical(n) not in question_allowed
        ]
        if not substantive_nums:
            repaired.append(sentence)
            continue

        currently_cited_nums = set()
        for ref in valid_refs:
            currently_cited_nums.update(source_data[ref - 1]["canon_nums"])

        unsupported_nums = [
            n for n in substantive_nums
            if canonical(n) not in currently_cited_nums
            and not (canonical(n)[1] and (canonical(n)[0], False) in currently_cited_nums)
            and not (not canonical(n)[1] and (canonical(n)[0], True) in currently_cited_nums and "percent" in sentence.lower())
        ]

        if not unsupported_nums:
            repaired.append(sentence)
            continue

        claim_terms = {
            term.casefold() for term in re.findall(r"[A-Za-z]{3,}", claim)
            if term.casefold() not in _CITATION_MATCH_STOP
        }

        candidates = []
        for s in source_data:
            s_idx = s["index"]
            matched_unsupported = [
                n for n in unsupported_nums
                if canonical(n) in s["canon_nums"]
                or (canonical(n)[1] and (canonical(n)[0], False) in s["canon_nums"])
                or (not canonical(n)[1] and (canonical(n)[0], True) in s["canon_nums"])
            ]
            if not matched_unsupported:
                continue

            matched_all = [
                n for n in substantive_nums
                if canonical(n) in s["canon_nums"]
                or (canonical(n)[1] and (canonical(n)[0], False) in s["canon_nums"])
                or (not canonical(n)[1] and (canonical(n)[0], True) in s["canon_nums"])
            ]

            term_overlap = claim_terms & s["terms"]
            term_score = len(term_overlap) / max(1, len(claim_terms))

            score = (
                len(matched_unsupported) / len(unsupported_nums),
                len(matched_all) / len(substantive_nums),
                term_score,
                -s_idx,
            )
            candidates.append((score, s_idx))

        if not candidates:
            repaired.append(sentence)
            continue

        candidates.sort(key=lambda c: c[0], reverse=True)
        best_idx = candidates[0][1]

        supported_by_existing = [
            n for n in substantive_nums
            if canonical(n) in currently_cited_nums
            or (canonical(n)[1] and (canonical(n)[0], False) in currently_cited_nums)
            or (not canonical(n)[1] and (canonical(n)[0], True) in currently_cited_nums and "percent" in sentence.lower())
        ]

        new_sentence = sentence
        if not valid_refs:
            citation = f"[{best_idx}]"
            new_sentence = re.sub(r"([.!?])([\"'”’)]*)$", f" {citation}\\1\\2", new_sentence)
            if not _NUMERIC_REF.search(new_sentence):
                new_sentence += f" {citation}"
        elif not supported_by_existing:
            # Existing citations supported NONE of the numbers! Replace them with best_idx
            if len(valid_refs) == 1:
                old_cite = re.search(r"\[\s*" + str(valid_refs[0]) + r"\s*\]", new_sentence)
                if old_cite:
                    new_sentence = new_sentence[:old_cite.start()] + f"[{best_idx}]" + new_sentence[old_cite.end():]
                else:
                    new_sentence = re.sub(r"\[\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\]", f"[{best_idx}]", new_sentence, count=1)
            else:
                cleaned_sent = _NUMERIC_REF.sub("", new_sentence)
                cleaned_sent = re.sub(r"\s+([.!?])", r"\1", cleaned_sent).strip()
                citation = f"[{best_idx}]"
                new_sentence = re.sub(r"([.!?])([\"'”’)]*)$", f" {citation}\\1\\2", cleaned_sent)
                if not _NUMERIC_REF.search(new_sentence):
                    new_sentence += f" {citation}"
        else:
            merged_refs = sorted(set(valid_refs) | {best_idx})
            citation = "[" + ", ".join(map(str, merged_refs)) + "]"
            cleaned_sent = _NUMERIC_REF.sub("", new_sentence)
            cleaned_sent = re.sub(r"\s+([.!?])", r"\1", cleaned_sent).strip()
            new_sentence = re.sub(r"([.!?])([\"'”’)]*)$", f" {citation}\\1\\2", cleaned_sent)
            if not _NUMERIC_REF.search(new_sentence):
                new_sentence += f" {citation}"

        repaired.append(new_sentence)

    return " ".join(repaired)


def _filter_document_section_sentences(answer: str) -> list[str]:
    """Return sentences expected to carry [n] document citations when mixed provenance headers exist."""
    doc_sentences: list[str] = []
    in_general_section = False
    for raw_line in (answer or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        heading_low = re.sub(r"[*_#:()]+", " ", stripped).strip().lower()
        heading_low = re.sub(r"\s+", " ", heading_low)
        if heading_low.startswith(("additional general knowledge", "general knowledge", "synthesis interpretation", "synthesis & interpretation", "comparison & synthesis", "model interpretation")) and len(heading_low) <= 45:
            in_general_section = True
            continue
        if heading_low.startswith(("from the uploaded document", "from the document", "document evidence")) and len(heading_low) <= 45:
            in_general_section = False
            continue
        if in_general_section:
            continue
        doc_sentences.extend(_sentences(stripped))
    return doc_sentences


def validate_citation_references(
    answer: str,
    source_count: int,
    source_labels: list[str] | None = None,
    *,
    allow_uncited_general: bool = False,
) -> dict:
    """Validate numeric evidence references [1], [2], etc.; report, do not guess."""
    answer = answer or ""
    # Accept both individual references ([1] [2]) and a comma-separated list
    # ([1, 2]). Small local models often vary this formatting despite the prompt.
    refs = []
    for match in re.finditer(r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]", answer):
        refs.extend(int(value.strip()) for value in match.group(1).split(","))
    invalid = sorted({n for n in refs if n < 1 or n > source_count})
    valid = sorted({n for n in refs if 1 <= n <= source_count})
    labels = source_labels or []
    # Catch explicit filename-style citations that name a source not in the evidence.
    known = {_norm_filename_token(x) for x in labels if x}
    filename_cites = re.findall(
        r"(?:\[|\()([^\]\()\n]+\.(?:pdf|docx?|txt|md|xlsx?|pptx?|csv|html?))(?:,|\]|\))",
        answer, flags=re.I)
    unknown_labels = sorted({
        name.strip() for name in filename_cites
        if _norm_filename_token(name) not in known
        and not any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", _norm_filename_token(name))
            for k in known if len(k) >= 4
        )
    })
    # Bracketed text that is neither a numeric reference nor a known filename is
    # a phantom citation: small models sometimes copy editorial markers from the
    # source (for example "[editorial_note]") and present them as sources.
    phantom = []
    for match in _ANY_BRACKET.finditer(answer):
        content = match.group(1).strip()
        if not content or _NUMERIC_REF.fullmatch(match.group(0)):
            continue
        # Markdown links use brackets for their visible URL label; they are
        # links, not fabricated source labels. Their factual claims still need
        # a numeric evidence citation, checked independently below.
        after = answer[match.end():]
        if (_URL.fullmatch(content) or re.match(r"\s*\]\(", after)):
            continue
        if content.lower() in _BRACKET_ALLOW or _FILENAME.search(content):
            continue
        # Bracketed numbers (e.g. HSN code [84716060], years [2024], currency values [₹21.28]) are data, not source citations
        clean_num = re.sub(r"[,\s.₹$€£%+-]", "", content)
        if clean_num and clean_num.isdigit():
            continue
        # Multi-word inline legal/template/prose brackets (e.g. "[or limited liability partnership or llp]",
        # "[enter date here]", "[insert company name]") are document content, not phantom source citations.
        words = re.findall(r"[A-Za-z0-9']+", content)
        if len(words) >= 4 and not re.search(
            r"\b(?:source|sources|doc|docs|document|ref|reference|cite|citation|footnote|page|sec|section|chapter)\b",
            content,
            flags=re.I,
        ):
            continue
        if re.match(r"^(?:enter|insert|specify|select|delete|omit|redacted)\b", content, flags=re.I):
            continue
        phantom.append(content)
    phantom = sorted(set(phantom))
    # Report citation density: a long factual sentence with no reference at all
    # is a coverage gap even when the answer contains one valid citation. List
    # lead-ins and bare enumerators are structural, not factual, so they do not
    # need a citation of their own.
    if allow_uncited_general and source_count > 0:
        target_sentences = _filter_document_section_sentences(answer)
    elif allow_uncited_general and source_count == 0:
        target_sentences = []
    else:
        target_sentences = _sentences(answer)
    present = bool(refs)
    factual = [s for s in target_sentences
               if _content_words(s) >= 3
               and not _is_structural_fragment(s)
               and not (present and _is_absence_disclaimer(s))]
    uncited = [s[:120] for s in factual if not _NUMERIC_REF.search(s)]
    if allow_uncited_general and source_count == 0:
        coverage = 1.0
    else:
        coverage = round(1 - (len(uncited) / len(factual)), 3) if factual else 0.0
    prose_without_cites = _BRACKET_SEGMENT.sub(" ", answer)
    has_substantive_text = bool(re.search(r"[A-Za-z0-9]{2,}", prose_without_cites))
    if allow_uncited_general and source_count == 0:
        references_valid = bool(has_substantive_text and not invalid and not unknown_labels and not phantom)
    elif allow_uncited_general:
        doc_requires_cite = len(factual) > 0
        references_valid = bool((present or not doc_requires_cite) and has_substantive_text and not invalid and not unknown_labels and not phantom)
    else:
        references_valid = bool(present and has_substantive_text and not invalid and not unknown_labels and not phantom)
    fully_cited = coverage == 1.0
    return {
        "valid": references_valid and fully_cited,
        "references_valid": references_valid,
        "fully_cited": fully_cited,
        "references_found": valid,
        "invalid_reference_numbers": invalid,
        "unknown_source_labels": unknown_labels,
        "phantom_labels": phantom,
        "uncited_sentences": uncited,
        "citation_present": present,
        "citation_coverage": coverage,
    }
