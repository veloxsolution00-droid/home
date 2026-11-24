"""Citation reference validation against the exact evidence supplied to the model."""
from __future__ import annotations
import re

_SENTENCE = re.compile(r"[^.!?]+[.!?]?")
_NUMERIC_REF = re.compile(r"\[\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\]")
_ANY_BRACKET = re.compile(r"\[([^\]\n]+)\]")
_FILENAME = re.compile(r"\.(?:pdf|docx?|txt|md|xlsx?|pptx?|csv|html?)\b", re.I)
_BRACKET_SEGMENT = re.compile(r"\[[^\]\n]*\]")
_URL = re.compile(
    r"\b(?:https?://|www\.)[^\s<>()]+"
    r"|\b(?:[A-Z0-9-]+\.)+[A-Z]{2,}(?:/[^\s<>()]*)?",
    re.I,
)
_CITATION = re.compile(
    r"\[\s*\d{1,3}(?:\s*,\s*\d{1,3})*\s*\]"
    r"|\[[^\]\n]*\.(?:pdf|docx?|txt|md|xlsx?|pptx?|csv|html?)[^\]\n]*\]",
    re.I,
)

_DECIMAL = re.compile(r"(?:\b\d+|\B)(?:\.\d+)+\b")
_FILENAME_EXT = re.compile(
    r"\b[A-Za-z0-9_.-]+\.(?:pdf|docx?|txt|md|xlsx?|xlsm|pptx?|csv|html?|json|jsonl|xml|ya?ml|log|eml|ods|odt|rtf|png|jpe?g|webp|bmp|tiff?)\b",
    re.I,
)
_INITIAL = re.compile(r"\b[A-Za-z]\.")
_ABBREVIATION = re.compile(
    r"\b(?:Mr|Ms|Mrs|Dr|Prof|Inc|Ltd|Corp|Co|vs|Rs|No|Fig|Eq|Sec|Ch|Vol|St|Sr|Jr|etc|al|Jan|Feb|Mar|Apr|Aug|Sept?|Oct|Nov|Dec|e\.g|i\.e|U\.S|U\.K)\.",
    re.I,
)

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
                source_text = (source.get("text") or "").casefold()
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


def cite_supported_uncited_sentences(answer: str, sources: list[dict]) -> str:
    """Attach a source only when an uncited factual sentence matches its text.

    This is a formatting recovery for omitted citations, not a support verdict:
    low lexical matches are left untouched and the normal verifier still has to
    accept the cited claim. It never invents a new claim or a source number.
    """
    if not answer or not sources:
        return answer or ""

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
            term.casefold() for term in re.findall(r"[A-Za-z]{3,}",
                                                     _BRACKET_SEGMENT.sub(" ", sentence))
            if term.casefold() not in _CITATION_MATCH_STOP
        }
        if len(claim_terms) < 2:
            repaired.append(sentence)
            continue
        ranked_sources = []
        for index, source in enumerate(sources, 1):
            text = source.get("text") or source.get("supporting_text") or ""
            source_terms = {term.casefold() for term in re.findall(r"[A-Za-z]{3,}", text)}
            overlap = claim_terms & source_terms
            coverage = len(overlap) / len(claim_terms)
            ranked_sources.append((index, overlap, coverage))
        remaining = set(claim_terms)
        selected = []
        while remaining and len(selected) < 4:
            best = max(ranked_sources,
                       key=lambda item: (len(item[1] & remaining), item[2]),
                       default=None)
            if best is None:
                break
            source_number, overlap, _ = best
            useful = overlap & remaining
            if len(useful) < 2:
                break
            selected.append(source_number)
            remaining.difference_update(useful)
            ranked_sources = [item for item in ranked_sources if item[0] != source_number]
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

        claim = re.sub(r"\[[^\]\n]*\]", " ", sentence)
        claim = re.sub(r"\((?:page|p\.)\s*\d+[^)]*\)", " ", claim, flags=re.I)
        claim = re.sub(r"\b(?:page|p\.)\s*\d+\b", " ", claim, flags=re.I)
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


def validate_citation_references(answer: str, source_count: int, source_labels: list[str] | None = None) -> dict:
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
    known = {str(x).lower() for x in labels if x}
    filename_cites = re.findall(
        r"(?:\[|\()([^\]\()\n]+\.(?:pdf|docx?|txt|md|xlsx?|pptx?|csv|html?))(?:,|\]|\))",
        answer, flags=re.I)
    unknown_labels = sorted({name.strip() for name in filename_cites if name.strip().lower() not in known})
    # Bracketed text that is neither a numeric reference nor a known filename is
    # a phantom citation: small models sometimes copy editorial markers from the
    # source (for example "[UVAstudstaff]") and present them as sources.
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
        phantom.append(content)
    phantom = sorted(set(phantom))
    # Report citation density: a long factual sentence with no reference at all
    # is a coverage gap even when the answer contains one valid citation. List
    # lead-ins and bare enumerators are structural, not factual, so they do not
    # need a citation of their own.
    factual = [s for s in _sentences(answer)
               if _content_words(s) >= 3 and not _is_structural_fragment(s)]
    uncited = [s[:120] for s in factual if not _NUMERIC_REF.search(s)]
    coverage = round(1 - (len(uncited) / len(factual)), 3) if factual else 0.0
    # The answer/verifier contract uses passage numbers, not display filenames.
    # A filename label may be recognized for diagnostics, but it cannot map a
    # claim to an exact evidence block and therefore cannot satisfy citation
    # coverage or the presence requirement on its own.
    present = bool(refs)
    # Separate two independent questions:
    #  * references_valid: every citation the answer does carry is legal (in
    #    range, not a phantom label, not an unknown filename) and at least one
    #    citation is present. This is what makes an answer trustworthy enough to
    #    return at all.
    #  * fully_cited: additionally, every factual sentence carries a citation.
    # Treating the second as a hard requirement discarded correct, evidence-
    # grounded answers whenever the local model omitted a single citation.
    prose_without_cites = _BRACKET_SEGMENT.sub(" ", answer)
    has_substantive_text = bool(re.search(r"[A-Za-z0-9]{2,}", prose_without_cites))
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
