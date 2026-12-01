"""Public answer validation adapter; syntax validation is not entailment proof."""
from decimal import Decimal, InvalidOperation
import re

from app.rag.citations import validate_citation_references, realign_numeric_citations, _sentences


def _canonical_numeric(value) -> tuple[str, bool]:
    raw = str(value).replace(",", "").strip()
    try:
        number = Decimal(raw.rstrip("%"))
        normalized = format(number.normalize(), "f")
        return normalized, raw.endswith("%")
    except (InvalidOperation, ValueError):
        return raw.casefold(), raw.endswith("%")


_WORD_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_WORD_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000}
_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
}
_ALL_NUM_WORDS = set(_WORD_UNITS) | set(_WORD_TENS) | set(_WORD_SCALES) | set(_ORDINAL_WORDS) | {"and"}


def _add_word_numbers(text_blob: str, target_set: set) -> None:
    """Parse spelled-out English numbers (e.g. 'twenty-five', 'ten thousand') into target_set."""
    tokens = re.findall(r"[a-z]+", (text_blob or "").lower())
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _ORDINAL_WORDS:
            target_set.add((str(_ORDINAL_WORDS[tok]), False))
        # Only start multi-word number parsing on an actual unit/ten word (not bare 'million'/'thousands' after digits)
        if tok not in _WORD_UNITS and tok not in _WORD_TENS:
            i += 1
            continue
        total = 0
        current = 0
        consumed = False
        j = i
        while j < len(tokens):
            w = tokens[j]
            if w == "and" and consumed and j + 1 < len(tokens) and (tokens[j + 1] in _WORD_UNITS or tokens[j + 1] in _WORD_TENS):
                j += 1
                continue
            if w in _WORD_UNITS:
                current += _WORD_UNITS[w]
                consumed = True
            elif w in _WORD_TENS:
                current += _WORD_TENS[w]
                consumed = True
            elif w == "hundred":
                current = (current or 1) * 100
                consumed = True
            elif w in ("thousand", "million", "billion"):
                total += (current or 1) * _WORD_SCALES[w]
                current = 0
                consumed = True
            else:
                break
            j += 1
        if consumed:
            val = total + current
            target_set.add((str(val), False))
            i = j
        else:
            i += 1


UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "thousand": Decimal(1000),
    "million": Decimal(1000000),
    "billion": Decimal(1000000000),
}
_ABBREV_UNITS = {"k": "thousand", "m": "million", "b": "billion"}
HEADER_SCALE_RE = re.compile(
    r"\b(?:in|amounts?\s+in)\s+(thousand|million|billion)s\b|"
    r"\(\s*(?:\$|USD|EUR|GBP|INR|₹)?\s*in\s+(thousand|million|billion)s\b",
    re.I,
)


def _scale_headers(text_blob: str) -> list[tuple[int, Decimal]]:
    """Return sorted (char_offset, multiplier) entries for '(in thousands/millions/billions)' headers."""
    headers: list[tuple[int, Decimal]] = []
    for hm in HEADER_SCALE_RE.finditer(text_blob or ""):
        unit = (hm.group(1) or hm.group(2) or "").lower()
        mult = UNIT_MULTIPLIERS.get(unit)
        if mult is not None:
            headers.append((hm.start(), mult))
    return headers


_MONTH_RE = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
)
_DATE_SPAN_RE = re.compile(
    rf"\b{_MONTH_RE}\s+\d{{1,2}}(?:\s*,\s*\d{{4}})?\b|\b\d{{1,2}}\s+{_MONTH_RE}(?:\s+\d{{4}})?\b",
    re.I,
)


def extract_passage_numeric_sets(text_blob: str) -> dict[str, set]:
    """Collect raw, unit-scaled, and unheaded numeric value sets from a single evidence passage."""
    raw_set: set = set()
    scaled_set: set = set()
    unheaded_set: set = set()
    blob = text_blob or ""
    _add_word_numbers(blob, raw_set)
    _add_word_numbers(blob, unheaded_set)
    if re.search(r"(?:\|\s*—|—\s*\||\b(?:nil|none)\b)", blob, re.I):
        raw_set.add(("0", False))
        unheaded_set.add(("0", False))

    date_spans = [dm.span() for dm in _DATE_SPAN_RE.finditer(blob)]
    headers = _scale_headers(blob)
    explicit_spans: list[tuple[int, int]] = []
    for sm in re.finditer(r"(?<![\w])([-+]?\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion)s?\b", blob, re.I):
        explicit_spans.append(sm.span())
        try:
            val = Decimal(sm.group(1).replace(",", ""))
            mult = UNIT_MULTIPLIERS[sm.group(2).lower()]
            scaled_set.add(_canonical_numeric(format((val * mult).normalize(), "f")))
        except (InvalidOperation, ValueError):
            pass
    for am in re.finditer(r"[$€£¥₹]\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*([KMB])\b", blob):
        explicit_spans.append(am.span())
        try:
            val = Decimal(am.group(1).replace(",", ""))
            mult = UNIT_MULTIPLIERS[_ABBREV_UNITS[am.group(2).lower()]]
            scaled_set.add(_canonical_numeric(format((val * mult).normalize(), "f")))
        except (InvalidOperation, ValueError):
            pass

    for nm in re.finditer(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", blob):
        raw_ev = nm.group(0)
        canon = _canonical_numeric(raw_ev)
        raw_set.add(canon)
        if canon[1]:  # percentages stay unscaled
            unheaded_set.add(canon)
            continue
        in_explicit = any(s <= nm.start() and nm.end() <= e for s, e in explicit_spans)
        if in_explicit:
            continue
        in_date = any(s <= nm.start() and nm.end() <= e for s, e in date_spans)
        if headers and not in_date:
            preceding = [mult for pos, mult in headers if pos <= nm.start()]
            header_mult = preceding[-1] if preceding else headers[0][1]
            try:
                val = Decimal(raw_ev.replace(",", ""))
                if abs(val) >= 1 and not (1900 <= val <= 2100 and "." not in raw_ev and "," not in raw_ev):
                    scaled_set.add(_canonical_numeric(format((val * header_mult).normalize(), "f")))
                    continue
            except (InvalidOperation, ValueError):
                pass
        unheaded_set.add(canon)
    return {"raw": raw_set, "scaled": scaled_set, "unheaded": unheaded_set}


def _add_scaled_evidence_values(text_blob: str, target_set: set) -> None:
    """Include explicit unit-scaled equivalents ('169.3 million', '(in thousands/millions/billions)') supported by text_blob."""
    sets = extract_passage_numeric_sets(text_blob)
    target_set.update(sets["scaled"])
    _add_word_numbers(text_blob, target_set)


def _claim_number_unit(claim_text: str, raw_number: str) -> str | None:
    """Return 'thousand'|'million'|'billion' only when directly attached to `raw_number` in `claim_text`."""
    if not claim_text or not raw_number:
        return None
    esc = re.escape(raw_number)
    m = re.search(rf"(?<![\w]){esc}\s*(thousand|million|billion)s?\b", claim_text, re.I)
    if m:
        return m.group(1).lower()
    m_abbr = re.search(rf"[$€£¥₹]\s*{esc}\s*([KMB])\b", claim_text)
    if m_abbr:
        return _ABBREV_UNITS[m_abbr.group(1).lower()]
    m_rng = re.search(
        rf"(?<![\w]){esc}\s*(?:to|and|[-–])\s*(?:[$€£¥₹]\s*)?\d[\d,]*(?:\.\d+)?\s*(thousand|million|billion)s?\b",
        claim_text,
        re.I,
    )
    if m_rng:
        return m_rng.group(1).lower()
    return None


def _claim_scaled_match(
    claim_text: str,
    raw_number: str,
    supported_set: set,
    canonical_fn,
    scaled_targets: set | None = None,
) -> bool:
    """True when a numeric claim with an explicit scale word matches supported scaled targets."""
    unit = _claim_number_unit(claim_text, raw_number)
    if not unit:
        return False
    try:
        val = Decimal(raw_number.replace(",", "").rstrip("%"))
    except (InvalidOperation, ValueError):
        return False
    mult = UNIT_MULTIPLIERS[unit]
    scaled = val * mult
    targets = scaled_targets if scaled_targets is not None else supported_set
    if canonical_fn(format(scaled.normalize(), "f")) in targets:
        return True
    exp = val.as_tuple().exponent
    dp = max(0, -exp) if isinstance(exp, int) else 0
    # Allow 1- or 2-decimal rounding when converting units (e.g. 315,289 thousand -> 315.3 million)
    for s_num, is_pct in targets:
        if is_pct:
            continue
        try:
            cand = Decimal(s_num)
            if abs(scaled) >= Decimal(1000) and abs(cand) >= Decimal(1000) and abs(cand - scaled) <= abs(cand) * Decimal("0.0015"):
                return True
            if dp in (0, 1, 2) and abs(cand) >= mult * Decimal("0.1"):
                if round(cand / mult, dp) == val:
                    return True
        except (InvalidOperation, ValueError):
            pass
    return False


def strip_non_claim_numeric_labels(text: str) -> str:
    """Strip citations, page numbers, and hierarchical section/figure/table labels before numeric auditing."""
    claim = re.sub(r"\[[^\]\n]*\]", " ", str(text or ""))
    claim = re.sub(r"\((?:pages?|pp?\.|evidence|source)\s*\d+(?:\s*[-–]\s*\d+)?[^)]*\)", " ", claim, flags=re.I)
    claim = re.sub(r"\b(?:pages?|pp?\.|evidence)\s*\d+(?:\s*[-–]\s*\d+)?\b", " ", claim, flags=re.I)
    _label_pat = r"(?:tables?|chapters?|sections?|slides?|rows?|figures?|fig\.|notes?|items?|clauses?|box(?:es)?)\s*[\dIVXLCDM]+(?:\.[\dA-Za-z]+)*(?:\s*[-–]\s*[\dA-Za-z.]+)?"
    claim = re.sub(rf"\(\s*{_label_pat}[^)]*\)", " ", claim, flags=re.I)
    claim = re.sub(rf"\b{_label_pat}\b", " ", claim, flags=re.I)
    # Strip trailing source/footnote reference numbers like "Source: WHO (12)"
    claim = re.sub(r"\b(?:source|ref\.?|note)\s*:\s*[^.\n(]*\(\d{1,3}\)", " ", claim, flags=re.I)
    claim = re.sub(r"(?:^|\n)\s*(?:\(\d{1,2}\)|\d{1,2}\s*[.)])\s*", " ", claim)
    claim = re.sub(r":\s*\d{1,2}\s*$", ":", claim)
    return claim


def validate_answer(
    answer: str,
    source_count: int,
    source_labels: list[str] | None = None,
    *,
    allow_uncited_general: bool = False,
) -> dict:
    return validate_citation_references(
        answer, source_count, source_labels, allow_uncited_general=allow_uncited_general
    )


def validate_numeric_claims(answer: str, evidence: list[dict], question: str = "") -> dict:
    """Fail-closed check that numeric claims occur in their cited evidence.

    This is a literal-value check, not semantic verification. It intentionally
    does not infer unit conversions or validate computed results. Calculation
    answers are validated by the separate evidence-calculation path.
    Numbers explicitly provided in the user's question are treated as premises
    rather than ungrounded claims.
    Numbers representing valid arithmetic combinations (sums, differences, margins)
    from operands cited in evidence are verified when arithmetic is requested.
    """
    canonical = _canonical_numeric

    question_numbers = re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", question or "")
    question_allowed = {canonical(v) for v in question_numbers}

    _ARITHMETIC_CUE = re.compile(
        r"\b(?:differ|difference|increase|decrease|growth|change|sum|total|margin|minus|plus|"
        r"between|percentage|percent|add|subtract|combined|lower|higher|greater|smaller|larger|fewer|compared)\b",
        re.I,
    )
    is_arithmetic_question = bool(_ARITHMETIC_CUE.search(question or ""))

    issues = []
    sentences = _sentences(answer or "")
    for sentence in sentences:
        sentence = re.sub(r"^\s*\d+[.)]\s*", "", sentence).strip()
        if not sentence:
            continue
        refs = []
        for match in re.finditer(r"\[\s*(\d{1,3}(?:\s*,\s*\d{1,3})*)\s*\]", sentence):
            refs.extend(int(x) for x in re.findall(r"\d+", match.group(1)))
        # Strip citations, page/section/figure/table structural labels, and ordinals.
        claim = strip_non_claim_numeric_labels(sentence)
        if re.fullmatch(r"[\s\d.)(:;-]*", claim):
            continue
        numbers = re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", claim)
        if not numbers:
            continue
        cited_passages = [
            str(evidence[index - 1].get("context_text") or evidence[index - 1].get("text") or "")
            for index in sorted(set(refs))
            if 1 <= index <= len(evidence)
        ]
        cited_text = " ".join(cited_passages)
        evidence_numbers = re.findall(
            r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", cited_text
        )
        supported = set()
        scaled_only = set()
        unheaded_raw = set()
        for p_blob in cited_passages:
            psets = extract_passage_numeric_sets(p_blob)
            supported.update(psets["raw"])
            scaled_only.update(psets["scaled"])
            unheaded_raw.update(psets["unheaded"])
        supported_with_scaled = supported | scaled_only

        is_calc_sentence = is_arithmetic_question or bool(_ARITHMETIC_CUE.search(sentence))
        if is_calc_sentence and (evidence_numbers or question_numbers):
            operands = []
            seen_ops = set()
            for raw_num in list(evidence_numbers) + list(question_numbers):
                try:
                    val = Decimal(raw_num.replace(",", "").rstrip("%"))
                    if val not in seen_ops:
                        seen_ops.add(val)
                        operands.append(val)
                except (InvalidOperation, ValueError):
                    pass
            operands = operands[:40]
            derived = set()
            for i, a in enumerate(operands):
                for j, b in enumerate(operands):
                    if i <= j:
                        total_val = a + b
                        derived.add(canonical(format(total_val.normalize(), "f")))
                        derived.add(canonical(format(round(total_val, 2).normalize(), "f")))
                        prod_val = a * b
                        derived.add(canonical(format(prod_val.normalize(), "f")))
                        derived.add(canonical(format(round(prod_val, 2).normalize(), "f")))
                    if i != j:
                        diff = abs(a - b)
                        derived.add(canonical(format(diff.normalize(), "f")))
                        derived.add(canonical(format(round(diff, 2).normalize(), "f")))
                        if b != 0:
                            ratio = a / b
                            for dp in (0, 1, 2):
                                derived.add(canonical(format(round(ratio, dp).normalize(), "f")))
                            share_pct = abs(a / b) * Decimal(100)
                            for dp in (0, 1, 2):
                                s_pct = format(round(share_pct, dp).normalize(), "f")
                                derived.add(canonical(s_pct + "%"))
                                derived.add(canonical(s_pct))
                        base = b if b != 0 else (a if a != 0 else None)
                        if base:
                            pct = abs(a - b) / abs(base) * Decimal(100)
                            for dp in (0, 1, 2):
                                s_pct = format(round(pct, dp).normalize(), "f")
                                derived.add(canonical(s_pct + "%"))
                                derived.add(canonical(s_pct))
            supported.update(derived)
            supported_with_scaled.update(derived)

        for number in numbers:
            c = canonical(number)
            if c in question_allowed:
                continue
            explicit_unit = _claim_number_unit(claim, number)
            if explicit_unit is not None and not c[1]:
                is_supported = _claim_scaled_match(
                    claim, number, supported_with_scaled, canonical,
                    scaled_targets=(scaled_only | unheaded_raw),
                )
            else:
                is_supported = (
                    c in supported_with_scaled
                    or (not c[1] and (c[0], True) in supported_with_scaled and "percent" in sentence.lower())
                    or (c[1] and (c[0], False) in supported_with_scaled and "percent" in cited_text.lower())
                )
            if not is_supported:
                found_in_passages = []
                for p_idx, p_item in enumerate(evidence, 1):
                    p_text = str(p_item.get("context_text") or p_item.get("text") or "")
                    psets = extract_passage_numeric_sets(p_text)
                    p_all = psets["raw"] | psets["scaled"]
                    p_targets = psets["scaled"] | psets["unheaded"]
                    if explicit_unit is not None and not c[1]:
                        p_ok = _claim_scaled_match(claim, number, p_all, canonical, scaled_targets=p_targets)
                    else:
                        p_ok = (
                            c in p_all
                            or (not c[1] and (c[0], True) in p_all and "percent" in sentence.lower())
                            or (c[1] and (c[0], False) in p_all and "percent" in p_text.lower())
                        )
                    if p_ok:
                        found_in_passages.append(p_idx)

                issue = {
                    "sentence": sentence,
                    "number": number,
                    "citation_refs": sorted(set(refs)),
                    "reason": "numeric value is not present in the cited evidence",
                }
                if found_in_passages:
                    issue["found_in_passages"] = found_in_passages
                issues.append(issue)
    return {"valid": not issues, "unsupported_numeric_claims": issues}
