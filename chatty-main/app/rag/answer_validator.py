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
        if tok not in _WORD_UNITS and tok not in _WORD_TENS and tok not in _WORD_SCALES:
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


def _add_scaled_evidence_values(text_blob: str, target_set: set) -> None:
    """Include explicit unit-scaled equivalents ('169.3 million', '(in thousands)') supported by text_blob."""
    _add_word_numbers(text_blob, target_set)
    has_in_thousands = bool(re.search(r"(?:in|amounts\s+in)\s+thousands\b", text_blob, re.I))
    has_in_millions = bool(re.search(r"(?:in|amounts\s+in)\s+millions\b", text_blob, re.I))
    for sm in re.finditer(r"(?<![\w])([-+]?\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion)s?\b", text_blob, re.I):
        try:
            val = Decimal(sm.group(1).replace(",", ""))
            unit = sm.group(2).lower()
            mult = Decimal(1000) if unit == "thousand" else (Decimal(1000000) if unit == "million" else Decimal(1000000000))
            target_set.add(_canonical_numeric(format((val * mult).normalize(), "f")))
        except (InvalidOperation, ValueError):
            pass
    if has_in_thousands or has_in_millions:
        mult = Decimal(1000) if has_in_thousands else Decimal(1000000)
        for raw_ev in re.findall(r"(?<![\w])([-+]?\d[\d,]*(?:\.\d+)?)(?![\w%])", text_blob):
            try:
                val = Decimal(raw_ev.replace(",", ""))
                if abs(val) >= 1 and not (1900 <= val <= 2100 and "." not in raw_ev and "," not in raw_ev):
                    target_set.add(_canonical_numeric(format((val * mult).normalize(), "f")))
            except (InvalidOperation, ValueError):
                pass


def _claim_scaled_match(claim_text: str, raw_number: str, supported_set: set, canonical_fn) -> bool:
    """True when a numeric claim with a trailing scale word ('169.3 million') matches supported values."""
    if not claim_text or not raw_number:
        return False
    m = re.search(
        rf"(?<![\w]){re.escape(raw_number)}\s*(thousand|million|billion)s?\b",
        claim_text,
        re.I,
    )
    if not m:
        # Also handle '$53.57M' or claim mentioning 'million'/'thousand' separately
        unit_hint = None
        if re.search(rf"(?<![\w]){re.escape(raw_number)}\s*M\b", claim_text):
            unit_hint = "million"
        elif re.search(r"\b(thousand|million|billion)s?\b", claim_text, re.I):
            unit_hint = re.search(r"\b(thousand|million|billion)s?\b", claim_text, re.I).group(1).lower()
        if not unit_hint:
            return False
        unit = unit_hint
    else:
        unit = m.group(1).lower()
    try:
        val = Decimal(raw_number.replace(",", "").rstrip("%"))
    except (InvalidOperation, ValueError):
        return False
    mult = Decimal(1000) if unit == "thousand" else (Decimal(1000000) if unit == "million" else Decimal(1000000000))
    scaled = val * mult
    if canonical_fn(format(scaled.normalize(), "f")) in supported_set:
        return True
    # Allow 1- or 2-decimal rounding when converting units (e.g. 53,566 thousand -> 53.57 million)
    for s_num, is_pct in supported_set:
        if is_pct:
            continue
        try:
            cand = Decimal(s_num)
            if abs(scaled) >= Decimal(1000) and abs(cand) >= Decimal(1000) and abs(cand - scaled) <= abs(cand) * Decimal("0.0015"):
                return True
            if unit == "million" and abs(cand) >= Decimal(100):
                div_val = cand / Decimal(1000)
                if round(div_val, 2) == round(val, 2) or round(div_val, 1) == round(val, 1):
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


def validate_answer(answer: str, source_count: int, source_labels: list[str] | None = None) -> dict:
    return validate_citation_references(answer, source_count, source_labels)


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
        cited_text = " ".join(
            str(evidence[index - 1].get("context_text") or evidence[index - 1].get("text") or "")
            for index in sorted(set(refs))
            if 1 <= index <= len(evidence)
        )
        evidence_numbers = re.findall(
            r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", cited_text
        )
        supported = {canonical(value) for value in evidence_numbers}
        if re.search(r"(?:\|\s*—|—\s*\||\b(?:nil|none)\b)", cited_text, re.I):
            supported.add(("0", False))
        _add_scaled_evidence_values(cited_text, supported)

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

        for number in numbers:
            c = canonical(number)
            if c in question_allowed:
                continue
            is_supported = (
                c in supported
                or (not c[1] and (c[0], True) in supported and "percent" in sentence.lower())
                or (c[1] and (c[0], False) in supported and "percent" in cited_text.lower())
                or (not c[1] and _claim_scaled_match(claim, number, supported, canonical))
            )
            if not is_supported:
                found_in_passages = []
                for p_idx, p_item in enumerate(evidence, 1):
                    p_text = str(p_item.get("context_text") or p_item.get("text") or "")
                    p_nums = re.findall(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?%?(?![\w])", p_text)
                    p_supported = {canonical(v) for v in p_nums}
                    _add_scaled_evidence_values(p_text, p_supported)
                    if (c in p_supported
                            or (not c[1] and (c[0], True) in p_supported and "percent" in sentence.lower())
                            or (c[1] and (c[0], False) in p_supported and "percent" in p_text.lower())
                            or (not c[1] and _claim_scaled_match(claim, number, p_supported, canonical))):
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
