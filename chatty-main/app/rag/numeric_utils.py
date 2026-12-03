"""Shared numeric normalization, scale parsing, and label stripping helpers."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re

UNIT_MULTIPLIERS: dict[str, Decimal] = {
    "thousand": Decimal(1000),
    "million": Decimal(1000000),
    "billion": Decimal(1000000000),
}
_ABBREV_UNITS = {"k": "thousand", "m": "million", "b": "billion"}
HEADER_SCALE_RE = re.compile(
    r"\b(?:in|amounts?\s+in)\s+(thousand|million|billion)s\b|"
    r"\(\s*(?:\$|USD|EUR|GBP|INR)?\s*in\s+(thousand|million|billion)s\b",
    re.I,
)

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

_MONTH_RE = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\.?"
)
_DATE_SPAN_RE = re.compile(
    rf"\b{_MONTH_RE}\s+\d{{1,2}}(?:\s*,\s*\d{{4}})?\b|\b\d{{1,2}}\s+{_MONTH_RE}(?:\s+\d{{4}})?\b",
    re.I,
)


def _canonical_numeric(value) -> tuple[str, bool]:
    raw = str(value).replace(",", "").strip()
    try:
        number = Decimal(raw.rstrip("%"))
        normalized = format(number.normalize(), "f")
        return normalized, raw.endswith("%")
    except (InvalidOperation, ValueError):
        return raw.casefold(), raw.endswith("%")


def _add_word_numbers(text_blob: str, target_set: set) -> None:
    """Parse spelled-out English numbers (e.g. 'twenty-five', 'ten thousand') into target_set."""
    tokens = re.findall(r"[a-z]+", (text_blob or "").lower())
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _ORDINAL_WORDS:
            target_set.add((str(_ORDINAL_WORDS[tok]), False))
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


def _scale_headers(text_blob: str) -> list[tuple[int, Decimal]]:
    """Return sorted (char_offset, multiplier) entries for '(in thousands/millions/billions)' headers."""
    headers: list[tuple[int, Decimal]] = []
    for hm in HEADER_SCALE_RE.finditer(text_blob or ""):
        unit = (hm.group(1) or hm.group(2) or "").lower()
        mult = UNIT_MULTIPLIERS.get(unit)
        if mult is not None:
            headers.append((hm.start(), mult))
    return headers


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
        if canon[1]:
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
    claim = re.sub(r"\b(?:source|ref\.?|note)\s*:\s*[^.\n(]*\(\d{1,3}\)", " ", claim, flags=re.I)
    claim = re.sub(r"(?:^|\n)\s*(?:\(\d{1,2}\)|\d{1,2}\s*[.)])\s*", " ", claim)
    claim = re.sub(r":\s*\d{1,2}\s*$", ":", claim)
    return claim
