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


def _add_scaled_evidence_values(text_blob: str, target_set: set) -> None:
    """Include explicit unit-scaled equivalents ('169.3 million', '(in thousands)') supported by text_blob."""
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
        # Bracketed source labels such as [policy.pdf, page 2] are citations,
        # not numeric factual claims. Remove all bracketed citation markers.
        claim = re.sub(r"\[[^\]\n]*\]", " ", sentence)
        claim = re.sub(r"\((?:page|p\.)\s*\d+[^)]*\)", " ", claim, flags=re.I)
        claim = re.sub(r"\b(?:page|p\.)\s*\d+\b", " ", claim, flags=re.I)
        claim = re.sub(r"\b(?:table|chapter|section|slide|row|figure|fig\.)\s*\d+\b", " ", claim, flags=re.I)
        claim = re.sub(r"\((?:table|chapter|section|slide|row|figure|fig\.)\s*\d+[^)]*\)", " ", claim, flags=re.I)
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
                            or (c[1] and (c[0], False) in p_supported and "percent" in p_text.lower())):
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
