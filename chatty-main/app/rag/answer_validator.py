"""Public answer validation adapter; syntax validation is not entailment proof."""
from decimal import Decimal, InvalidOperation
import re

from app.rag.citations import validate_citation_references, realign_numeric_citations, _sentences
from app.rag.numeric_utils import (
    HEADER_SCALE_RE,
    UNIT_MULTIPLIERS,
    _ABBREV_UNITS,
    _DATE_SPAN_RE,
    _add_scaled_evidence_values,
    _add_word_numbers,
    _canonical_numeric,
    _claim_number_unit,
    _claim_scaled_match,
    _scale_headers,
    extract_passage_numeric_sets,
    strip_non_claim_numeric_labels,
)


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
