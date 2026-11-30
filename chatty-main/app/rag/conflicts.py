"""Conservative heuristic to flag evidence pairs that deserve conflict review.

This is a warning signal, not a truth detector. Semantic conflict decisions remain
with the grounded answer stage, which must cite both statements and avoid silently
choosing one source.
"""
from __future__ import annotations
from decimal import Decimal, InvalidOperation
import re

from app.rag.answer_validator import extract_passage_numeric_sets

_STOP = {"the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "for", "in", "on", "and", "or", "with", "must", "may", "can", "should", "document", "policy"}
_NEGATION = {"not", "never", "no", "cannot", "can't", "prohibited", "forbidden", "disallowed", "without"}

def _terms(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z][a-z0-9-]*", (text or "").lower()) if len(t) > 2 and t not in _STOP}

def _base_source_location(location: str | None) -> str:
    loc = str(location or "").strip().lower()
    return re.sub(r"\s+visual\s+ocr$", "", loc).strip()


def _same_source_page(left: dict, right: dict) -> bool:
    lmeta = left.get("metadata") or {}
    rmeta = right.get("metadata") or {}
    ldoc = lmeta.get("document_id") or lmeta.get("filename")
    rdoc = rmeta.get("document_id") or rmeta.get("filename")
    lloc = _base_source_location(lmeta.get("source_location"))
    rloc = _base_source_location(rmeta.get("source_location"))
    return bool(ldoc and rdoc and ldoc == rdoc and lloc and rloc and lloc == rloc)


def _normalized_numeric_values(text: str) -> set[tuple[Decimal, bool]]:
    """Parse numeric claims with commas and scale units into comparable (Decimal, is_pct) pairs."""
    sets = extract_passage_numeric_sets(text or "")
    out: set[tuple[Decimal, bool]] = set()
    for raw_num, is_pct in sets["scaled"] | sets["unheaded"]:
        try:
            out.add((Decimal(raw_num), bool(is_pct)))
        except (InvalidOperation, ValueError):
            pass
    return out


def _numbers_match_within_scale_rounding(
    left_nums: set[tuple[Decimal, bool]],
    right_nums: set[tuple[Decimal, bool]],
) -> bool:
    """True when every value on each side matches an equivalent value (or <=0.2% cross-scale rounding) on the other."""
    def _has_match(val: Decimal, is_pct: bool, pool: set[tuple[Decimal, bool]]) -> bool:
        if (val, is_pct) in pool:
            return True
        if is_pct:
            return False
        for cand, cand_pct in pool:
            if cand_pct:
                continue
            hi = max(abs(val), abs(cand))
            if hi >= Decimal(1000) and min(abs(val), abs(cand)) >= Decimal(1000):
                if abs(val - cand) <= hi * Decimal("0.002"):
                    return True
        return False

    return (
        all(_has_match(v, p, right_nums) for v, p in left_nums)
        and all(_has_match(v, p, left_nums) for v, p in right_nums)
    )


def detect_potential_conflicts(hits: list[dict], max_pairs: int = 5) -> list[dict]:
    findings = []
    for i, left in enumerate(hits):
        lt = _terms(left.get("text", ""))
        if not lt: continue
        for right in hits[i + 1:]:
            if _same_source_page(left, right):
                continue
            rt = _terms(right.get("text", ""))
            shared = lt & rt
            denominator = max(1, min(len(lt), len(rt)))
            overlap = len(shared) / denominator
            if overlap < 0.55: continue
            ltext, rtext = left.get("text", ""), right.get("text", "")
            ln = bool(_NEGATION & _terms(ltext)); rn = bool(_NEGATION & _terms(rtext))
            lnums = _normalized_numeric_values(ltext)
            rnums = _normalized_numeric_values(rtext)
            reasons = []
            if ln != rn: reasons.append("opposite polarity/negation signal")
            if lnums and rnums and not _numbers_match_within_scale_rounding(lnums, rnums):
                reasons.append("different numeric values")
            # Only report a candidate when there is an observable disagreement cue.
            if reasons:
                findings.append({"left_filename": left.get("metadata", {}).get("filename"),
                    "left_location": left.get("metadata", {}).get("source_location"),
                    "right_filename": right.get("metadata", {}).get("filename"),
                    "right_location": right.get("metadata", {}).get("source_location"),
                    "shared_terms": sorted(shared)[:12], "signals": reasons})
                if len(findings) >= max_pairs: return findings
    return findings
