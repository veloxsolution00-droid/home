"""Multi-document comparison, field extraction, and cross-period analysis.

Implements PRD §6.11 and Tech Plan §14:
- Extract structured field observations per document and reporting period
- Semantic comparability validation (prevent illegal conversions/comparisons)
- Pairwise comparison with delta, percentage change, and trend detection
- Conflict detection across reporting periods and sources
"""
from __future__ import annotations

import re
import hashlib
from typing import Any

# Retain existing prompt instructions for full backward compatibility
def comparison_instructions() -> str:
    return ("Compare requested items using the same criteria. Cite evidence for each side, "
            "mark missing criteria as 'not found in the supplied documents', and do not treat "
            "missing information as proof that a feature or rule does not exist.")


_PERIOD_PATTERN = re.compile(
    r"\b(?:FY\s*20\d{2}(?:[-/]\d{2,4})?|20\d{2}|Q[1-4](?:\s*20\d{2})?)\b",
    re.IGNORECASE
)

_NUMERIC_FIELD_PATTERN = re.compile(
    r"(?P<field>[A-Za-z][A-Za-z0-9\s/_\-]{2,35}?)\s*(?::|=|\bis\b|\bwas\b|\bof\b)\s*"
    r"(?P<currency>[\$€£₹]|USD|EUR|GBP|INR)?\s*"
    r"(?P<sign>-|\+)?\s*"
    r"(?P<value>\d[\d,]*(?:\.\d+)?)\s*"
    r"(?P<multiplier>(?:trillion|billion|million|thousand|[kmbt])\b)?\s*"
    r"(?P<unit>%|[A-Za-z]+)?",
    re.IGNORECASE
)

_CURRENCY_ALIASES = {
    "$": "USD", "usd": "USD", "us$": "USD",
    "₹": "INR", "inr": "INR", "rs": "INR", "rs.": "INR",
    "€": "EUR", "eur": "EUR",
    "£": "GBP", "gbp": "GBP",
}

def _normalize_currency(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().lower()
    return _CURRENCY_ALIASES.get(cleaned, raw.strip().upper())

def _normalize_period(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", "", raw.strip().upper())
    return cleaned

_MULTIPLIERS = {
    "k": 1_000.0,
    "thousand": 1_000.0,
    "m": 1_000_000.0,
    "million": 1_000_000.0,
    "b": 1_000_000_000.0,
    "billion": 1_000_000_000.0,
    "t": 1_000_000_000_000.0,
    "trillion": 1_000_000_000_000.0,
}

_STOP_FIELDS = frozenset({
    "page", "chapter", "section", "part", "table", "figure", "volume",
    "version", "step", "level", "note", "item", "article", "clause"
})


def _normalize_field_name(raw: str) -> str:
    # Strip period tokens (e.g. FY 2024, 2025, Q1) from field names so cross-period
    # observations ("FY 2024 Total Revenue" vs "FY2025 Total Revenue") align under
    # the same canonical field while retaining their separate `period` metadata.
    cleaned = _PERIOD_PATTERN.sub(" ", raw or "")
    cleaned = re.sub(r"[_\-]+", " ", cleaned.lower().strip())
    cleaned = re.sub(r"\b(the|a|an|for|in)\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def extract_field_observations(
    text: str,
    document_id: str = "",
    document_name: str = "",
    source_location: str | None = None
) -> list[dict[str, Any]]:
    """Extract structured quantitative and factual field observations from a text snippet."""
    if not text:
        return []

    observations: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for line in text.splitlines():
        line_clean = line.strip()
        if not line_clean:
            continue

        period_match = _PERIOD_PATTERN.search(line_clean)
        detected_period = _normalize_period(period_match.group(0)) if period_match else None

        for match in _NUMERIC_FIELD_PATTERN.finditer(line_clean):
            field_raw = match.group("field").strip()
            norm_field = _normalize_field_name(field_raw)

            if len(norm_field) < 3 or norm_field in _STOP_FIELDS:
                continue

            raw_val = match.group("value").replace(",", "")
            try:
                num_val = float(raw_val)
            except ValueError:
                continue

            if match.group("sign") == "-":
                num_val = -num_val

            multiplier_str = (match.group("multiplier") or "").lower()
            if multiplier_str in _MULTIPLIERS:
                num_val *= _MULTIPLIERS[multiplier_str]

            currency = match.group("currency") or None
            unit = match.group("unit") or None
            if unit and unit.lower() in _MULTIPLIERS:
                unit = None

            dedup_key = f"{document_id}:{norm_field}:{num_val}:{detected_period}:{unit}:{currency}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            obs_hash = hashlib.sha256(dedup_key.encode("utf-8")).hexdigest()[:12]
            observations.append({
                "observation_id": f"obs_{obs_hash}",
                "field_name": norm_field,
                "raw_field": field_raw,
                "numeric_value": round(num_val, 4),
                "currency": currency.strip() if currency else None,
                "unit": unit.lower() if unit else None,
                "period": detected_period,
                "document_id": document_id,
                "document_name": document_name or document_id,
                "source_location": source_location,
                "context": line_clean[:180],
            })

    return observations


def compare_fields(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group field observations and produce pairwise cross-document/period comparisons.
    
    Adheres strictly to PRD §6.11:
    - Never converts or compares mismatched currencies or incompatible units
    - Calculates absolute delta and percentage change when units match
    - Identifies trend direction: increase, decrease, constant
    - Flags conflicting values reported for the same document and period
    """
    if len(observations) < 2:
        return []

    by_field: dict[str, list[dict[str, Any]]] = {}
    for obs in observations:
        by_field.setdefault(obs["field_name"], []).append(obs)

    comparisons: list[dict[str, Any]] = []

    for field, obs_list in by_field.items():
        if len(obs_list) < 2:
            continue

        for i in range(len(obs_list)):
            for j in range(i + 1, len(obs_list)):
                a, b = obs_list[i], obs_list[j]

                # Distinct comparison pair (different documents or different periods)
                same_doc = (a["document_id"] == b["document_id"] and bool(a["document_id"]))
                same_period = (a.get("period") == b.get("period") and a.get("period") is not None)

                val_a = a["numeric_value"]
                val_b = b["numeric_value"]

                # Check comparability: normalized currency and unit must match
                curr_a, curr_b = a.get("currency"), b.get("currency")
                norm_curr_a = _normalize_currency(curr_a)
                norm_curr_b = _normalize_currency(curr_b)
                unit_a, unit_b = a.get("unit"), b.get("unit")

                curr_mismatch = (norm_curr_a != norm_curr_b and (norm_curr_a is not None or norm_curr_b is not None))
                unit_mismatch = (unit_a != unit_b and (unit_a is not None or unit_b is not None))

                if curr_mismatch or unit_mismatch:
                    comparisons.append({
                        "field": field,
                        "document_a": a["document_name"],
                        "period_a": a.get("period"),
                        "value_a": val_a,
                        "document_b": b["document_name"],
                        "period_b": b.get("period"),
                        "value_b": val_b,
                        "comparable": False,
                        "incomparability_reason": "currency_mismatch" if curr_mismatch else "unit_mismatch",
                        "delta": None,
                        "pct_change": None,
                        "trend": "incomparable",
                        "conflict": False,
                        "source_a": a.get("source_location"),
                        "source_b": b.get("source_location"),
                    })
                    continue

                # Comparable
                delta = round(val_b - val_a, 4)
                pct_change = round((delta / abs(val_a)) * 100.0, 2) if val_a != 0.0 else None

                if delta > 0:
                    trend = "increase"
                elif delta < 0:
                    trend = "decrease"
                else:
                    trend = "constant"

                # Conflict: same document and same period but different reported values
                conflict = (same_doc and same_period and delta != 0.0)

                comparisons.append({
                    "field": field,
                    "document_a": a["document_name"],
                    "period_a": a.get("period"),
                    "value_a": val_a,
                    "document_b": b["document_name"],
                    "period_b": b.get("period"),
                    "value_b": val_b,
                    "currency": curr_a,
                    "unit": unit_a,
                    "comparable": True,
                    "delta": delta,
                    "pct_change": pct_change,
                    "trend": trend,
                    "conflict": conflict,
                    "source_a": a.get("source_location"),
                    "source_b": b.get("source_location"),
                })

    return comparisons


def extract_observations_from_sources(sources: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract all field observations from retrieved evidence sources and compute comparisons."""
    all_observations: list[dict[str, Any]] = []
    for src in sources:
        text = src.get("supporting_text") or src.get("text") or ""
        doc_id = src.get("document_id") or ""
        doc_name = src.get("filename") or src.get("document_name") or doc_id
        loc = src.get("source_location") or (f"Page {src['page']}" if "page" in src else None)
        obs = extract_field_observations(text, document_id=doc_id, document_name=doc_name, source_location=loc)
        all_observations.extend(obs)

    comparisons = compare_fields(all_observations)
    return all_observations, comparisons

def detect_missing_fields(
    observations: list[dict[str, Any]],
    expected_documents: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Identify comparable fields present in some selected documents but missing in others."""
    docs = list(dict.fromkeys(
        expected_documents or [obs["document_name"] for obs in observations if obs.get("document_name")]
    ))
    if len(docs) < 2:
        return []
    fields_by_doc: dict[str, set[str]] = {d: set() for d in docs}
    for obs in observations:
        d = obs.get("document_name")
        if d in fields_by_doc:
            fields_by_doc[d].add(obs["field_name"])
    all_fields = sorted({f for fs in fields_by_doc.values() for f in fs})
    missing: list[dict[str, Any]] = []
    for field in all_fields:
        present_in = [d for d in docs if field in fields_by_doc[d]]
        absent_in = [d for d in docs if field not in fields_by_doc[d]]
        if present_in and absent_in:
            missing.append({
                "field": field,
                "present_in": present_in,
                "missing_in": absent_in,
                "status": "missing_in_source",
                "note": f"Not found in supplied document(s): {', '.join(absent_in)}",
            })
    return missing


def _format_obs_value(val: float | None, currency: str | None, unit: str | None) -> str:
    if val is None:
        return "not found"
    num_str = f"{val:,.2f}" if abs(val - round(val)) > 1e-6 else f"{int(round(val)):,}"
    if currency and unit:
        return f"{currency} {num_str} {unit}"
    if currency:
        return f"{currency} {num_str}"
    if unit:
        return f"{num_str}{unit}" if unit == "%" else f"{num_str} {unit}"
    return num_str


def build_comparison_table(
    observations: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    expected_documents: list[str] | None = None,
) -> dict[str, Any]:
    """Produce a normalized, source-attributed comparison table (PRD §6.11)."""
    rows: list[dict[str, Any]] = []
    for comp in comparisons:
        val_a = _format_obs_value(comp.get("value_a"), comp.get("currency"), comp.get("unit"))
        val_b = _format_obs_value(comp.get("value_b"), comp.get("currency"), comp.get("unit"))
        side_a = f"{val_a} ({comp['document_a']}" + (f", {comp['period_a']}" if comp.get("period_a") else "") + (f", {comp['source_a']}" if comp.get("source_a") else "") + ")"
        side_b = f"{val_b} ({comp['document_b']}" + (f", {comp['period_b']}" if comp.get("period_b") else "") + (f", {comp['source_b']}" if comp.get("source_b") else "") + ")"
        if not comp.get("comparable"):
            change_str = "Incomparable"
            status_str = f"Blocked: {comp.get('incomparability_reason', 'unit/currency mismatch')}"
        else:
            delta_fmt = _format_obs_value(comp.get("delta"), comp.get("currency"), comp.get("unit"))
            pct = comp.get("pct_change")
            change_str = f"{delta_fmt} ({pct:+.2f}%)" if pct is not None else delta_fmt
            status_str = "Conflict (same doc & period)" if comp.get("conflict") else comp.get("trend", "comparable")
        rows.append({
            "field": comp["field"],
            "source_a": side_a,
            "source_b": side_b,
            "change": change_str,
            "status": status_str,
        })

    for miss in detect_missing_fields(observations, expected_documents):
        rows.append({
            "field": miss["field"],
            "source_a": f"Present in {', '.join(miss['present_in'])}",
            "source_b": f"Not found in {', '.join(miss['missing_in'])}",
            "change": "N/A",
            "status": "missing_in_source",
        })

    if not rows:
        return {"rows": [], "markdown": ""}

    lines = [
        "| Field | Source A | Source B | Change | Status |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['field']} | {r['source_a']} | {r['source_b']} | {r['change']} | {r['status']} |")
    return {"rows": rows, "markdown": "\n".join(lines)}


__all__ = [
    "comparison_instructions",
    "extract_field_observations",
    "compare_fields",
    "extract_observations_from_sources",
    "detect_missing_fields",
    "build_comparison_table",
]
