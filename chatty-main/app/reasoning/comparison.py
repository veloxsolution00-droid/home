"""Multi-document comparison, field extraction, source-completeness verification, and cross-period analysis.

Implements PRD §6.11 and Tech Plan §14 with:
- Centralized currency, scale, unit, parentheses-negative, and table-header normalization
- Period-aware comparative extraction across multi-year annual reports
- Strict separation of retrieved-evidence absence vs verified complete-document absence
- Financial metric & GAAP/Non-GAAP comparability enforcement
"""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Callable

from app.reasoning.normalization import (
    PERIOD_PATTERN,
    check_comparability,
    classify_financial_metric,
    extract_header_unit_context,
    extract_report_publication_year,
    normalize_period,
    parse_numeric_value,
    period_year,
)

logger = logging.getLogger(__name__)

STATUS_FOUND = "found"
STATUS_NOT_FOUND_IN_RETRIEVED = "not_found_in_retrieved_evidence"
STATUS_VERIFICATION_PENDING = "document_verification_pending"
STATUS_MISSING_IN_SOURCE = "missing_in_source"
STATUS_CONFLICTING_EVIDENCE = "conflicting_evidence"
STATUS_INSUFFICIENT_EVIDENCE = "insufficient_evidence"

# Retain existing prompt instructions for full backward compatibility
def comparison_instructions() -> str:
    return (
        "Compare requested items using the same criteria. Cite evidence for each side, "
        "mark missing criteria as 'not found in the supplied documents', and do not treat "
        "missing information as proof that a feature or rule does not exist."
    )


_PERIOD_PATTERN = PERIOD_PATTERN

_NUMERIC_FIELD_PATTERN = re.compile(
    r"(?P<field>[A-Za-z][A-Za-z0-9\s/_\-]{2,45}?)\s*(?::|=|\bis\b|\bwas\b|\bof\b)\s*"
    r"(?P<raw_val>(?:\(\s*)?(?:[-+]?\s*(?:US\$|U\.S\.\$|Rs\.?|[$€£¥₹]|USD|EUR|GBP|INR|JPY)|(?:US\$|U\.S\.\$|Rs\.?|[$€£¥₹]|USD|EUR|GBP|INR|JPY)\s*[-+]?)?\s*\d[\d,]*(?:\.\d+)?\s*"
    r"(?:(?:trillions?|billions?|millions?|thousands?|[kmbt]n?)(?=$|[\s)/]))?\s*(?:%|percent|pct|bps|basis\s+points?|per[-\s]+(?:basic\s+|diluted\s+)?share|/share|dollars?|euros?|rupees?|USD|EUR|GBP|INR|employees|shares|units|days?|months?|years?|mg|kg|g|tonnes?|mm|cm|km|meters?|metres?|m|ms|sec(?:ond)?s?|min(?:ute)?s?|hrs?|hours?|h|bytes?|kb|mb|gb|tb|khz|mhz|ghz|hz|watts?|kw|mw|gw|w|ml|liters?|litres?|l)?\s*\)?)",
    re.IGNORECASE,
)

_STOP_FIELDS = frozenset({
    "page", "chapter", "section", "part", "table", "figure", "volume",
    "version", "step", "level", "note", "item", "article", "clause",
    "row", "columns", "source",
})


def _normalize_field_name(raw: str) -> str:
    # Strip period tokens and GAAP/Non-GAAP qualifiers from canonical field name
    # while keeping `period` and `accounting_basis` intact on the observation so
    # comparability checks catch GAAP vs Non-GAAP mismatches cleanly.
    cleaned = PERIOD_PATTERN.sub(" ", raw or "")
    cleaned = re.sub(r"\b(?:non[-\s]?gaap|gaap)\b", " ", cleaned, flags=re.I)
    cleaned = re.sub(r"[_\-]+", " ", cleaned.lower().strip())
    cleaned = re.sub(r"\b(the|a|an|for|in)\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _extract_raw_currency_token(raw_display: str) -> str | None:
    m = re.search(r"(US\$|U\.S\.\$|Rs\.?|[$€£¥₹]|USD|EUR|GBP|INR|JPY)\b|([$€£¥₹])", raw_display or "", re.I)
    if not m:
        return None
    return (m.group(1) or m.group(2) or "").strip() or None


def _build_observation(
    *,
    field_raw: str,
    parsed: dict[str, Any],
    detected_period: str | None,
    document_id: str,
    document_name: str,
    source_location: str | None,
    chunk_id: str | None,
    page_number: int | None,
    context_line: str,
    header_currency: str | None,
    report_year: int | None,
    verification_status: str = STATUS_FOUND,
) -> dict[str, Any]:
    norm_field = _normalize_field_name(field_raw)
    fin_meta = classify_financial_metric(field_raw, context_line)
    raw_curr = _extract_raw_currency_token(parsed["display_value"]) or header_currency
    num_val = parsed["normalized_value"]
    norm_curr = parsed["currency"]
    unit = parsed["unit"]
    dedup_key = f"{document_id}:{norm_field}:{num_val}:{detected_period}:{unit}:{norm_curr}:{fin_meta.get('accounting_basis')}"
    obs_hash = hashlib.sha256(dedup_key.encode("utf-8")).hexdigest()[:12]
    return {
        "observation_id": f"obs_{obs_hash}",
        "field_name": norm_field,
        "raw_field": field_raw,
        "display_value": parsed["display_value"],
        "raw_numeric": parsed["raw_numeric"],
        "numeric_value": round(float(num_val), 4),
        "normalized_value": round(float(num_val), 4),
        "currency": raw_curr,
        "normalized_currency": norm_curr,
        "unit": unit,
        "unit_family": parsed.get("unit_family"),
        "canonical_unit": parsed.get("canonical_unit") or unit,
        "canonical_value": round(float(parsed.get("canonical_value", num_val)), 6),
        "unit_source": parsed["unit_source"],
        "scale_multiplier": parsed["scale_multiplier"],
        "scale_source": parsed["scale_source"],
        "accounting_basis": fin_meta["accounting_basis"],
        "metric_family": fin_meta["metric_family"],
        "period": detected_period,
        "report_year": report_year,
        "document_id": document_id,
        "document_name": document_name or document_id,
        "source_location": source_location,
        "page_number": page_number,
        "chunk_id": chunk_id,
        "verification_status": verification_status,
        "context": context_line[:180],
    }


def _extract_table_row_observations(
    lines: list[str],
    *,
    header_ctx: dict[str, Any],
    report_year: int | None,
    document_id: str,
    document_name: str,
    source_location: str | None,
    chunk_id: str | None,
    page_number: int | None,
) -> list[dict[str, Any]]:
    """Extract period-attributed observations from pipe-delimited financial tables."""
    col_periods: list[str | None] = []
    out: list[dict[str, Any]] = []

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("Columns:"):
            raw_cols = [c.strip() for c in s[len("Columns:"):].split("|")]
            col_periods = [
                normalize_period(PERIOD_PATTERN.search(c).group(0)) if PERIOD_PATTERN.search(c) else None
                for c in raw_cols
            ]
            continue
        if "|" not in s:
            continue
        row_body = re.sub(r"^Row\s+\d+:\s*", "", s)
        row_body = re.sub(r"^First source row \(header candidate\):\s*", "", row_body)
        cells = [c.strip() for c in row_body.split("|")]
        if len(cells) < 2:
            continue

        # Detect header row containing comparative year labels (e.g. "Metric | FY2024 | FY2023")
        period_hits = [
            normalize_period(PERIOD_PATTERN.search(c).group(0)) if PERIOD_PATTERN.search(c) else None
            for c in cells
        ]
        if sum(1 for p in period_hits if p is not None) >= 1 and sum(
            1 for c in cells[1:] if re.fullmatch(r"(?:FY\s*)?20\d{2}|Q[1-4](?:\s*20\d{2})?", c, re.I)
        ) >= 1:
            col_periods = period_hits
            continue

        label = cells[0]
        norm_lbl = _normalize_field_name(label)
        if len(norm_lbl) < 3 or norm_lbl in _STOP_FIELDS:
            continue
        # Only parse numeric row cells
        for idx, cell in enumerate(cells[1:], start=1):
            if not cell or not re.search(r"\d", cell):
                continue
            parsed = parse_numeric_value(
                cell,
                field_name=label,
                context_text=s,
                header_context=header_ctx,
            )
            if parsed is None:
                continue
            col_period = col_periods[idx] if idx < len(col_periods) else None
            if col_period is None:
                pm = PERIOD_PATTERN.search(s)
                col_period = normalize_period(pm.group(0)) if pm else None
            out.append(
                _build_observation(
                    field_raw=label,
                    parsed=parsed,
                    detected_period=col_period,
                    document_id=document_id,
                    document_name=document_name,
                    source_location=source_location,
                    chunk_id=chunk_id,
                    page_number=page_number,
                    context_line=s,
                    header_currency=header_ctx.get("currency"),
                    report_year=report_year,
                )
            )
    return out


def extract_field_observations(
    text: str,
    document_id: str = "",
    document_name: str = "",
    source_location: str | None = None,
    chunk_id: str | None = None,
    page_number: int | None = None,
) -> list[dict[str, Any]]:
    """Extract structured quantitative and factual field observations from a text snippet."""
    if not text:
        return []

    lines = text.splitlines()
    header_ctx = extract_header_unit_context(text)
    report_year = extract_report_publication_year(document_name, text)
    if page_number is None and source_location:
        m_pg = re.search(r"\bPage\s+(\d+)\b", str(source_location), re.I)
        if m_pg:
            page_number = int(m_pg.group(1))

    observations: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1. Structured table rows (handles multi-year columns & header scale inheritance cleanly)
    for obs in _extract_table_row_observations(
        lines,
        header_ctx=header_ctx,
        report_year=report_year,
        document_id=document_id,
        document_name=document_name,
        source_location=source_location,
        chunk_id=chunk_id,
        page_number=page_number,
    ):
        if obs["observation_id"] not in seen_ids:
            seen_ids.add(obs["observation_id"])
            observations.append(obs)

    # 2. Inline prose key-value patterns with header scale/currency context
    rolling_header = dict(header_ctx)
    for line in lines:
        line_clean = line.strip()
        if not line_clean:
            continue
        line_hdr = extract_header_unit_context(line_clean)
        if line_hdr.get("scale_multiplier") or line_hdr.get("currency"):
            rolling_header = line_hdr

        period_match = PERIOD_PATTERN.search(line_clean)
        detected_period = normalize_period(period_match.group(0)) if period_match else None

        for match in _NUMERIC_FIELD_PATTERN.finditer(line_clean):
            field_raw = match.group("field").strip()
            norm_field = _normalize_field_name(field_raw)
            if len(norm_field) < 3 or norm_field in _STOP_FIELDS:
                continue

            parsed = parse_numeric_value(
                match.group("raw_val"),
                field_name=field_raw,
                context_text=line_clean,
                header_context=rolling_header,
            )
            if parsed is None:
                continue

            obs = _build_observation(
                field_raw=field_raw,
                parsed=parsed,
                detected_period=detected_period,
                document_id=document_id,
                document_name=document_name,
                source_location=source_location,
                chunk_id=chunk_id,
                page_number=page_number,
                context_line=line_clean,
                header_currency=rolling_header.get("currency"),
                report_year=report_year,
            )
            if obs["observation_id"] not in seen_ids:
                seen_ids.add(obs["observation_id"])
                observations.append(obs)

    return observations


def compare_fields(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group field observations and produce pairwise cross-document/period comparisons.

    - Distinguishes comparable, currency_mismatch, unit_mismatch, unknown_unit, incomparable
    - Preserves original display strings alongside normalized numeric values
    - Never compares across mismatched accounting basis (GAAP vs Non-GAAP) or different metric families
    - Flags overlapping period disclosures across multi-year annual reports and true same-doc conflicts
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

                same_doc = (a["document_id"] == b["document_id"] and bool(a["document_id"]))
                per_a = normalize_period(a.get("period"))
                per_b = normalize_period(b.get("period"))
                same_period = (per_a == per_b and per_a is not None)

                # Never silently compare values when one side has a reporting period and the other is unidentified
                if (per_a is None) != (per_b is None) and not same_doc:
                    comparisons.append({
                        "field": field,
                        "document_a": a["document_name"],
                        "period_a": a.get("period"),
                        "value_a": a["numeric_value"],
                        "display_a": a.get("display_value"),
                        "document_b": b["document_name"],
                        "period_b": b.get("period"),
                        "value_b": b["numeric_value"],
                        "display_b": b.get("display_value"),
                        "comparable": False,
                        "comparability_status": "incomparable",
                        "incomparability_reason": "period_unspecified",
                        "delta": None,
                        "pct_change": None,
                        "trend": "incomparable",
                        "conflict": False,
                        "overlapping_period_update": False,
                        "source_a": a.get("source_location"),
                        "source_b": b.get("source_location"),
                    })
                    continue

                comp_check = check_comparability(a, b)
                use_canonical = bool(
                    comp_check.get("unit_family")
                    and a.get("canonical_value") is not None
                    and b.get("canonical_value") is not None
                )
                val_a = a["canonical_value"] if use_canonical else a["numeric_value"]
                val_b = b["canonical_value"] if use_canonical else b["numeric_value"]
                eff_unit = (
                    (a.get("canonical_unit") or b.get("canonical_unit"))
                    if use_canonical
                    else (a.get("unit") or b.get("unit"))
                )

                if not comp_check["comparable"]:
                    comparisons.append({
                        "field": field,
                        "document_a": a["document_name"],
                        "period_a": a.get("period"),
                        "value_a": val_a,
                        "display_a": a.get("display_value"),
                        "document_b": b["document_name"],
                        "period_b": b.get("period"),
                        "value_b": val_b,
                        "display_b": b.get("display_value"),
                        "comparable": False,
                        "comparability_status": comp_check["status"],
                        "incomparability_reason": comp_check["reason"],
                        "delta": None,
                        "pct_change": None,
                        "trend": "incomparable",
                        "conflict": False,
                        "overlapping_period_update": False,
                        "source_a": a.get("source_location"),
                        "source_b": b.get("source_location"),
                    })
                    continue

                delta = round(val_b - val_a, 4)
                pct_change = round((delta / abs(val_a)) * 100.0, 2) if val_a != 0.0 else None

                if abs(delta) <= 1e-6:
                    trend = "constant"
                elif delta > 0:
                    trend = "increase"
                else:
                    trend = "decrease"

                # Conflict: same document and same period with materially different values
                conflict = bool(same_doc and same_period and abs(delta) > 1e-6)

                # Overlapping comparative period across two annual reports of different publication years
                ry_a = a.get("report_year")
                ry_b = b.get("report_year")
                overlapping_update = bool(
                    not same_doc
                    and same_period
                    and ry_a is not None
                    and ry_b is not None
                    and ry_a != ry_b
                    and abs(delta) > 1e-6
                )
                newer_report = None
                if overlapping_update:
                    newer_report = b["document_name"] if ry_b > ry_a else a["document_name"]

                comparisons.append({
                    "field": field,
                    "document_a": a["document_name"],
                    "period_a": a.get("period"),
                    "value_a": val_a,
                    "display_a": a.get("display_value"),
                    "document_b": b["document_name"],
                    "period_b": b.get("period"),
                    "value_b": val_b,
                    "display_b": b.get("display_value"),
                    "currency": a.get("currency") or b.get("currency"),
                    "normalized_currency": a.get("normalized_currency") or b.get("normalized_currency"),
                    "unit": eff_unit,
                    "comparable": True,
                    "comparability_status": "comparable",
                    "delta": delta,
                    "pct_change": pct_change,
                    "trend": trend,
                    "conflict": conflict,
                    "overlapping_period_update": overlapping_update,
                    "newer_report": newer_report,
                    "source_a": a.get("source_location"),
                    "source_b": b.get("source_location"),
                })

    return comparisons


def extract_observations_from_sources(sources: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract all field observations from retrieved evidence sources and compute comparisons."""
    all_observations: list[dict[str, Any]] = []
    for src in sources:
        text = src.get("supporting_text") or src.get("context_text") or src.get("text") or ""
        doc_id = src.get("document_id") or ""
        doc_name = src.get("filename") or src.get("document_name") or doc_id
        loc = src.get("source_location") or (f"Page {src['page']}" if "page" in src else None)
        chunk_id = src.get("chunk_id") or src.get("evidence_id") or src.get("id")
        page_num = src.get("page_number") or src.get("page")
        obs = extract_field_observations(
            text,
            document_id=doc_id,
            document_name=doc_name,
            source_location=loc,
            chunk_id=chunk_id,
            page_number=page_num,
        )
        all_observations.extend(obs)

    comparisons = compare_fields(all_observations)
    return all_observations, comparisons


def detect_missing_fields(
    observations: list[dict[str, Any]],
    expected_documents: list[str] | None = None,
    *,
    verification_pending: bool = False,
) -> list[dict[str, Any]]:
    """Identify fields absent from retrieved evidence without prematurely asserting source absence."""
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
    status_val = STATUS_VERIFICATION_PENDING if verification_pending else STATUS_NOT_FOUND_IN_RETRIEVED
    note_prefix = (
        "Document-level verification pending in"
        if verification_pending
        else "Not found in initial retrieved evidence for"
    )
    missing: list[dict[str, Any]] = []
    for field in all_fields:
        present_in = [d for d in docs if field in fields_by_doc[d]]
        absent_in = [d for d in docs if field not in fields_by_doc[d]]
        if present_in and absent_in:
            missing.append({
                "field": field,
                "present_in": present_in,
                "missing_in": absent_in,
                "status": status_val,
                "verified_complete": False,
                "note": f"{note_prefix}: {', '.join(absent_in)}",
            })
    return missing


def verify_missing_fields_against_documents(
    observations: list[dict[str, Any]],
    expected_documents: list[str],
    document_verifier: Callable[[str, str | None, str], dict[str, Any]] | None = None,
    *,
    document_ids_by_name: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run complete-document verification for any field missing in retrieved evidence.

    Only returns ``missing_in_source`` when ``verified_complete=True`` across all
    reporting periods/sections of the target document. If verification fails or is
    incomplete, returns ``insufficient_evidence`` (or ``document_verification_pending``).
    """
    candidates = detect_missing_fields(
        observations,
        expected_documents,
        verification_pending=(document_verifier is None),
    )
    if not candidates:
        return {
            "observations": list(observations),
            "comparisons": compare_fields(observations),
            "completeness_entries": [],
        }

    updated_obs = list(observations)
    existing_obs_ids = {o.get("observation_id") for o in updated_obs if o.get("observation_id")}
    doc_id_map = dict(document_ids_by_name or {})
    for o in observations:
        if o.get("document_name") and o.get("document_id") and o["document_name"] not in doc_id_map:
            doc_id_map[o["document_name"]] = o["document_id"]

    completeness_entries: list[dict[str, Any]] = []

    for item in candidates:
        field = item["field"]
        present_in = list(item["present_in"])
        still_missing_docs: list[str] = []
        found_docs: list[str] = []
        unverified_docs: list[str] = []
        verification_evidence: list[dict[str, Any]] = []

        if document_verifier is None:
            completeness_entries.append({
                "field": field,
                "present_in": present_in,
                "missing_in": item["missing_in"],
                "status": STATUS_VERIFICATION_PENDING,
                "verified_complete": False,
                "verification_evidence": [],
                "note": f"Document verification pending for: {', '.join(item['missing_in'])}",
            })
            continue

        for target_doc in item["missing_in"]:
            target_id = doc_id_map.get(target_doc)
            try:
                v_res = document_verifier(target_doc, target_id, field) or {}
            except Exception as exc:
                logger.warning("Document verification failed for %s (%s): %s", target_doc, field, exc)
                unverified_docs.append(target_doc)
                verification_evidence.append({
                    "document_name": target_doc,
                    "document_id": target_id,
                    "verified_complete": False,
                    "error": str(exc),
                })
                continue

            verified_complete = bool(v_res.get("verified_complete"))
            found_hits = list(v_res.get("hits") or [])
            if found_hits:
                recovered_for_field = []
                for hit in found_hits:
                    meta = hit.get("metadata") or {}
                    h_text = hit.get("supporting_text") or hit.get("text") or ""
                    h_doc_id = str(meta.get("document_id") or target_id or "")
                    h_doc_name = str(meta.get("filename") or meta.get("document_name") or target_doc)
                    h_loc = meta.get("source_location") or hit.get("source_location")
                    h_chunk_id = hit.get("id") or meta.get("chunk_id") or meta.get("evidence_id")
                    h_page = meta.get("page_number")
                    extracted = extract_field_observations(
                        h_text,
                        document_id=h_doc_id,
                        document_name=h_doc_name,
                        source_location=h_loc,
                        chunk_id=h_chunk_id,
                        page_number=h_page,
                    )
                    matching = [
                        eo for eo in extracted
                        if eo["field_name"] == field
                        or field in eo["field_name"]
                        or eo["field_name"] in field
                    ]
                    if matching:
                        for eo in matching:
                            eo["field_name"] = field
                            if eo["observation_id"] not in existing_obs_ids:
                                existing_obs_ids.add(eo["observation_id"])
                                updated_obs.append(eo)
                            recovered_for_field.append(eo)
                if recovered_for_field:
                    found_docs.append(target_doc)
                    for r_obs in recovered_for_field[:4]:
                        verification_evidence.append({
                            "document_name": r_obs["document_name"],
                            "document_id": r_obs["document_id"],
                            "page_number": r_obs.get("page_number"),
                            "source_location": r_obs.get("source_location"),
                            "chunk_id": r_obs.get("chunk_id"),
                            "verified_complete": True,
                            "matched": True,
                            "value": r_obs.get("display_value") or r_obs.get("numeric_value"),
                        })
                    continue
                # Hit text matched keywords but yielded no numeric observation for this field;
                # fall through to verified_complete check.
                if verified_complete:
                    still_missing_docs.append(target_doc)
                    verification_evidence.append({
                        "document_name": target_doc,
                        "document_id": target_id,
                        "verified_complete": True,
                        "matched": False,
                        "chunks_checked": v_res.get("chunks_checked", 0),
                    })
                    continue

            if verified_complete:
                still_missing_docs.append(target_doc)
                verification_evidence.append({
                    "document_name": target_doc,
                    "document_id": target_id,
                    "verified_complete": True,
                    "matched": False,
                    "chunks_checked": v_res.get("chunks_checked", 0),
                })
            else:
                unverified_docs.append(target_doc)
                verification_evidence.append({
                    "document_name": target_doc,
                    "document_id": target_id,
                    "verified_complete": False,
                    "matched": False,
                    "chunks_checked": v_res.get("chunks_checked", 0),
                })

        if found_docs and not still_missing_docs and not unverified_docs:
            entry_status = STATUS_FOUND
            note = f"Verified across full document(s): {', '.join(found_docs)}"
        elif still_missing_docs and not unverified_docs:
            entry_status = STATUS_MISSING_IN_SOURCE
            note = f"Confirmed absent after complete document verification in: {', '.join(still_missing_docs)}"
        else:
            entry_status = STATUS_INSUFFICIENT_EVIDENCE
            note = (
                "Complete document verification could not be completed for: "
                + ", ".join(unverified_docs or item["missing_in"])
            )

        completeness_entries.append({
            "field": field,
            "present_in": sorted(set(present_in + found_docs)),
            "missing_in": still_missing_docs,
            "unverified_in": unverified_docs,
            "status": entry_status,
            "verified_complete": (entry_status in {STATUS_FOUND, STATUS_MISSING_IN_SOURCE}),
            "verification_evidence": verification_evidence,
            "note": note,
        })

    new_comparisons = compare_fields(updated_obs)
    # Mark conflicting_evidence if verified comparisons found conflicting same-doc same-period values
    for entry in completeness_entries:
        if any(c.get("field") == entry["field"] and c.get("conflict") for c in new_comparisons):
            entry["status"] = STATUS_CONFLICTING_EVIDENCE

    return {
        "observations": updated_obs,
        "comparisons": new_comparisons,
        "completeness_entries": completeness_entries,
    }


def _format_obs_value(
    val: float | None,
    currency: str | None,
    unit: str | None,
    display_val: str | None = None,
) -> str:
    if val is None:
        return "not found"
    num_str = f"{val:,.2f}" if abs(val - round(val)) > 1e-6 else f"{int(round(val)):,}"
    if currency and unit:
        norm_str = f"{currency} {num_str} {unit}"
    elif currency:
        norm_str = f"{currency} {num_str}"
    elif unit:
        norm_str = f"{num_str}{unit}" if unit == "%" else f"{num_str} {unit}"
    else:
        norm_str = num_str
    if display_val and display_val.strip() and display_val.strip() != norm_str:
        return f"{norm_str} [as reported: {display_val.strip()}]"
    return norm_str


def build_qualitative_comparison(sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a structured qualitative comparison table when sources span multiple non-numeric documents."""
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for src in sources or []:
        fn = str(src.get("filename") or src.get("document_name") or "").strip()
        if fn:
            by_doc.setdefault(fn, []).append(src)
    if len(by_doc) < 2:
        return {"rows": [], "markdown": ""}

    rows: list[dict[str, Any]] = []
    for doc_name, items in by_doc.items():
        top = items[0]
        loc = str(top.get("source_location") or "Source").strip()
        sec = str(top.get("section_heading") or "").strip()
        txt = re.sub(r"\s+", " ", str(top.get("supporting_text") or top.get("text") or top.get("snippet") or "")).strip()
        excerpt = (txt[:180].rstrip() + "...") if len(txt) > 180 else txt
        topic = sec or loc
        rows.append({
            "document": doc_name,
            "location": loc,
            "topic": topic,
            "summary": excerpt,
            "status": "qualitative_evidence",
        })
    lines = [
        "| Document | Location | Topic / Section | Key Evidence Excerpt |",
        "|---|---|---|---|",
    ]
    for r in rows:
        safe_doc = str(r["document"]).replace("|", "/")
        safe_loc = str(r["location"]).replace("|", "/")
        safe_topic = str(r["topic"]).replace("|", "/")
        safe_sum = str(r["summary"]).replace("|", "/")
        lines.append(f"| {safe_doc} | {safe_loc} | {safe_topic} | {safe_sum} |")
    return {"rows": rows, "markdown": "\n".join(lines)}


def build_comparison_table(
    observations: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    expected_documents: list[str] | None = None,
    *,
    completeness_entries: list[dict[str, Any]] | None = None,
    sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Produce a normalized, source-attributed comparison table (numeric, or qualitative fallback)."""
    rows: list[dict[str, Any]] = []
    for comp in comparisons:
        val_a = _format_obs_value(comp.get("value_a"), comp.get("currency"), comp.get("unit"), comp.get("display_a"))
        val_b = _format_obs_value(comp.get("value_b"), comp.get("currency"), comp.get("unit"), comp.get("display_b"))
        side_a = f"{val_a} ({comp['document_a']}" + (f", {comp['period_a']}" if comp.get("period_a") else "") + (f", {comp['source_a']}" if comp.get("source_a") else "") + ")"
        side_b = f"{val_b} ({comp['document_b']}" + (f", {comp['period_b']}" if comp.get("period_b") else "") + (f", {comp['source_b']}" if comp.get("source_b") else "") + ")"
        if not comp.get("comparable"):
            change_str = "Incomparable"
            reason = comp.get("incomparability_reason") or comp.get("comparability_status") or "incomparable"
            status_str = f"{comp.get('comparability_status', 'incomparable')}: {reason}"
        else:
            delta_fmt = _format_obs_value(comp.get("delta"), comp.get("currency"), comp.get("unit"))
            pct = comp.get("pct_change")
            change_str = f"{delta_fmt} ({pct:+.2f}%)" if pct is not None else delta_fmt
            if comp.get("conflict"):
                status_str = STATUS_CONFLICTING_EVIDENCE
            elif comp.get("overlapping_period_update"):
                status_str = f"overlapping_period_update (newer: {comp.get('newer_report')})"
            else:
                status_str = comp.get("trend", "comparable")
        rows.append({
            "field": comp["field"],
            "source_a": side_a,
            "source_b": side_b,
            "change": change_str,
            "status": status_str,
            "comparability_status": comp.get("comparability_status"),
        })

    entries = completeness_entries if completeness_entries is not None else detect_missing_fields(
        observations, expected_documents
    )
    for miss in entries:
        if miss.get("status") == STATUS_FOUND:
            continue
        absent = miss.get("missing_in") or miss.get("unverified_in") or []
        rows.append({
            "field": miss["field"],
            "source_a": f"Present in {', '.join(miss.get('present_in') or [])}",
            "source_b": miss.get("note") or f"{miss.get('status')}: {', '.join(absent)}",
            "change": "N/A",
            "status": miss["status"],
            "verified_complete": bool(miss.get("verified_complete")),
            "verification_evidence": miss.get("verification_evidence") or [],
        })

    if not rows:
        if sources:
            return build_qualitative_comparison(sources)
        return {"rows": [], "markdown": ""}

    lines = [
        "| Field | Source A | Source B | Change | Status |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['field']} | {r['source_a']} | {r['source_b']} | {r['change']} | {r['status']} |")
    return {"rows": rows, "markdown": "\n".join(lines)}


__all__ = [
    "STATUS_FOUND",
    "STATUS_NOT_FOUND_IN_RETRIEVED",
    "STATUS_VERIFICATION_PENDING",
    "STATUS_MISSING_IN_SOURCE",
    "STATUS_CONFLICTING_EVIDENCE",
    "STATUS_INSUFFICIENT_EVIDENCE",
    "comparison_instructions",
    "extract_field_observations",
    "compare_fields",
    "extract_observations_from_sources",
    "detect_missing_fields",
    "verify_missing_fields_against_documents",
    "build_qualitative_comparison",
    "build_comparison_table",
]
