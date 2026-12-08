"""Structured chunk metadata extraction, normalization, and table parsing.

Keeps ChromaDB metadata scalar-safe while preserving rich section headings,
content-type taxonomy, page spans, and structured table schemas across
SQLite, FTS5, retrieval, reranking, evidence selection, and citations.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

CONTENT_TYPES = frozenset({
    "paragraph",
    "heading",
    "table",
    "list",
    "code",
    "caption",
    "ocr_text",
    "other",
})

_PAGE_NUM_RE = re.compile(r"\bPage\s+(\d+)\b", re.I)
_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
_NUM_HEADING_RE = re.compile(r"^\s*\d+(?:\.\d+)*[.)]?\s+([A-Z][^\n]{2,120})\s*$")
_CAPS_HEADING_RE = re.compile(r"^\s*([A-Z][A-Z0-9 /&(),_-]{3,100}):?\s*$")
_CAPTION_RE = re.compile(r"^\s*(?:Table|Figure|Fig\.|Chart|Exhibit|Diagram)\s+\d+(?:[.:]\s+|\s*[-–:])", re.I)
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d{1,3}[.)])\s+\S")
_CODE_LINE_RE = re.compile(
    r"^\s*(?:```|def\s+\w+\(|class\s+\w+|import\s+\w+|from\s+\w+\s+import|"
    r"SELECT\s+|CREATE\s+TABLE|function\s+\w+|const\s+\w+\s*=|let\s+\w+\s*=|"
    r"<\?xml|<[a-zA-Z_][\w:-]*>|[\w.-]+\s*[:=]\s*[\[{])"
)


_EMAIL_CHUNK_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def annotate_email_contact_header(text: str) -> str:
    """Prepend a 'Contact information' context header when a chunk contains an email address."""
    raw = str(text or "").strip()
    if not raw or not _EMAIL_CHUNK_RE.search(raw):
        return raw
    if re.search(r"\bcontact\s+information\b", raw, re.I):
        return raw
    return f"Contact information\n{raw}"


def prepend_chunk_context_header(
    text: str,
    *,
    filename: str | None = None,
    section_heading: str | None = None,
    location: str | None = None,
) -> str:
    """Prepend a compact [Document | Section | Location] header for retrieval context."""
    raw = str(text or "").strip()
    if not raw or raw.startswith("[Document:"):
        return raw
    parts = []
    if filename:
        parts.append(f"Document: {filename}")
    if section_heading:
        parts.append(f"Section: {section_heading}")
    if location:
        parts.append(str(location))
    if not parts:
        return raw
    return f"[{' | '.join(parts)}]\n{raw}"


def parse_page_number(source_location: str | None) -> int | None:
    m = _PAGE_NUM_RE.search(str(source_location or ""))
    return int(m.group(1)) if m else None


def derive_section_heading(text: str, prior_heading: str | None = None) -> str | None:
    """Return a real section heading found in `text`, or inherit `prior_heading`.

    Never fabricates a heading when none exists in the document.
    """
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    for line in lines[:4]:
        if len(line) > 140 or "|" in line:
            continue
        md = _MD_HEADING_RE.match(line)
        if md:
            return md.group(1).strip()
        num = _NUM_HEADING_RE.match(line)
        if num and not line.endswith(".") and len(line.split()) <= 14:
            return line
        caps = _CAPS_HEADING_RE.match(line)
        if caps and any(ch.isalpha() for ch in line) and len(line.split()) <= 10:
            if not re.match(r"^(?:PAGE|ROW|COLUMNS|TABLE)\b", line, re.I):
                return line.rstrip(":").strip()
    return prior_heading


def _clean_cell(val: str) -> str:
    return re.sub(r"\s+", " ", str(val or "")).strip()


_SCALE_NOTE_RE = re.compile(
    r"\((?:\$|USD|EUR|GBP|INR|₹)?\s*(?:amounts?\s+)?in\s+(?:thousand|million|billion)s[^)\n]{0,40}\)|"
    r"\b(?:amounts?\s+in|in)\s+(?:thousand|million|billion)s\b",
    re.I,
)


def extract_table_scale_note(text: str) -> str | None:
    """Return a concise unit-scale header (e.g. '(in thousands, except par values)') when present."""
    m = _SCALE_NOTE_RE.search(text or "")
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(0)).strip()


def extract_table_metadata(
    text: str,
    source_location: str = "",
    *,
    document_id: str = "",
    table_counter: int = 1,
    section_heading: str | None = None,
    table_id: str | None = None,
) -> dict[str, Any] | None:
    """Extract structured columns & rows from tabular blocks without flattening."""
    raw = str(text or "").strip()
    if not raw:
        return None
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines and lines[0].startswith("[Document:") and lines[0].endswith("]"):
        lines = lines[1:]
    if not lines:
        return None

    page_num = parse_page_number(source_location)
    columns: list[str] = []
    rows: list[dict[str, str]] = []
    table_title: str | None = None

    # 1. Explicit Columns: ... + Row N: ... format (CSV / XLSX / ODS / DOCX _table_blocks)
    if lines[0].startswith("Columns: "):
        columns = [_clean_cell(c) for c in lines[0][len("Columns: "):].split("|") if _clean_cell(c)]
        for ln in lines[1:]:
            if ln.startswith("First source row (header candidate):"):
                vals = [_clean_cell(c) for c in ln.split(":", 1)[1].split("|")]
                if vals and vals != columns and any(vals):
                    row_dict = {
                        columns[i] if i < len(columns) else f"Column {i + 1}": vals[i]
                        for i in range(max(len(columns), len(vals)))
                        if i < len(vals)
                    }
                    if row_dict:
                        rows.append(row_dict)
                continue
            m_row = re.match(r"^Row\s+\d+:\s*(.*)$", ln)
            if m_row:
                vals = [_clean_cell(c) for c in m_row.group(1).split("|")]
                row_dict = {
                    columns[i] if i < len(columns) else f"Column {i + 1}": (vals[i] if i < len(vals) else "")
                    for i in range(max(len(columns), len(vals)))
                }
                rows.append(row_dict)
        if source_location and not re.match(r"^Page\s+\d+", source_location, re.I):
            table_title = source_location
        elif section_heading:
            table_title = section_heading
    else:
        # 2. Pipe-delimited PDF tables reconstructed by _extract_pdf_page_table_rows
        pipe_lines = [ln for ln in lines if ln.count(" | ") >= 1 or ln.count("|") >= 2]
        if len(pipe_lines) < 2:
            return None
        # Check preceding caption/header before first pipe line
        first_pipe_idx = lines.index(pipe_lines[0])
        if first_pipe_idx > 0:
            candidate_title = lines[first_pipe_idx - 1]
            if len(candidate_title) <= 140 and "|" not in candidate_title:
                table_title = candidate_title.rstrip(":").strip()
        if not table_title and section_heading:
            table_title = section_heading

        split_rows = [[_clean_cell(c) for c in ln.split("|")] for ln in pipe_lines]
        max_cols = max((len(r) for r in split_rows), default=0)
        if max_cols < 2:
            return None
        first_row = split_rows[0]
        # Treat first row as column headers if mostly non-numeric header labels
        header_non_num = sum(1 for c in first_row if c and not re.fullmatch(r"[\d,.$€£¥₹%()-]+", c))
        if header_non_num >= max(1, len(first_row) // 2):
            columns = [c or f"Column {i + 1}" for i, c in enumerate(first_row)]
            data_rows = split_rows[1:]
        else:
            columns = [f"Column {i + 1}" for i in range(max_cols)]
            data_rows = split_rows
        for vals in data_rows:
            row_dict = {
                columns[i] if i < len(columns) else f"Column {i + 1}": (vals[i] if i < len(vals) else "")
                for i in range(max(len(columns), len(vals)))
            }
            if any(row_dict.values()):
                rows.append(row_dict)

    if not columns or not rows:
        return None

    computed_id = table_id or (
        f"table_{table_counter:03d}" if not document_id
        else f"{document_id[:12]}_table_{table_counter:03d}_{hashlib.sha1((source_location + '|' + '|'.join(columns)).encode('utf-8')).hexdigest()[:8]}"
    )
    meta = {
        "table_id": computed_id,
        "table_title": table_title,
        "page_number": page_num,
        "page_start": page_num,
        "page_end": page_num,
        "columns": columns,
        "rows": rows[:250],  # cap extremely large tables while preserving full schema
        "row_count": len(rows),
    }
    scale_note = extract_table_scale_note(raw)
    if scale_note:
        meta["unit_scale"] = scale_note
    return meta


def classify_content_type(
    text: str,
    *,
    extraction_method: str = "",
    source_location: str = "",
    table_metadata: dict | None = None,
) -> str:
    """Classify a chunk using the canonical content-type taxonomy."""
    method_l = str(extraction_method or "").lower()
    loc_l = str(source_location or "").lower()
    raw = str(text or "").strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]

    if "ocr" in method_l or "ocr" in loc_l:
        return "ocr_text"
    if table_metadata is not None or method_l == "table_extraction":
        return "table"
    if lines and sum(1 for ln in lines if ln.count(" | ") >= 1) >= max(2, len(lines) // 2):
        return "table"
    if lines and len(lines) == 1 and len(lines[0]) <= 120:
        if _CAPTION_RE.match(lines[0]):
            return "caption"
        if _MD_HEADING_RE.match(lines[0]) or _NUM_HEADING_RE.match(lines[0]) or _CAPS_HEADING_RE.match(lines[0]):
            return "heading"
    if lines and _CAPTION_RE.match(lines[0]) and len(lines) <= 3:
        return "caption"
    if "```" in raw or (lines and sum(1 for ln in lines if _CODE_LINE_RE.match(ln)) >= max(2, len(lines) // 2)):
        return "code"
    if len(lines) >= 2 and sum(1 for ln in lines if _LIST_LINE_RE.match(ln)) >= max(2, len(lines) // 2):
        return "list"
    if raw:
        return "paragraph"
    return "other"


def chroma_safe_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Convert chunk metadata into ChromaDB-safe scalar types without losing table data."""
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        if v is None:
            continue
        if k == "table_metadata":
            if isinstance(v, dict):
                encoded = json.dumps(v, ensure_ascii=False)
                out["table_metadata_json"] = encoded[:8192]
                if v.get("table_id"):
                    out["table_id"] = str(v["table_id"])
            elif isinstance(v, str) and v.strip():
                out["table_metadata_json"] = v[:8192]
            continue
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = json.dumps(v, ensure_ascii=False)[:4096]
    return out


def normalize_hit_metadata(meta: dict[str, Any], *, chunk_id: str = "") -> dict[str, Any]:
    """Ensure retrieved hit metadata carries canonical schema with safe legacy defaults."""
    m = dict(meta or {})
    source_loc = str(m.get("source_location") or m.get("source_unit") or "")
    doc_name = m.get("document_name") or m.get("filename")
    page_num = m.get("page_number")
    if page_num is None and source_loc:
        page_num = parse_page_number(source_loc)

    table_meta = m.get("table_metadata")
    if table_meta is None and isinstance(m.get("table_metadata_json"), str) and m["table_metadata_json"].strip():
        try:
            table_meta = json.loads(m["table_metadata_json"])
        except ValueError:
            table_meta = None

    content_type = m.get("content_type")
    if not content_type or content_type not in CONTENT_TYPES:
        method = str(m.get("extraction_method") or "").lower()
        if "ocr" in method or "ocr" in source_loc.lower():
            content_type = "ocr_text"
        elif table_meta is not None or method == "table_extraction":
            content_type = "table"
        else:
            content_type = "paragraph"

    normalized = {
        **m,
        "chunk_id": m.get("chunk_id") or chunk_id or None,
        "document_name": doc_name,
        "page_number": page_num,
        "page_start": m.get("page_start") if m.get("page_start") is not None else page_num,
        "page_end": m.get("page_end") if m.get("page_end") is not None else page_num,
        "section_heading": m.get("section_heading") or None,
        "section_id": m.get("section_id") or None,
        "parent_section_id": m.get("parent_section_id") or None,
        "content_type": content_type,
        "table_metadata": table_meta,
    }
    return normalized
