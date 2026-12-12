"""Render pipe tables as labelled records for the answer prompt.

A small model reading ``P-300 | 72 | 750 | 31 | 12.4`` under a header has to
count columns to know which value is the "Max head", and it miscounts. The
same row written as ``Model: P-300 | Flow rate (L/min): 72 | Power (W): 750 |
Max head (m): 31 | Weight (kg): 12.4`` carries its labels with every value.

This works on any table that reached the index as pipe-separated text (PDF
tables, Word/PowerPoint tables, spreadsheets) and changes only the prompt:
citations, stored chunks and validation still use the original text.
"""
from __future__ import annotations

import re

_ROW_PREFIX = re.compile(r"^(Row\s+\d+:\s*)", re.I)
_COLUMNS_PREFIX = re.compile(r"^Columns:\s*", re.I)
_NUMERIC_CELL = re.compile(r"^[\s$€£¥₹(+-]*\d[\d,.\s]*%?\)?\s*[A-Za-z%]{0,3}$")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
MAX_COLUMNS = 20


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.split("|")]


def _is_header(cells: list[str]) -> bool:
    if len(cells) < 2 or any(not c for c in cells):
        return False
    numeric = sum(1 for c in cells if _NUMERIC_CELL.match(c) and not _YEAR.match(c))
    return numeric * 3 <= len(cells)


def render_tables_as_records(text: str) -> str:
    """Rewrite each data row under a recognised header as ``label: value`` pairs."""
    if not text or "|" not in text:
        return text
    lines = text.split("\n")
    out: list[str] = []
    header: list[str] | None = None
    for line in lines:
        stripped = line.strip()
        explicit_columns = bool(_COLUMNS_PREFIX.match(stripped))
        body = _COLUMNS_PREFIX.sub("", stripped)
        prefix_match = _ROW_PREFIX.match(body)
        prefix = prefix_match.group(1) if prefix_match else ""
        row_body = body[len(prefix):]
        cells = _cells(row_body) if row_body.count("|") >= 1 else []

        if cells and (explicit_columns or (not prefix and header is None and _is_header(cells))):
            header = cells if len(cells) <= MAX_COLUMNS else None
            out.append(line)
            continue
        if header and cells and len(cells) == len(header):
            if [c.casefold() for c in cells[1:]] == [h.casefold() for h in header[1:]]:
                out.append(line)  # repeated or labelled copy of the header
                continue
            pairs = [f"{h}: {v}" for h, v in zip(header, cells) if v]
            out.append(prefix + " | ".join(pairs))
            continue
        if header and not cells and stripped:
            header = None  # prose ends the table
        elif header and cells and len(cells) != len(header) and not prefix:
            header = cells if _is_header(cells) and len(cells) <= MAX_COLUMNS else None
        out.append(line)
    return "\n".join(out)


_STOP = {
    "what", "which", "who", "when", "where", "how", "much", "many", "the", "a", "an", "of", "and",
    "or", "is", "are", "was", "were", "does", "do", "did", "has", "have", "than", "more", "less",
    "higher", "lower", "greater", "larger", "smaller", "difference", "between", "by", "in", "on",
    "for", "to", "with", "compare", "compared", "versus", "vs", "total", "combined", "its", "their",
}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z0-9]+", (text or "").lower()) if w not in _STOP}


def _number(cell: str) -> float | None:
    match = re.fullmatch(r"\s*[$€£¥₹]?\s*(-?\d[\d,]*(?:\.\d+)?)\s*%?\s*", cell or "")
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _tables(text: str):
    """Yield (header, rows) for each pipe table with a recognised header."""
    header, rows = None, []
    for line in (text or "").split("\n"):
        body = _ROW_PREFIX.sub("", _COLUMNS_PREFIX.sub("", line.strip()))
        cells = _cells(body) if body.count("|") >= 1 else []
        if cells and header is None and _is_header(cells):
            header, rows = cells, []
        elif header and cells and len(cells) == len(header):
            if [c.casefold() for c in cells[1:]] != [h.casefold() for h in header[1:]]:
                rows.append(cells)
        elif header:
            if rows:
                yield header, rows
            header, rows = (cells, []) if cells and _is_header(cells) else (None, [])
    if header and rows:
        yield header, rows


def compare_table_values(question: str, hits: list[dict]) -> dict | None:
    """Exact values for the rows a question compares, read from one cited table.

    For "Which pump has the higher flow rate, the P-100 or the P-200?" this
    finds the table column whose header matches the question ("Flow rate
    (L/min)") and the rows whose label the question names ("P-100", "P-200"),
    and returns their values and difference. Nothing is computed from text the
    table does not contain; when the match is not unambiguous it returns None.
    """
    q_low = (question or "").lower()
    q_words = _words(question)
    for index, hit in enumerate(hits or [], 1):
        text = str(hit.get("context_text") or hit.get("text") or "")
        for header, rows in _tables(text):
            named = [r for r in rows if r[0] and re.search(r"(?<![\w-])" + re.escape(r[0].lower()) + r"(?![\w-])", q_low)]
            if len(named) != 2:
                continue
            best_col, best_overlap = None, 0
            for col in range(1, len(header)):
                overlap = len(_words(header[col]) & q_words)
                if overlap > best_overlap and all(_number(r[col]) is not None for r in named):
                    best_col, best_overlap = col, overlap
            if best_col is None:
                continue
            a, b = named
            va, vb = _number(a[best_col]), _number(b[best_col])
            return {
                "passage": index, "column": header[best_col],
                "rows": [(a[0], a[best_col]), (b[0], b[best_col])],
                "difference": round(abs(va - vb), 6), "higher": a[0] if va > vb else (b[0] if vb > va else None),
                "total": round(va + vb, 6),
            }
    return None


def format_table_comparison(facts: dict, wants_total: bool = False) -> str:
    def fmt(x: float) -> str:
        return str(int(x)) if float(x).is_integer() else f"{x:g}"
    (ra, va), (rb, vb) = facts["rows"]
    col, n = facts["column"], facts["passage"]
    line = f"From the table: {ra} {col} = {va}; {rb} {col} = {vb} [{n}]."
    if wants_total:
        return f"{line} Total: {va} + {vb} = {fmt(facts['total'])}."
    if facts["higher"] is None:
        return f"{line} The two values are equal."
    low_label, low_val = (ra, va) if facts["higher"] == rb else (rb, vb)
    high_val = vb if facts["higher"] == rb else va
    return f"{line} Difference: {high_val} - {low_val} = {fmt(facts['difference'])} ({facts['higher']} is higher)."


__all__ = ["compare_table_values", "format_table_comparison", "render_tables_as_records"]
