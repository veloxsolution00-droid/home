"""Local, multi-format document text extraction.

Extraction is deterministic and never downloads models or contacts remote services.
"""
from __future__ import annotations
import csv, io, json, logging, re, struct, zipfile, os, hashlib, itertools, unicodedata
from pathlib import Path
import defusedxml.ElementTree as ElementTree

from app.core.config import settings

logger = logging.getLogger(__name__)
SUPPORTED = {'.xml','.xlsm','.jpg','.webp','.bmp','.csv','.htm','.pptx','.md','.txt','.html','.tiff','.rtf','.yml','.png','.tif','.log','.eml','.json','.ods','.odt','.doc','.docx','.jpeg','.pdf','.xlsx','.yaml'}

class NoReadableTextError(ValueError):
    """Raised when a supported file contains no extractable text."""


def _block(text: str, location: str, **extra):
    value = re.sub(r'\x00', '', str(text or '')).strip()
    return (location, value) if value else None


def _clean_cell(value):
    value = re.sub(r"\s+", " ", str(value or "")).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", value)


_DIGIT_VAL = re.compile(r"\d")


def _extract_pdf_page_table_rows(page, raw_text: str) -> str:
    """Reconstruct multi-column horizontal table rows from PDF word coordinates.

    PyMuPDF's plain ``get_text('text')`` often splits borderless multi-year
    financial table cells vertically across lines (e.g. placing ``2024``, ``2023``,
    ``37,427``, ``21%`` on separate lines). When a page contains >=3 dotted-leader
    rows or wide numeric table rows without side-by-side multi-word prose columns,
    rebuild those rows into ``Label | Val1 | Val2`` lines while keeping prose intact.
    """
    if not raw_text or not raw_text.strip():
        return raw_text or ""
    try:
        words = page.get_text("words") or []
    except Exception:
        return raw_text
    if len(words) < 10:
        return raw_text

    sorted_w = sorted(words, key=lambda w: (w[1], w[0]))
    rows: list[list[tuple[float, float, str]]] = []
    cur: list[tuple[float, float, str]] = []
    cur_y: float | None = None
    for w in sorted_w:
        x0, y0, x1, txt = float(w[0]), float(w[1]), float(w[2]), str(w[4])
        if cur_y is None or abs(y0 - cur_y) <= 3.5:
            cur.append((x0, x1, txt))
            cur_y = y0 if cur_y is None else (cur_y * 0.7 + y0 * 0.3)
        else:
            rows.append(sorted(cur, key=lambda t: t[0]))
            cur = [(x0, x1, txt)]
            cur_y = y0
    if cur:
        rows.append(sorted(cur, key=lambda t: t[0]))

    def _parse_row(row: list[tuple[float, float, str]]) -> tuple[list[str], int, int, int]:
        dots = sum(1 for _, _, t in row if t == ".")
        cells: list[str] = []
        tok_buf: list[str] = []
        prev_x1: float | None = None
        for x0, x1, txt in row:
            if txt == ".":
                continue
            gap = (x0 - prev_x1) if prev_x1 is not None else 0.0
            prev_tok = tok_buf[-1] if tok_buf else ""
            split_num_pair = (
                gap >= 8.0
                and tok_buf
                and bool(_DIGIT_VAL.search(prev_tok))
                and (bool(_DIGIT_VAL.search(txt)) or txt in {"$", "€", "£", "¥", "₹"})
            )
            if (prev_x1 is not None and gap >= 14.0 and tok_buf) or split_num_pair:
                cells.append(" ".join(tok_buf))
                tok_buf = [txt]
            else:
                tok_buf.append(txt)
            prev_x1 = x1
        if tok_buf:
            cells.append(" ".join(tok_buf))
        joined = " | ".join(cells)
        joined = re.sub(r"([$€£¥₹])\s*(?:\|\s*)?(?=[\d(])", r"\1", joined)
        joined = re.sub(r"\s*\|\s*%", "%", joined)
        joined = re.sub(r"(\d)\s+%", r"\1%", joined)
        final_cells = [c.strip() for c in joined.split(" | ") if c.strip()]
        num_cells = sum(1 for c in final_cells if _DIGIT_VAL.search(c) and len(c.split()) <= 3)
        text_cols = sum(
            1 for c in final_cells
            if sum(1 for w in c.split() if re.fullmatch(r"[A-Za-z*:,/-]{3,}", w)) >= 2
        )
        return final_cells, dots, num_cells, text_cols

    parsed = [_parse_row(r) for r in rows]
    dot_table_rows = sum(1 for fc, dots, nc, tc in parsed if dots >= 3 and nc >= 1)
    wide_num_rows = sum(1 for fc, dots, nc, tc in parsed if len(fc) >= 2 and nc >= 2 and tc <= 1)
    dual_text_cols = sum(1 for fc, dots, nc, tc in parsed if tc >= 2)
    if dot_table_rows < 3 and (wide_num_rows < 3 or dual_text_cols >= 3):
        return raw_text

    out_lines: list[str] = []
    for fc, dots, nc, tc in parsed:
        is_tbl = (len(fc) >= 2 and nc >= 2) or (dots >= 3 and len(fc) >= 2 and nc >= 1)
        line = " | ".join(fc) if is_tbl else " ".join(fc)
        if line.strip():
            out_lines.append(line.strip())
    return "\n".join(out_lines) or raw_text


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float], min_overlap: float = 1.0) -> bool:
    return (min(a[2], b[2]) - max(a[0], b[0])) > min_overlap and (min(a[3], b[3]) - max(a[1], b[1])) > min_overlap


def _extract_bordered_pdf_tables(page) -> tuple[list[tuple[float, str]], list[tuple[float, float, float, float]]]:
    """Extract clean Markdown/pipe-delimited tables using PyMuPDF find_tables when present."""
    if not hasattr(page, "find_tables"):
        return [], []
    try:
        finder = page.find_tables()
        tables = list(getattr(finder, "tables", None) or [])
    except Exception:
        return [], []
    formatted: list[tuple[float, str]] = []
    boxes: list[tuple[float, float, float, float]] = []
    for tbl in tables:
        try:
            raw_rows = tbl.extract() or []
            bbox = tuple(float(v) for v in tbl.bbox)
        except Exception:
            continue
        cleaned_rows: list[list[str]] = []
        for r in raw_rows:
            cells = [re.sub(r"\s+", " ", str(c or "")).strip() for c in (r or [])]
            if any(cells):
                cleaned_rows.append(cells)
        if len(cleaned_rows) < 2:
            continue
        width = max(len(r) for r in cleaned_rows)
        if width < 2:
            continue
        non_empty_cols = sum(
            1 for col_i in range(width)
            if any(col_i < len(r) and r[col_i] for r in cleaned_rows)
        )
        if non_empty_cols < 2:
            continue
        non_empty_cells = sum(1 for r in cleaned_rows for c in r if c)
        if non_empty_cells < 4:
            continue
        padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
        keep_cols = [
            col_i for col_i in range(width)
            if any(r[col_i] for r in padded)
        ]
        if len(keep_cols) < 2:
            continue
        compact_rows = [[r[col_i] for col_i in keep_cols] for r in padded]
        hdr = compact_rows[0]
        header_line = " | ".join(hdr[i] or f"Column {i + 1}" for i in range(len(keep_cols)))
        lines = [f"Columns: {header_line}"]
        for row_idx, r in enumerate(compact_rows[1:], 2):
            lines.append(f"Row {row_idx}: " + " | ".join(r))
        formatted.append((bbox[1], "\n".join(lines)))
        boxes.append(bbox)
    return formatted, boxes


def _extract_pdf_page_layout_and_tables(page, raw_text: str) -> str:
    """Reconstruct bordered PDF tables and 2-column prose reading order safely."""
    if not raw_text or not raw_text.strip():
        return raw_text or ""
    tables_out, table_boxes = _extract_bordered_pdf_tables(page)
    page_w = float(getattr(getattr(page, "rect", None), "width", 0.0) or 0.0)
    try:
        blocks_raw = page.get_text("blocks") or []
    except Exception:
        blocks_raw = []

    text_blocks: list[tuple[float, float, float, float, str]] = []
    for b in blocks_raw:
        if len(b) < 7 or int(b[6] or 0) != 0:
            continue
        bx0, by0, bx1, by1, btxt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4] or "").strip()
        if not btxt:
            continue
        if table_boxes and any(_bbox_overlaps((bx0, by0, bx1, by1), tb) for tb in table_boxes):
            continue
        text_blocks.append((bx0, by0, bx1, by1, btxt))

    # Detect clean 2-column layout (side-by-side non-table blocks separated around page midpoint)
    if page_w >= 200.0 and len(text_blocks) >= 4:
        left = [blk for blk in text_blocks if blk[2] <= page_w * 0.54 and len(blk[4]) >= 20]
        right = [blk for blk in text_blocks if blk[0] >= page_w * 0.46 and len(blk[4]) >= 20]
        if len(left) >= 2 and len(right) >= 2:
            col_top = max(min(b[1] for b in left), min(b[1] for b in right))
            col_bot = min(max(b[3] for b in left), max(b[3] for b in right))
            spanning_inside = [
                blk for blk in text_blocks
                if blk[0] < page_w * 0.38 and blk[2] > page_w * 0.62
                and blk[3] > col_top + 4 and blk[1] < col_bot - 4
            ]
            if col_bot > col_top + 20 and not spanning_inside:
                header_blks = sorted([blk for blk in text_blocks if blk not in left and blk not in right and blk[3] <= col_top + 6], key=lambda t: (t[1], t[0]))
                footer_blks = sorted([blk for blk in text_blocks if blk not in left and blk not in right and blk[1] >= col_bot - 6], key=lambda t: (t[1], t[0]))
                left_sorted = sorted(left, key=lambda t: (t[1], t[0]))
                right_sorted = sorted(right, key=lambda t: (t[1], t[0]))
                ordered_items: list[tuple[int, float, str]] = []
                for blk in header_blks:
                    ordered_items.append((0, blk[1], blk[4]))
                for blk in left_sorted:
                    ordered_items.append((1, blk[1], blk[4]))
                for blk in right_sorted:
                    ordered_items.append((2, blk[1], blk[4]))
                for blk in footer_blks:
                    ordered_items.append((3, blk[1], blk[4]))
                for _ty, ttxt in tables_out:
                    ordered_items.append((4, _ty, ttxt))
                return "\n\n".join(txt for _, _, txt in ordered_items if txt.strip()) or raw_text

    if tables_out and blocks_raw:
        combined: list[tuple[float, float, str]] = [
            (blk[1], blk[0], blk[4]) for blk in text_blocks if blk[4].strip()
        ]
        for _ty, ttxt in tables_out:
            if ttxt.strip():
                combined.append((_ty, 0.0, ttxt))
        combined.sort(key=lambda item: (item[0], item[1]))
        joined = "\n\n".join(item[2] for item in combined).strip()
        if joined:
            return joined

    base_text = _extract_pdf_page_table_rows(page, raw_text)
    if tables_out and " | " not in base_text:
        return "\n\n".join([base_text.strip(), *(t for _, t in tables_out)]).strip()
    return base_text


def _visual_pdf_boundary_lines(page) -> tuple[list[str], list[str]]:
    """Return visually top and bottom boundary candidate lines using PDF block geometry."""
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        blocks = []
    vis_lines: list[tuple[float, float, float, str]] = []
    for b in blocks:
        if len(b) < 7 or int(b[6] or 0) != 0:
            continue
        bx0, by0, bx1, by1, btxt = float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4] or "")
        sublines = [ln.strip() for ln in btxt.splitlines() if ln.strip()]
        if not sublines:
            continue
        n = len(sublines)
        span_h = max(0.0, by1 - by0)
        for idx, sub in enumerate(sublines):
            ly0 = by0 + (span_h * idx / n)
            ly1 = by0 + (span_h * (idx + 1) / n)
            vis_lines.append((ly0, ly1, bx0, sub))
    if not vis_lines:
        return [], []
    vis_lines.sort(key=lambda item: (round(item[0], 1), item[2]))
    if len(vis_lines) < 3:
        return [], []
    page_h = float(getattr(getattr(page, "rect", None), "height", 0.0) or 0.0)
    k = 2 if len(vis_lines) >= 6 else 1
    top_lines = [
        sub for ly0, _ly1, _lx0, sub in vis_lines[:k]
        if page_h <= 0.0 or ly0 <= page_h * 0.25
    ]
    bot_lines = [
        sub for _ly0, ly1, _lx0, sub in vis_lines[-k:]
        if page_h <= 0.0 or ly1 >= page_h * 0.75
    ]
    return top_lines, bot_lines


def _find_repeated_pdf_boundary_lines(doc) -> set[str]:
    """Identify normalized top/bottom header or footer lines repeated across >=60% of PDF pages."""
    page_count = len(doc)
    if page_count < 3:
        return set()
    min_pages = max(3, int(page_count * 0.60))
    freq: dict[str, set[int]] = {}
    for p_idx in range(page_count):
        page = doc[p_idx]
        top_lines, bot_lines = _visual_pdf_boundary_lines(page)
        if top_lines or bot_lines:
            boundary = top_lines + bot_lines
        else:
            try:
                txt = page.get_text("text") or ""
            except Exception:
                continue
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            if len(lines) < 3:
                continue
            boundary = (lines[:2] + lines[-2:]) if len(lines) >= 6 else [lines[0], lines[-1]]
        for ln in boundary:
            if len(ln) > 120 or len(ln.split()) > 14 or "|" in ln:
                continue
            sig = re.sub(r"\d+", "#", ln).strip().casefold()
            if len(sig) < 3:
                continue
            freq.setdefault(sig, set()).add(p_idx)
    return {sig for sig, pages in freq.items() if len(pages) >= min_pages}


def _strip_repeated_boundary_lines(text: str, repeated_sigs: set[str], page=None) -> str:
    """Strip repeating header/footer boundary lines without altering interior prose."""
    if not text or not repeated_sigs:
        return text or ""
    lines = text.splitlines()
    if len(lines) <= 2:
        return text
    non_empty_idxs = [idx for idx, ln in enumerate(lines) if ln.strip()]
    if len(non_empty_idxs) < 3:
        return text
    remove_idxs: set[int] = set()
    if page is not None:
        top_lines, bot_lines = _visual_pdf_boundary_lines(page)
        if top_lines or bot_lines:
            top_sigs = {re.sub(r"\d+", "#", ln).strip().casefold() for ln in top_lines} & repeated_sigs
            bot_sigs = {re.sub(r"\d+", "#", ln).strip().casefold() for ln in bot_lines} & repeated_sigs
            if not top_sigs and not bot_sigs:
                return text
            for sig in top_sigs:
                for idx in non_empty_idxs:
                    if idx not in remove_idxs and re.sub(r"\d+", "#", lines[idx].strip()).strip().casefold() == sig:
                        remove_idxs.add(idx)
                        break
            for sig in bot_sigs:
                for idx in reversed(non_empty_idxs):
                    if idx not in remove_idxs and re.sub(r"\d+", "#", lines[idx].strip()).strip().casefold() == sig:
                        remove_idxs.add(idx)
                        break
            return "\n".join(ln for idx, ln in enumerate(lines) if idx not in remove_idxs).strip()

    if len(non_empty_idxs) >= 6:
        boundary_idxs = set(non_empty_idxs[:2] + non_empty_idxs[-2:])
    else:
        boundary_idxs = {non_empty_idxs[0], non_empty_idxs[-1]}
    kept = []
    for idx, ln in enumerate(lines):
        if idx in boundary_idxs:
            sig = re.sub(r"\d+", "#", ln.strip()).strip().casefold()
            if sig in repeated_sigs:
                continue
        kept.append(ln)
    return "\n".join(kept).strip()


def _filter_noisy_ocr_lines(text: str) -> str:
    """Drop severely garbled visual-OCR symbol/glyph artifacts while keeping readable values."""
    kept: list[str] = []
    for ln in (text or "").splitlines():
        s = ln.strip()
        if not s:
            kept.append(ln)
            continue
        non_ws = re.sub(r"\s+", "", s)
        alnum = re.findall(r"[A-Za-z0-9]", s)
        letters = re.findall(r"[A-Za-z]", s)
        words_3 = re.findall(r"[A-Za-z]{3,}", s)
        digits = re.findall(r"\d", s)
        has_num_unit = bool(re.search(r"(?:[$€£¥₹]\s*\d|\d[\d,.]*\s*%)", s))
        if len(alnum) < 2:
            continue
        if len(letters) == 0 and not has_num_unit and re.search(r"[©®™§¶†‡~|°•■□▪▫◆◇★☆`^_\\]", s):
            continue
        if len(words_3) == 0 and len(digits) < 2 and not has_num_unit:
            continue
        if non_ws and (len(alnum) / len(non_ws)) < 0.45 and not has_num_unit and len(words_3) < 2:
            continue
        kept.append(ln)
    return "\n".join(kept)


def _clean_extracted_pdf_text(text: str, is_ocr: bool = False) -> str:
    """Normalize PDF ligatures, soft-wrapped words, and common OCR numeric typos cleanly."""
    if not text:
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin lowercase words split by soft line-break hyphens (e.g. "opera-\nting")
    value = re.sub(r"([a-z]{2,})-\n([a-z]{2,})", r"\1\2", value)
    if is_ocr:
        value = re.sub(r"\bmilion\b", "million", value, flags=re.I)
        value = re.sub(r"\bbilion\b", "billion", value, flags=re.I)
        value = _filter_noisy_ocr_lines(value)
    # Collapse mid-sentence line wraps on non-tabular text while preserving paragraph breaks and bullets
    if not _looks_tabular(value):
        value = re.sub(r"(?<=[A-Za-z,;])\n(?=[a-z(])", " ", value)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _looks_tabular(text):
    lines=[line for line in str(text or "").splitlines() if line.strip()]
    if len(lines)<2: return False
    return sum(bool(re.search(r"\S\s{2,}\S", line) or line.count(" | ")>=2) for line in lines)/len(lines) >= 0.5


def _table_blocks(rows, title="Table", rows_per_block=1000):
    """Render tabular rows without dropping blank-header columns or source row 1."""
    iterator = iter(rows)
    try:
        first = [_clean_cell(c) for c in next(iterator)]
    except StopIteration:
        return
    width = max(len(first), 1)
    labels = " | ".join(
        first[i] if i < len(first) and first[i] else f"Column {i + 1}"
        for i in range(width)
    )
    first_values = " | ".join(first[i] if i < len(first) else "" for i in range(width))
    batch_size = max(1, int(rows_per_block))
    pending = []
    for row_number, row in enumerate(iterator, 2):
        pending.append((row_number, [_clean_cell(c) for c in row]))
        if len(pending) >= batch_size:
            parts = [f"Columns: {labels}", f"First source row (header candidate): {first_values}"]
            for offset, values in pending:
                padded = values + [""] * max(0, width - len(values))
                parts.append(f"Row {offset}: " + " | ".join(padded))
            yield (title, "\n".join(parts))
            pending = []
    if pending:
        parts = [f"Columns: {labels}", f"First source row (header candidate): {first_values}"]
        for offset, values in pending:
            padded = values + [""] * max(0, width - len(values))
            parts.append(f"Row {offset}: " + " | ".join(padded))
        yield (title, "\n".join(parts))
    else:
        yield (title, f"Columns: {labels}\nFirst source row (header candidate): {first_values}")


def _iter_ods_tables(source):
    """Yield (sheet_name, row_iterator) pairs from ODS content.xml incrementally."""
    table_ns = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
    office_ns = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
    row_tag = f"{{{table_ns}}}table-row"
    table_tag = f"{{{table_ns}}}table"
    cell_tags = {f"{{{table_ns}}}table-cell", f"{{{table_ns}}}covered-table-cell"}
    name_attr = f"{{{table_ns}}}name"
    repeat_attr = f"{{{table_ns}}}number-columns-repeated"
    repeat_rows_attr = f"{{{table_ns}}}number-rows-repeated"
    value_attrs = (f"{{{office_ns}}}value", f"{{{office_ns}}}date-value",
                   f"{{{office_ns}}}string-value")
    archive = zipfile.ZipFile(source)
    xml_stream = archive.open("content.xml")
    events = iter(ElementTree.iterparse(xml_stream, events=("start", "end")))
    stack = []
    try:
        for event, element in events:
            if event == "start":
                stack.append(element)
                if element.tag != table_tag:
                    continue
                sheet_name = element.attrib.get(name_attr, "Sheet")
                table_element = element

                def rows_for_table():
                    row_count = 0
                    for row_event, row_element in events:
                        if row_event == "start":
                            stack.append(row_element)
                            continue
                        if row_element.tag == row_tag:
                            repeated_rows = int(row_element.attrib.get(repeat_rows_attr, "1") or "1")
                            if repeated_rows < 1 or repeated_rows > 1000:
                                raise ValueError("ODS row repetition exceeds the configured safety limit.")
                            row_count += repeated_rows
                            if row_count > 1_000_000:
                                raise ValueError("ODS sheet exceeds the configured row safety limit.")
                            row = []
                            for cell in list(row_element):
                                if cell.tag not in cell_tags:
                                    continue
                                value = " ".join(part.strip() for part in cell.itertext() if part.strip())
                                if not value:
                                    value = next((cell.attrib[attr] for attr in value_attrs if attr in cell.attrib), "")
                                repeated = int(cell.attrib.get(repeat_attr, "1") or "1")
                                if repeated < 1 or repeated > 1000:
                                    raise ValueError("ODS cell repetition exceeds the configured safety limit.")
                                row.extend([value] * repeated)
                            parent = stack[-2] if len(stack) > 1 else None
                            if parent is not None:
                                parent.remove(row_element)
                            row_element.clear()
                            if stack and stack[-1] is row_element:
                                stack.pop()
                            for _ in range(repeated_rows):
                                yield row
                        elif row_element is table_element:
                            parent = stack[-2] if len(stack) > 1 else None
                            if parent is not None:
                                parent.remove(row_element)
                            row_element.clear()
                            if stack and stack[-1] is row_element:
                                stack.pop()
                            return
                        elif stack and stack[-1] is row_element:
                            stack.pop()

                yield sheet_name, rows_for_table()
            elif stack and stack[-1] is element:
                stack.pop()
    finally:
        xml_stream.close()
        archive.close()


def _count_office_visual_assets(source, suffix: str) -> dict:
    """Count embedded Office images/charts that the text parser does not inspect."""
    counts = {"images": 0, "charts": 0}
    try:
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                lowered = name.lower()
                if suffix == ".docx":
                    if lowered.startswith("word/media/") and not lowered.endswith("/"):
                        counts["images"] += 1
                    if lowered.startswith("word/charts/") and lowered.endswith(".xml"):
                        counts["charts"] += 1
                elif suffix == ".pptx":
                    if lowered.startswith("ppt/media/") and not lowered.endswith("/"):
                        counts["images"] += 1
                    if lowered.startswith("ppt/charts/") and lowered.endswith(".xml"):
                        counts["charts"] += 1
                elif suffix in {".xlsx", ".xlsm"}:
                    if lowered.startswith("xl/media/") and not lowered.endswith("/"):
                        counts["images"] += 1
                    if lowered.startswith("xl/charts/") and lowered.endswith(".xml"):
                        counts["charts"] += 1
    except (OSError, zipfile.BadZipFile):
        # The format parser below remains responsible for reporting invalid files.
        return counts
    return counts



def _configure_tesseract(pytesseract):
    """Prefer a valid configured executable, then PATH, then standard Windows install paths."""
    from app.ingestion.ocr_health import find_tesseract_binary
    binary = find_tesseract_binary()
    if binary:
        pytesseract.pytesseract.tesseract_cmd = binary
    else:
        configured = str(settings.tesseract_cmd or "").strip()
        pytesseract.pytesseract.tesseract_cmd = configured or "tesseract"


def _iter_office_visual_text(source, suffix: str, audit: dict | None = None):
    """Extract text from embedded Office images and cached chart labels/values.

    This is a bounded local OCR/XML fallback, not visual-semantic understanding.
    Every emitted block names its archive member so the source can be inspected.
    """
    image_prefixes = {
        ".docx": "word/media/", ".pptx": "ppt/media/",
        ".xlsx": "xl/media/", ".xlsm": "xl/media/",
    }
    chart_prefixes = {
        ".docx": "word/charts/", ".pptx": "ppt/charts/",
        ".xlsx": "xl/charts/", ".xlsm": "xl/charts/",
    }
    if suffix not in image_prefixes:
        return
    try:
        with zipfile.ZipFile(source) as archive:
            members = archive.namelist()
            image_names = [n for n in members if n.lower().startswith(image_prefixes[suffix])
                           and not n.endswith("/")]
            chart_names = [n for n in members if n.lower().startswith(chart_prefixes[suffix])
                           and n.lower().endswith(".xml")]
            max_member_bytes = max(1, int(settings.max_archive_uncompressed_mb)) * 1024 * 1024
            for name in chart_names:
                try:
                    info = archive.getinfo(name)
                    if info.file_size > max_member_bytes:
                        if audit is not None:
                            audit["warnings"].append(f"Skipped oversized embedded chart {name}.")
                        continue
                    root = ElementTree.fromstring(archive.read(name))
                    values = [re.sub(r"\s+", " ", (node.text or "")).strip()
                              for node in root.iter()
                              if node.tag.rsplit("}", 1)[-1] in {"v", "t"}
                              and (node.text or "").strip()]
                    # Preserve labels and cached datapoints in original order.
                    if values:
                        text = "Chart data/labels (cached XML values):\n" + " | ".join(values[:2000])
                        block = _block(text, f"Embedded chart: {name}")
                        if block:
                            if audit is not None:
                                audit["visual_assets_processed"] = int(audit.get("visual_assets_processed", 0)) + 1
                            yield block
                except Exception as exc:
                    if audit is not None:
                        audit["warnings"].append(f"Could not parse embedded chart {name}: {type(exc).__name__}")
            if image_names and settings.ocr_enabled:
                try:
                    import pytesseract
                    from PIL import Image
                    _configure_tesseract(pytesseract)
                except Exception as exc:
                    if audit is not None:
                        audit["warnings"].append(f"Embedded Office images detected but OCR is unavailable: {exc}")
                    image_names = []
                for name in image_names:
                    try:
                        info = archive.getinfo(name)
                        if info.file_size > max_member_bytes:
                            if audit is not None:
                                audit["warnings"].append(f"Skipped oversized embedded image {name}.")
                            continue
                        payload = archive.read(name)
                        with Image.open(io.BytesIO(payload)) as image:
                            image.load()
                            if image.width * image.height > settings.max_image_pixels:
                                raise ValueError("embedded image exceeds configured pixel limit")
                            text = pytesseract.image_to_string(image, timeout=settings.ocr_timeout_seconds)
                        if audit is not None:
                            audit.setdefault("ocr_source_units", []).append(f"Embedded image: {name}")
                        block = _block(text, f"Embedded image OCR: {name}")
                        if block:
                            if audit is not None:
                                audit["visual_assets_processed"] = int(audit.get("visual_assets_processed", 0)) + 1
                            yield block
                        elif audit is not None:
                            audit["warnings"].append(f"OCR returned no readable text for embedded image {name}.")
                    except Exception as exc:
                        if audit is not None:
                            audit["warnings"].append(f"Embedded image OCR failed for {name}: {type(exc).__name__}: {exc}")
            elif image_names and audit is not None:
                audit["warnings"].append("Embedded Office images were detected but OCR is disabled; visual content remains unprocessed.")
    except (OSError, zipfile.BadZipFile) as exc:
        if audit is not None:
            audit["warnings"].append(f"Could not inspect embedded Office visual assets: {exc}")


from html.parser import HTMLParser as _BaseHTMLParser


class _StructuredHTMLParser(_BaseHTMLParser):
    """Stream-friendly HTML parser preserving headings (h1-h6), blocks, lists, and table rows."""

    _HEADING_TAGS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####", "h5": "#####", "h6": "######"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "header", "footer", "main", "blockquote", "pre", "li", "br"}

    def __init__(self):
        super().__init__()
        self.lines: list[str] = []
        self.pending_chars = 0
        self.skip_depth = 0
        self._heading_prefix: str | None = None
        self._heading_buf: list[str] = []
        self._in_tr = False
        self._in_cell = False
        self._row_cells: list[str] = []
        self._cell_buf: list[str] = []
        self._text_buf: list[str] = []

    def _flush_text_buf(self) -> None:
        raw = re.sub(r"\s+", " ", "".join(self._text_buf)).strip()
        self._text_buf.clear()
        if raw:
            self.lines.append(raw)
            self.pending_chars += len(raw) + 1

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if t in self._HEADING_TAGS:
            self._flush_text_buf()
            self._heading_prefix = self._HEADING_TAGS[t]
            self._heading_buf = []
        elif t == "tr":
            self._flush_text_buf()
            self._in_tr = True
            self._row_cells = []
        elif t in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._cell_buf = []
        elif t in self._BLOCK_TAGS:
            self._flush_text_buf()
            if t == "li":
                self._text_buf.append("- ")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if t in self._HEADING_TAGS and self._heading_prefix is not None:
            heading = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if heading:
                line = f"{self._heading_prefix} {heading}"
                self.lines.append(line)
                self.pending_chars += len(line) + 1
            self._heading_prefix = None
            self._heading_buf = []
        elif t in ("td", "th") and self._in_cell:
            cell = _clean_cell("".join(self._cell_buf))
            self._row_cells.append(cell)
            self._in_cell = False
            self._cell_buf = []
        elif t == "tr" and self._in_tr:
            if any(c.strip() for c in self._row_cells):
                row_line = " | ".join(self._row_cells)
                self.lines.append(row_line)
                self.pending_chars += len(row_line) + 1
            self._in_tr = False
            self._in_cell = False
            self._row_cells = []
        elif t in self._BLOCK_TAGS:
            self._flush_text_buf()

    def handle_data(self, data):
        if self.skip_depth or not data:
            return
        if self._heading_prefix is not None:
            self._heading_buf.append(data)
        elif self._in_cell:
            self._cell_buf.append(data)
        else:
            self._text_buf.append(data)

    def take(self, *, final: bool = False) -> str:
        if final:
            self._flush_text_buf()
        out = "\n".join(self.lines)
        self.lines = []
        self.pending_chars = 0
        return out


def _extract_html_text(raw_html: str) -> str:
    parser = _StructuredHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.take(final=True)


def _read_ole2_streams(data: bytes) -> dict[str, bytes]:
    """Read named streams from an MS-CFB (OLE2) binary container without external deps."""
    if len(data) < 512 or data[:8] != b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise ValueError("Not a valid OLE2 compound document.")

    _free_sec = 0xFFFFFFFF
    _end_sec = 0xFFFFFFFE
    _max_reg_sec = 0xFFFFFFFA

    sector_shift, mini_sector_shift = struct.unpack_from("<HH", data, 30)
    if sector_shift not in (9, 12) or mini_sector_shift != 6:
        raise ValueError("Unsupported OLE2 sector geometry.")
    sector_size = 1 << sector_shift
    mini_sector_size = 1 << mini_sector_shift

    first_dir_sector = struct.unpack_from("<I", data, 48)[0]
    mini_cutoff = struct.unpack_from("<I", data, 56)[0]
    first_mini_fat_sector = struct.unpack_from("<I", data, 60)[0]
    num_mini_fat_sectors = struct.unpack_from("<I", data, 64)[0]
    first_difat_sector = struct.unpack_from("<I", data, 68)[0]
    num_difat_sectors = struct.unpack_from("<I", data, 72)[0]

    def read_sector(sec_idx: int) -> bytes:
        offset = (sec_idx + 1) * sector_size
        if offset < 512 or offset >= len(data):
            return b""
        return data[offset : offset + sector_size]

    # Collect FAT sector indices from header DIFAT (109 entries) + extra DIFAT chain
    fat_sectors = [
        sec for sec in struct.unpack_from("<109I", data, 76) if sec < _max_reg_sec
    ]
    difat_sec = first_difat_sector
    seen_difat = set()
    entries_per_sector = (sector_size // 4) - 1
    while difat_sec < _max_reg_sec and len(seen_difat) < max(1, num_difat_sectors + 1):
        if difat_sec in seen_difat:
            break
        seen_difat.add(difat_sec)
        sec_bytes = read_sector(difat_sec)
        if len(sec_bytes) < sector_size:
            break
        vals = struct.unpack_from(f"<{sector_size // 4}I", sec_bytes, 0)
        fat_sectors.extend(s for s in vals[:entries_per_sector] if s < _max_reg_sec)
        difat_sec = vals[-1]

    fat: list[int] = []
    for fsec in fat_sectors:
        sec_bytes = read_sector(fsec)
        if len(sec_bytes) < sector_size:
            break
        fat.extend(struct.unpack_from(f"<{sector_size // 4}I", sec_bytes, 0))

    def read_chain(start_sec: int, max_bytes: int | None = None) -> bytes:
        if start_sec >= _max_reg_sec or start_sec in (_free_sec, _end_sec):
            return b""
        out = bytearray()
        sec = start_sec
        seen = set()
        limit = max(1, len(fat) + 1)
        while sec < _max_reg_sec and sec not in seen and len(seen) < limit:
            seen.add(sec)
            chunk = read_sector(sec)
            if not chunk:
                break
            out.extend(chunk)
            if max_bytes is not None and len(out) >= max_bytes:
                return bytes(out[:max_bytes])
            sec = fat[sec] if sec < len(fat) else _end_sec
        return bytes(out[:max_bytes]) if max_bytes is not None else bytes(out)

    dir_bytes = read_chain(first_dir_sector)
    mini_fat_bytes = read_chain(first_mini_fat_sector) if num_mini_fat_sectors else b""
    mini_fat = list(
        struct.unpack_from(f"<{len(mini_fat_bytes) // 4}I", mini_fat_bytes, 0)
    ) if len(mini_fat_bytes) >= 4 else []

    entries = []
    mini_stream = b""
    for offset in range(0, len(dir_bytes) - 127, 128):
        entry = dir_bytes[offset : offset + 128]
        name_len = struct.unpack_from("<H", entry, 64)[0]
        obj_type = entry[66]
        if obj_type == 0 or name_len < 2 or name_len > 64:
            continue
        name = entry[: name_len - 2].decode("utf-16-le", errors="ignore")
        start_sec = struct.unpack_from("<I", entry, 116)[0]
        size_low = struct.unpack_from("<I", entry, 120)[0]
        size_high = struct.unpack_from("<I", entry, 124)[0] if sector_size >= 4096 else 0
        stream_size = size_low | (size_high << 32)
        if obj_type == 5:
            mini_stream = read_chain(start_sec, stream_size)
        elif obj_type == 2 and name in {"WordDocument", "0Table", "1Table"}:
            entries.append((name, start_sec, stream_size))

    def read_mini_chain(start_sec: int, size: int) -> bytes:
        if not mini_stream or start_sec >= _max_reg_sec:
            return b""
        out = bytearray()
        sec = start_sec
        seen = set()
        limit = max(1, len(mini_fat) + 1)
        while sec < _max_reg_sec and sec not in seen and len(seen) < limit and len(out) < size:
            seen.add(sec)
            off = sec * mini_sector_size
            if off >= len(mini_stream):
                break
            out.extend(mini_stream[off : off + mini_sector_size])
            sec = mini_fat[sec] if sec < len(mini_fat) else _end_sec
        return bytes(out[:size])

    streams: dict[str, bytes] = {}
    for name, start_sec, stream_size in entries:
        if stream_size == 0:
            streams[name] = b""
        elif stream_size < mini_cutoff and mini_stream:
            streams[name] = read_mini_chain(start_sec, stream_size)
        else:
            streams[name] = read_chain(start_sec, stream_size)
    return streams


def _clean_doc_text(raw_text: str) -> str:
    """Normalize MS-DOC control bytes, tables (\x07), and field codes into clean text."""
    # Strip Word field instructions (\x13 ... \x14 visible \x15 or \x13 ... \x15)
    cleaned_chars: list[str] = []
    field_depth = 0
    in_result = False
    for ch in raw_text:
        if ch == "\x13":
            field_depth += 1
            in_result = False
        elif ch == "\x14" and field_depth > 0:
            in_result = True
        elif ch == "\x15" and field_depth > 0:
            field_depth -= 1
            in_result = False
        elif field_depth == 0 or in_result:
            cleaned_chars.append(ch)
    text = "".join(cleaned_chars)
    # Row end is \x07\x07; cell end is single \x07
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x07\x07", "\n").replace("\x07", " | ")
    text = text.replace("\x0b", "\n").replace("\x0c", "\n")
    text = re.sub(r"[\x00-\x08\x0e-\x1f]", "", text)
    lines = [re.sub(r"\s*\|\s*$", "", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _extract_ole2_doc_fallback_text(word_doc: bytes) -> str:
    """Fallback span extraction for legacy Word formats lacking a modern PlcPcd table."""
    spans: list[str] = []
    # Check UTF-16LE runs first, then printable ASCII/Latin runs
    for m in re.finditer(rb"(?:[\x20-\x7e\r\n\t]\x00){12,}", word_doc):
        txt = m.group(0).decode("utf-16-le", errors="ignore").strip()
        if txt:
            spans.append(txt)
    if not spans:
        for m in re.finditer(rb"[\x20-\x7e\r\n\t]{20,}", word_doc):
            txt = m.group(0).decode("cp1252", errors="ignore").strip()
            if txt:
                spans.append(txt)
    return _clean_doc_text("\n".join(spans))


def _extract_legacy_doc_text(data: bytes) -> str:
    """Extract clean text from legacy .doc variants (OLE2 MS-DOC, RTF, or HTML/XML)."""
    stripped = data.lstrip()
    if stripped.startswith(b"\xef\xbb\xbf"):
        stripped = stripped[3:].lstrip()
    low_head = stripped[:256].lower()

    if stripped.startswith(b"{\\rtf"):
        from striprtf.striprtf import rtf_to_text
        return rtf_to_text(data.decode("utf-8", errors="replace"))

    if low_head.startswith((b"<html", b"<!doctype", b"<?xml", b"<w:worddocument", b"mime-version:")):
        raw_str = data.decode("utf-8", errors="replace")
        if low_head.startswith(b"<?xml") or b"<w:worddocument" in low_head:
            try:
                root = ElementTree.fromstring(data)
                return "\n".join(x.strip() for x in root.itertext() if x.strip())
            except Exception:
                pass
        return _extract_html_text(raw_str)

    if not data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raise ValueError("Unsupported or invalid .doc binary format.")

    streams = _read_ole2_streams(data)
    wd = streams.get("WordDocument")
    if not wd or len(wd) < 36:
        raise ValueError("Invalid .doc container: missing WordDocument stream.")

    w_ident, _n_fib = struct.unpack_from("<HH", wd, 0)
    flags = struct.unpack_from("<H", wd, 10)[0]
    if flags & 0x0100:
        raise ValueError("Password-protected/encrypted .doc files are not supported.")

    table_name = "1Table" if (flags & 0x0200) else "0Table"
    tbl = streams.get(table_name) or streams.get("1Table") or streams.get("0Table") or b""

    if w_ident == 0xA5EC and len(wd) >= 68:
        csw = struct.unpack_from("<H", wd, 32)[0]
        off_cslw = 34 + 2 * csw
        if off_cslw + 2 <= len(wd):
            cslw = struct.unpack_from("<H", wd, off_cslw)[0]
            off_lw = off_cslw + 2
            ccp_text = struct.unpack_from("<I", wd, off_lw + 12)[0] if (off_lw + 16 <= len(wd) and cslw >= 4) else 0
            off_cb = off_lw + 4 * cslw
            if off_cb + 2 <= len(wd):
                cb_rg_fc_lcb = struct.unpack_from("<H", wd, off_cb)[0]
                fc_clx_off = off_cb + 2 + 33 * 8
                if cb_rg_fc_lcb > 33 and fc_clx_off + 8 <= len(wd):
                    fc_clx, lcb_clx = struct.unpack_from("<II", wd, fc_clx_off)
                    clx = tbl[fc_clx : fc_clx + lcb_clx]
                    pos = 0
                    while pos < len(clx):
                        clxt = clx[pos]
                        if clxt == 0x01 and pos + 3 <= len(clx):
                            cb_grpprl = struct.unpack_from("<H", clx, pos + 1)[0]
                            pos += 3 + cb_grpprl
                        elif clxt == 0x02 and pos + 5 <= len(clx):
                            lcb_pcd = struct.unpack_from("<I", clx, pos + 1)[0]
                            pcd_bytes = clx[pos + 5 : pos + 5 + lcb_pcd]
                            n_pieces = (len(pcd_bytes) - 4) // 12 if len(pcd_bytes) >= 16 else 0
                            if n_pieces > 0:
                                cps = struct.unpack_from(f"<{n_pieces + 1}I", pcd_bytes, 0)
                                pcd_base = 4 * (n_pieces + 1)
                                parts: list[str] = []
                                max_cp = ccp_text if ccp_text > 0 else cps[-1]
                                for idx in range(n_pieces):
                                    cp_s = cps[idx]
                                    cp_e = min(cps[idx + 1], max_cp) if ccp_text > 0 else cps[idx + 1]
                                    if cp_e <= cp_s:
                                        continue
                                    count = cp_e - cp_s
                                    fc_raw = struct.unpack_from("<I", pcd_bytes, pcd_base + idx * 8 + 2)[0]
                                    if fc_raw & 0x40000000:
                                        off = (fc_raw & ~0x40000000) // 2
                                        parts.append(wd[off : off + count].decode("cp1252", errors="replace"))
                                    else:
                                        off = fc_raw & ~0x40000000
                                        parts.append(wd[off : off + count * 2].decode("utf-16-le", errors="replace"))
                                extracted = _clean_doc_text("".join(parts))
                                if extracted:
                                    return extracted
                            break
                        else:
                            break

    return _extract_ole2_doc_fallback_text(wd)


def iter_extract(path: str | Path, content: bytes | None = None, progress_callback=None, audit: dict | None = None):
    """Yield source blocks and optionally populate a machine-readable extraction audit.

    The two-item ``(source_location, text)`` yield contract is intentionally
    unchanged so existing callers remain compatible. ``audit`` is an optional
    mutable dictionary populated with format-specific coverage observations.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    raw = content
    source = io.BytesIO(raw) if raw is not None else path
    if audit is not None:
        audit.clear()
        audit.update({
            "schema_version": 1,
            "file_format": suffix.lstrip("."),
            "source_units_total": None,
            "source_units_with_text": 0,
            "empty_source_units": [],
            "ocr_source_units": [],
            "visual_assets_detected": {"images": 0, "charts": 0},
            "visual_assets_processed": 0,
            "warnings": [],
            "coverage_status": "not_fully_measured",
        })
        if suffix in {".docx", ".pptx", ".xlsx", ".xlsm"}:
            visual_source = io.BytesIO(raw) if raw is not None else path
            visual_counts = _count_office_visual_assets(visual_source, suffix)
            audit["visual_assets_detected"] = visual_counts
            if sum(visual_counts.values()):
                audit["coverage_status"] = "review_required"
                audit["warnings"].append(
                    "Embedded Office images/charts were detected. OCR/XML extraction is attempted where available, but visual meaning may still be missing; inspect the original assets."
                )
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file extension: {suffix or '(none)'}")
    if raw is None and (suffix in {".docx", ".pptx", ".xlsx", ".xlsm", ".ods", ".odt"} or (
        suffix == ".doc" and path.is_file() and path.open("rb").read(4) == b"PK\x03\x04"
    )):
        _check_archive_limits(path, ".docx" if suffix == ".doc" else suffix)
    if suffix == '.pdf':
        import fitz
        with (fitz.open(stream=raw, filetype='pdf') if raw is not None else fitz.open(path)) as doc:
            if audit is not None:
                audit["source_units_total"] = len(doc)
                audit["coverage_status"] = "measured"
            if len(doc) > settings.max_pdf_pages:
                raise ValueError(f"PDF exceeds configured page limit ({settings.max_pdf_pages})")
            repeated_boundaries = _find_repeated_pdf_boundary_lines(doc)
            for i, page in enumerate(doc, 1):
                if progress_callback:
                    progress_callback("Extraction", 10 + int(25 * (i - 1) / max(1, len(doc))), f"Reading PDF page {i}/{len(doc)}")
                text = page.get_text("text") or ""
                page_images = page.get_images()
                has_images = bool(page_images)
                if audit is not None and page_images:
                    audit["image_count"] = int(audit.get("image_count", 0)) + len(page_images)
                if len(text.strip()) < 20 and has_images and not settings.ocr_enabled:
                    raise NoReadableTextError(
                        f"PDF page {i} in {path.name} appears image-based. Enable local OCR to avoid incomplete extraction."
                    )
                if len(text.strip()) < 20 and has_images and settings.ocr_enabled:
                    try:
                        import pytesseract
                        from PIL import Image
                        rect = page.rect
                        requested_scale = 2.0
                        estimated_pixels = max(1.0, rect.width * requested_scale) * max(1.0, rect.height * requested_scale)
                        if estimated_pixels > settings.max_image_pixels:
                            requested_scale *= (settings.max_image_pixels / estimated_pixels) ** 0.5
                        pix = page.get_pixmap(matrix=fitz.Matrix(requested_scale, requested_scale), alpha=False)
                        image = Image.open(io.BytesIO(pix.tobytes("png")))
                        if image.width * image.height > settings.max_image_pixels:
                            raise ValueError("Rendered PDF page exceeds image pixel limit")
                        _configure_tesseract(pytesseract)
                        text = _clean_extracted_pdf_text(
                            pytesseract.image_to_string(image, timeout=settings.ocr_timeout_seconds),
                            is_ocr=True,
                        )
                        if audit is not None:
                            audit["ocr_source_units"].append(f"Page {i}")
                            audit["visual_assets_processed"] = int(audit.get("visual_assets_processed", 0)) + len(page_images)
                    except Exception as exc:
                        logger.exception("OCR failed on %s page %s", path.name, i)
                        raise RuntimeError(f"OCR failed on {path.name}, page {i}: {exc}") from exc
                else:
                    text = _extract_pdf_page_layout_and_tables(page, text)
                    if i >= 2 and repeated_boundaries:
                        text = _strip_repeated_boundary_lines(text, repeated_boundaries, page=page)
                    text = _clean_extracted_pdf_text(text, is_ocr=False)
                b = _block(text, f"Page {i}")
                significant_images = [img for img in page_images if len(img) > 3 and img[2] >= 80 and img[3] >= 80]
                if significant_images and len((page.get_text("text") or "").strip()) >= 20 and settings.ocr_enabled:
                    # OCR the full image-bearing page as a separate evidence block.
                    # Native PDF text remains untouched and retains its own citation.
                    try:
                        import pytesseract
                        from PIL import Image
                        rect = page.rect
                        scale = 1.75
                        pixels = max(1.0, rect.width * scale) * max(1.0, rect.height * scale)
                        if pixels > settings.max_image_pixels:
                            scale *= (settings.max_image_pixels / pixels) ** 0.5
                        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
                        visual_image = Image.open(io.BytesIO(pix.tobytes("png")))
                        _configure_tesseract(pytesseract)
                        visual_text = _clean_extracted_pdf_text(
                            pytesseract.image_to_string(
                                visual_image, timeout=settings.ocr_timeout_seconds
                            ),
                            is_ocr=True,
                        )
                        native_words = {
                            w.casefold()
                            for w in re.findall(r"[A-Za-z0-9]{2,}", text or "")
                        }
                        if native_words and visual_text:
                            unique_lines = []
                            for line in visual_text.splitlines():
                                lwords = [w.casefold() for w in re.findall(r"[A-Za-z0-9]{2,}", line)]
                                if not lwords:
                                    continue
                                overlap_ratio = sum(1 for w in lwords if w in native_words) / len(lwords)
                                if overlap_ratio < 0.8:
                                    unique_lines.append(line)
                            visual_text = "\n".join(unique_lines).strip()
                        visual_block = _block(visual_text, f"Page {i} visual OCR") if len(visual_text.strip()) >= 12 else None
                        if visual_block:
                            yield visual_block
                            if audit is not None:
                                audit["visual_assets_processed"] = int(audit.get("visual_assets_processed", 0)) + len(page_images)
                                audit["ocr_source_units"].append(f"Page {i} visual OCR")
                    except Exception as exc:
                        if audit is not None:
                            audit["warnings"].append(f"Visual OCR failed on Page {i}: {type(exc).__name__}: {exc}")
                if b:
                    if audit is not None:
                        audit["source_units_with_text"] += 1
                    yield b
                elif audit is not None:
                    audit["empty_source_units"].append(f"Page {i}")
                if audit is not None and has_images:
                    audit.setdefault("image_source_units", []).append(f"Page {i}")
                if progress_callback:
                    progress_callback("Extraction", 10 + int(25 * i / max(1, len(doc))), f"Read PDF page {i}/{len(doc)}")
            if audit is not None:
                has_unprocessed_visuals = bool(audit.get("image_source_units"))
                audit["coverage_status"] = (
                    "review_required" if audit["empty_source_units"] or has_unprocessed_visuals else "complete"
                )
                if audit["empty_source_units"]:
                    audit["warnings"].append(
                        "One or more PDF pages produced no text; inspect these pages before treating extraction as complete."
                    )
                if has_unprocessed_visuals:
                    audit["visual_assets_detected"] = {
                        "images": int(audit.get("image_count", 0)), "charts": 0
                    }
                    audit["visual_asset_pages"] = len(audit.get("image_source_units", []))
                    audit["warnings"].append(
                        "PDF pages contain embedded images. OCR was attempted where enabled, but OCR does not interpret visual relationships, charts, or diagrams reliably; inspect the original pages."
                    )
        return
    if suffix == '.doc':
        doc_bytes = raw if raw is not None else path.read_bytes()
        if doc_bytes.startswith(b"PK\x03\x04"):
            suffix = '.docx'
            raw = doc_bytes
        else:
            if progress_callback:
                progress_callback("Extraction", 20, "Reading legacy .doc content")
            text = _extract_legacy_doc_text(doc_bytes)
            for i, part in enumerate(re.split(r'\n\s*\n', text), 1):
                b = _block(part, "document" if i == 1 else f"Section {i}")
                if b:
                    yield b
            return
    if suffix == '.docx':
        from docx import Document
        doc = Document(io.BytesIO(raw) if raw is not None else str(path))
        from docx.text.paragraph import Paragraph
        from docx.table import Table
        pidx=tidx=0
        paragraph_buffer=[]
        def flush_paragraphs():
            nonlocal pidx, paragraph_buffer
            if paragraph_buffer:
                pidx += 1
                b=_block("\n".join(paragraph_buffer), "document" if pidx == 1 else f"document part {pidx}")
                paragraph_buffer=[]
                if b: return b
            return None
        child_count = max(1, len(list(doc.element.body.iterchildren())))
        for child_index, child in enumerate(doc.element.body.iterchildren(), 1):
            if progress_callback:
                progress_callback("Extraction", 10 + int(25 * child_index / child_count), f"Reading DOCX element {child_index}/{child_count}")
            if child.tag.endswith('}p'):
                para = Paragraph(child, doc)
                ptxt = para.text.strip()
                if ptxt:
                    style_name = str(getattr(getattr(para, "style", None), "name", "") or "")
                    h_m = re.match(r"Heading\s*(\d)", style_name, re.I)
                    if h_m:
                        level = min(6, max(1, int(h_m.group(1))))
                        paragraph_buffer.append(f"{'#' * level} {ptxt}")
                    elif style_name.lower() == "title":
                        paragraph_buffer.append(f"# {ptxt}")
                    else:
                        paragraph_buffer.append(ptxt)
            elif child.tag.endswith('}tbl'):
                b=flush_paragraphs()
                if b: yield b
                tidx += 1
                table=Table(child, doc)
                rows=[[cell.text for cell in row.cells] for row in table.rows]
                yield from _table_blocks(rows, f"Table {tidx}", settings.extraction_block_rows)
        b=flush_paragraphs()
        if b: yield b
        yield from _iter_office_visual_text(io.BytesIO(raw) if raw is not None else path, suffix, audit)
        return
    if suffix == '.pptx':
        from pptx import Presentation
        prs = Presentation(io.BytesIO(raw) if raw is not None else str(path))
        for si, slide in enumerate(prs.slides, 1):
            texts=[]
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip(): texts.append(shape.text)
                if getattr(shape, "has_table", False):
                    for row in shape.table.rows: texts.append(" | ".join(c.text for c in row.cells))
            b = _block("\n".join(texts), f"Slide {si}")
            if b: yield b
        yield from _iter_office_visual_text(io.BytesIO(raw) if raw is not None else path, suffix, audit)
        return
    if suffix in {'.xlsx', '.xlsm'}:
        # openpyxl read-only mode streams worksheet rows rather than materializing
        # every cell in a Pandas DataFrame.
        from openpyxl import load_workbook
        workbook = load_workbook(source, read_only=True, data_only=True)
        try:
            for sheet in workbook.worksheets:
                yield from _table_blocks(sheet.iter_rows(values_only=True),
                                         f"Sheet {sheet.title}", settings.extraction_block_rows)
        finally:
            workbook.close()
        yield from _iter_office_visual_text(io.BytesIO(raw) if raw is not None else path, suffix, audit)
        return
    if suffix == '.ods':
        for name, rows in _iter_ods_tables(source):
            yield from _table_blocks(rows, f"Sheet {name}", settings.extraction_block_rows)
        return
    if suffix == '.csv':
        if raw is not None:
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeDecodeError:
                text = raw.decode('cp1252', errors='replace')
            yield from _table_blocks(csv.reader(io.StringIO(text)), "CSV", settings.extraction_block_rows)
        else:
            encoding = "utf-8-sig"
            with path.open("rb") as probe:
                sample = probe.read(128 * 1024)
            try:
                sample.decode("utf-8-sig")
            except UnicodeDecodeError:
                encoding = "cp1252"
            with path.open("r", encoding=encoding, errors="replace", newline="") as stream:
                yield from _table_blocks(csv.reader(stream), "CSV", settings.extraction_block_rows)
        return
    if suffix in {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}:
        from PIL import Image
        image = Image.open(io.BytesIO(raw) if raw is not None else path)
        if image.width * image.height > settings.max_image_pixels: raise ValueError("Image exceeds configured pixel limit")
        if not settings.ocr_enabled: raise NoReadableTextError("Image has no directly extractable text; enable local Tesseract OCR to process images.")
        import pytesseract
        _configure_tesseract(pytesseract)
        if audit is not None:
            audit["source_units_total"] = 1
            audit["coverage_status"] = "measured"
            audit["visual_assets_detected"] = {"images": 1, "charts": 0}
            audit["ocr_source_units"].append("Image OCR")
        b = _block(pytesseract.image_to_string(image, timeout=settings.ocr_timeout_seconds), "Image OCR")
        if b:
            if audit is not None:
                audit["source_units_with_text"] = 1
                audit["visual_assets_processed"] = 1
                audit["coverage_status"] = "review_required"
                audit["warnings"].append(
                    "Image OCR completed, but recognition accuracy and visual meaning must be checked against the original image."
                )
            yield b
        elif audit is not None:
            audit["empty_source_units"].append("Image OCR")
            audit["coverage_status"] = "review_required"
            audit["warnings"].append("OCR returned no readable text for the image.")
        return
    if suffix in {'.txt', '.md', '.log', '.yaml', '.yml'} and raw is None:
        paragraph = []
        section = 0
        with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
            for line in stream:
                if line.strip():
                    paragraph.append(line.rstrip("\r\n"))
                elif paragraph:
                    section += 1
                    block = _block("\n".join(paragraph), f"Section {section}")
                    paragraph = []
                    if block:
                        yield block
            if paragraph:
                section += 1
                block = _block("\n".join(paragraph), f"Section {section}")
                if block:
                    yield block
        return
    if suffix == '.eml':
        from email import policy
        from email.parser import BytesParser
        message=BytesParser(policy=policy.default).parsebytes(raw if raw is not None else path.read_bytes())
        body=[]
        for part in message.walk() if message.is_multipart() else [message]:
            filename=part.get_filename()
            if filename:
                payload=part.get_payload(decode=True) or b''
                ext=Path(filename).suffix.lower()
                if ext in {'.txt','.md','.csv','.json','.yaml','.yml'}:
                    b=_block(payload.decode('utf-8',errors='replace'), f"email attachment: {filename}")
                    if b: yield b
            elif part.get_content_type() in ('text/plain','text/html'):
                try:
                    value=part.get_content()
                    if part.get_content_type() == 'text/html':
                        value = _extract_html_text(str(value))
                    if value: body.append(str(value))
                except Exception: pass
        b=_block(('Subject: '+str(message.get('Subject'))+'\n' if message.get('Subject') else '')+'\n'.join(body), 'email body')
        if b: yield b
        return
    if suffix == '.rtf':
        from striprtf.striprtf import rtf_to_text
        text = rtf_to_text((raw if raw is not None else path.read_bytes()).decode('utf-8', errors='replace'))
    elif suffix in {'.html','.htm'}:
        import codecs
        parser = _StructuredHTMLParser()
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        section = 0
        if raw is not None:
            chunks = (raw[i:i + 65536] for i in range(0, len(raw), 65536))
            for chunk in chunks:
                parser.feed(decoder.decode(chunk))
                if parser.pending_chars >= 65536:
                    value = _block(parser.take(), f"HTML section {section + 1}")
                    if value:
                        section += 1
                        yield value
        else:
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    parser.feed(decoder.decode(chunk))
                    if parser.pending_chars >= 65536:
                        value = _block(parser.take(), f"HTML section {section + 1}")
                        if value:
                            section += 1
                            yield value
        parser.feed(decoder.decode(b"", final=True))
        parser.close()
        final_text = _block(parser.take(final=True), f"HTML section {section + 1}")
        if final_text:
            yield final_text
        return
    elif suffix in {'.xml'}:
        root=ElementTree.fromstring(raw) if raw is not None else ElementTree.parse(path).getroot(); text='\n'.join(x.strip() for x in root.itertext() if x.strip())
    elif suffix in {'.json'}:
        obj=json.loads((raw if raw is not None else path.read_bytes()).decode('utf-8-sig')); text=json.dumps(obj, ensure_ascii=False, indent=2)
    elif suffix in {'.yaml','.yml'}:
        text=(raw if raw is not None else path.read_bytes()).decode('utf-8-sig',errors='replace')
    elif suffix == '.odt':
        with zipfile.ZipFile(io.BytesIO(raw) if raw is not None else path) as zf:
            root=ElementTree.fromstring(zf.read('content.xml'))
        text='\n'.join(x.strip() for x in root.itertext() if x.strip())
    elif suffix in {'.txt','.md','.log','.eml'}:
        text=(raw if raw is not None else path.read_bytes()).decode('utf-8-sig',errors='replace')
    else:
        text=(raw if raw is not None else path.read_bytes()).decode('utf-8-sig',errors='replace')
    for i, part in enumerate(re.split(r'\n\s*\n', text), 1):
        b=_block(part, f"Section {i}")
        if b: yield b


def extract(path: str | Path, content: bytes | None = None, progress_callback=None) -> list[tuple[str, str]]:
    blocks = list(iter_extract(path, content, progress_callback=progress_callback))
    if not any(text.strip() for _location, text in blocks):
        raise NoReadableTextError(f"No readable text found in {Path(path).name}. If this is a scanned document or image, configure local Tesseract OCR.")
    return blocks


def _copy_file_durable(source: Path, destination: Path, block_size: int = 1024 * 1024) -> None:
    """Copy a staged upload to permanent storage and flush it before DB commit."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, destination.open("wb") as dst:
        for block in iter(lambda: src.read(block_size), b""):
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_archive_limits(path: Path, suffix: str) -> None:
    """Reject archive-based office files whose expanded size is unsafe."""
    if suffix == ".doc":
        if not path.is_file():
            return
        with path.open("rb") as stream:
            if stream.read(4) != b"PK\x03\x04":
                return
    elif suffix not in {".docx", ".pptx", ".xlsx", ".xlsm", ".ods", ".odt"}:
        return
    max_bytes = int(settings.max_archive_uncompressed_mb) * 1024 * 1024
    max_ratio = float(settings.max_archive_compression_ratio)
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > int(settings.max_archive_entries):
                raise ValueError(
                    f"Office archive contains more than {settings.max_archive_entries} entries."
                )
            total = 0
            compressed = 0
            for info in infos:
                if info.is_dir():
                    continue
                total += int(info.file_size)
                compressed += int(info.compress_size)
                if total > max_bytes:
                    raise ValueError(
                        f"Office archive expands beyond the configured limit "
                        f"({settings.max_archive_uncompressed_mb} MB)."
                    )
                if info.file_size > 0 and info.compress_size == 0:
                    raise ValueError("Office archive contains an invalid zero-sized compressed entry.")
            ratio = total / max(1, compressed)
            if ratio > max_ratio:
                raise ValueError(
                    f"Office archive compression ratio {ratio:.1f} exceeds the configured limit ({max_ratio:.1f})."
                )
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid {suffix} archive: {exc}") from exc


def _section_identifier(document_id: str, heading: str | None) -> str | None:
    """Stable per-document section id derived from the normalized heading.

    Preserves a stable parent link across chunks without inventing a heading:
    chunks that inherit the same section heading share the same section id.
    """
    normalized = re.sub(r"\s+", " ", str(heading or "")).strip().casefold()
    if not normalized:
        return None
    return hashlib.sha256(f"{document_id}|section|{normalized}".encode("utf-8")).hexdigest()[:16]


def ingest(path: str, content: bytes | None = None, owner_id: str = "local", progress_callback=None,
           filename: str | None = None, job_id: str | None = None) -> dict:
    """Persist, extract and index a document using bounded extraction/index batches.

    ``content`` remains supported for compatibility and tests. The background
    worker passes None so large uploads are copied and read from disk incrementally.
    """
    import uuid
    from datetime import datetime, timezone
    from app.storage.database import save_document, update_document
    from app.retrieval.chunker import chunk_text
    from app.retrieval.store import add
    from app.storage.files import atomic_write

    staged = Path(path)
    filename = Path(filename or staged.name).name
    suffix = staged.suffix.lower().replace('.upload', '')
    if suffix not in SUPPORTED:
        suffix = staged.suffixes[-2].lower() if len(staged.suffixes) >= 2 else staged.suffix.lower()
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {suffix}")

    document_id = str(uuid.uuid4())
    now_stamp = datetime.now(timezone.utc).isoformat()
    permanent = Path(settings.uploads_path) / f"{document_id}{suffix}"
    extracted_path = Path(settings.extracted_path) / f"{document_id}.jsonl"
    spool_path = Path(settings.extracted_path) / f"{document_id}.chunks.jsonl"
    permanent.parent.mkdir(parents=True, exist_ok=True)
    extracted_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        if content is not None:
            atomic_write(permanent, content)
            digest = hashlib.sha256(content).hexdigest()
        else:
            if not staged.is_file():
                raise FileNotFoundError(f"Staged upload is missing: {staged}")
            _copy_file_durable(staged, permanent)
            digest = _sha256_file(permanent)
    except Exception:
        # A failed copy/hash must not leave an unregistered partial original.
        permanent.unlink(missing_ok=True)
        raise


    from app.storage.database import get_by_hash
    try:
        existing = get_by_hash(digest, owner_id)
    except Exception:
        permanent.unlink(missing_ok=True)
        raise
    if existing and existing.get("processing_status") == "indexed" and existing.get("indexing_status") == "complete":
        permanent.unlink(missing_ok=True)
        if job_id:
            from app.storage.database import update_job
            update_job(job_id, document_id=existing["document_id"], document_created=0, updated_at=now_stamp)
        return {"document_id": existing["document_id"], "filename": filename,
                "document_type": (existing.get("source_metadata") or {}).get("document_type", "generic"),
                "blocks": 0, "chunks": existing.get("chunk_count", 0), "status": "indexed", "duplicate": True}

    doc = {"document_id": document_id, "owner_id": owner_id, "filename": filename,
           "stored_filename": permanent.name, "original_path": str(permanent), "content_hash": digest,
           "file_format": suffix.lstrip('.'), "uploaded_at": now_stamp, "updated_at": now_stamp,
           "processing_status": "processing", "extraction_status": "pending", "indexing_status": "pending",
           "chunk_count": 0, "source_metadata": {"document_type": "generic"},
           "extracted_path": str(extracted_path), "processing_error": None, "last_reconciled_at": None}
    block_count = 0
    chunk_count = 0
    sample_parts = []
    sample_chars = 0
    extraction_audit = {
        "schema_version": 1, "file_format": suffix.lstrip("."),
        "source_units_total": None, "source_units_with_text": 0,
        "empty_source_units": [], "ocr_source_units": [],
        "visual_assets_detected": {"images": 0, "charts": 0},
        "visual_assets_processed": 0, "warnings": [],
        "coverage_status": "not_fully_measured",
    }
    document_saved = False
    ingestion_started = False
    try:
        save_document(doc)
        document_saved = True
        if job_id:
            from app.storage.database import update_job
            update_job(job_id, document_id=document_id, updated_at=now_stamp)
        ingestion_started = True
        _check_archive_limits(permanent, suffix)
        if progress_callback:
            progress_callback("Extraction", 10, "Extracting document text")
        from app.ingestion.chunk_metadata import (
            annotate_email_contact_header,
            classify_content_type,
            derive_section_heading,
            extract_table_metadata,
            parse_page_number,
            prepend_chunk_context_header,
        )
        # Spool extracted blocks and chunks to disk; never retain the full corpus
        # or all chunk records in RAM.
        current_heading: str | None = None
        table_counter = 0
        last_table_meta: dict | None = None
        with extracted_path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8", newline="\n") as extracted_out, \
             spool_path.open("w", encoding="utf-8", newline="\n") as chunks_out:
            for location, block_text in iter_extract(
                permanent, content, progress_callback=progress_callback, audit=extraction_audit
            ):
                block_count += 1
                block_hash = hashlib.sha256(block_text.encode("utf-8")).hexdigest()
                block_id = hashlib.sha256(
                    f"{digest}|block|{block_count}|{location}|{block_hash}".encode("utf-8")
                ).hexdigest()
                ocr_locations = set(extraction_audit.get("ocr_source_units", []))
                if "Embedded image OCR" in location:
                    extraction_method = "office_image_ocr"
                elif "Embedded chart" in location:
                    extraction_method = "office_chart_xml"
                elif "visual OCR" in location:
                    extraction_method = "pdf_visual_ocr"
                elif location in ocr_locations or (suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}):
                    extraction_method = "ocr"
                elif suffix == ".pdf":
                    extraction_method = "pdf_native_text"
                elif suffix in {".xlsx", ".xlsm", ".ods", ".csv"}:
                    extraction_method = "table_extraction"
                else:
                    extraction_method = "native_parser"
                page_num = parse_page_number(location)
                block_heading = derive_section_heading(block_text, prior_heading=current_heading)
                if block_heading:
                    current_heading = block_heading
                block_section_id = _section_identifier(document_id, block_heading)
                extracted_out.write(json.dumps({
                    "evidence_id": block_id, "document_id": document_id,
                    "source_location": location, "source_unit": location,
                    "block_index": block_count - 1, "extraction_method": extraction_method,
                    "page_number": page_num, "section_heading": block_heading,
                    "section_id": block_section_id,
                    "text_sha256": block_hash, "char_count": len(block_text), "text": block_text,
                }, ensure_ascii=False) + "\n")
                if sample_chars < 100_000:
                    sample = block_text[:100_000 - sample_chars]
                    sample_parts.append(sample)
                    sample_chars += len(sample)
                block_chunks = chunk_text(block_text, settings.chunk_size, settings.chunk_overlap)
                for chunk_ordinal, chunk in enumerate(block_chunks):
                    chunk = annotate_email_contact_header(chunk)
                    chunk_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                    evidence_id = hashlib.sha256(
                        f"{digest}|chunk|{block_id}|{chunk_ordinal}|{chunk_hash}".encode("utf-8")
                    ).hexdigest()
                    chunk_heading = derive_section_heading(chunk, prior_heading=current_heading)
                    if chunk_heading:
                        current_heading = chunk_heading
                    chunk = prepend_chunk_context_header(
                        chunk,
                        filename=filename,
                        section_heading=chunk_heading or current_heading,
                        location=location,
                    )
                    chunk_section_id = _section_identifier(document_id, chunk_heading)
                    table_meta = extract_table_metadata(
                        chunk,
                        location,
                        document_id=document_id,
                        table_counter=table_counter + 1,
                        section_heading=chunk_heading,
                    )
                    if table_meta is not None:
                        # Support multi-page tables continuing seamlessly with identical column schema
                        if (
                            last_table_meta is not None
                            and table_meta.get("columns") == last_table_meta.get("columns")
                            and page_num is not None
                            and last_table_meta.get("page_end") is not None
                            and page_num == int(last_table_meta["page_end"]) + 1
                        ):
                            table_meta["table_id"] = last_table_meta["table_id"]
                            table_meta["page_start"] = last_table_meta.get("page_start", page_num)
                            table_meta["page_end"] = page_num
                            if not table_meta.get("table_title"):
                                table_meta["table_title"] = last_table_meta.get("table_title")
                        else:
                            table_counter += 1
                        last_table_meta = table_meta
                    elif page_num is not None:
                        last_table_meta = None
                    c_type = classify_content_type(
                        chunk,
                        extraction_method=extraction_method,
                        source_location=location,
                        table_metadata=table_meta,
                    )
                    chunks_out.write(json.dumps({
                        "text": chunk, "source_location": location,
                        "source_unit": location, "parent_evidence_id": block_id,
                        "evidence_id": evidence_id, "block_index": block_count - 1,
                        "chunk_ordinal": chunk_ordinal, "chunks_in_block": len(block_chunks),
                        "extraction_method": extraction_method, "text_sha256": chunk_hash,
                        "document_name": filename,
                        "page_number": page_num,
                        "page_start": (table_meta or {}).get("page_start", page_num),
                        "page_end": (table_meta or {}).get("page_end", page_num),
                        "section_heading": chunk_heading,
                        "section_id": chunk_section_id,
                        "parent_section_id": block_section_id,
                        "content_type": c_type,
                        "table_id": (table_meta or {}).get("table_id"),
                        "table_metadata": table_meta,
                    }, ensure_ascii=False) + "\n")
                    chunk_count += 1
            extracted_out.flush()
            os.fsync(extracted_out.fileno())
            chunks_out.flush()
            os.fsync(chunks_out.fileno())
        if block_count == 0 or chunk_count == 0:
            raise NoReadableTextError(
                f"No readable text found in {filename}. If this is scanned, enable local Tesseract OCR."
            )
        extracted_tmp = extracted_path.with_suffix(".jsonl.tmp")
        os.replace(extracted_tmp, extracted_path)

        from app.ingestion.classify import detect_document_type
        from app.ingestion.doc_aliases import extract_document_aliases
        classification = detect_document_type("\n".join(sample_parts), filename)
        document_aliases = extract_document_aliases(sample_parts, filename)
        extraction_audit["blocks_extracted"] = block_count
        extraction_audit["chunks_created"] = chunk_count
        extraction_audit["empty_source_unit_count"] = len(extraction_audit.get("empty_source_units", []))
        extraction_audit["ocr_source_unit_count"] = len(extraction_audit.get("ocr_source_units", []))
        extraction_audit["coverage_status"] = extraction_audit.get("coverage_status") or "not_fully_measured"
        visual_detected = extraction_audit.get("visual_assets_detected") or {}
        if sum(int(v or 0) for v in visual_detected.values()):
            extraction_audit["coverage_status"] = "review_required"
            if not extraction_audit.get("warnings"):
                extraction_audit["warnings"].append(
                    "Visual assets were present; automated extraction is not a substitute for checking the original visual content."
                )
        if extraction_audit.get("source_units_total") is None:
            extraction_audit["source_units_with_text"] = block_count
            extraction_audit["warnings"].append(
                "Exact source-unit coverage is not measured for this format; block counts are recorded."
            )
        update_document(document_id, extraction_status="complete",
                        source_metadata={"document_type": classification["type"],
                                         "classification": classification,
                                         "document_aliases": document_aliases,
                                         "extraction_audit": extraction_audit})
        if progress_callback:
            progress_callback("Indexing", 45, f"Prepared {chunk_count} chunks")

        batch_size = max(1, int(settings.embedding_batch_size))
        records = []
        next_index = 0
        with spool_path.open("r", encoding="utf-8") as chunks_in:
            for line in chunks_in:
                item = json.loads(line)
                records.append({
                    "id": f"{document_id}:{next_index}",
                    "text": item["text"],
                    "metadata": {"document_id": document_id, "owner_id": owner_id,
                                 "filename": filename, "document_name": item.get("document_name", filename),
                                 "chunk_id": f"{document_id}:{next_index}",
                                 "source_location": item["source_location"],
                                 "source_unit": item.get("source_unit", item["source_location"]),
                                 "evidence_id": item.get("evidence_id"),
                                 "parent_evidence_id": item.get("parent_evidence_id"),
                                 "block_index": item.get("block_index", 0),
                                 "chunk_ordinal": item.get("chunk_ordinal", 0),
                                 "chunks_in_block": item.get("chunks_in_block", 1),
                                 "extraction_method": item.get("extraction_method", "unknown"),
                                 "text_sha256": item.get("text_sha256"),
                                 "page_number": item.get("page_number"),
                                 "page_start": item.get("page_start"),
                                 "page_end": item.get("page_end"),
                                 "section_heading": item.get("section_heading"),
                                 "section_id": item.get("section_id"),
                                 "parent_section_id": item.get("parent_section_id"),
                                 "content_type": item.get("content_type", "paragraph"),
                                 "table_id": item.get("table_id"),
                                 "table_metadata": item.get("table_metadata"),
                                 "chunk_index": next_index, "document_type": classification["type"]},
                })
                next_index += 1
                if len(records) >= batch_size:
                    add(records, progress_callback=progress_callback)
                    records = []
        if records:
            add(records, progress_callback=progress_callback)
        spool_path.unlink(missing_ok=True)
        update_document(document_id, processing_status="indexed", extraction_status="complete",
                        indexing_status="complete", chunk_count=chunk_count,
                        updated_at=datetime.now(timezone.utc).isoformat(), processing_error=None)
        if progress_callback:
            progress_callback("Complete", 100, "Document indexed and searchable")
        return {"document_id": document_id, "filename": filename,
                "document_type": classification["type"], "blocks": block_count,
                "chunks": chunk_count, "status": "indexed"}
    except Exception as exc:
        spool_path.unlink(missing_ok=True)
        extracted_path.with_suffix(".jsonl.tmp").unlink(missing_ok=True)
        try:
            from app.retrieval.store import delete
            delete(document_id)
        except Exception:
            logger.exception("Could not clean partially indexed chunks for %s", document_id)
        if document_saved and ingestion_started:
            update_document(document_id, processing_status="failed", indexing_status="failed",
                            chunk_count=0, processing_error=str(exc),
                            updated_at=datetime.now(timezone.utc).isoformat())
        else:
            if document_saved:
                try:
                    from app.storage.database import remove_document_record
                    remove_document_record(document_id)
                except Exception:
                    logger.exception("Could not roll back document registry after startup failure: %s", document_id)
            permanent.unlink(missing_ok=True)
        raise
