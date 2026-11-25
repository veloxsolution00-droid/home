"""Structure-aware, bounded-overlap text chunking for offline RAG."""
from __future__ import annotations
import hashlib
import re
import unicodedata

_HEADING = re.compile(
    r"(?m)^\s*(?:#{1,6}\s+|\d+(?:\.\d+)*[.)]?\s+[A-Z]|[A-Z][A-Z0-9 /&()_-]{3,}:\s*$|Columns:\s+)"
)


def _snap_tail(text: str, max_chars: int) -> str:
    """Return a clean word/sentence-aligned suffix overlap without slicing mid-word."""
    if not text or max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text.strip()
    raw_start = max(0, len(text) - max_chars)
    # Prefer starting cleanly right after a sentence break or newline, else next word space
    window = text[raw_start:]
    for sep in (". ", "? ", "! ", "\n\n", "\n"):
        pos = window.find(sep)
        if 0 <= pos < len(window) - max(12, max_chars // 4):
            return window[pos + len(sep):].strip()
    if raw_start > 0 and not text[raw_start - 1].isspace() and not text[raw_start].isspace():
        ws = re.search(r"\s+", window)
        if ws and ws.end() < len(window):
            return window[ws.end():].strip()
    return window.strip()


def _split_long_block(block: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split a long block at line/sentence/word boundaries with clean non-stub overlap."""
    parts: list[str] = []
    start = 0
    length = len(block)
    eff_overlap = max(0, min(int(overlap), chunk_size // 3))
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            candidates = [
                block.rfind("\n\n", start, end),
                block.rfind("\n", start, end),
                block.rfind(". ", start, end),
                block.rfind("? ", start, end),
                block.rfind("! ", start, end),
                block.rfind("; ", start, end),
                block.rfind(" ", start, end),
            ]
            boundary = max(candidates)
            if boundary > start + max(1, chunk_size // 2):
                end = boundary + 1
        piece = block[start:end].strip()
        if piece:
            parts.append(piece)
        if end >= length:
            break
        if eff_overlap > 0:
            back_start = max(start + 1, end - eff_overlap)
            # Snap overlap start forward to a clean word boundary if whitespace exists
            tail_ws = block.find(" ", back_start, end)
            if tail_ws != -1 and tail_ws + 1 < end:
                next_start = tail_ws + 1
            else:
                next_start = back_start
            start = max(start + 1, next_start)
        else:
            start = end
    return parts


def chunk_text(text, chunk_size=1800, overlap=300):
    """Prefer paragraph/heading boundaries, then sentences, with word-safe overlap.

    The extractor yields page/slide/sheet/row-labelled blocks. This function
    avoids slicing words/numbers mid-token, carries section/table headers on
    overflow, eliminates duplicate overlap stubs, and merges tiny trailing shards.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    overlap = max(0, min(int(overlap), chunk_size // 2))
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = re.sub(r"\r\n?", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    raw_blocks = re.split(r"\n\s*\n", normalized)
    blocks: list[str] = []
    for raw in raw_blocks:
        lines = raw.splitlines()
        current: list[str] = []
        for line in lines:
            if _HEADING.match(line) and current:
                joined = "\n".join(current).strip()
                if joined:
                    blocks.append(joined)
                current = []
            current.append(line)
        if current:
            block = "\n".join(current).strip()
            if block:
                blocks.append(block)

    atomic: list[tuple[str | None, str]] = []
    active_header: str | None = None
    for block in blocks:
        first_line = block.splitlines()[0].strip() if block else ""
        if _HEADING.match(first_line) and len(first_line) <= 180:
            active_header = first_line
        elif first_line.startswith("Columns: ") and len(first_line) <= 220:
            active_header = first_line

        if len(block) <= chunk_size:
            atomic.append((active_header, block))
        else:
            split_budget = chunk_size
            prefix = ""
            if active_header and not block.startswith(active_header) and len(active_header) + 2 < chunk_size // 2:
                prefix = active_header
                split_budget = max(1, chunk_size - len(prefix) - 1)
            for idx, piece in enumerate(_split_long_block(block, split_budget, overlap=overlap)):
                if idx > 0 and prefix and not piece.startswith(prefix) and len(prefix) + 1 + len(piece) <= chunk_size:
                    atomic.append((active_header, f"{prefix}\n{piece}"))
                else:
                    atomic.append((active_header, piece))

    result: list[str] = []
    current = ""
    for header, block in atomic:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            result.append(current.strip())
            tail = _snap_tail(current, overlap) if overlap else ""
            # Only prepend overlap tail if tail + block fits cleanly in a single chunk;
            # otherwise start cleanly at the block (with active header if it fits) so we
            # never emit redundant ~180-char tail-only stub chunks.
            if tail and tail != block and len(tail) + 2 + len(block) <= chunk_size:
                current = f"{tail}\n\n{block}"
            elif header and not block.startswith(header) and len(header) + 1 + len(block) <= chunk_size and len(block) > chunk_size // 3:
                current = f"{header}\n{block}"
            else:
                current = block
        else:
            pieces = _split_long_block(block, chunk_size, overlap=overlap)
            result.extend(pieces[:-1])
            current = pieces[-1] if pieces else ""
    if current.strip():
        result.append(current.strip())

    # Coalesce tiny trailing chunks with neighbors when combined length <= chunk_size,
    # and strip bare page-number fragments when alongside richer chunks.
    min_chunk = min(140, max(20, chunk_size // 5))
    coalesced: list[str] = []
    for chunk in result:
        if coalesced and len(chunk) < min_chunk and len(coalesced[-1]) + 2 + len(chunk) <= chunk_size:
            if chunk not in coalesced[-1]:
                coalesced[-1] = f"{coalesced[-1]}\n\n{chunk}"
            continue
        coalesced.append(chunk)

    if len(coalesced) > 1:
        coalesced = [
            c for c in coalesced
            if not (c.strip().isdigit() and len(c.strip()) <= 5)
        ] or coalesced

    return [part for part in coalesced if part and len(part) <= chunk_size]


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
