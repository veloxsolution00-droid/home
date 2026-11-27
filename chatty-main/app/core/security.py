"""Security gateway utilities for input validation, sanitization, and defense-in-depth."""
from __future__ import annotations

import re
from pathlib import Path

# Windows reserved device names
_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

# Dangerous executable / script magic headers
_EXECUTABLE_MAGIC_PREFIXES = (
    b"MZ",              # DOS / Windows PE (EXE, DLL, SYS, OCX)
    b"\x7fELF",         # Linux / Unix ELF
    b"\xca\xfe\xba\xbe", # Java Class or Mach-O Fat
    b"\xfe\xed\xfa\xce", # Mach-O 32-bit
    b"\xfe\xed\xfa\xcf", # Mach-O 64-bit
    b"\xce\xfa\xed\xfe", # Mach-O little endian
    b"\xcf\xfa\xed\xfe", # Mach-O little endian 64-bit
)

# Extension to magic header patterns
_MAGIC_SIGNATURES: dict[str, list[bytes]] = {
    ".pdf": [b"%PDF-"],
    ".docx": [b"PK\x03\x04"],
    ".xlsx": [b"PK\x03\x04"],
    ".xlsm": [b"PK\x03\x04"],
    ".pptx": [b"PK\x03\x04"],
    ".odt": [b"PK\x03\x04"],
    ".ods": [b"PK\x03\x04"],
    ".png": [b"\x89PNG\r\n\x1a\n"],
    ".jpg": [b"\xff\xd8\xff"],
    ".jpeg": [b"\xff\xd8\xff"],
    ".bmp": [b"BM"],
    ".tiff": [b"II*\x00", b"MM\x00*"],
    ".tif": [b"II*\x00", b"MM\x00*"],
    ".rtf": [b"{\\rtf"],
}


def sanitize_filename(name: str) -> str:
    """Sanitize and normalize an untrusted upload filename.

    - Strips directory traversal (e.g., ../, ..\\, /etc/passwd).
    - Removes ASCII control characters and null bytes.
    - Neutralizes Windows reserved device names (CON, NUL, AUX, etc.).
    - Caps filename length to 255 characters.
    """
    if not name or not isinstance(name, str):
        return "upload.bin"

    # Replace backslashes with forward slashes, take base name
    clean = Path(name.replace("\\", "/")).name.strip()

    # Remove null bytes and control characters
    clean = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", clean)

    # Strip leading/trailing dots and spaces
    clean = clean.strip(". ")
    if not clean:
        return "upload.bin"

    stem = Path(clean).stem.upper()
    suffix = Path(clean).suffix.lower()

    if stem in _RESERVED_NAMES:
        clean = f"safe_{clean}"

    # Cap length to 255
    if len(clean) > 255:
        max_stem = max(1, 255 - len(suffix))
        clean = f"{Path(clean).stem[:max_stem]}{suffix}"

    return clean


def validate_file_content(filename: str, header_bytes: bytes) -> tuple[bool, str]:
    """Validate that file content matches its declared format and is not an executable.

    Returns:
        (is_valid: bool, error_message: str)
    """
    if not header_bytes:
        # Empty files will be handled by size checks or parsers
        return True, ""

    suffix = Path(filename).suffix.lower()

    # 1. Immediately reject executable / binary payloads disguised as documents
    for magic in _EXECUTABLE_MAGIC_PREFIXES:
        if header_bytes.startswith(magic):
            return False, f"{filename}: file contains an executable binary signature which is prohibited."

    # 2. Check known binary format magic bytes
    if suffix == ".pdf":
        # PDF magic can appear within first 1024 bytes per PDF specification
        if b"%PDF-" not in header_bytes[:1024]:
            return False, f"{filename}: missing required PDF header (%PDF-)."

    elif suffix in _MAGIC_SIGNATURES:
        valid_magics = _MAGIC_SIGNATURES[suffix]
        matches = any(header_bytes.startswith(magic) for magic in valid_magics)
        if not matches:
            return False, f"{filename}: file content does not match expected {suffix} format signature."

    elif suffix == ".webp":
        if not (header_bytes.startswith(b"RIFF") and b"WEBP" in header_bytes[:16]):
            return False, f"{filename}: file content does not match expected WebP format signature."

    elif suffix == ".doc":
        stripped = header_bytes.lstrip()
        if stripped.startswith(b"\xef\xbb\xbf"):
            stripped = stripped[3:].lstrip()
        low_head = stripped[:256].lower()
        is_ole2 = header_bytes.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
        is_rtf = stripped.startswith(b"{\\rtf")
        is_zip_docx = header_bytes.startswith(b"PK\x03\x04")
        is_markup_doc = low_head.startswith((b"<html", b"<!doctype", b"<?xml", b"<w:worddocument", b"mime-version:"))
        if not (is_ole2 or is_rtf or is_zip_docx or is_markup_doc):
            return False, f"{filename}: file content does not match expected .doc format signature."

    # 3. For text formats (.txt, .md, .csv, .tsv, .tab, .log, .yaml, .yml, .json, .jsonl, .ndjson, .xml, .html, .htm, .eml, .sql, .conf, .ini, .cfg, .env, .rst, .tex)
    elif suffix in {".txt", ".md", ".csv", ".tsv", ".tab", ".log", ".yaml", ".yml", ".json", ".jsonl", ".ndjson", ".xml", ".html", ".htm", ".eml", ".sql", ".conf", ".ini", ".cfg", ".env", ".rst", ".tex"}:
        # Check for excessive binary null bytes (null byte ratio > 10% indicates binary masquerading as text)
        sample = header_bytes[:1024]
        # Strip UTF-8 BOM if present (common in Windows text/JSON exports)
        if sample.startswith(b"\xef\xbb\xbf"):
            sample = sample[3:]
        null_count = sample.count(b"\x00")
        if null_count > len(sample) * 0.1:
            return False, f"{filename}: file contains excessive binary null bytes; not a valid text document."

        # For JSON, verify first non-whitespace character
        if suffix == ".json":
            stripped = sample.strip()
            if stripped and stripped[0:1] not in (b"{", b"["):
                return False, f"{filename}: JSON document must begin with '{{' or '['."

    return True, ""
