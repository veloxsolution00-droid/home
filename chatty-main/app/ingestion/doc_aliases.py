"""Document title and alias extraction for filename-independent document resolution."""
from __future__ import annotations

import os
import re
from typing import Iterable

_STOP_ALIASES = frozenset({
    "document", "documents", "report", "reports", "annual report", "annual",
    "final", "draft", "copy", "notes", "paper", "slides", "chapter",
    "chapters", "novel", "book", "books", "volume", "english", "translation",
    "edition", "sample", "extract", "excerpt", "table of contents", "contents",
    "introduction", "foreword", "preface", "index", "appendix", "services",
    "master data", "certificate", "agreement", "handbook", "statistics",
})

# Only uppercase acronyms of 2-6 uppercase letters (avoid matching English pronouns like "who").
_UPPER_ACRONYM_RE = re.compile(r"\b([A-Z]{2,6})\b")
_PAREN_ACRONYM_RE = re.compile(r"([A-Z][A-Za-z&'\-]+(?:\s+(?:of|and|for|in|the|[A-Z][A-Za-z&'\-]+)){1,7})\s*\(([A-Z]{2,8})\)")


def _norm(text: str) -> str:
    cleaned = re.sub(r"['’]s\b", "", str(text or ""))
    cleaned = re.sub(r"[^A-Za-z0-9.%/-]+", " ", cleaned).strip().lower()
    return re.sub(r"\s+", " ", cleaned)


def extract_document_aliases(
    front_texts: Iterable[str] | str,
    filename: str = "",
) -> dict[str, object]:
    """Extract searchable document aliases, primary years, and uppercase acronyms.

    Works generically from front-matter text (cover pages / headers) and filename
    so documents uploaded with opaque names (e.g. ``0AR29052026...pdf`` or
    ``FINAL Annual Report.pdf``) still resolve accurately to their real titles.
    """
    if isinstance(front_texts, str):
        sample = front_texts
    else:
        sample = "\n".join(str(t or "") for t in front_texts if t)
    head = sample[:4500]
    head_norm = _norm(head)
    stem = os.path.splitext(filename or "")[0]
    stem_norm = _norm(re.sub(r"[-_]+", " ", stem))

    aliases: list[str] = []
    upper_acronyms: list[str] = []
    years: list[str] = []

    def _add_alias(val: str) -> None:
        n = _norm(val)
        if not n or len(n) < 3 or n in _STOP_ALIASES:
            return
        if n not in aliases:
            aliases.append(n)

    def _add_acronym(val: str) -> None:
        v = str(val or "").strip().upper()
        if 2 <= len(v) <= 8 and v not in {"PDF", "INC", "LLC", "LTD", "PVT", "URL", "HTTP", "ISBN", "PAGE", "PART", "ITEM", "FORM", "DATE"}:
            if v not in upper_acronyms:
                upper_acronyms.append(v)

    # 1. Explicit stem phrases and arXiv / code prefixes
    if stem_norm and not re.fullmatch(r"[0-9a-z]{20,}", stem_norm.replace(" ", "")):
        _add_alias(stem_norm)
    arxiv_m = re.match(r"^(\d{4}\.\d{4,5})(?:v\d+)?$", stem.strip(), re.I)
    if arxiv_m:
        _add_alias(arxiv_m.group(1))

    # 2. Extract parenthesized organization/institution acronyms in cover text
    for m in _PAREN_ACRONYM_RE.finditer(head):
        full_name = _norm(m.group(1))
        acr = m.group(2).strip().upper()
        if len(full_name) >= 6:
            _add_alias(full_name)
        _add_acronym(acr)

    # 3. Extract canonical fiscal / publication / edition years from front text and filename
    year_hits = re.findall(r"\b((?:1[5-9]|20)\d{2}(?:-\d{2,4})?)\b", f"{stem} {head[:2500]}")
    for y in year_hits:
        if y not in years:
            years.append(y)
        if "-" in y:
            base_y = y.split("-", 1)[0]
            if base_y not in years:
                years.append(base_y)

    fy_m = re.search(r"fiscal\s+year\s+ended\s+[A-Za-z]+\s+\d{1,2},\s*((?:19|20)\d{2})", head, re.I)
    primary_years: list[str] = []
    if fy_m:
        primary_years.append(fy_m.group(1))
    for ym in re.finditer(
        r"(?:(?:annual\s+report|report|statistics|edition|handbook|manual|yearbook|review|survey)\s+((?:19|20)\d{2}(?:-\d{2})?)|((?:19|20)\d{2})\s+(?:annual\s+report|report|edition|handbook))",
        head,
        re.I,
    ):
        found_y = ym.group(1) or ym.group(2)
        if found_y and found_y not in primary_years:
            primary_years.append(found_y)
    if not primary_years and years:
        for y in years[:2]:
            if y not in primary_years:
                primary_years.append(y)

    # 4. Generic front-matter entity, title, copyright, and initialism extraction (zero corpus hardcoding)
    _connector_words = {"of", "and", "for", "in", "on", "the", "to", "at", "by"}
    _generic_cap_stop = {
        "Annual", "Report", "Board", "Directors", "Central", "Fiscal", "Year",
        "Ended", "Table", "Contents", "Chapter", "Section", "Page", "Part",
        "Monitoring", "Driving", "Smart", "Solutions", "For", "The", "This",
        "All", "Rights", "Reserved", "United", "States", "Form", "Consolidated",
    }

    # 4a. Corporate names (e.g. "ACME LABS, INC.", "Global Robotics Ltd.")
    for corp_m in re.finditer(
        r"\b([A-Z][A-Za-z0-9&'.-]*(?:\s+[A-Z][A-Za-z0-9&'.-]*){0,5})\s*,?\s*\b(?:INC|CORP|CORPORATION|LTD|LIMITED|LLC|LLP|PLC|GMBH|CO)\b\.?",
        head[:2500],
    ):
        raw_corp = corp_m.group(1).strip()
        # Trim any preceding cover title ending at ANNUAL REPORT / FORM 10-K / REPORT
        raw_corp = re.sub(r"^.*?\b(?:ANNUAL\s+REPORT|FORM\s+10-[KQ]|REPORT)\s+", "", raw_corp, flags=re.I).strip()
        cname = _norm(raw_corp)
        if cname and len(cname) >= 3:
            _add_alias(cname)
            for py in primary_years[:2]:
                if re.search(r"\bannual\s+report\b", head, re.I):
                    _add_alias(f"{cname} {py} annual report")
                    _add_alias(f"{cname} annual report {py}")

    # 4b. Multi-word Title-Case organization/institution phrases -> full alias + natural initialism
    _org_span_re = re.compile(
        r"\b([A-Z][a-z]{2,}(?:(?:\s+(?:of|and|for|the|on|in|to)){1,2}\s+[A-Z][a-z]{2,}|\s+[A-Z][a-z]{2,}){1,10})\b"
    )
    _cand_phrases: list[str] = []
    for org_m in _org_span_re.finditer(head[:2500]):
        span = org_m.group(1).strip()
        # Split nested "Report of the X of the Y" chains into clean sub-phrases too
        parts = re.split(r"\s+(?:of|for|by|from|in)\s+the\s+", span)
        for seg in ([span] + parts):
            cleaned_seg = re.sub(r"^(?:Report|Summary|Notes?|Review|Overview)\s+(?:of|on)\s+(?:the\s+)?", "", seg.strip(), flags=re.I).strip()
            if cleaned_seg and cleaned_seg not in _cand_phrases:
                _cand_phrases.append(cleaned_seg)

    for phrase in _cand_phrases:
        words = phrase.split()
        cap_words = [w for w in words if w[0].isupper() and w.lower() not in _connector_words]
        if len(cap_words) < 2 or len(cap_words) > 6:
            continue
        if all(w in _generic_cap_stop for w in cap_words):
            continue
        pnorm = _norm(phrase)
        _add_alias(pnorm)
        sig_words = [w for w in words if w.lower() not in _connector_words]
        if 2 <= len(sig_words) <= 6:
            init = "".join(w[0].upper() for w in sig_words if w and w[0].isalpha())
            if 2 <= len(init) <= 6:
                _add_acronym(init)
                if re.search(r"\bannual\s+report\b", head, re.I):
                    _add_alias(f"{init.lower()} annual report")
                    for py in primary_years[:2]:
                        _add_alias(f"{init.lower()} annual report {py}")
                        _add_alias(f"{pnorm} annual report {py}")

    # 4c. ALL-CAPS short acronyms / publication codes / copyright holders / authors on front cover
    for copy_m in re.finditer(r"©\s*([A-Z][A-Za-z0-9&'.\-\s]{3,70}?)(?:\s+(?:19|20)\d{2}|\s*$|\n)", head[:2000]):
        holder = _norm(copy_m.group(1))
        if holder and len(holder) >= 4:
            _add_alias(holder)
            hw = [w for w in copy_m.group(1).split() if w.lower() not in _connector_words and w[0].isupper()]
            if 2 <= len(hw) <= 6:
                _add_acronym("".join(w[0].upper() for w in hw))

    for upper_m in _UPPER_ACRONYM_RE.finditer(head[:1200]):
        tok = upper_m.group(1)
        if tok not in {"ANNUAL", "REPORT", "FORM", "CHAPTER", "TABLE", "SECTION", "GLOBAL", "LEGAL", "NOTES", "INDEX", "DRAFT", "FINAL"}:
            _add_acronym(tok)

    # Document / specification / technical standard codes (e.g. SP-2016-6105, ISO-9001, RFC-9110, Form XY-10)
    for code_m in re.finditer(r"\b([A-Z]{2,6}-\d{2,6}(?:-\d{2,6})?)\b", head[:2000]):
        _add_alias(code_m.group(1))

    # Front-matter title/heading phrases (first lines before dense prose, e.g. cover titles & publication years)
    for raw_line in head[:1500].splitlines()[:12]:
        line = re.sub(r"[©®™]+", " ", raw_line).strip()
        line = re.sub(r"\s+", " ", line)
        if not line or len(line) < 4 or len(line) > 95:
            continue
        # Look for title segments preceding "©" or "Monitoring"/"For the fiscal year" or trailing year
        seg = re.split(r"\s+(?:For the fiscal year|Monitoring|Published by|By\s+[A-Z])", line, maxsplit=1)[0].strip()
        seg = re.sub(r"\s+ANNUAL\s+REPORT.*$", "", seg, flags=re.I).strip()
        if 2 <= len(seg.split()) <= 8:
            _add_alias(seg)
            seg_no_year = re.sub(r"\b(?:1[89]|20)\d{2}(?:-\d{2,4})?\b", "", seg).strip()
            if 2 <= len(seg_no_year.split()) <= 7:
                _add_alias(seg_no_year)
                for acr in upper_acronyms[:3]:
                    _add_alias(f"{acr.lower()} {seg_no_year}")
                    for py in primary_years[:2]:
                        _add_alias(f"{acr.lower()} {seg_no_year} {py}")

    # 5. Author ("by <Name>") & title extraction from cover/header metadata
    for by_m in re.finditer(r"(?:^|\n|\s)by\s+([A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z]+){1,2})\b", head[:1500], re.I):
        if by_m.group(1)[0].isupper():
            _add_alias(by_m.group(1))

    return {
        "aliases": aliases[:24],
        "upper_acronyms": upper_acronyms[:10],
        "primary_years": primary_years[:4],
    }
