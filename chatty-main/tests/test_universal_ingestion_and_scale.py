from __future__ import annotations

import pytest


def test_pdf_two_column_reading_order_and_repeated_headers(tmp_path):
    fitz = pytest.importorskip("fitz")
    from app.ingestion.extractor import iter_extract

    pdf_path = tmp_path / "two_col_multi_page.pdf"
    doc = fitz.open()
    for page_no in range(1, 5):
        page = doc.new_page(width=595, height=842)
        # Running header and footer on all 4 pages
        page.insert_text((40, 35), "Universal Corpus Technical Standard")
        page.insert_text((40, 815), f"Confidential Page {page_no} of 4")
        if page_no == 1:
            # Left column blocks
            page.insert_text((40, 120), "Left column paragraph one discusses system architecture and storage engines.")
            page.insert_text((40, 220), "Left column paragraph two explains verification pipelines and indexing rules.")
            # Right column blocks vertically overlapping left column
            page.insert_text((320, 120), "Right column paragraph three summarizes deployment procedures and safeguards.")
            page.insert_text((320, 220), "Right column paragraph four describes monitoring telemetry and audits.")
        else:
            page.insert_text((40, 140), f"Unique body content belonging only to page {page_no}.")
    doc.save(pdf_path)
    doc.close()

    blocks = list(iter_extract(pdf_path))
    assert len(blocks) == 4
    p1_text = blocks[0][1]
    # Left column must precede right column in reading order
    assert p1_text.index("Left column paragraph one") < p1_text.index("Left column paragraph two")
    assert p1_text.index("Left column paragraph two") < p1_text.index("Right column paragraph three")
    assert p1_text.index("Right column paragraph three") < p1_text.index("Right column paragraph four")
    # Page 1 keeps document header; pages 2..4 strip running headers & footers
    assert "Universal Corpus Technical Standard" in p1_text
    for _, body in blocks[1:]:
        assert "Universal Corpus Technical Standard" not in body
        assert "Confidential Page" not in body
        assert "Unique body content" in body


def test_pdf_bordered_table_extraction(tmp_path):
    fitz = pytest.importorskip("fitz")
    from app.ingestion.extractor import iter_extract

    pdf_path = tmp_path / "table_grid.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    # Draw a 3x3 bordered table grid
    x0, y0 = 60, 100
    col_w, row_h = 150, 32
    rows_data = [
        ["Module", "Latency", "Status"],
        ["Parser", "12 ms", "Active"],
        ["Reranker", "45 ms", "Active"],
    ]
    for r_idx, row in enumerate(rows_data):
        for c_idx, cell in enumerate(row):
            rect = fitz.Rect(x0 + c_idx * col_w, y0 + r_idx * row_h, x0 + (c_idx + 1) * col_w, y0 + (r_idx + 1) * row_h)
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 6, rect.y0 + 20), cell)
    doc.save(pdf_path)
    doc.close()

    blocks = list(iter_extract(pdf_path))
    assert len(blocks) == 1
    txt = blocks[0][1]
    assert "Columns: Module | Latency | Status" in txt
    assert "Parser | 12 ms | Active" in txt
    assert "Reranker | 45 ms | Active" in txt


def test_filter_noisy_ocr_lines_and_doc_aliases_multiline():
    from app.ingestion.extractor import _clean_extracted_pdf_text
    from app.ingestion.doc_aliases import extract_document_aliases

    noisy = "©0008\n@ & |\nActual throughput improved by 80% after indexing.\n$12.5M\ni x !"
    cleaned = _clean_extracted_pdf_text(noisy, is_ocr=True)
    assert "©0008" not in cleaned
    assert "@ & |" not in cleaned
    assert "Actual throughput improved by 80% after indexing." in cleaned
    assert "$12.5M" in cleaned

    # Newline-separated bullet headings must not synthesize cross-line fake uppercase acronyms
    aliases = extract_document_aliases(
        "Mean Time to Detect\nAlert Fatigue\nOperational Noise",
        filename="platform_guide.pdf",
    )
    assert "MTAF" not in aliases["upper_acronyms"]
    assert "AFON" not in aliases["upper_acronyms"]


def test_format_evidence_block_strips_redundant_doc_header_and_vocab_cache(monkeypatch, tmp_path):
    from app.rag.chat import _format_evidence_block
    from app.core import config
    from app.storage import database as db

    hit = {
        "text": "[Document: manual.pdf | Section: Deployment | Page 3]\nConfigure TLS before enabling access.",
        "metadata": {"filename": "manual.pdf", "source_location": "Page 3", "section_heading": "Deployment"},
    }
    block = _format_evidence_block(1, hit)
    assert block.startswith("[1] manual.pdf (Page 3):")
    assert "[Document:" not in block
    assert "Configure TLS before enabling access." in block

    data = tmp_path / "data"
    for name in ("uploads", "extracted", "metadata", "logs", "jobs"):
        monkeypatch.setattr(config.settings, f"{name}_path", data / name)
    monkeypatch.setattr(config.settings, "chroma_path", data / "chroma_db")
    monkeypatch.setattr(config.settings, "data_path", data)
    monkeypatch.setattr(config.settings, "sqlite_path", data / "metadata" / "documents.sqlite3")
    db.initialize()
    db.indexed_vocabulary.cache_clear()
    _ = db.indexed_vocabulary()
    assert db.indexed_vocabulary.cache_info().currsize >= 1
    db.clear_indexed_vocabulary_cache()
    assert db.indexed_vocabulary.cache_info().currsize == 0
