"""Regression coverage for extraction completeness and evidence lineage."""
import json
import sys
import types

import pytest


def _configure_storage(monkeypatch, tmp_path):
    from app.core import config
    from app.storage import database as db

    data = tmp_path / "data"
    for name in ("uploads", "extracted", "metadata", "logs", "jobs"):
        monkeypatch.setattr(config.settings, f"{name}_path", data / name)
    monkeypatch.setattr(config.settings, "chroma_path", data / "chroma_db")
    monkeypatch.setattr(config.settings, "data_path", data)
    monkeypatch.setattr(config.settings, "sqlite_path", data / "metadata" / "documents.sqlite3")
    db.initialize()
    return db


def test_pdf_audit_flags_pages_with_no_extracted_text(monkeypatch, tmp_path):
    fitz = pytest.importorskip("fitz")
    from app.ingestion.extractor import iter_extract

    pdf_path = tmp_path / "mixed.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "A page with searchable native text.")
    doc.new_page()  # intentionally blank page
    doc.save(pdf_path)
    doc.close()

    audit = {}
    blocks = list(iter_extract(pdf_path, audit=audit))

    assert len(blocks) == 1
    assert blocks[0][0] == "Page 1"
    assert audit["source_units_total"] == 2
    assert audit["source_units_with_text"] == 1
    assert audit["empty_source_units"] == ["Page 2"]
    assert audit["coverage_status"] == "review_required"
    assert audit["warnings"]


def test_ingestion_persists_block_and_chunk_evidence_lineage(monkeypatch, tmp_path):
    db = _configure_storage(monkeypatch, tmp_path)
    from app.core import config

    monkeypatch.setattr(config.settings, "chunk_size", 32)
    monkeypatch.setattr(config.settings, "chunk_overlap", 5)
    captured = []
    fake_store = types.ModuleType("app.retrieval.store")
    fake_store.add = lambda records, progress_callback=None: captured.extend(records)
    fake_store.delete = lambda document_id: None
    monkeypatch.setitem(sys.modules, "app.retrieval.store", fake_store)

    from app.ingestion.extractor import ingest
    staged = tmp_path / "source.txt"
    staged.write_text(
        "Invoice Number: INV-2026-41\n\nTotal Amount: 12500 INR\n\nPayment Status: Paid",
        encoding="utf-8",
    )

    result = ingest(str(staged), filename="invoice.txt")
    saved = db.get_document(result["document_id"])
    audit = saved["source_metadata"]["extraction_audit"]
    extracted_records = [
        json.loads(line)
        for line in (tmp_path / "data" / "extracted" / f"{result['document_id']}.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert result["status"] == "indexed"
    assert audit["blocks_extracted"] >= 1
    assert audit["chunks_created"] == result["chunks"]
    assert audit["coverage_status"] == "not_fully_measured"
    assert extracted_records[0]["evidence_id"]
    assert extracted_records[0]["text_sha256"]
    assert captured
    for record in captured:
        metadata = record["metadata"]
        assert metadata["evidence_id"]
        assert metadata["parent_evidence_id"]
        assert metadata["source_location"]
        assert metadata["extraction_method"] == "native_parser"
        assert metadata["text_sha256"]


def test_fts_keyword_results_keep_evidence_provenance(monkeypatch, tmp_path):
    db = _configure_storage(monkeypatch, tmp_path)
    record = {
        "id": "doc-1:0",
        "text": "Unique invoice reference INV-77821 total amount 5000 rupees",
        "metadata": {
            "document_id": "doc-1", "owner_id": "local", "filename": "invoice.txt",
            "source_location": "Section 1", "source_unit": "Section 1",
            "evidence_id": "evidence-0", "parent_evidence_id": "block-0",
            "extraction_method": "native_parser", "block_index": 0,
            "chunk_ordinal": 0, "chunks_in_block": 1, "text_sha256": "abc123",
        },
    }
    db.index_chunks([record])
    hits = db.search_indexed_chunks('"INV-77821"', owner_id="local", limit=5)

    assert hits
    assert hits[0]["evidence_id"] == "evidence-0"
    assert hits[0]["parent_evidence_id"] == "block-0"
    assert hits[0]["source_unit"] == "Section 1"
    assert hits[0]["extraction_method"] == "native_parser"
    assert hits[0]["text_sha256"] == "abc123"


def test_citation_source_records_expose_evidence_lineage(monkeypatch):
    # Chat module imports the optional vector backend at module load; this pure
    # source-serialization test does not exercise ChromaDB itself.
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    from app.rag.chat import _source_records

    sources = _source_records([{
        "text": "Revenue was 12500 INR.", "similarity": 0.91,
        "metadata": {
            "document_id": "doc-1", "filename": "report.pdf", "source_location": "Page 4",
            "source_unit": "Page 4", "evidence_id": "chunk-evidence-4",
            "parent_evidence_id": "block-evidence-4", "extraction_method": "pdf_native_text",
            "block_index": 3, "chunk_ordinal": 1, "chunks_in_block": 2,
            "text_sha256": "hash-value",
        },
    }])

    assert sources[0]["evidence_id"] == "chunk-evidence-4"
    assert sources[0]["parent_evidence_id"] == "block-evidence-4"
    assert sources[0]["source_location"] == "Page 4"
    assert sources[0]["extraction_method"] == "pdf_native_text"
    assert sources[0]["chunk_ordinal"] == 1


def test_parent_context_expansion_uses_adjacent_sibling_chunks(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.retrieval.store as store

    class FakeCollection:
        def get(self, where, include):
            return {
                "documents": ["opening row", "selected row", "closing row"],
                "metadatas": [
                    {"parent_evidence_id": "block-9", "chunk_ordinal": 0},
                    {"parent_evidence_id": "block-9", "chunk_ordinal": 1},
                    {"parent_evidence_id": "block-9", "chunk_ordinal": 2},
                ],
            }

    monkeypatch.setattr(store, "collection", lambda: FakeCollection())
    context = store.get_block_context("doc-9", 4, 1, max_chars=100)

    assert context == "opening row\n\nselected row\n\nclosing row"


def test_chat_adds_parent_context_without_replacing_citation_chunk(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.retrieval.store as store
    from app.rag.chat import _attach_adjacent_chunk_context

    monkeypatch.setattr(store, "get_block_context", lambda *args, **kwargs: "before\n\nselected\n\nafter")
    hits = [{
        "text": "selected", "metadata": {
            "document_id": "doc-1", "block_index": 2, "chunk_ordinal": 1,
            "parent_evidence_id": "parent-1",
        },
    }]

    assert _attach_adjacent_chunk_context(hits, 100) == 1
    assert hits[0]["context_text"] == "before\n\nselected\n\nafter"
    assert hits[0]["text"] == "selected"  # citation anchor is unchanged


def test_pdf_with_embedded_visual_is_marked_for_review(tmp_path):
    fitz = pytest.importorskip("fitz")
    Image = pytest.importorskip("PIL.Image")
    from app.ingestion.extractor import iter_extract

    image_path = tmp_path / "chart.png"
    Image.new("RGB", (40, 30), "white").save(image_path)
    pdf_path = tmp_path / "text_plus_chart.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "This page contains enough native text to skip full page OCR.")
    page.insert_image(fitz.Rect(72, 100, 250, 220), filename=str(image_path))
    doc.save(pdf_path)
    doc.close()

    audit = {}
    blocks = list(iter_extract(pdf_path, audit=audit))

    assert blocks
    assert audit["coverage_status"] == "review_required"
    assert audit["visual_assets_detected"]["images"] >= 1
    assert any("OCR was attempted" in warning for warning in audit["warnings"])


def test_office_visual_asset_counter_detects_images_and_charts(tmp_path):
    import zipfile
    from app.ingestion.extractor import _count_office_visual_assets

    path = tmp_path / "sample.pptx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("ppt/media/image1.png", b"placeholder")
        archive.writestr("ppt/charts/chart1.xml", "<chart />")

    assert _count_office_visual_assets(path, ".pptx") == {"images": 1, "charts": 1}


def test_dense_and_keyword_routes_generate_independent_candidate_sets(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.retrieval.store as store

    class FakeCollection:
        def count(self):
            return 20

        def query(self, **kwargs):
            return {
                "ids": [["shared", "dense-only"]],
                "documents": [["alpha beta shared passage", "alpha only semantic passage"]],
                "metadatas": [[
                    {"document_id": "d1", "filename": "a.pdf", "source_location": "Page 1"},
                    {"document_id": "d1", "filename": "a.pdf", "source_location": "Page 2"},
                ]],
                "distances": [[0.1, 0.2]],
            }

    monkeypatch.setattr(store, "collection", lambda: FakeCollection())
    monkeypatch.setattr(store, "embed_query", lambda question: [0.1, 0.2])
    monkeypatch.setattr(store.db, "indexed_lexical_statistics", lambda terms: (20, {t: 2 for t in terms}))
    monkeypatch.setattr(store.db, "search_indexed_chunks", lambda query, owner_id, limit: [
        {"chunk_id": "shared", "text": "alpha beta shared passage", "document_id": "d1",
         "filename": "a.pdf", "source_location": "Page 1"},
        {"chunk_id": "keyword-only", "text": "alpha beta exact keyword passage", "document_id": "d2",
         "filename": "b.pdf", "source_location": "Page 4"},
    ])

    hits = store.search("alpha beta", owner_id="local")
    by_id = {hit["id"]: hit for hit in hits}

    assert set(by_id) == {"shared", "dense-only", "keyword-only"}
    assert by_id["shared"]["dense_rank"] == 1
    assert by_id["shared"]["keyword_rank"] == 1
    assert by_id["dense-only"]["dense_rank"] == 2
    assert by_id["keyword-only"]["keyword_rank"] == 2
    assert by_id["keyword-only"]["semantic_similarity"] is None


def test_keyword_route_remains_available_when_chroma_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    import app.retrieval.store as store

    monkeypatch.setattr(store, "collection", lambda: (_ for _ in ()).throw(RuntimeError("Chroma offline")))
    monkeypatch.setattr(store.db, "indexed_lexical_statistics", lambda terms: (10, {t: 1 for t in terms}))
    monkeypatch.setattr(store.db, "search_indexed_chunks", lambda query, owner_id, limit: [
        {"chunk_id": "fts-only", "text": "invoice INV-991 amount 2000", "document_id": "d1",
         "filename": "invoice.pdf", "source_location": "Page 3"},
    ])

    hits = store.search("invoice INV-991", owner_id="local")

    assert len(hits) == 1
    assert hits[0]["id"] == "fts-only"
    assert hits[0]["keyword_rank"] == 1
    assert hits[0]["semantic_similarity"] is None


def test_pipeline_marks_real_route_ranked_candidates_as_independent(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.ModuleType("chromadb"))
    from app.retrieval.pipeline import rank_candidates_with_diagnostics
    candidates = [
        {"id": "dense-only", "text": "alpha revenue grew", "similarity": 0.8,
         "semantic_similarity": 0.9, "dense_rank": 1, "metadata": {}},
        {"id": "keyword-only", "text": "revenue amount 500", "similarity": 0.7,
         "semantic_similarity": None, "lexical_similarity": 1.0, "keyword_rank": 1, "metadata": {}},
    ]
    ranked, diagnostics = rank_candidates_with_diagnostics("revenue amount", candidates)

    assert {hit["id"] for hit in ranked} == {"dense-only", "keyword-only"}
    assert diagnostics["routes_generated_independently"] is True
    assert diagnostics["candidate_pool_shared"] is False
    assert diagnostics["retrieval_routes"] == ["dense_chroma", "fts5_keyword", "hybrid_score"]


def test_docx_embedded_image_ocr_is_indexable_and_audited(monkeypatch, tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    from docx import Document
    from app.ingestion.extractor import iter_extract

    image_path = tmp_path / "embedded.png"
    image = Image.new("RGB", (1200, 240), "white")
    draw = ImageDraw.Draw(image)
    draw.text((30, 70), "CONTRACT VALUE 987654 INR", fill="black")
    image.save(image_path)

    docx_path = tmp_path / "with_image.docx"
    document = Document()
    document.add_paragraph("Native document text is present.")
    document.add_picture(str(image_path))
    document.save(docx_path)

    from app.core import config
    monkeypatch.setattr(config.settings, "ocr_enabled", True)
    monkeypatch.setattr(config.settings, "tesseract_cmd", None)

    audit = {}
    blocks = list(iter_extract(docx_path, audit=audit))
    visual = [text for location, text in blocks if "Embedded image OCR" in location]

    assert visual, f"embedded image should produce a separate OCR evidence block: {audit}"
    assert "987654" in " ".join(visual).replace(" ", "")
    assert audit["visual_assets_detected"]["images"] >= 1
    assert audit["visual_assets_processed"] >= 1
    assert audit["coverage_status"] == "review_required"


def test_chart_xml_cached_values_are_extracted(tmp_path):
    import zipfile
    from app.ingestion.extractor import _iter_office_visual_text

    archive_path = tmp_path / "chart.docx"
    chart = '''<c:chartSpace xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><c:tx><c:strRef><c:strCache><c:pt><c:v>Revenue</c:v></c:pt></c:strCache></c:strRef></c:tx><c:val><c:numRef><c:numCache><c:pt><c:v>125000</c:v></c:pt></c:numCache></c:numRef></c:val></c:chartSpace>'''
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.writestr("word/charts/chart1.xml", chart)
    audit = {"visual_assets_processed": 0, "warnings": []}
    blocks = list(_iter_office_visual_text(archive_path, ".docx", audit))
    assert blocks
    assert "Revenue" in blocks[0][1]
    assert "125000" in blocks[0][1]
    assert audit["visual_assets_processed"] == 1


def test_mixed_pdf_runs_visual_ocr_without_replacing_native_text(monkeypatch, tmp_path):
    fitz = pytest.importorskip("fitz")
    from PIL import Image, ImageDraw, ImageFont
    from app.core import config
    from app.ingestion.extractor import iter_extract

    image_path = tmp_path / "chart_text.png"
    image = Image.new("RGB", (1400, 260), "white")
    font = ImageFont.load_default(size=76)
    ImageDraw.Draw(image).text((30, 70), "VISUAL REVENUE 654321 INR", fill="black", font=font)
    image.save(image_path)
    pdf_path = tmp_path / "mixed_visual.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Native paragraph remains searchable on this page.")
    page.insert_image(fitz.Rect(72, 120, 500, 240), filename=str(image_path))
    doc.save(pdf_path)
    doc.close()

    monkeypatch.setattr(config.settings, "ocr_enabled", True)
    monkeypatch.setattr(config.settings, "tesseract_cmd", None)
    audit = {}
    blocks = list(iter_extract(pdf_path, audit=audit))

    assert any(location == "Page 1" and "Native paragraph" in text for location, text in blocks)
    visual_text = " ".join(text for location, text in blocks if "visual OCR" in location)
    assert "654321" in visual_text
    assert audit["visual_assets_processed"] >= 1
    assert audit["coverage_status"] == "review_required"
