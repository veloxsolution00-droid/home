"""Ingestion tests for document typing and structure-preserving extraction."""
import pytest

from app.ingestion.classify import detect_document_type
from app.ingestion.extractor import _clean_cell, _looks_tabular, _table_blocks, iter_extract


def test_classification_is_structural_not_topical():
    # Short key/value documents of any subject get the same layout type:
    # the classifier never looks for subject words such as "invoice" or "whereas".
    invoice = ("Invoice No: 2041\nBill To: Acme Ltd\nSubtotal 100.00\n"
               "VAT 20.00\nTotal Due 120.00\nDue Date: 2026-01-31")
    lab = ("Sample No: 2041\nCollected By: Ward 3\nGlucose 100.00\n"
           "Sodium 20.00\nPotassium 120.00\nReported: 2026-01-31")
    assert detect_document_type(invoice, "invoice-2041.pdf")["type"] == detect_document_type(lab, "x.pdf")["type"]
    assert detect_document_type(invoice, "invoice-2041.pdf")["type"] in {"generic", "spreadsheet"}


def test_contract_prose_is_prose():
    text = ("This agreement is made between the parties and sets out the terms on which the services "
            "will be supplied, including termination, notice and the governing law that applies. ") * 12
    assert detect_document_type(text, "service-contract.pdf")["type"] == "prose"


def test_detects_question_bank():
    text = ("Which systems are in scope? How are alerts triaged? "
            "Who owns the SIEM? What is the retention period? How often is it reviewed?")
    result = detect_document_type(text, "siem.docx")
    assert result["type"] == "question_bank"
    assert result["signals"]["question_ratio"] >= 0.6


def test_spreadsheet_extension_wins():
    assert detect_document_type("anything", "ledger.xlsx")["type"] == "spreadsheet"


def test_detects_prose_book():
    text = ("It was a fine day and the sun shone brightly over the hills. " * 40)
    result = detect_document_type(text, "novel.txt")
    assert result["type"] == "prose"


def test_table_blocks_repeat_header_and_batch_rows():
    rows = [["Description", "Qty", "Amount"],
            ["Consulting", "10", "1500"],
            ["Support", "2", "200"],
            ["Training", "1", "300"]]
    blocks = list(_table_blocks(rows, "Table 1", rows_per_block=2))
    assert len(blocks) == 2
    assert all("Columns: Description | Qty | Amount" in body for _, body in blocks)
    assert "First source row (header candidate): Description | Qty | Amount" in blocks[0][1]
    assert "Row 2: Consulting | 10 | 1500" in blocks[0][1]
    assert "Row 4: Training | 1 | 300" in blocks[1][1]


def test_table_blocks_preserve_blank_header_columns():
    rows = [["Description", "", "Amount"], ["Service", "", "100"]]
    blocks = list(_table_blocks(rows, "Table 1", rows_per_block=5))
    assert "Columns: Description | Column 2 | Amount" in blocks[0][1]
    assert "First source row (header candidate): Description |  | Amount" in blocks[0][1]
    assert "Row 2: Service |  | 100" in blocks[0][1]


def test_clean_cell_joins_detached_punctuation():
    assert _clean_cell("1500\n.") == "1500."
    assert _clean_cell("two\nlines") == "two lines"


def test_looks_tabular_separates_prose():
    assert _looks_tabular("A    B    C\n1    2    3\n4    5    6")
    assert not _looks_tabular(
        "This is an ordinary paragraph with normal spacing. It continues for a while. "
        "Another sentence follows here without column alignment.")


def test_docx_preserves_paragraph_table_paragraph_order(tmp_path):
    docx = pytest.importorskip("docx")
    path = tmp_path / "invoice.docx"
    document = docx.Document()
    document.add_paragraph("Invoice No: 7")
    document.add_paragraph("Bill To: Acme")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Item"
    table.cell(0, 1).text = "Amount"
    table.cell(1, 0).text = "Service"
    table.cell(1, 1).text = "100"
    document.add_paragraph("Governing Law: England")
    document.save(path)

    blocks = list(iter_extract(path))
    locations = [loc for loc, _ in blocks]
    assert locations == ["document", "Table 1", "document part 2"]
    assert "Invoice No: 7" in blocks[0][1]
    assert "Columns: Item | Amount" in blocks[1][1]
    assert "Governing Law" in blocks[2][1]


def test_eml_extracts_supported_attachment(tmp_path):
    email_message = pytest.importorskip("email.message")
    path = tmp_path / "message.eml"
    message = email_message.EmailMessage()
    message["Subject"] = "Invoice 42"
    message["From"] = "sender@example.com"
    message.set_content("Please find the invoice attached.")
    message.add_attachment(b"Invoice No: 42\nTotal Due: 120.00\n",
                           maintype="text", subtype="plain", filename="invoice.txt")
    path.write_bytes(message.as_bytes())

    blocks = list(iter_extract(path))
    attachment_blocks = [text for loc, text in blocks if loc.startswith("email attachment:")]
    assert attachment_blocks
    assert "Total Due: 120.00" in attachment_blocks[0]


def test_ods_extraction_streams_sheet_rows(tmp_path):
    import zipfile

    path = tmp_path / "ledger.ods"
    content = """<?xml version="1.0" encoding="UTF-8"?>
    <office:document-content
      xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"
      xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0"
      xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">
      <office:body><office:spreadsheet>
        <table:table table:name="Ledger">
          <table:table-row>
            <table:table-cell office:value-type="string"><text:p>Account</text:p></table:table-cell>
            <table:table-cell office:value-type="string"><text:p>Amount</text:p></table:table-cell>
          </table:table-row>
          <table:table-row>
            <table:table-cell office:value-type="string"><text:p>Cash</text:p></table:table-cell>
            <table:table-cell office:value-type="float" office:value="125"><text:p>125</text:p></table:table-cell>
          </table:table-row>
        </table:table>
      </office:spreadsheet></office:body>
    </office:document-content>"""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("content.xml", content)

    blocks = list(iter_extract(path))
    assert blocks
    assert blocks[0][0] == "Sheet Ledger"
    assert "Cash" in blocks[0][1]
    assert "125" in blocks[0][1]


def _build_minimal_ole2_doc(body_text: str, encrypted: bool = False) -> bytes:
    """Construct a valid MS-CFB (OLE2) + MS-DOC binary stream with a PlcPcd piece table."""
    import struct

    def pad_sec(raw: bytes) -> bytes:
        rem = len(raw) % 512
        return raw + (b"\x00" * ((512 - rem) % 512))

    # Encode text cleanly at offset 2048 inside WordDocument stream using compressed cp1252
    text_offset = 2048
    encoded = body_text.encode("cp1252")
    word_doc = bytearray(max(4096, text_offset + len(encoded) + 64))
    struct.pack_into("<HH", word_doc, 0, 0xA5EC, 0x00C1)
    flags = 0x0200 | (0x0100 if encrypted else 0)  # bit 9 => 1Table
    struct.pack_into("<H", word_doc, 10, flags)

    # FibRgW97 (csw=14), FibRgLw97 (cslw=22 -> ccpText at index 3), FibRgFcLcb (cb=66)
    csw = 14
    struct.pack_into("<H", word_doc, 32, csw)
    off_cslw = 34 + 2 * csw
    cslw = 22
    struct.pack_into("<H", word_doc, off_cslw, cslw)
    off_lw = off_cslw + 2
    struct.pack_into("<I", word_doc, off_lw + 12, len(body_text))  # ccpText
    off_cb = off_lw + 4 * cslw
    cb_rg = 66
    struct.pack_into("<H", word_doc, off_cb, cb_rg)

    # PlcPcd: 2 CPs (0, len), 1 PCD (8 bytes, fc = (offset * 2) | 0x40000000)
    plc_pcd = struct.pack("<II", 0, len(body_text)) + struct.pack("<HIH", 0, (text_offset * 2) | 0x40000000, 0)
    clx = struct.pack("<BI", 0x02, len(plc_pcd)) + plc_pcd
    one_table = pad_sec(clx.ljust(4096, b"\x00"))
    struct.pack_into("<II", word_doc, off_cb + 2 + 33 * 8, 0, len(clx))  # fcClx, lcbClx
    word_doc[text_offset : text_offset + len(encoded)] = encoded
    word_doc_bytes = pad_sec(bytes(word_doc))

    wd_secs = len(word_doc_bytes) // 512
    tbl_secs = len(one_table) // 512
    # Layout: sec 0 = FAT, sec 1 = Directory, sec 2.. = WordDocument, then 1Table
    wd_start = 2
    tbl_start = wd_start + wd_secs
    total_secs = tbl_start + tbl_secs

    fat = [0xFFFFFFFF] * 128
    fat[0] = 0xFFFFFFFD  # FATSEC
    fat[1] = 0xFFFFFFFE  # Directory end
    for idx in range(wd_secs):
        fat[wd_start + idx] = (wd_start + idx + 1) if idx + 1 < wd_secs else 0xFFFFFFFE
    for idx in range(tbl_secs):
        fat[tbl_start + idx] = (tbl_start + idx + 1) if idx + 1 < tbl_secs else 0xFFFFFFFE
    fat_sec = struct.pack("<128I", *fat)

    def dir_entry(name: str, obj_type: int, start_sec: int, size: int) -> bytes:
        buf = bytearray(128)
        raw_name = (name + "\x00").encode("utf-16-le") if name else b""
        buf[: len(raw_name)] = raw_name
        struct.pack_into("<H", buf, 64, len(raw_name))
        buf[66] = obj_type
        struct.pack_into("<III", buf, 68, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)
        struct.pack_into("<II", buf, 116, start_sec, size)
        return bytes(buf)

    dir_sec = (
        dir_entry("Root Entry", 5, 0xFFFFFFFE, 0)
        + dir_entry("WordDocument", 2, wd_start, len(word_doc_bytes))
        + dir_entry("1Table", 2, tbl_start, len(one_table))
        + b"\x00" * 128
    )

    header = bytearray(512)
    header[:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    struct.pack_into("<HHHH", header, 24, 0x003E, 0x0003, 0xFFFE, 9)
    struct.pack_into("<H", header, 32, 6)
    struct.pack_into("<IIIIII", header, 44, 1, 1, 0, 4096, 0xFFFFFFFE, 0)
    struct.pack_into("<II", header, 68, 0xFFFFFFFE, 0)
    difat = [0] + [0xFFFFFFFF] * 108
    struct.pack_into("<109I", header, 76, *difat)

    assert total_secs <= 128
    return bytes(header) + fat_sec + dir_sec + word_doc_bytes + one_table


def test_legacy_doc_ole2_and_rtf_extraction(tmp_path):
    ole_path = tmp_path / "legacy.doc"
    ole_path.write_bytes(_build_minimal_ole2_doc("Annual revenue reached $179.5 million.\r\nForecast\x07On Track\x07\x07"))
    blocks = list(iter_extract(ole_path))
    combined = "\n".join(text for _loc, text in blocks)
    assert "Annual revenue reached $179.5 million." in combined
    assert "Forecast | On Track" in combined

    rtf_path = tmp_path / "wordpad_export.doc"
    rtf_path.write_bytes(b"{\\rtf1\\ansi\\deff0 Quarterly margin improved to 74%.}")
    rtf_blocks = list(iter_extract(rtf_path))
    assert any("Quarterly margin improved to 74%." in text for _loc, text in rtf_blocks)

    enc_path = tmp_path / "locked.doc"
    enc_path.write_bytes(_build_minimal_ole2_doc("Secret text", encrypted=True))
    with pytest.raises(ValueError, match="encrypted"):
        list(iter_extract(enc_path))

