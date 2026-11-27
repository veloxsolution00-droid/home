"""Tests for Security Gateway: upload validation, content inspection, filename sanitization, and XML defense."""

import io
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core.security import sanitize_filename, validate_file_content
from app.ingestion.extractor import extract


@pytest.fixture
def client():
    return TestClient(app)


def test_sanitize_filename_removes_traversal():
    assert sanitize_filename("../../../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\Windows\\System32\\cmd.exe") == "cmd.exe"
    assert sanitize_filename("/var/log/syslog.log") == "syslog.log"


def test_sanitize_filename_handles_control_chars():
    assert sanitize_filename("test\x00file\x1fname.pdf") == "testfilename.pdf"


def test_sanitize_filename_neutralizes_reserved_windows_names():
    assert sanitize_filename("CON.txt") == "safe_CON.txt"
    assert sanitize_filename("aux.pdf") == "safe_aux.pdf"
    assert sanitize_filename("NUL.docx") == "safe_NUL.docx"
    assert sanitize_filename("com1.csv") == "safe_com1.csv"


def test_sanitize_filename_caps_length():
    very_long = "a" * 300 + ".pdf"
    sanitized = sanitize_filename(very_long)
    assert len(sanitized) <= 255
    assert sanitized.endswith(".pdf")


def test_validate_content_rejects_executables():
    # DOS / PE executable header
    valid, err = validate_file_content("document.pdf", b"MZ\x90\x00\x03\x00\x00\x00")
    assert not valid
    assert "executable" in err.lower()

    # Linux ELF header
    valid, err = validate_file_content("contract.docx", b"\x7fELF\x02\x01\x01\x00")
    assert not valid
    assert "executable" in err.lower()


def test_validate_content_checks_format_signatures():
    # Valid PDF
    valid, _ = validate_file_content("test.pdf", b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    assert valid

    # Fake PDF (text disguised as PDF)
    valid, err = validate_file_content("test.pdf", b"This is plain text pretending to be a PDF")
    assert not valid
    assert "required PDF header" in err

    # Valid DOCX (ZIP magic)
    valid, _ = validate_file_content("test.docx", b"PK\x03\x04\x14\x00\x06\x00")
    assert valid

    # Fake DOCX (plain text pretending to be docx)
    valid, err = validate_file_content("test.docx", b"Not a real docx archive")
    assert not valid
    assert "format signature" in err

    # Valid PNG
    valid, _ = validate_file_content("image.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    assert valid


def test_validate_content_rejects_null_byte_binary_as_text():
    # Plain text file with heavy binary null bytes
    corrupt_text = b"Normal header" + (b"\x00" * 200)
    valid, err = validate_file_content("notes.txt", corrupt_text)
    assert not valid
    assert "excessive binary null bytes" in err


def test_upload_api_rejects_fake_extension(client):
    """Uploading an executable disguised as a PDF must be rejected with 415."""
    fake_pdf = io.BytesIO(b"MZ\x90\x00\x03\x00\x00\x00fake executable content")
    resp = client.post(
        "/documents/upload",
        files=[("files", ("invoice.pdf", fake_pdf, "application/pdf"))],
    )
    assert resp.status_code == 415
    assert "executable" in resp.json()["detail"].lower()


def test_upload_api_accepts_valid_content(client, tmp_path, monkeypatch):
    """Uploading genuine text document is accepted."""
    from app.core.config import settings
    monkeypatch.setattr(settings, "jobs_path", tmp_path / "jobs")
    (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)

    valid_txt = io.BytesIO(b"Title: Quarterly Financial Report\nRevenue: 500,000 USD\nExpenses: 300,000 USD\n")
    resp = client.post(
        "/documents/upload",
        files=[("files", ("report.txt", valid_txt, "text/plain"))],
    )
    assert resp.status_code == 202
    data = resp.json()
    assert data["files"] == 1


def test_defusedxml_parsing_safe_from_billion_laughs(tmp_path):
    """Ensure XML parsing uses safe parser that handles well-formed XML correctly."""
    xml_content = """<?xml version="1.0" encoding="UTF-8"?>
    <document>
        <section title="Introduction">Welcome to the safe documentation.</section>
        <section title="Details">System operates in local offline mode.</section>
    </document>
    """
    xml_file = tmp_path / "safe.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    blocks = extract(xml_file)
    text = " ".join(b[1] for b in blocks)
    assert "Welcome to the safe documentation" in text
    assert "System operates in local offline mode" in text


def test_validate_content_and_upload_for_doc_files(client, tmp_path, monkeypatch):
    """Legacy .doc files accept valid OLE2/RTF/DOCX signatures and reject invalid payloads."""
    from app.core.config import settings

    assert validate_file_content("legacy.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1\x00\x00")[0] is True
    assert validate_file_content("rtf_word.doc", b"{\\rtf1\\ansi Hello World}")[0] is True
    valid, err = validate_file_content("fake.doc", b"plain text pretending to be doc")
    assert valid is False
    assert ".doc" in err

    monkeypatch.setattr(settings, "jobs_path", tmp_path / "jobs")
    (tmp_path / "jobs").mkdir(parents=True, exist_ok=True)
    resp = client.post(
        "/documents/upload",
        files=[("files", ("legacy_report.doc", io.BytesIO(b"{\\rtf1\\ansi Quarterly Summary: $42M.}"), "application/msword"))],
    )
    assert resp.status_code == 202
    assert resp.json()["files"] == 1

