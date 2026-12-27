"""Unit tests for backend/app/ingestion/extractor.py."""

from __future__ import annotations

import io

import pymupdf
import pytest
from docx import Document

from backend.app.ingestion.extractor import (
    SCANNED_PDF_WARNING,
    ExtractionError,
    extract_text,
    sanitize_filename,
)


def _make_pdf_bytes(texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_extract_txt_utf8_and_bom() -> None:
    content = "Café résumé — neural provenance prototype.\nSecond line."
    result = extract_text(content.encode("utf-8-sig"), "notes.txt")
    assert result.file_type == "txt"
    assert result.page_count == 1
    assert result.text == content
    assert result.warnings == []


def test_extract_txt_invalid_utf8_raises() -> None:
    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"\xff\xfe\xfd", "bad.txt")
    assert exc_info.value.code == "invalid_utf8"
    assert exc_info.value.status_code == 400


def test_extract_txt_binary_content_raises() -> None:
    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"hello\x00world", "fake.txt")
    assert exc_info.value.code == "invalid_text_file"


def test_extract_pdf_multipage() -> None:
    pdf_bytes = _make_pdf_bytes(["First page content about transformers.", "Second page content about retrieval."])
    result = extract_text(pdf_bytes, "paper.pdf")
    assert result.file_type == "pdf"
    assert result.page_count == 2
    assert "First page content" in result.text
    assert "Second page content" in result.text
    assert result.warnings == []


def test_extract_scanned_pdf_warns() -> None:
    pdf_bytes = _make_pdf_bytes(["", ""])
    result = extract_text(pdf_bytes, "scanned.pdf")
    assert result.file_type == "pdf"
    assert result.page_count == 2
    assert result.text.strip() == ""
    assert SCANNED_PDF_WARNING in result.warnings


def test_extract_docx_paragraphs_and_tables() -> None:
    docx_bytes = _make_docx_bytes(
        paragraphs=["Introduction paragraph.", "Conclusion paragraph."],
        table_rows=[["Model", "Score"], ["BGE-Small", "0.84"]],
    )
    result = extract_text(docx_bytes, "report.docx")
    assert result.file_type == "docx"
    assert "Introduction paragraph." in result.text
    assert "Model | Score" in result.text
    assert "BGE-Small | 0.84" in result.text
    assert result.warnings == []


def test_extract_rejects_spoofed_and_unsupported_files() -> None:
    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"not really a pdf", "spoof.pdf")
    assert exc_info.value.code == "invalid_pdf"

    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"not really a docx", "spoof.docx")
    assert exc_info.value.code == "invalid_docx"

    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"hello", "archive.zip")
    assert exc_info.value.code == "unsupported_media_type"


def test_extract_size_and_empty_limits() -> None:
    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"", "empty.txt")
    assert exc_info.value.status_code == 422

    with pytest.raises(ExtractionError) as exc_info:
        extract_text(b"a" * 1024, "big.txt", max_bytes=512)
    assert exc_info.value.status_code == 413


def test_sanitize_filename_strips_traversal() -> None:
    assert sanitize_filename("../../secret/draft (1).pdf") == "draft _1_.pdf"
    assert sanitize_filename("C:\\Users\\bob\\paper.docx") == "paper.docx"
