"""Document text extraction for TXT, PDF, and DOCX uploads (Cookbook I1-01 & I1-02)."""

from __future__ import annotations

import io
import os
import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Literal

import pymupdf
from docx import Document as DocxDocument
from docx.document import Document as DocxDocumentType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pydantic import BaseModel, Field

SupportedFileType = Literal["txt", "pdf", "docx"]

SUPPORTED_EXTENSIONS: dict[str, SupportedFileType] = {
    ".txt": "txt",
    ".pdf": "pdf",
    ".docx": "docx",
}

DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

SCANNED_PDF_WARNING = "Scanned/image PDFs without OCR are not supported"


class ExtractionError(ValueError):
    """Structured extraction error carrying an HTTP-friendly status & code."""

    def __init__(self, message: str, *, code: str = "extraction_error", status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class ExtractionResult(BaseModel):
    text: str
    file_type: SupportedFileType
    page_count: int = Field(..., ge=0)
    warnings: list[str] = Field(default_factory=list)
    sanitized_filename: str = ""


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from client filenames."""
    base = PureWindowsPath(filename).name
    base = PurePosixPath(base).name
    cleaned = re.sub(r"[^\w.\- ]+", "_", base).strip()
    return cleaned or "upload"


def _detect_file_type(filename: str) -> SupportedFileType:
    sanitized = sanitize_filename(filename)
    _, ext = os.path.splitext(sanitized.lower())
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(
            f"Unsupported file extension '{ext or '(none)'}'. Supported formats: .txt, .pdf, .docx.",
            code="unsupported_media_type",
            status_code=400,
        )
    return SUPPORTED_EXTENSIONS[ext]


def _extract_txt(file_bytes: bytes) -> tuple[str, int, list[str]]:
    if b"\x00" in file_bytes[:4096]:
        raise ExtractionError(
            "Binary content detected in .txt file.",
            code="invalid_text_file",
            status_code=400,
        )
    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ExtractionError(
            f"TXT file is not valid UTF-8: {exc.reason}.",
            code="invalid_utf8",
            status_code=400,
        ) from exc
    return text, 1, []


def _extract_pdf(file_bytes: bytes) -> tuple[str, int, list[str]]:
    if not file_bytes.lstrip().startswith(b"%PDF-"):
        raise ExtractionError(
            "File does not appear to be a valid PDF (missing %PDF- header).",
            code="invalid_pdf",
            status_code=400,
        )
    warnings: list[str] = []
    try:
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            page_count = doc.page_count
            if getattr(doc, "needs_pass", False):
                raise ExtractionError(
                    "Encrypted/password-protected PDFs are not supported.",
                    code="encrypted_pdf",
                    status_code=422,
                )
            pages_text: list[str] = []
            for page in doc:
                page_txt = page.get_text("text")
                if page_txt:
                    pages_text.append(page_txt)
            combined = "\n\n".join(pages_text)
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(
            f"Failed to parse PDF document: {exc}",
            code="corrupt_pdf",
            status_code=400,
        ) from exc

    if not combined.strip():
        warnings.append(SCANNED_PDF_WARNING)
    return combined, page_count, warnings


def _iter_docx_blocks(doc: DocxDocumentType):
    """Yield paragraphs and tables in document body order."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _extract_docx(file_bytes: bytes) -> tuple[str, int, list[str]]:
    # DOCX is a ZIP container starting with PK magic bytes.
    if not file_bytes.startswith(b"PK\x03\x04"):
        raise ExtractionError(
            "File does not appear to be a valid DOCX archive.",
            code="invalid_docx",
            status_code=400,
        )
    warnings: list[str] = []
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ExtractionError(
            f"Failed to parse DOCX document: {exc}",
            code="corrupt_docx",
            status_code=400,
        ) from exc

    parts: list[str] = []
    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            txt = block.text.strip()
            if txt:
                parts.append(txt)
        elif isinstance(block, Table):
            for row in block.rows:
                # Deduplicate horizontally merged cells sharing the same XML element.
                seen_tcs: set[int] = set()
                row_cells: list[str] = []
                for cell in row.cells:
                    tc_id = id(cell._tc)
                    if tc_id in seen_tcs:
                        continue
                    seen_tcs.add(tc_id)
                    cell_text = " ".join(p.text.strip() for p in cell.paragraphs if p.text.strip())
                    if cell_text:
                        row_cells.append(cell_text)
                if row_cells:
                    parts.append(" | ".join(row_cells))

    combined = "\n\n".join(parts)
    if not combined.strip():
        warnings.append("DOCX document contains no extractable text.")
    # DOCX does not carry a reliable fixed page count without layout rendering.
    page_count = 1 if combined.strip() else 0
    return combined, page_count, warnings


def extract_text(
    file_bytes: bytes,
    filename: str,
    *,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> ExtractionResult:
    """Extract readable text from uploaded .txt, .pdf, or .docx bytes."""
    if not file_bytes:
        raise ExtractionError(
            "Uploaded file is empty.",
            code="empty_file",
            status_code=422,
        )
    if len(file_bytes) > max_bytes:
        raise ExtractionError(
            f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            code="payload_too_large",
            status_code=413,
        )

    sanitized = sanitize_filename(filename)
    file_type = _detect_file_type(sanitized)

    if file_type == "txt":
        text, page_count, warnings = _extract_txt(file_bytes)
    elif file_type == "pdf":
        text, page_count, warnings = _extract_pdf(file_bytes)
    else:
        text, page_count, warnings = _extract_docx(file_bytes)

    return ExtractionResult(
        text=text,
        file_type=file_type,
        page_count=page_count,
        warnings=warnings,
        sanitized_filename=sanitized,
    )
