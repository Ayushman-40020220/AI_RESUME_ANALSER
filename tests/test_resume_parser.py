"""Unit tests for PDF, DOCX, and TXT resume parsing and section extraction."""

import io

import pymupdf as fitz
from docx import Document

from backend.app.services.resume_parser import (
    clean_resume_text,
    extract_certifications,
    extract_contact_information,
    extract_education,
    extract_experience,
    extract_projects,
    extract_resume_text,
    parse_resume,
)


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 60), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(lines: list[str], table_row: list[str] | None = None) -> bytes:
    doc = Document()
    for line in lines:
        doc.add_paragraph(line)
    if table_row:
        table = doc.add_table(rows=1, cols=len(table_row))
        for idx, val in enumerate(table_row):
            table.cell(0, idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_pdf_parsing_and_sections(sample_ml_resume_text):
    pdf_bytes = _make_pdf_bytes(sample_ml_resume_text)
    raw, method = extract_resume_text(pdf_bytes, "aarav_ml.pdf")
    assert method.startswith("pymupdf")
    assert "Aarav Mehta" in raw

    cleaned = clean_resume_text(raw)
    contact = extract_contact_information(cleaned)
    assert contact["email"] == "aarav.mehta@example.com"
    assert "linkedin.com/in/aarav-mehta-dev" in (contact["linkedin"] or "")
    assert "github.com/aarav-mehta-dev" in (contact["github"] or "")

    assert any("B.Tech" in e for e in extract_education(cleaned))
    assert any("NovaAI" in e for e in extract_experience(cleaned))
    assert any("FastAPI" in p for p in extract_projects(cleaned))
    assert any("AWS" in c or "DeepLearning" in c for c in extract_certifications(cleaned))


def test_docx_parsing_with_table(sample_backend_resume_text):
    lines = sample_backend_resume_text.splitlines()
    docx_bytes = _make_docx_bytes(lines, table_row=["Extra Skill", "Terraform"])
    parsed = parse_resume(docx_bytes, "maya_backend.docx")

    assert parsed["extraction_method"] == "python-docx"
    assert "Terraform" in parsed["extracted_text"]
    assert parsed["contact_information"]["email"] == "maya.verma@example.com"
    assert len(parsed["sections"]["experience"]) >= 1
    assert len(parsed["sections"]["education"]) >= 1


def test_clean_resume_text_removes_duplicates():
    messy = "Python Developer\r\n• Built APIs\n• Built APIs\nPage 1 of 2\n   \nFastAPI   Engineer"
    cleaned = clean_resume_text(messy)
    assert cleaned.count("Built APIs") == 1
    assert "Page 1 of 2" not in cleaned
    assert "FastAPI Engineer" in cleaned
