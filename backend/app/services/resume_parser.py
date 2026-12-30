"""Resume parsing engine supporting PDF (with OCR fallback), DOCX, and TXT files.

Provides standalone functions for text extraction, cleaning, section identification,
contact information extraction, education, experience, projects, and certifications.
"""

import io
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.app.config import get_settings
from backend.app.utils.text_utils import deduplicate_lines, normalize_unicode


SECTION_PATTERNS: Dict[str, List[str]] = {
    "summary": [
        r"professional\s+summary", r"executive\s+summary", r"summary",
        r"profile", r"about\s+me", r"objective", r"career\s+objective",
    ],
    "skills": [
        r"technical\s+skills", r"core\s+competencies", r"skills\s*&\s*technologies",
        r"key\s+skills", r"skills\s+and\s+tools", r"technologies", r"tech\s+stack", r"skills",
    ],
    "experience": [
        r"work\s+experience", r"professional\s+experience", r"employment\s+history",
        r"experience", r"career\s+history", r"internships?", r"work\s+history",
    ],
    "projects": [
        r"selected\s+projects", r"academic\s+projects", r"personal\s+projects",
        r"key\s+projects", r"projects?", r"open\s+source",
    ],
    "education": [
        r"education(?:\s*&\s*training)?", r"academic\s+background",
        r"academics", r"qualifications?", r"degrees?",
    ],
    "certifications": [
        r"certifications?(?:\s*&\s*licenses)?", r"licenses?(?:\s*&\s*certifications)?",
        r"certificates?", r"credentials", r"courses?(?:\s*&\s*certifications)?",
    ],
    "achievements": [
        r"achievements?", r"awards?(?:\s*&\s*honors)?", r"honors?",
        r"publications?", r"hackathons?",
    ],
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s.\-]?)?(?:\(?\d{2,5}\)?[\s.\-]?)?\d{3,5}[\s.\-]?\d{4}(?!\d)")
_LINKEDIN_RE = re.compile(r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_\-%]+/?", re.IGNORECASE)
_GITHUB_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_\-]+/?", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s,|;)>]+", re.IGNORECASE)

_DEGREE_CUES = re.compile(
    r"\b(b\.?\s?tech|b\.?\s?e\.?|b\.?\s?sc?\.?|bachelor|m\.?\s?tech|m\.?\s?e\.?|m\.?\s?sc?\.?|"
    r"m\.?\s?s\.?|master|ph\.?\s?d\.?|doctorate|diploma|university|college|institute|"
    r"gpa|cgpa|computer\s+science|engineering|information\s+technology)\b",
    re.IGNORECASE,
)
_CERT_CUES = re.compile(
    r"\b(certified|certification|certificate|coursera|udemy|edx|aws\s+certified|"
    r"google\s+cloud|azure|deeplearning\.ai|oracle|cisco|pmp|scrum|credential|license)\b",
    re.IGNORECASE,
)


def is_ocr_available() -> bool:
    """Return True when both pytesseract and the Tesseract binary are available."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import pytesseract  # noqa: F401
        return True
    except ImportError:
        return False


def _extract_pdf_text(file_bytes: bytes) -> Tuple[str, str]:
    """Extract text from PDF via PyMuPDF with automatic OCR fallback for scanned pages."""
    settings = get_settings()
    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        try:
            import fitz  # PyMuPDF legacy alias
        except ImportError as exc:
            raise RuntimeError(
                "PyMuPDF (fitz) is required to parse PDF files. Install it with `pip install PyMuPDF`."
            ) from exc

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    pages_text: List[str] = []
    used_ocr = False

    try:
        for page in doc:
            page_text = (page.get_text("text") or "").strip()
            # Trigger OCR only on low-text pages (likely scanned images)
            if len(page_text) < 40 and settings.enable_ocr and is_ocr_available():
                try:
                    import pytesseract
                    from PIL import Image

                    pix = page.get_pixmap(dpi=250)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    ocr_text = (pytesseract.image_to_string(img) or "").strip()
                    if len(ocr_text) > len(page_text):
                        page_text = ocr_text
                        used_ocr = True
                except Exception:
                    # Keep whatever text was extracted natively
                    pass
            if page_text:
                pages_text.append(page_text)
    finally:
        doc.close()

    combined = "\n\n".join(pages_text)
    method = "pymupdf+ocr" if used_ocr else "pymupdf"
    return combined, method


def _extract_docx_text(file_bytes: bytes) -> Tuple[str, str]:
    """Extract text from DOCX paragraphs and layout tables."""
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required to parse DOCX files. Install it with `pip install python-docx`."
        ) from exc

    document = Document(io.BytesIO(file_bytes))
    chunks: List[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            chunks.append(text)

    # Resumes often store experience or skills inside tables
    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip().replace("\n", " | ") for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Deduplicate merged cell duplicates in python-docx
                dedup_cells: List[str] = []
                for cell_text in row_cells:
                    if not dedup_cells or dedup_cells[-1] != cell_text:
                        dedup_cells.append(cell_text)
                chunks.append(" | ".join(dedup_cells))

    return "\n".join(chunks), "python-docx"


def _extract_txt_text(file_bytes: bytes) -> Tuple[str, str]:
    """Extract text from plain text resume with encoding detection."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_bytes.decode(encoding), f"text:{encoding}"
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="ignore"), "text:fallback"


def extract_resume_text(file_bytes: bytes, filename: str) -> Tuple[str, str]:
    """Extract raw text from PDF, DOCX, or TXT resume bytes.

    Args:
        file_bytes: Raw uploaded file bytes.
        filename: Original or sanitized filename used to determine parser.

    Returns:
        Tuple of (raw_text, extraction_method).
    """
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _extract_pdf_text(file_bytes)
    if ext == ".docx":
        return _extract_docx_text(file_bytes)
    if ext == ".txt":
        return _extract_txt_text(file_bytes)
    raise ValueError(f"Unsupported resume format: {ext or 'unknown'}")


def clean_resume_text(text: str) -> str:
    """Clean extracted resume text, normalize punctuation/bullets, and remove duplicates."""
    normalized = normalize_unicode(text)
    cleaned_lines: List[str] = []
    for raw_line in normalized.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        # Strip page-number footers like "Page 1 of 2"
        if re.fullmatch(r"page\s+\d+(?:\s+of\s+\d+)?", line, flags=re.IGNORECASE):
            continue
        cleaned_lines.append(line)

    deduped = deduplicate_lines(cleaned_lines)
    return "\n".join(deduped).strip()


def _match_heading(line: str) -> Optional[str]:
    """Return canonical section name if a line looks like a resume heading."""
    candidate = line.strip(" :|-_\t#").strip()
    if not candidate or len(candidate) > 52 or len(candidate.split()) > 6:
        return None
    # Headings rarely end with sentence periods
    if candidate.endswith("."):
        return None

    for section_name, patterns in SECTION_PATTERNS.items():
        for pat in patterns:
            if re.fullmatch(pat, candidate, flags=re.IGNORECASE):
                return section_name
    return None


def identify_sections(text: str) -> Dict[str, str]:
    """Segment a resume into logical sections without assuming a fixed template."""
    sections: Dict[str, List[str]] = {"header": []}
    current_section = "header"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if sections[current_section] and sections[current_section][-1] != "":
                sections[current_section].append("")
            continue

        # Support inline heading syntax like "Skills: Python, FastAPI, Docker"
        inline_split = re.match(r"^([A-Za-z &/]{3,40}):\s+(.+)$", line)
        if inline_split:
            heading_hit = _match_heading(inline_split.group(1))
            if heading_hit:
                current_section = heading_hit
                sections.setdefault(current_section, []).append(inline_split.group(2).strip())
                continue

        heading_hit = _match_heading(line)
        if heading_hit:
            current_section = heading_hit
            sections.setdefault(current_section, [])
            continue

        sections.setdefault(current_section, []).append(line)

    return {
        name: "\n".join(lines).strip()
        for name, lines in sections.items()
        if "\n".join(lines).strip()
    }


def extract_contact_information(text: str) -> Dict[str, Optional[str]]:
    """Extract contact details and heuristic candidate name from resume text."""
    header_window = "\n".join(text.splitlines()[:15])
    email_match = _EMAIL_RE.search(text)
    linkedin_match = _LINKEDIN_RE.search(text)
    github_match = _GITHUB_RE.search(text)

    phone_value: Optional[str] = None
    for match in _PHONE_RE.finditer(header_window + "\n" + text[:600]):
        digits = re.sub(r"\D", "", match.group(0))
        # Avoid matching year ranges like 2020-2024
        if 10 <= len(digits) <= 15:
            phone_value = match.group(0).strip()
            break

    other_urls = []
    for url in _URL_RE.findall(header_window):
        low = url.lower()
        if "linkedin.com" not in low and "github.com" not in low:
            other_urls.append(url.rstrip("."))

    # Heuristic candidate name: first clean non-contact short line in top 5 lines
    name_value: Optional[str] = None
    for line in header_window.splitlines()[:5]:
        clean = line.strip(" |-")
        if not clean or len(clean) > 48:
            continue
        if _EMAIL_RE.search(clean) or _LINKEDIN_RE.search(clean) or _GITHUB_RE.search(clean):
            continue
        if _match_heading(clean):
            continue
        if any(ch.isdigit() for ch in clean):
            continue
        words = clean.split()
        if 2 <= len(words) <= 4 and all(re.fullmatch(r"[A-Za-z.\-']+", w) for w in words):
            name_value = clean
            break

    return {
        "name": name_value,
        "email": email_match.group(0) if email_match else None,
        "phone": phone_value,
        "linkedin": linkedin_match.group(0) if linkedin_match else None,
        "github": github_match.group(0) if github_match else None,
        "portfolio": other_urls[0] if other_urls else None,
    }


def _split_entries(section_text: str) -> List[str]:
    """Split a resume section into readable bullet/entry items."""
    if not section_text:
        return []
    items: List[str] = []
    for line in section_text.splitlines():
        cleaned = re.sub(r"^\s*[-*]\s*", "", line).strip()
        if len(cleaned) >= 4:
            items.append(cleaned)
    return items


def extract_education(text: str, sections: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract education entries from the education section or via degree cues."""
    secs = sections if sections is not None else identify_sections(text)
    if secs.get("education"):
        return _split_entries(secs["education"])

    fallback: List[str] = []
    for line in text.splitlines():
        clean = line.strip(" -*")
        if len(clean) >= 6 and _DEGREE_CUES.search(clean):
            fallback.append(clean)
    return fallback[:12]


def extract_experience(text: str, sections: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract work experience entries from the experience section or date-anchored lines."""
    secs = sections if sections is not None else identify_sections(text)
    if secs.get("experience"):
        return _split_entries(secs["experience"])

    date_role_re = re.compile(
        r"\b(intern|engineer|developer|analyst|scientist|manager|architect|consultant)\b.*\b(20\d{2}|19\d{2}|present)\b",
        re.IGNORECASE,
    )
    fallback = [
        line.strip(" -*")
        for line in text.splitlines()
        if date_role_re.search(line)
    ]
    return fallback[:20]


def extract_projects(text: str, sections: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract project entries from the projects section or project-cue lines."""
    secs = sections if sections is not None else identify_sections(text)
    if secs.get("projects"):
        return _split_entries(secs["projects"])

    cue_re = re.compile(r"\b(built|developed|created|implemented|designed)\b", re.IGNORECASE)
    fallback = [
        line.strip(" -*")
        for line in text.splitlines()
        if len(line.strip()) >= 20 and cue_re.search(line)
    ]
    return fallback[:15]


def extract_certifications(text: str, sections: Optional[Dict[str, str]] = None) -> List[str]:
    """Extract certification entries from the certifications section or credential cues."""
    secs = sections if sections is not None else identify_sections(text)
    if secs.get("certifications"):
        return _split_entries(secs["certifications"])

    fallback = [
        line.strip(" -*")
        for line in text.splitlines()
        if len(line.strip()) >= 6 and _CERT_CUES.search(line)
    ]
    return fallback[:12]


def parse_resume(file_bytes: bytes, filename: str) -> Dict[str, object]:
    """Run the full resume parsing pipeline and return structured results."""
    raw_text, extraction_method = extract_resume_text(file_bytes, filename)
    cleaned_text = clean_resume_text(raw_text)
    sections_raw = identify_sections(cleaned_text)

    education = extract_education(cleaned_text, sections_raw)
    experience = extract_experience(cleaned_text, sections_raw)
    projects = extract_projects(cleaned_text, sections_raw)
    certifications = extract_certifications(cleaned_text, sections_raw)
    contact_info = extract_contact_information(cleaned_text)

    return {
        "extracted_text": cleaned_text,
        "extraction_method": extraction_method,
        "contact_information": contact_info,
        "sections": {
            "summary": sections_raw.get("summary", ""),
            "skills_raw": sections_raw.get("skills", ""),
            "education": education,
            "experience": experience,
            "projects": projects,
            "certifications": certifications,
            "achievements": _split_entries(sections_raw.get("achievements", "")),
        },
        "raw_sections": sections_raw,
    }
