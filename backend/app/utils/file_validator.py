"""Secure file upload validation checking extension, size, filename, and magic bytes."""

import io
import re
import zipfile
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, status

from backend.app.config import get_settings


PDF_MAGIC = b"%PDF-"
ZIP_MAGIC = b"PK\x03\x04"

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._\- ]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory traversal components and unsafe characters from a filename."""
    base = Path(filename or "resume.txt").name
    base = base.replace("\x00", "").strip()
    cleaned = _SAFE_FILENAME_RE.sub("_", base)
    cleaned = re.sub(r"_+", "_", cleaned).strip(" .")
    if not cleaned:
        cleaned = "resume.txt"
    return cleaned[:200]


def validate_upload_file(filename: str, content: bytes) -> Tuple[str, str]:
    """Validate uploaded resume filename, size, extension, and actual binary signature.

    Returns:
        Tuple of (sanitized_filename, normalized_extension).
    Raises:
        HTTPException with 400/413/415 status codes on invalid input.
    """
    settings = get_settings()
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    if ext not in settings.allowed_extensions_list:
        allowed = ", ".join(settings.allowed_extensions_list)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension '{ext or 'none'}'. Allowed formats: {allowed}.",
        )

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
        )

    # Verify actual file content matches the declared extension
    if ext == ".pdf":
        if not content.lstrip()[:1024].startswith(PDF_MAGIC) and PDF_MAGIC not in content[:1024]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content does not match a valid PDF document header.",
            )
    elif ext == ".docx":
        if not content.startswith(ZIP_MAGIC):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File content does not match a valid DOCX archive signature.",
            )
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Archive does not contain a valid DOCX document structure (word/document.xml).",
                    )
        except zipfile.BadZipFile as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded DOCX file is corrupted or unreadable.",
            ) from exc
    elif ext == ".txt":
        if b"\x00" in content[:4096]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded TXT file appears to contain binary data.",
            )
        try:
            decoded = content.decode("utf-8")
        except UnicodeDecodeError:
            try:
                decoded = content.decode("cp1252")
            except UnicodeDecodeError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="TXT file encoding could not be decoded as UTF-8 or Windows-1252.",
                ) from exc
        if len(decoded.strip()) < 10:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="TXT file contains insufficient text content for analysis.",
            )

    return safe_name, ext
