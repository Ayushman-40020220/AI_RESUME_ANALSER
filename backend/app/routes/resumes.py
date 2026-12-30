"""Resume upload, retrieval, inspection, and deletion endpoints."""

import json
import logging
from collections import defaultdict
from typing import Dict, List

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy.orm import Session, joinedload

from backend.app.database import get_db
from backend.app.models.entities import Resume, ResumeSkill, Skill, User
from backend.app.schemas.schemas import (
    ResumeResponse,
    ResumeSkillItem,
    ResumeSummaryResponse,
)
from backend.app.services.resume_parser import parse_resume
from backend.app.services.skill_extractor import get_skill_extractor
from backend.app.utils.file_validator import validate_upload_file
from backend.app.utils.security import get_current_user


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/resumes", tags=["Resumes"])


def _get_or_create_skill(db: Session, skill_name: str, category: str) -> Skill:
    skill = db.query(Skill).filter(Skill.skill_name == skill_name).first()
    if skill is None:
        skill = Skill(skill_name=skill_name, category=category)
        db.add(skill)
        db.flush()
    return skill


def _serialize_resume(resume: Resume) -> ResumeResponse:
    try:
        meta = json.loads(resume.parsed_metadata or "{}")
    except json.JSONDecodeError:
        meta = {}

    skills: List[ResumeSkillItem] = []
    grouped: Dict[str, List[str]] = defaultdict(list)
    for rs in resume.resume_skills:
        skill_name = rs.skill.skill_name
        category = rs.skill.category
        skills.append(
            ResumeSkillItem(
                skill_name=skill_name,
                category=category,
                evidence_text=rs.evidence_text,
                confidence=rs.confidence,
            )
        )
        grouped[category].append(skill_name)

    skills.sort(key=lambda s: (s.category, s.skill_name.lower()))
    skills_by_cat = {k: sorted(v) for k, v in sorted(grouped.items())}

    return ResumeResponse(
        id=resume.id,
        user_id=resume.user_id,
        filename=resume.filename,
        extraction_method=resume.extraction_method,
        extracted_text=resume.extracted_text,
        contact_information=meta.get("contact_information", {}),
        sections=meta.get("sections", {}),
        skills=skills,
        skills_by_category=skills_by_cat,
        upload_date=resume.upload_date,
    )


@router.post("/upload", response_model=ResumeResponse, status_code=status.HTTP_201_CREATED)
async def upload_resume(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeResponse:
    """Validate, parse, extract skills with evidence, and persist a user resume."""
    content = await file.read()
    safe_filename, _ = validate_upload_file(file.filename or "resume.txt", content)

    try:
        parsed = parse_resume(content, safe_filename)
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.warning("Failed to parse uploaded resume '%s': %s", safe_filename, type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not extract readable content from the uploaded document.",
        ) from exc

    extracted_text = str(parsed["extracted_text"]).strip()
    if len(extracted_text) < 20:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Insufficient readable text detected. If this is a scanned PDF, ensure Tesseract OCR is installed.",
        )

    extractor = get_skill_extractor()
    extracted_skills = extractor.extract_skills(extracted_text)

    # Note: never log raw resume contents for privacy
    logger.info(
        "Parsed resume for user_id=%s filename='%s' method=%s skills=%d",
        current_user.id,
        safe_filename,
        parsed["extraction_method"],
        len(extracted_skills),
    )

    try:
        resume = Resume(
            user_id=current_user.id,
            filename=safe_filename,
            extraction_method=str(parsed["extraction_method"]),
            extracted_text=extracted_text,
            parsed_metadata=json.dumps(
                {
                    "contact_information": parsed["contact_information"],
                    "sections": parsed["sections"],
                }
            ),
        )
        db.add(resume)
        db.flush()

        for item in extracted_skills:
            skill_row = _get_or_create_skill(db, str(item["skill_name"]), str(item["category"]))
            db.add(
                ResumeSkill(
                    resume_id=resume.id,
                    skill_id=skill_row.id,
                    evidence_text=str(item.get("evidence_text", "")),
                    confidence=float(item.get("confidence", 1.0)),
                )
            )

        db.commit()
    except Exception as exc:
        db.rollback()
        logger.error("Database transaction failed on resume upload: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save analyzed resume.",
        ) from exc

    loaded = (
        db.query(Resume)
        .options(joinedload(Resume.resume_skills).joinedload(ResumeSkill.skill))
        .filter(Resume.id == resume.id)
        .first()
    )
    return _serialize_resume(loaded)


@router.get("", response_model=List[ResumeSummaryResponse])
def list_resumes(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[ResumeSummaryResponse]:
    """List resumes owned by the authenticated user."""
    rows = (
        db.query(Resume)
        .options(joinedload(Resume.resume_skills))
        .filter(Resume.user_id == current_user.id)
        .order_by(Resume.upload_date.desc())
        .all()
    )
    return [
        ResumeSummaryResponse(
            id=r.id,
            user_id=r.user_id,
            filename=r.filename,
            extraction_method=r.extraction_method,
            skill_count=len(r.resume_skills),
            upload_date=r.upload_date,
        )
        for r in rows
    ]


@router.get("/{resume_id}", response_model=ResumeResponse)
def get_resume(
    resume_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ResumeResponse:
    """Fetch detailed parsing results and extracted skills for an owned resume."""
    resume = (
        db.query(Resume)
        .options(joinedload(Resume.resume_skills).joinedload(ResumeSkill.skill))
        .filter(Resume.id == resume_id)
        .first()
    )
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    if resume.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this resume.",
        )
    return _serialize_resume(resume)


@router.delete("/{resume_id}", status_code=status.HTTP_200_OK)
def delete_resume(
    resume_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Permanently delete a resume, its extracted skills, and associated match history."""
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    if resume.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this resume.",
        )
    db.delete(resume)
    db.commit()
    return {"deleted": True, "resume_id": resume_id}
