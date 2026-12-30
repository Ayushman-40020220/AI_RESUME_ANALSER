"""Job description creation, listing, retrieval, and FAISS vector search endpoints."""

import json
import logging
from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload

from backend.app.database import get_db
from backend.app.models.entities import JobDescription, JobSkill, Skill, User
from backend.app.schemas.schemas import (
    JobCreateRequest,
    JobResponse,
    JobSkillItem,
    JobSummaryResponse,
)
from backend.app.services.job_analyzer import analyze_job_description
from backend.app.utils.security import get_current_user


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/jobs", tags=["Job Descriptions"])


def _get_or_create_skill(db: Session, skill_name: str, category: str) -> Skill:
    skill = db.query(Skill).filter(Skill.skill_name == skill_name).first()
    if skill is None:
        skill = Skill(skill_name=skill_name, category=category)
        db.add(skill)
        db.flush()
    return skill


def _serialize_job(job: JobDescription) -> JobResponse:
    try:
        structured = json.loads(job.structured_data or "{}")
    except json.JSONDecodeError:
        structured = {}

    skills = [
        JobSkillItem(
            skill_name=js.skill.skill_name,
            category=js.skill.category,
            importance=js.importance,
            evidence_text=js.evidence_text,
        )
        for js in job.job_skills
    ]
    skills.sort(key=lambda s: (0 if s.importance == "required" else 1, s.skill_name.lower()))

    return JobResponse(
        id=job.id,
        user_id=job.user_id,
        title=job.title,
        company=job.company,
        description=job.description,
        structured_data=structured,
        skills=skills,
        created_at=job.created_at,
    )


@router.post("", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
def create_job(
    payload: JobCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> JobResponse:
    """Analyze a job description, extract structured requirements/skills, and persist it."""
    analysis = analyze_job_description(
        description=payload.description,
        title=payload.title,
        company=payload.company,
    )

    try:
        job = JobDescription(
            user_id=current_user.id,
            title=str(analysis["job_title"])[:200],
            company=str(analysis["company"])[:200],
            description=payload.description.strip(),
            structured_data=json.dumps(analysis),
        )
        db.add(job)
        db.flush()

        for skill_item in analysis.get("all_skills", []):
            skill_row = _get_or_create_skill(db, str(skill_item["skill_name"]), str(skill_item["category"]))
            db.add(
                JobSkill(
                    job_id=job.id,
                    skill_id=skill_row.id,
                    importance=str(skill_item.get("importance", "required")),
                    evidence_text=str(skill_item.get("evidence_text", "")),
                )
            )
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.error("Database transaction failed while saving job description: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save job description.",
        ) from exc

    loaded = (
        db.query(JobDescription)
        .options(joinedload(JobDescription.job_skills).joinedload(JobSkill.skill))
        .filter(JobDescription.id == job.id)
        .first()
    )
    return _serialize_job(loaded)


@router.get("", response_model=List[JobSummaryResponse])
def list_jobs(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[JobSummaryResponse]:
    """List saved job descriptions owned by the authenticated user."""
    rows = (
        db.query(JobDescription)
        .options(joinedload(JobDescription.job_skills))
        .filter(JobDescription.user_id == current_user.id)
        .order_by(JobDescription.created_at.desc())
        .all()
    )
    return [
        JobSummaryResponse(
            id=j.id,
            title=j.title,
            company=j.company,
            required_skill_count=sum(1 for s in j.job_skills if s.importance == "required"),
            preferred_skill_count=sum(1 for s in j.job_skills if s.importance == "preferred"),
            created_at=j.created_at,
        )
        for j in rows
    ]


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> JobResponse:
    """Retrieve structured analysis for a saved job description."""
    job = (
        db.query(JobDescription)
        .options(joinedload(JobDescription.job_skills).joinedload(JobSkill.skill))
        .filter(JobDescription.id == job_id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job description not found.")
    if job.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this job description.",
        )
    return _serialize_job(job)


@router.delete("/{job_id}", status_code=status.HTTP_200_OK)
def delete_job(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Delete a saved job description owned by the authenticated user."""
    job = db.query(JobDescription).filter(JobDescription.id == job_id).first()
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job description not found.")
    if job.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: you do not own this job description.",
        )
    db.delete(job)
    db.commit()
    return {"deleted": True, "job_id": job_id}
