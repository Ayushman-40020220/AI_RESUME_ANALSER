"""Resume-to-job matching, batch comparison, FAISS semantic ranking, and PDF report endpoints."""

import json
import logging
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session, joinedload

from backend.app.database import get_db
from backend.app.models.entities import (
    JobDescription,
    JobSkill,
    MatchResult,
    Resume,
    ResumeSkill,
    User,
)
from backend.app.schemas.schemas import (
    BatchMatchRequest,
    BatchMatchResponse,
    MatchCreateRequest,
    MatchResponse,
    MatchSummaryResponse,
)
from backend.app.services.embedding_engine import VectorSearchIndex, get_embedding_engine
from backend.app.services.matching_engine import compute_match
from backend.app.services.report_generator import generate_match_pdf, save_report_copy
from backend.app.utils.security import get_current_user


logger = logging.getLogger(__name__)
router = APIRouter(tags=["Matching & Reports"])


def _serialize_match(match: MatchResult) -> MatchResponse:
    try:
        explanation = json.loads(match.explanation or "{}")
    except json.JSONDecodeError:
        explanation = {}
    return MatchResponse(
        id=match.id,
        resume_id=match.resume_id,
        resume_filename=match.resume.filename,
        job_id=match.job_id,
        job_title=match.job.title,
        job_company=match.job.company,
        semantic_score=match.semantic_score,
        skill_score=match.skill_score,
        project_score=match.project_score,
        experience_score=match.experience_score,
        overall_score=match.overall_score,
        explanation=explanation,
        created_at=match.created_at,
    )


def _run_and_persist_match(
    db: Session,
    resume: Resume,
    job: JobDescription,
    weights: Optional[Dict[str, float]] = None,
) -> MatchResult:
    try:
        resume_meta = json.loads(resume.parsed_metadata or "{}")
    except json.JSONDecodeError:
        resume_meta = {}
    try:
        job_structured = json.loads(job.structured_data or "{}")
    except json.JSONDecodeError:
        job_structured = {}

    resume_skills = [
        {
            "skill_name": rs.skill.skill_name,
            "category": rs.skill.category,
            "evidence_text": rs.evidence_text,
            "confidence": rs.confidence,
        }
        for rs in resume.resume_skills
    ]
    job_skills = [
        {
            "skill_name": js.skill.skill_name,
            "category": js.skill.category,
            "importance": js.importance,
            "evidence_text": js.evidence_text,
        }
        for js in job.job_skills
    ]

    result = compute_match(
        resume_text=resume.extracted_text,
        resume_sections=resume_meta.get("sections", {}),
        resume_skills=resume_skills,
        job_text=job.description,
        job_title=job.title,
        job_skills=job_skills,
        job_structured=job_structured,
        weights=weights,
    )

    match_row = MatchResult(
        resume_id=resume.id,
        job_id=job.id,
        semantic_score=result["semantic_score"],
        skill_score=result["skill_score"],
        project_score=result["project_score"],
        experience_score=result["experience_score"],
        overall_score=result["overall_score"],
        explanation=json.dumps(result["explanation"]),
    )
    db.add(match_row)
    db.commit()
    db.refresh(match_row)
    match_row.resume = resume
    match_row.job = job
    return match_row


@router.post("/match", response_model=MatchResponse, status_code=status.HTTP_201_CREATED)
def match_resume_to_job(
    payload: MatchCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MatchResponse:
    """Compute and store an explainable alignment report between a resume and a job description."""
    resume = (
        db.query(Resume)
        .options(joinedload(Resume.resume_skills).joinedload(ResumeSkill.skill))
        .filter(Resume.id == payload.resume_id)
        .first()
    )
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    if resume.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this resume.")

    job = (
        db.query(JobDescription)
        .options(joinedload(JobDescription.job_skills).joinedload(JobSkill.skill))
        .filter(JobDescription.id == payload.job_id)
        .first()
    )
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job description not found.")
    if job.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this job description.")

    weights_dict = payload.weights.model_dump() if payload.weights else None
    match_row = _run_and_persist_match(db, resume, job, weights_dict)
    return _serialize_match(match_row)


@router.post("/match/batch", response_model=BatchMatchResponse, status_code=status.HTTP_201_CREATED)
def batch_match_resume(
    payload: BatchMatchRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BatchMatchResponse:
    """Compare one resume against multiple saved job descriptions using configurable weights."""
    resume = (
        db.query(Resume)
        .options(joinedload(Resume.resume_skills).joinedload(ResumeSkill.skill))
        .filter(Resume.id == payload.resume_id)
        .first()
    )
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    if resume.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this resume.")

    weights_dict = payload.weights.model_dump() if payload.weights else None
    results: List[MatchResponse] = []
    for job_id in dict.fromkeys(payload.job_ids):
        job = (
            db.query(JobDescription)
            .options(joinedload(JobDescription.job_skills).joinedload(JobSkill.skill))
            .filter(JobDescription.id == job_id)
            .first()
        )
        if job is None or job.user_id != current_user.id:
            continue
        row = _run_and_persist_match(db, resume, job, weights_dict)
        results.append(_serialize_match(row))

    if not results:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No accessible job descriptions found for the provided job_ids.",
        )

    results.sort(key=lambda r: r.overall_score, reverse=True)
    return BatchMatchResponse(
        resume_id=resume.id,
        resume_filename=resume.filename,
        results=results,
    )


@router.get("/match/semantic-search/{resume_id}")
def semantic_search_jobs(
    resume_id: int,
    top_k: int = 5,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    """Find the most semantically similar saved job descriptions using FAISS vector search."""
    resume = db.query(Resume).filter(Resume.id == resume_id).first()
    if resume is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resume not found.")
    if resume.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this resume.")

    jobs = (
        db.query(JobDescription)
        .filter(JobDescription.user_id == current_user.id)
        .order_by(JobDescription.created_at.desc())
        .all()
    )
    if not jobs:
        return {"resume_id": resume_id, "backend": "none", "hits": []}

    engine = get_embedding_engine()
    corpus = [resume.extracted_text] + [j.description for j in jobs]
    vectors, emb_backend = engine.encode_batch(corpus)

    query_vec = vectors[0]
    job_vecs = vectors[1:]
    meta = [{"job_id": j.id, "title": j.title, "company": j.company} for j in jobs]

    index = VectorSearchIndex()
    index.build(job_vecs, meta)
    hits = index.search(query_vec, top_k=max(1, min(top_k, 20)))

    return {
        "resume_id": resume_id,
        "embedding_backend": emb_backend,
        "vector_index_backend": index.backend,
        "hits": hits,
    }


@router.get("/matches", response_model=List[MatchSummaryResponse])
def list_matches(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[MatchSummaryResponse]:
    """List historical alignment analyses belonging to the authenticated user."""
    rows = (
        db.query(MatchResult)
        .join(Resume, MatchResult.resume_id == Resume.id)
        .join(JobDescription, MatchResult.job_id == JobDescription.id)
        .options(joinedload(MatchResult.resume), joinedload(MatchResult.job))
        .filter(Resume.user_id == current_user.id)
        .order_by(MatchResult.created_at.desc())
        .all()
    )
    return [
        MatchSummaryResponse(
            id=m.id,
            resume_id=m.resume_id,
            resume_filename=m.resume.filename,
            job_id=m.job_id,
            job_title=m.job.title,
            job_company=m.job.company,
            semantic_score=m.semantic_score,
            skill_score=m.skill_score,
            project_score=m.project_score,
            experience_score=m.experience_score,
            overall_score=m.overall_score,
            created_at=m.created_at,
        )
        for m in rows
    ]


@router.get("/matches/{match_id}", response_model=MatchResponse)
def get_match(
    match_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MatchResponse:
    """Fetch complete explainable alignment result for one match ID."""
    match = (
        db.query(MatchResult)
        .options(joinedload(MatchResult.resume), joinedload(MatchResult.job))
        .filter(MatchResult.id == match_id)
        .first()
    )
    if match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match result not found.")
    if match.resume.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this match result.")
    return _serialize_match(match)


@router.get("/matches/{match_id}/report/pdf")
def download_match_pdf(
    match_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    """Generate and stream a downloadable PDF alignment report for a match result."""
    match = (
        db.query(MatchResult)
        .options(joinedload(MatchResult.resume), joinedload(MatchResult.job))
        .filter(MatchResult.id == match_id)
        .first()
    )
    if match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match result not found.")
    if match.resume.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this report.")

    serialized = _serialize_match(match)
    pdf_bytes = generate_match_pdf(serialized.model_dump())
    try:
        save_report_copy(match.id, pdf_bytes)
    except Exception:
        pass

    filename = f"alignment_report_match_{match.id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
