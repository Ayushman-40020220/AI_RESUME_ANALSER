"""Pydantic v2 request and response schemas for input validation and OpenAPI docs."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


# ---------------------------------------------------------------------------
# Auth & User Schemas
# ---------------------------------------------------------------------------
class UserRegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserResponse


# ---------------------------------------------------------------------------
# Health Schema
# ---------------------------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database: str
    embedding_backend: str
    vector_index_backend: str
    ocr_available: bool
    spacy_available: bool
    auth_enabled: bool
    data_retention_days: int
    timestamp: datetime


# ---------------------------------------------------------------------------
# Resume Schemas
# ---------------------------------------------------------------------------
class ResumeSkillItem(BaseModel):
    skill_name: str
    category: str
    evidence_text: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ResumeSummaryResponse(BaseModel):
    id: int
    user_id: int
    filename: str
    extraction_method: str
    skill_count: int
    upload_date: datetime


class ResumeResponse(BaseModel):
    id: int
    user_id: int
    filename: str
    extraction_method: str
    extracted_text: str
    contact_information: Dict[str, Any] = Field(default_factory=dict)
    sections: Dict[str, Any] = Field(default_factory=dict)
    skills: List[ResumeSkillItem] = Field(default_factory=list)
    skills_by_category: Dict[str, List[str]] = Field(default_factory=dict)
    upload_date: datetime
    privacy_notice: str = (
        "Resume data is stored solely for your personal analysis and can be permanently deleted at any time."
    )


# ---------------------------------------------------------------------------
# Job Description Schemas
# ---------------------------------------------------------------------------
class JobSkillItem(BaseModel):
    skill_name: str
    category: str
    importance: str = Field(pattern="^(required|preferred)$")
    evidence_text: str = ""


class JobCreateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=200)
    company: str = Field(default="", max_length=200)
    description: str = Field(..., min_length=20, max_length=50000)


class JobSummaryResponse(BaseModel):
    id: int
    title: str
    company: str
    required_skill_count: int
    preferred_skill_count: int
    created_at: datetime


class JobResponse(BaseModel):
    id: int
    user_id: int
    title: str
    company: str
    description: str
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    skills: List[JobSkillItem] = Field(default_factory=list)
    created_at: datetime


# ---------------------------------------------------------------------------
# Matching & Scoring Schemas
# ---------------------------------------------------------------------------
class ScoringWeights(BaseModel):
    semantic: float = Field(default=0.35, ge=0.0, le=1.0)
    skills: float = Field(default=0.40, ge=0.0, le=1.0)
    projects: float = Field(default=0.15, ge=0.0, le=1.0)
    experience: float = Field(default=0.10, ge=0.0, le=1.0)

    @field_validator("experience")
    @classmethod
    def check_nonzero_total(cls, value: float, info) -> float:
        total = (
            info.data.get("semantic", 0.0)
            + info.data.get("skills", 0.0)
            + info.data.get("projects", 0.0)
            + value
        )
        if total <= 0:
            raise ValueError("At least one scoring weight must be greater than 0.")
        return value


class MatchCreateRequest(BaseModel):
    resume_id: int = Field(..., gt=0)
    job_id: int = Field(..., gt=0)
    weights: Optional[ScoringWeights] = None


class BatchMatchRequest(BaseModel):
    resume_id: int = Field(..., gt=0)
    job_ids: List[int] = Field(..., min_length=1, max_length=20)
    weights: Optional[ScoringWeights] = None


class MatchSummaryResponse(BaseModel):
    id: int
    resume_id: int
    resume_filename: str
    job_id: int
    job_title: str
    job_company: str
    semantic_score: float
    skill_score: float
    project_score: float
    experience_score: float
    overall_score: float
    created_at: datetime


class MatchResponse(BaseModel):
    id: int
    resume_id: int
    resume_filename: str
    job_id: int
    job_title: str
    job_company: str
    semantic_score: float
    skill_score: float
    project_score: float
    experience_score: float
    overall_score: float
    explanation: Dict[str, Any]
    created_at: datetime


class BatchMatchResponse(BaseModel):
    resume_id: int
    resume_filename: str
    results: List[MatchResponse]
