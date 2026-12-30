"""Database schema, foreign key, uniqueness, and cascade deletion tests."""

import pytest
from sqlalchemy.exc import IntegrityError

from backend.app.models.entities import (
    JobDescription,
    JobSkill,
    MatchResult,
    Resume,
    ResumeSkill,
    Skill,
    User,
)
from backend.app.utils.security import hash_password, verify_password


def test_user_password_hashing_and_unique_email(db_session):
    pw_hash = hash_password("MySecretPass!99")
    assert pw_hash != "MySecretPass!99"
    assert verify_password("MySecretPass!99", pw_hash)
    assert not verify_password("WrongPassword", pw_hash)

    u1 = User(name="Alice", email="unique@example.com", password_hash=pw_hash)
    db_session.add(u1)
    db_session.commit()

    u2 = User(name="Alice Clone", email="unique@example.com", password_hash=pw_hash)
    db_session.add(u2)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_cascade_delete_resume_removes_skills_and_matches(db_session):
    user = User(name="Owner", email="owner@example.com", password_hash=hash_password("Pass12345!"))
    db_session.add(user)
    db_session.flush()

    resume = Resume(user_id=user.id, filename="r.txt", extracted_text="Python FastAPI developer", parsed_metadata="{}")
    job = JobDescription(user_id=user.id, title="Backend Dev", company="Acme", description="Python FastAPI", structured_data="{}")
    skill = Skill(skill_name="Python", category="Programming")
    db_session.add_all([resume, job, skill])
    db_session.flush()

    db_session.add(ResumeSkill(resume_id=resume.id, skill_id=skill.id, evidence_text="Python FastAPI"))
    db_session.add(JobSkill(job_id=job.id, skill_id=skill.id, importance="required"))
    db_session.add(
        MatchResult(
            resume_id=resume.id,
            job_id=job.id,
            semantic_score=80.0,
            skill_score=100.0,
            project_score=70.0,
            experience_score=60.0,
            overall_score=82.5,
            explanation="{}",
        )
    )
    db_session.commit()

    db_session.delete(resume)
    db_session.commit()

    assert db_session.query(ResumeSkill).count() == 0
    assert db_session.query(MatchResult).count() == 0
    # Job and Skill catalog must remain intact
    assert db_session.query(JobDescription).count() == 1
    assert db_session.query(Skill).count() == 1
