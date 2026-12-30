"""Initial normalized schema for AI Resume Analyzer & Job Matcher.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-30
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op


revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("name", sa.String(length=120), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_id", "users", ["id"])
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "skills",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("skill_name", sa.String(length=120), nullable=False),
        sa.Column("category", sa.String(length=80), nullable=False),
    )
    op.create_index("ix_skills_id", "skills", ["id"])
    op.create_index("ix_skills_skill_name", "skills", ["skill_name"], unique=True)
    op.create_index("ix_skills_category", "skills", ["category"])

    op.create_table(
        "resumes",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("extraction_method", sa.String(length=64), nullable=False, server_default="text"),
        sa.Column("extracted_text", sa.Text(), nullable=False),
        sa.Column("parsed_metadata", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("upload_date", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_resumes_id", "resumes", ["id"])
    op.create_index("ix_resumes_user_id", "resumes", ["user_id"])
    op.create_index("ix_resumes_user_upload_date", "resumes", ["user_id", "upload_date"])

    op.create_table(
        "job_descriptions",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("company", sa.String(length=200), nullable=False, server_default=""),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("structured_data", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_job_descriptions_id", "job_descriptions", ["id"])
    op.create_index("ix_job_descriptions_user_id", "job_descriptions", ["user_id"])
    op.create_index("ix_job_descriptions_title", "job_descriptions", ["title"])
    op.create_index("ix_jobs_user_created_at", "job_descriptions", ["user_id", "created_at"])

    op.create_table(
        "resume_skills",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("resume_id", sa.Integer(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("skill_id", sa.Integer(), sa.ForeignKey("skills.id", ondelete="CASCADE"), nullable=False),
        sa.Column("evidence_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.UniqueConstraint("resume_id", "skill_id", name="uq_resume_skill"),
    )
    op.create_index("ix_resume_skills_resume_id", "resume_skills", ["resume_id"])

    op.create_table(
        "job_skills",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("job_descriptions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("skill_id", sa.Integer(), sa.ForeignKey("skills.id", ondelete="CASCADE"), nullable=False),
        sa.Column("importance", sa.String(length=32), nullable=False, server_default="required"),
        sa.Column("evidence_text", sa.Text(), nullable=False, server_default=""),
        sa.UniqueConstraint("job_id", "skill_id", name="uq_job_skill"),
    )
    op.create_index("ix_job_skills_job_id", "job_skills", ["job_id"])

    op.create_table(
        "match_results",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("resume_id", sa.Integer(), sa.ForeignKey("resumes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("job_id", sa.Integer(), sa.ForeignKey("job_descriptions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("semantic_score", sa.Float(), nullable=False),
        sa.Column("skill_score", sa.Float(), nullable=False),
        sa.Column("project_score", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("experience_score", sa.Float(), nullable=False, server_default="0.0"),
        sa.Column("overall_score", sa.Float(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_match_results_resume_job", "match_results", ["resume_id", "job_id"])
    op.create_index("ix_match_results_created_at", "match_results", ["created_at"])


def downgrade() -> None:
    op.drop_table("match_results")
    op.drop_table("job_skills")
    op.drop_table("resume_skills")
    op.drop_table("job_descriptions")
    op.drop_table("resumes")
    op.drop_table("skills")
    op.drop_table("users")
