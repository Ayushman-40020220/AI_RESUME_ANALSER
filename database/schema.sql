-- Normalized PostgreSQL DDL reference for AI Resume Analyzer & Job Matcher

CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_users_email ON users (email);

CREATE TABLE IF NOT EXISTS resumes (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename VARCHAR(255) NOT NULL,
    extraction_method VARCHAR(64) NOT NULL DEFAULT 'text',
    extracted_text TEXT NOT NULL,
    parsed_metadata TEXT NOT NULL DEFAULT '{}',
    upload_date TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_resumes_user_id ON resumes (user_id);
CREATE INDEX IF NOT EXISTS ix_resumes_user_upload_date ON resumes (user_id, upload_date);

CREATE TABLE IF NOT EXISTS job_descriptions (
    id SERIAL PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    title VARCHAR(200) NOT NULL,
    company VARCHAR(200) NOT NULL DEFAULT '',
    description TEXT NOT NULL,
    structured_data TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_job_descriptions_user_id ON job_descriptions (user_id);
CREATE INDEX IF NOT EXISTS ix_job_descriptions_title ON job_descriptions (title);
CREATE INDEX IF NOT EXISTS ix_jobs_user_created_at ON job_descriptions (user_id, created_at);

CREATE TABLE IF NOT EXISTS skills (
    id SERIAL PRIMARY KEY,
    skill_name VARCHAR(120) NOT NULL UNIQUE,
    category VARCHAR(80) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_skills_category ON skills (category);

CREATE TABLE IF NOT EXISTS resume_skills (
    id SERIAL PRIMARY KEY,
    resume_id INTEGER NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
    skill_id INTEGER NOT NULL REFERENCES skills(id) ON DELETE CASCADE,
    evidence_text TEXT NOT NULL DEFAULT '',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    CONSTRAINT uq_resume_skill UNIQUE (resume_id, skill_id)
);
CREATE INDEX IF NOT EXISTS ix_resume_skills_resume_id ON resume_skills (resume_id);

CREATE TABLE IF NOT EXISTS job_skills (
    id SERIAL PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES job_descriptions(id) ON DELETE CASCADE,
    skill_id INTEGER NOT NULL REFERENCES skills(id) ON DELETE CASCADE,
    importance VARCHAR(32) NOT NULL DEFAULT 'required',
    evidence_text TEXT NOT NULL DEFAULT '',
    CONSTRAINT uq_job_skill UNIQUE (job_id, skill_id)
);
CREATE INDEX IF NOT EXISTS ix_job_skills_job_id ON job_skills (job_id);

CREATE TABLE IF NOT EXISTS match_results (
    id SERIAL PRIMARY KEY,
    resume_id INTEGER NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
    job_id INTEGER NOT NULL REFERENCES job_descriptions(id) ON DELETE CASCADE,
    semantic_score DOUBLE PRECISION NOT NULL,
    skill_score DOUBLE PRECISION NOT NULL,
    project_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    experience_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    overall_score DOUBLE PRECISION NOT NULL,
    explanation TEXT NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS ix_match_results_resume_job ON match_results (resume_id, job_id);
CREATE INDEX IF NOT EXISTS ix_match_results_created_at ON match_results (created_at);
