# AI Resume Analyzer & Job Matcher

An end-to-end, production-style AI/ML web application that parses resumes (`PDF`, `DOCX`, `TXT`, with scanned PDF OCR fallback), extracts normalized technical skills with sentence-level evidence, analyzes job descriptions into structured JSON, calculates **explainable** semantic alignment scores using **Sentence Transformers (`all-MiniLM-L6-v2`)** and **FAISS**, identifies 4-bucket skill gaps, generates honest learning recommendations, and exports polished **ReportLab PDF reports**.

> **Responsible AI & Limitations Notice:** Alignment scores produced by this application are configurable informational heuristics for personal self-review and learning guidance. They are **not** a probability of getting hired, **not** a scientifically validated measure of candidate quality, and must **not** be used for automated rejection or ranking in employment decisions.

---

## Architecture Overview

```mermaid
flowchart LR
    U[User / Browser] --> FE["Streamlit Dashboard<br/>(Plotly + Glassmorphism CSS)"]
    FE -->|REST + JWT Bearer| API["FastAPI Backend<br/>(Pydantic v2 + Security Middleware)"]
    API --> RP["Resume Parser<br/>(PyMuPDF + python-docx + Tesseract OCR)"]
    API --> SE["Skill Extractor<br/>(Taxonomy + Disambiguation + Evidence)"]
    API --> JA["Job Description Analyzer<br/>(Required / Preferred / Structure)"]
    API --> EE["Embedding & Vector Engine<br/>(Sentence Transformers + FAISS)"]
    API --> ME["Explainable Matching Engine<br/>(Weighted Heuristic + 4-Bucket Gaps)"]
    ME --> RE["Recommendation Engine<br/>(Non-Fabricating Study/Project Tips)"]
    API --> PDF["PDF Report Generator<br/>(ReportLab)"]
    API --> DB[("PostgreSQL / SQLite<br/>SQLAlchemy 2.0 + Alembic")]
```

### Project Directory Structure

```text
ai-resume-analyzer/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app factory, CORS, security headers, exception handlers
│   │   ├── config.py                  # Pydantic Settings driven by environment variables
│   │   ├── database.py                # SQLAlchemy 2.0 engine, SQLite FK pragma, session dependency
│   │   ├── models/entities.py         # Users, Resumes, JobDescriptions, Skills, ResumeSkills, JobSkills, MatchResults
│   │   ├── schemas/schemas.py         # Pydantic v2 request/response schemas
│   │   ├── routes/
│   │   │   ├── auth.py                # /api/auth/register, /login, /me
│   │   │   ├── health.py              # /api/health
│   │   │   ├── resumes.py             # /api/resumes/upload, list, get, delete
│   │   │   ├── jobs.py                # /api/jobs create, list, get, delete
│   │   │   └── matches.py             # /api/match, /match/batch, /match/semantic-search, /matches, PDF export
│   │   ├── services/
│   │   │   ├── resume_parser.py       # PDF/OCR/DOCX/TXT extraction + section NLP
│   │   │   ├── skill_extractor.py     # Context-aware skill normalization & evidence sentences
│   │   │   ├── job_analyzer.py        # Structured JD JSON extractor
│   │   │   ├── embedding_engine.py    # MiniLM Sentence Transformers + FAISS (with local TF-IDF/NumPy fallbacks)
│   │   │   ├── matching_engine.py     # Configurable weighted scoring & 4-bucket gap analysis
│   │   │   ├── recommendation_engine.py # Honest study topics, projects & portfolio guidance
│   │   │   └── report_generator.py    # ReportLab PDF generator
│   │   └── utils/
│   │       ├── security.py            # bcrypt hashing & JWT auth
│   │       ├── file_validator.py      # Extension, size, filename & magic-bytes validation
│   │       ├── skill_taxonomy.py      # Canonical skill taxonomy, aliases, disambiguation & related-skill graph
│   │       └── text_utils.py          # Unicode cleanup, deduplication, spaCy/regex sentence splitting
│   └── requirements.txt
├── frontend/
│   ├── dashboard.py                   # 8-section dark futuristic Streamlit dashboard
│   ├── components/
│   │   ├── api_client.py              # REST client with JWT support
│   │   ├── charts.py                  # Dark-themed Plotly charts
│   │   └── styles.py                  # Glassmorphism HTML/CSS render helpers
│   └── assets/custom.css
├── database/
│   ├── alembic.ini
│   ├── env.py
│   ├── schema.sql                     # Normalized PostgreSQL DDL reference
│   └── versions/0001_initial_schema.py
├── tests/
│   ├── conftest.py
│   ├── samples/                       # Synthetic ML & backend resumes and JDs
│   ├── test_resume_parser.py
│   ├── test_skill_extractor.py
│   ├── test_job_analyzer.py
│   ├── test_embedding_and_matching.py
│   ├── test_database.py
│   └── test_api.py
├── docker/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
├── docker-compose.yml
├── render.yaml
├── .env.example
└── requirements.txt
```

---

## Key Features & Design Decisions

1. **Multi-Format Resume Parsing (`resume_parser.py`)**
   - `PyMuPDF` for native PDFs with automatic low-text-density detection triggering `Tesseract OCR` (`pytesseract` + `Pillow`) for scanned documents.
   - `python-docx` extracts both paragraphs and layout tables.
   - Separate functions for `extract_resume_text()`, `clean_resume_text()`, `extract_contact_information()`, `extract_education()`, `extract_experience()`, `extract_projects()`, and `extract_certifications()`.
2. **Context-Aware Skill Extraction (`skill_extractor.py`)**
   - Normalizes aliases (`NodeJS` → `Node.js`, `sklearn` → `Scikit-learn`, `k8s` → `Kubernetes`, `postgres` → `PostgreSQL`).
   - Prevents false positives on ambiguous words (`"go to"`, `"express ideas"`, `"rest of"`, `"vitamin C"`).
   - Retains the supporting sentence and confidence score for every extracted skill.
3. **Explainable Semantic Matching (`embedding_engine.py`, `matching_engine.py`)**
   - Primary embedding backend: `sentence-transformers/all-MiniLM-L6-v2` with L2-normalized cosine similarity.
   - Vector search: `FAISS` (`IndexFlatIP`) for fast reusable semantic retrieval across saved job descriptions.
   - Offline/lightweight local fallback: deterministic `TfidfVectorizer` + NumPy inner-product search when heavy ML libraries are unavailable.
   - Configurable weights (default: Semantic `35%`, Skill Coverage `40%`, Project Evidence `15%`, Experience Evidence `10%`).
4. **4-Bucket Skill Gap Analysis & Honest Recommendations**
   - Categorizes into **Matching Skills**, **Required Skills Not Detected**, **Preferred Skills Not Detected**, and **Related Skills to Verify** (e.g., job asks for `TensorFlow`, resume shows `PyTorch`).
   - Suggests study topics, practical projects, and portfolio improvements without ever advising the user to claim unverified experience.
5. **Security & Privacy Safeguards**
   - `bcrypt` password hashing + HS256 JWT tokens + strict per-user document ownership (`403 Forbidden` on cross-user access).
   - Upload validation verifies extension whitelist, size limit, sanitized filename, and binary magic bytes (`%PDF-`, ZIP OOXML `word/document.xml`, non-binary text).
   - Raw resume text is never written to logs.
   - Cascade deletion (`DELETE /api/resumes/{id}`) permanently removes the resume, extracted skills, and match history.

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service health, DB check, active ML/OCR/vector backends |
| `POST` | `/api/auth/register` | Register a user account (bcrypt + JWT) |
| `POST` | `/api/auth/login` | Authenticate and obtain JWT Bearer token |
| `GET` | `/api/auth/me` | Current user profile |
| `POST` | `/api/resumes/upload` | Validate, parse, extract skills, store resume |
| `GET` | `/api/resumes` | List current user's resumes |
| `GET` | `/api/resumes/{resume_id}` | Full parsed sections, skills & evidence |
| `DELETE` | `/api/resumes/{resume_id}` | Permanently delete resume & cascaded data |
| `POST` | `/api/jobs` | Analyze and store a job description |
| `GET` | `/api/jobs` | List saved job descriptions |
| `GET` | `/api/jobs/{job_id}` | Structured JSON analysis for one job |
| `DELETE` | `/api/jobs/{job_id}` | Delete a saved job description |
| `POST` | `/api/match` | Run explainable match with configurable weights |
| `POST` | `/api/match/batch` | Compare one resume against multiple JDs |
| `GET` | `/api/match/semantic-search/{resume_id}` | FAISS semantic ranking of saved JDs |
| `GET` | `/api/matches` | Match history for current user |
| `GET` | `/api/matches/{match_id}` | Full explainable match breakdown |
| `GET` | `/api/matches/{match_id}/report/pdf` | Download ReportLab PDF alignment report |

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

---

## Local Setup & Installation

### 1. Clone & Create Virtual Environment (Python 3.11+)

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

*(Optional for scanned PDF OCR)*: install the Tesseract binary on your OS (`apt install tesseract-ocr`, `brew install tesseract`, or the Windows UB-Mannheim installer) and ensure `tesseract` is on `PATH`.

### 2. Configure Environment Variables

```bash
cp .env.example .env
# Generate a strong secret key and place it in SECRET_KEY inside .env:
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

By default `.env.example` uses SQLite (`sqlite:///./database/resume_analyzer.db`) for zero-friction local development. To use PostgreSQL, update `DATABASE_URL` and run migrations:

```bash
alembic -c database/alembic.ini upgrade head
```

### 3. Start the Backend (FastAPI)

```bash
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

### 4. Start the Frontend (Streamlit)

Open a second terminal with the same virtual environment activated:

```bash
streamlit run frontend/dashboard.py
```

Open `http://localhost:8501`, register an account in the sidebar, upload a resume, save job descriptions, and run explainable matches!

### 5. Run the Test Suite

```bash
pytest
```

---

## Deployment

### Docker Compose (PostgreSQL + FastAPI + Streamlit)

```bash
cp .env.example .env
# Set a strong POSTGRES_PASSWORD and SECRET_KEY in .env
docker compose up --build -d
```

- Frontend Dashboard: `http://localhost:8501`
- Backend API & Swagger Docs: `http://localhost:8000/docs`
- PostgreSQL: `localhost:5432`

### Render / Railway + Streamlit Cloud

1. **Backend (Render)**: Deploy using the included `render.yaml` Blueprint (provisions managed PostgreSQL + Docker FastAPI service). Set `CORS_ORIGINS` to your Streamlit Cloud URL.
2. **Frontend (Streamlit Cloud)**: Connect your repo, set main file path to `frontend/dashboard.py`, and configure secret/env var `BACKEND_API_URL=https://your-api.onrender.com`.

---

## Limitations & Future Improvements

- **Lexicon + Heuristic Parsing**: While context-aware disambiguation handles common false positives, unusual visual resume layouts (multi-column graphics, heavily stylized fonts) may require layout-aware PDF parsers or fine-tuned NER models.
- **Scoring Calibration**: Default weights (`0.35 / 0.40 / 0.15 / 0.10`) are transparent engineering heuristics rather than empirically trained predictors.
- **Future Enhancements**:
  - Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`) alongside bi-encoder retrieval.
  - Persistent per-user FAISS index syncing on job insert/delete.
  - Optional encrypted-at-rest object storage for original documents and automated retention cron cleanup.
  - Async task queue (Celery + Redis) for batch OCR and large resume collections.
  - Fine-tuned skill extraction NER model trained on anonymized technical resumes.
