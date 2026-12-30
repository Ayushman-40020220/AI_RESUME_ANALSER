"""Health and runtime capability endpoint."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.app.database import get_db
from backend.app.schemas.schemas import HealthResponse
from backend.app.services.embedding_engine import VectorSearchIndex, get_embedding_engine
from backend.app.services.resume_parser import is_ocr_available
from backend.app.utils.text_utils import is_spacy_available


router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Report service health, database status, and active AI/NLP backends."""
    settings = get_settings()
    db_status = "healthy"
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_status = "unhealthy"

    embedding_engine = get_embedding_engine()
    vector_index = VectorSearchIndex()

    return HealthResponse(
        status="ok" if db_status == "healthy" else "degraded",
        app_name=settings.app_name,
        environment=settings.app_env,
        database=db_status,
        embedding_backend=embedding_engine.active_backend,
        vector_index_backend=vector_index.backend,
        ocr_available=is_ocr_available(),
        spacy_available=is_spacy_available(),
        auth_enabled=settings.auth_enabled,
        data_retention_days=settings.data_retention_days,
        timestamp=datetime.now(timezone.utc),
    )
