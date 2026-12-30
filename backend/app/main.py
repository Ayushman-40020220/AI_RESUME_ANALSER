"""FastAPI application entrypoint for AI Resume Analyzer & Job Matcher."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import get_settings
from backend.app.database import init_db
from backend.app.routes import auth, health, jobs, matches, resumes


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database tables and runtime directories on startup."""
    settings = get_settings()
    settings.ensure_directories()
    init_db()
    logger.info("Initialized %s in '%s' mode.", settings.app_name, settings.app_env)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Explainable AI Resume Analyzer & Job Matcher REST API. "
            "Supports PDF/DOCX/TXT parsing (with OCR fallback), context-aware NLP skill extraction, "
            "structured job-description analysis, semantic similarity via Sentence Transformers & FAISS, "
            "skill gap recommendations, and ReportLab PDF export.\n\n"
            "**Responsible AI Notice:** Alignment scores are configurable informational heuristics "
            "for self-review, not hiring probabilities or automated rejection tools."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled exception on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred. Please check server logs."},
        )

    prefix = settings.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(auth.router, prefix=prefix)
    app.include_router(resumes.router, prefix=prefix)
    app.include_router(jobs.router, prefix=prefix)
    app.include_router(matches.router, prefix=prefix)

    @app.get("/", tags=["Root"])
    def root() -> dict:
        return {
            "service": settings.app_name,
            "version": "1.0.0",
            "docs": "/docs",
            "health": f"{prefix}/health",
        }

    return app


app = create_app()
