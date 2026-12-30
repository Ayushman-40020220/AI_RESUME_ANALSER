"""Application configuration powered by environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Centralized runtime settings with safe defaults for local development."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "AI Resume Analyzer & Job Matcher"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/api"

    # Security & auth
    secret_key: str = Field(
        default="dev-only-insecure-secret-change-in-production-min-32-chars",
        min_length=16,
    )
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 120
    auth_enabled: bool = True

    # Database
    database_url: str = f"sqlite:///{(BASE_DIR / 'database' / 'resume_analyzer.db').as_posix()}"

    # Uploads & privacy
    max_upload_size_mb: int = 10
    allowed_extensions: str = ".pdf,.docx,.txt"
    data_retention_days: int = 90
    allow_external_ai: bool = False

    # AI / ML
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_backend: str = "auto"  # auto | sentence-transformers | tfidf
    faiss_index_dir: str = str(BASE_DIR / "ml_models" / "faiss_index")
    reports_dir: str = str(BASE_DIR / "reports")
    enable_ocr: bool = True

    # Default scoring weights
    weight_semantic: float = 0.35
    weight_skills: float = 0.40
    weight_projects: float = 0.15
    weight_experience: float = 0.10

    # CORS
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    @field_validator("max_upload_size_mb")
    @classmethod
    def validate_upload_size(cls, value: int) -> int:
        if value <= 0 or value > 50:
            raise ValueError("MAX_UPLOAD_SIZE_MB must be between 1 and 50.")
        return value

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [ext.strip().lower() for ext in self.allowed_extensions.split(",") if ext.strip()]

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        Path(self.faiss_index_dir).mkdir(parents=True, exist_ok=True)
        Path(self.reports_dir).mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "database").mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
