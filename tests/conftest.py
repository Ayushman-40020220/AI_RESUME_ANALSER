"""Shared pytest fixtures using an isolated temporary SQLite database."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

# Configure deterministic local test environment before importing app modules
os.environ["EMBEDDING_BACKEND"] = "tfidf"
os.environ["AUTH_ENABLED"] = "true"
os.environ["SECRET_KEY"] = "test-secret-key-for-automated-pytest-suite-123456"

from backend.app.database import Base, get_db  # noqa: E402
from backend.app.main import create_app  # noqa: E402


SAMPLES_DIR = Path(__file__).parent / "samples"


@pytest.fixture()
def sample_ml_resume_text() -> str:
    return (SAMPLES_DIR / "sample_resume_ml.txt").read_text(encoding="utf-8")


@pytest.fixture()
def sample_backend_resume_text() -> str:
    return (SAMPLES_DIR / "sample_resume_backend.txt").read_text(encoding="utf-8")


@pytest.fixture()
def sample_ml_jd_text() -> str:
    return (SAMPLES_DIR / "sample_jd_ml_engineer.txt").read_text(encoding="utf-8")


@pytest.fixture()
def sample_backend_jd_text() -> str:
    return (SAMPLES_DIR / "sample_jd_backend_dev.txt").read_text(encoding="utf-8")


@pytest.fixture()
def db_session(tmp_path):
    """Provide an isolated SQLite session with foreign keys enabled."""
    db_file = tmp_path / "test_resume_analyzer.db"
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _fk_pragma(dbapi_connection, _):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def client(db_session):
    """FastAPI TestClient wired to the isolated temporary database."""
    app = create_app()

    def _override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def auth_headers(client):
    """Register a primary test user and return Bearer auth headers."""
    resp = client.post(
        "/api/auth/register",
        json={
            "name": "Alice Tester",
            "email": "alice@example.com",
            "password": "StrongPassword123!",
        },
    )
    assert resp.status_code == 201
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def second_user_headers(client):
    """Register a second user to verify authorization isolation."""
    resp = client.post(
        "/api/auth/register",
        json={
            "name": "Bob Other",
            "email": "bob@example.com",
            "password": "OtherPassword456!",
        },
    )
    assert resp.status_code == 201
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
