"""Unit tests for the structured job description analyzer."""

from backend.app.services.job_analyzer import analyze_job_description


def test_ml_job_description_structured_extraction(sample_ml_jd_text):
    result = analyze_job_description(sample_ml_jd_text)

    assert result["job_title"] == "Machine Learning Engineer"
    assert result["company"] == "QuantumNLP Labs"

    req_names = {s["skill_name"] for s in result["required_skills"]}
    pref_names = {s["skill_name"] for s in result["preferred_skills"]}

    assert "Python" in req_names
    assert "FastAPI" in req_names
    assert "PostgreSQL" in req_names
    assert "FAISS" in req_names
    assert "Kubernetes" in pref_names
    assert "AWS" in pref_names
    assert "Redis" in pref_names

    assert result["experience_requirements"]["min_years"] == 0
    assert len(result["responsibilities"]) >= 3
    assert len(result["education_requirements"]) >= 1
    assert "Python" in result["technical_keywords"]


def test_backend_job_description_respects_override_title(sample_backend_jd_text):
    result = analyze_job_description(
        sample_backend_jd_text,
        title="Platform Backend Engineer",
        company="Override Corp",
    )
    assert result["job_title"] == "Platform Backend Engineer"
    assert result["company"] == "Override Corp"
    assert result["experience_requirements"]["min_years"] == 3
