"""Unit tests for context-aware skill extraction, normalization, and evidence retention."""

from backend.app.services.skill_extractor import SkillExtractor


def test_synonym_normalization_and_evidence(sample_backend_resume_text):
    extractor = SkillExtractor()
    skills = extractor.extract_skills(sample_backend_resume_text)
    by_name = {s["skill_name"]: s for s in skills}

    # NodeJS normalized to Node.js
    assert "Node.js" in by_name
    assert by_name["Node.js"]["category"] == "Web Development"
    assert len(by_name["Node.js"]["evidence_text"]) > 5

    assert "PostgreSQL" in by_name
    assert "Kubernetes" in by_name
    assert "Docker" in by_name
    assert "FastAPI" in by_name


def test_false_positive_prevention():
    extractor = SkillExtractor()
    prose = (
        "I love to go to conferences, express ideas clearly to stakeholders, "
        "and manage the rest of the team schedule. I also drink vitamin C."
    )
    names = {s["skill_name"] for s in extractor.extract_skills(prose)}
    assert "Go" not in names
    assert "C" not in names
    assert "Express.js" not in names
    assert "REST APIs" not in names


def test_ambiguous_go_detected_when_technical():
    extractor = SkillExtractor()
    tech_text = "Technical Skills: Python, Go, SQL, Docker. Built backend microservices using Go and gRPC."
    names = {s["skill_name"] for s in extractor.extract_skills(tech_text)}
    assert "Go" in names
    assert "Python" in names
    assert "Docker" in names


def test_category_grouping(sample_ml_resume_text):
    extractor = SkillExtractor()
    skills = extractor.extract_skills(sample_ml_resume_text)
    grouped = extractor.group_by_category(skills)

    assert "Programming" in grouped
    assert "AI & Machine Learning" in grouped
    assert "Python" in grouped["Programming"]
    assert "Sentence Transformers" in grouped["AI & Machine Learning"]
    assert "FAISS" in grouped["Databases"]
