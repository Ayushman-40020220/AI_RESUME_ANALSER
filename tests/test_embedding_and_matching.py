"""Unit tests for embeddings, vector search index, matching engine, and recommendations."""

import numpy as np

from backend.app.services.embedding_engine import (
    EmbeddingEngine,
    VectorSearchIndex,
    cosine_similarity,
)
from backend.app.services.job_analyzer import analyze_job_description
from backend.app.services.matching_engine import compute_match
from backend.app.services.resume_parser import parse_resume
from backend.app.services.skill_extractor import SkillExtractor


def test_embedding_similarity_prefers_aligned_role(sample_ml_resume_text, sample_ml_jd_text, sample_backend_jd_text):
    engine = EmbeddingEngine(backend="tfidf")
    sim_ml, backend = engine.compute_similarity(sample_ml_resume_text, sample_ml_jd_text)
    sim_be, _ = engine.compute_similarity(sample_ml_resume_text, sample_backend_jd_text)

    assert backend == "tfidf-local"
    assert 0.0 <= sim_ml <= 1.0
    assert sim_ml > sim_be


def test_vector_search_index_ranking():
    index = VectorSearchIndex()
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
        ],
        dtype=np.float32,
    )
    meta = [{"id": 1}, {"id": 2}, {"id": 3}]
    index.build(vectors, meta)
    hits = index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)

    assert len(hits) == 2
    assert hits[0]["metadata"]["id"] == 1
    assert hits[1]["metadata"]["id"] == 3
    assert cosine_similarity(vectors[0], vectors[0]) > 0.99


def test_explainable_matching_and_skill_gaps(sample_ml_resume_text, sample_ml_jd_text):
    parsed = parse_resume(sample_ml_resume_text.encode("utf-8"), "ml_resume.txt")
    extractor = SkillExtractor()
    resume_skills = extractor.extract_skills(parsed["extracted_text"])
    jd = analyze_job_description(sample_ml_jd_text)

    result = compute_match(
        resume_text=parsed["extracted_text"],
        resume_sections=parsed["sections"],
        resume_skills=resume_skills,
        job_text=sample_ml_jd_text,
        job_title=jd["job_title"],
        job_skills=jd["all_skills"],
        job_structured=jd,
        weights={"semantic": 0.30, "skills": 0.45, "projects": 0.15, "experience": 0.10},
    )

    assert 0.0 <= result["overall_score"] <= 100.0
    exp = result["explanation"]
    assert abs(sum(exp["weights"].values()) - 1.0) < 0.01
    assert "NOT a probability of getting hired" in exp["disclaimer"]

    matched_names = {m["skill_name"] for m in exp["matching_skills"]}
    missing_pref_names = {m["skill_name"] for m in exp["missing_preferred_skills"]}
    assert "Python" in matched_names
    assert "FAISS" in matched_names
    assert "Kubernetes" in missing_pref_names or "MLflow" in missing_pref_names

    # Ensure TensorFlow (missing required alternative) surfaces PyTorch as related skill to verify
    related_targets = {r["target_skill"] for r in exp["related_skills_to_verify"]}
    if "TensorFlow" in {m["skill_name"] for m in exp["missing_required_skills"]}:
        assert "TensorFlow" in related_targets

    recs = exp["recommendations"]
    assert "integrity_note" in recs
    assert len(recs["portfolio_improvements"]) >= 1
