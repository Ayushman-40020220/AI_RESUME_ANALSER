"""Explainable matching engine combining semantic similarity, skills, projects, and experience."""

import re
from typing import Dict, List, Optional, Tuple

from backend.app.config import get_settings
from backend.app.services.embedding_engine import get_embedding_engine
from backend.app.services.recommendation_engine import generate_recommendations
from backend.app.utils.skill_taxonomy import RELATED_SKILLS


METHODOLOGY_DISCLAIMER = (
    "This alignment score is a configurable informational heuristic designed for self-review and portfolio feedback. "
    "It is NOT a probability of getting hired, NOT a scientifically validated measure of candidate quality, "
    "and must NOT be used to automatically reject or rank candidates in hiring decisions."
)


def normalize_weights(weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """Normalize scoring weights so they sum cleanly to 1.0."""
    settings = get_settings()
    raw = {
        "semantic": float(settings.weight_semantic),
        "skills": float(settings.weight_skills),
        "projects": float(settings.weight_projects),
        "experience": float(settings.weight_experience),
    }
    if weights:
        for key in raw:
            if key in weights and weights[key] is not None:
                raw[key] = max(0.0, float(weights[key]))

    total = sum(raw.values())
    if total <= 0:
        return {"semantic": 0.35, "skills": 0.40, "projects": 0.15, "experience": 0.10}
    return {k: round(v / total, 4) for k, v in raw.items()}


def _analyze_skill_gaps(
    resume_skills: List[Dict[str, object]],
    job_skills: List[Dict[str, object]],
) -> Dict[str, object]:
    """Categorize skills into 4 transparent buckets required for skill gap analysis."""
    resume_map = {str(s["skill_name"]): s for s in resume_skills}
    resume_names = set(resume_map.keys())

    required_job = [s for s in job_skills if str(s.get("importance", "required")) == "required"]
    preferred_job = [s for s in job_skills if str(s.get("importance", "required")) == "preferred"]

    matching_skills: List[Dict[str, object]] = []
    missing_required: List[Dict[str, object]] = []
    missing_preferred: List[Dict[str, object]] = []
    related_to_verify: List[Dict[str, object]] = []

    req_matched = 0
    pref_matched = 0

    for js in required_job:
        name = str(js["skill_name"])
        if name in resume_map:
            req_matched += 1
            rs = resume_map[name]
            matching_skills.append(
                {
                    "skill_name": name,
                    "category": js.get("category", rs.get("category", "General")),
                    "importance": "required",
                    "resume_evidence": rs.get("evidence_text", ""),
                    "job_evidence": js.get("evidence_text", ""),
                    "confidence": rs.get("confidence", 1.0),
                }
            )
        else:
            missing_required.append(
                {
                    "skill_name": name,
                    "category": js.get("category", "General"),
                    "importance": "required",
                    "job_evidence": js.get("evidence_text", ""),
                }
            )
            related_found = sorted(set(RELATED_SKILLS.get(name, [])) & resume_names)
            if related_found:
                related_to_verify.append(
                    {
                        "target_skill": name,
                        "importance": "required",
                        "related_skills_in_resume": related_found,
                        "note": (
                            f"'{name}' was not explicitly detected, but your resume mentions related "
                            f"skill(s): {', '.join(related_found)}. Verify whether you have hands-on "
                            f"experience with '{name}' or plan to learn it."
                        ),
                    }
                )

    for js in preferred_job:
        name = str(js["skill_name"])
        if name in resume_map:
            pref_matched += 1
            rs = resume_map[name]
            matching_skills.append(
                {
                    "skill_name": name,
                    "category": js.get("category", rs.get("category", "General")),
                    "importance": "preferred",
                    "resume_evidence": rs.get("evidence_text", ""),
                    "job_evidence": js.get("evidence_text", ""),
                    "confidence": rs.get("confidence", 1.0),
                }
            )
        else:
            missing_preferred.append(
                {
                    "skill_name": name,
                    "category": js.get("category", "General"),
                    "importance": "preferred",
                    "job_evidence": js.get("evidence_text", ""),
                }
            )
            related_found = sorted(set(RELATED_SKILLS.get(name, [])) & resume_names)
            if related_found:
                related_to_verify.append(
                    {
                        "target_skill": name,
                        "importance": "preferred",
                        "related_skills_in_resume": related_found,
                        "note": (
                            f"Preferred skill '{name}' was not explicitly detected, though related "
                            f"skill(s) appear: {', '.join(related_found)}."
                        ),
                    }
                )

    # Weighted skill coverage score (required skills carry 80% when both lists are non-empty)
    if required_job and preferred_job:
        req_ratio = req_matched / len(required_job)
        pref_ratio = pref_matched / len(preferred_job)
        skill_score = (0.80 * req_ratio + 0.20 * pref_ratio) * 100.0
    elif required_job:
        skill_score = (req_matched / len(required_job)) * 100.0
    elif preferred_job:
        skill_score = (pref_matched / len(preferred_job)) * 100.0
    else:
        skill_score = 0.0

    return {
        "skill_score": round(skill_score, 2),
        "required_matched_count": req_matched,
        "required_total_count": len(required_job),
        "preferred_matched_count": pref_matched,
        "preferred_total_count": len(preferred_job),
        "matching_skills": sorted(matching_skills, key=lambda x: (0 if x["importance"] == "required" else 1, x["skill_name"])),
        "missing_required_skills": sorted(missing_required, key=lambda x: x["skill_name"]),
        "missing_preferred_skills": sorted(missing_preferred, key=lambda x: x["skill_name"]),
        "related_skills_to_verify": related_to_verify,
    }


def _estimate_section_evidence_score(
    section_entries: List[str],
    job_text: str,
    job_skill_names: List[str],
    engine,
) -> Tuple[float, str, List[str]]:
    """Score relevance of a resume section (Projects or Experience) using semantics + skill cues."""
    joined = "\n".join(section_entries).strip()
    if not joined:
        return 0.0, "No dedicated section text detected in resume.", []

    sim, backend = engine.compute_similarity(joined, job_text)
    # Normalize raw cosine similarity gently into [0, 100] (TF-IDF similarities are typically lower)
    if backend == "tfidf-local":
        scaled_sim = min(100.0, sim * 160.0)
    else:
        scaled_sim = min(100.0, max(0.0, sim) * 115.0)

    low_joined = joined.lower()
    evidenced_skills = [
        name for name in job_skill_names
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name.lower())}(?![A-Za-z0-9_+#])", low_joined)
    ]
    skill_density = (len(evidenced_skills) / max(1, len(job_skill_names))) * 100.0 if job_skill_names else 0.0

    score = round(min(100.0, 0.55 * scaled_sim + 0.45 * skill_density), 2)
    note = (
        f"Evaluated {len(section_entries)} entry line(s); found {len(evidenced_skills)} "
        f"job-relevant skill mention(s) with semantic similarity {sim:.3f}."
    )
    return score, note, evidenced_skills[:12]


def _extract_relevant_evidence(
    resume_skills_matched: List[Dict[str, object]],
    projects: List[str],
    experience: List[str],
) -> List[Dict[str, str]]:
    """Compile concise, verifiable evidence quotes directly from the uploaded resume."""
    evidence: List[Dict[str, str]] = []
    seen = set()

    for item in resume_skills_matched:
        quote = str(item.get("resume_evidence", "")).strip()
        if not quote or quote.lower() in seen:
            continue
        seen.add(quote.lower())
        evidence.append(
            {
                "source": f"Skill: {item['skill_name']}",
                "quote": quote,
            }
        )
        if len(evidence) >= 12:
            break

    if len(evidence) < 15:
        for entry in projects[:3]:
            if entry.lower() not in seen:
                seen.add(entry.lower())
                evidence.append({"source": "Projects Section", "quote": entry[:240]})
        for entry in experience[:3]:
            if entry.lower() not in seen:
                seen.add(entry.lower())
                evidence.append({"source": "Experience Section", "quote": entry[:240]})
    return evidence


def compute_match(
    resume_text: str,
    resume_sections: Dict[str, object],
    resume_skills: List[Dict[str, object]],
    job_text: str,
    job_title: str,
    job_skills: List[Dict[str, object]],
    job_structured: Dict[str, object],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """Compute a complete, explainable resume-to-job alignment evaluation."""
    engine = get_embedding_engine()
    norm_weights = normalize_weights(weights)

    # 1. Global semantic similarity
    raw_cos, embedding_backend = engine.compute_similarity(resume_text, job_text)
    if embedding_backend == "tfidf-local":
        semantic_score = round(min(100.0, raw_cos * 165.0), 2)
    else:
        # MiniLM cosine scores for strong domain matches commonly sit around 0.50-0.85
        semantic_score = round(min(100.0, max(0.0, raw_cos) * 115.0), 2)

    # 2. Skill coverage & 4-bucket skill gap analysis
    gap_analysis = _analyze_skill_gaps(resume_skills, job_skills)
    skill_score = float(gap_analysis["skill_score"])

    # 3. Project & Experience evidence scores
    job_skill_names = [str(s["skill_name"]) for s in job_skills]
    project_entries = list(resume_sections.get("projects", []) or [])
    experience_entries = list(resume_sections.get("experience", []) or [])

    project_score, project_note, project_skills = _estimate_section_evidence_score(
        project_entries, job_text, job_skill_names, engine
    )
    experience_score, experience_note, experience_skills = _estimate_section_evidence_score(
        experience_entries, job_text, job_skill_names, engine
    )

    # 4. Transparent weighted combination
    contributions = {
        "semantic": round(semantic_score * norm_weights["semantic"], 2),
        "skills": round(skill_score * norm_weights["skills"], 2),
        "projects": round(project_score * norm_weights["projects"], 2),
        "experience": round(experience_score * norm_weights["experience"], 2),
    }
    overall_score = round(min(100.0, sum(contributions.values())), 2)

    # 5. Evidence quotes & honest improvement recommendations
    relevant_evidence = _extract_relevant_evidence(
        gap_analysis["matching_skills"], project_entries, experience_entries
    )
    recommendations = generate_recommendations(
        job_title=job_title,
        matching_skills=gap_analysis["matching_skills"],
        missing_required=gap_analysis["missing_required_skills"],
        missing_preferred=gap_analysis["missing_preferred_skills"],
        related_skills=gap_analysis["related_skills_to_verify"],
        resume_sections=resume_sections,
        job_structured=job_structured,
    )

    explanation = {
        "overall_score": overall_score,
        "component_scores": {
            "semantic_score": semantic_score,
            "skill_score": skill_score,
            "project_score": project_score,
            "experience_score": experience_score,
        },
        "raw_cosine_similarity": round(raw_cos, 4),
        "embedding_backend": embedding_backend,
        "weights": norm_weights,
        "weighted_contributions": contributions,
        "formula": (
            f"({semantic_score} * {norm_weights['semantic']}) + "
            f"({skill_score} * {norm_weights['skills']}) + "
            f"({project_score} * {norm_weights['projects']}) + "
            f"({experience_score} * {norm_weights['experience']}) = {overall_score}"
        ),
        "skill_coverage_summary": {
            "required_matched": gap_analysis["required_matched_count"],
            "required_total": gap_analysis["required_total_count"],
            "preferred_matched": gap_analysis["preferred_matched_count"],
            "preferred_total": gap_analysis["preferred_total_count"],
        },
        "matching_skills": gap_analysis["matching_skills"],
        "missing_required_skills": gap_analysis["missing_required_skills"],
        "missing_preferred_skills": gap_analysis["missing_preferred_skills"],
        "related_skills_to_verify": gap_analysis["related_skills_to_verify"],
        "section_notes": {
            "projects": {"note": project_note, "evidenced_skills": project_skills},
            "experience": {"note": experience_note, "evidenced_skills": experience_skills},
        },
        "relevant_evidence": relevant_evidence,
        "recommendations": recommendations,
        "disclaimer": METHODOLOGY_DISCLAIMER,
    }

    return {
        "semantic_score": semantic_score,
        "skill_score": skill_score,
        "project_score": project_score,
        "experience_score": experience_score,
        "overall_score": overall_score,
        "explanation": explanation,
    }
