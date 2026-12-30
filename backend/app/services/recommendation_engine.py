"""Honest, evidence-grounded skill-gap recommendation engine."""

from typing import Dict, List

from backend.app.utils.skill_taxonomy import SKILL_RECOMMENDATIONS


def _build_skill_study_tip(skill_name: str, category: str) -> dict:
    curated = SKILL_RECOMMENDATIONS.get(skill_name)
    if curated:
        return {
            "skill": skill_name,
            "category": category,
            "topic": curated["study"],
            "suggested_project": curated["project"],
            "explore": curated["explore"],
        }
    return {
        "skill": skill_name,
        "category": category,
        "topic": (
            f"Study core fundamentals, idioms, and production best practices for {skill_name} "
            f"({category}) through official documentation and hands-on exercises."
        ),
        "suggested_project": (
            f"Build a small, well-tested GitHub demo integrating {skill_name} with one of your "
            f"existing strengths and document architectural tradeoffs in its README."
        ),
        "explore": f"Explore common testing, deployment, and security patterns around {skill_name}.",
    }


def generate_recommendations(
    job_title: str,
    matching_skills: List[Dict[str, object]],
    missing_required: List[Dict[str, object]],
    missing_preferred: List[Dict[str, object]],
    related_skills: List[Dict[str, object]],
    resume_sections: Dict[str, object],
    job_structured: Dict[str, object],
) -> Dict[str, object]:
    """Generate actionable study, project, and portfolio suggestions without inventing experience."""
    study_topics: List[Dict[str, str]] = []
    suggested_projects: List[str] = []
    technologies_to_explore: List[str] = []
    portfolio_improvements: List[str] = []

    priority_missing = missing_required[:6] + missing_preferred[:3]
    for item in priority_missing:
        name = str(item["skill_name"])
        category = str(item.get("category", "General"))
        importance = str(item.get("importance", "required"))
        tip = _build_skill_study_tip(name, category)
        study_topics.append(
            {
                "skill": name,
                "priority": "High (Required)" if importance == "required" else "Medium (Preferred)",
                "guidance": tip["topic"],
            }
        )
        if len(suggested_projects) < 5:
            suggested_projects.append(f"[{name}] {tip['suggested_project']}")
        if len(technologies_to_explore) < 6:
            technologies_to_explore.append(f"{name}: {tip['explore']}")

    # Resume & portfolio presentation tips ONLY referencing demonstrated skills/sections
    matched_names = [str(m["skill_name"]) for m in matching_skills[:4]]
    if matched_names:
        portfolio_improvements.append(
            f"Highlight measurable outcomes (latency, accuracy, throughput, users) for the skills "
            f"already demonstrated in your resume: {', '.join(matched_names)}."
        )

    projects = list(resume_sections.get("projects", []) or [])
    if len(projects) < 2:
        portfolio_improvements.append(
            f"Add 1-2 documented end-to-end projects aligned with '{job_title}' including architecture "
            f"diagrams, automated tests, and deployment steps."
        )

    certifications = list(resume_sections.get("certifications", []) or [])
    if not certifications and (missing_required or missing_preferred):
        portfolio_improvements.append(
            "Consider completing a recognized hands-on course or lab certificate in your highest-priority "
            "gap area only after building a practical project."
        )

    if related_skills:
        example_rel = related_skills[0]
        portfolio_improvements.append(
            f"Review transferable foundations: your resume lists {', '.join(example_rel['related_skills_in_resume'])}, "
            f"which is adjacent to '{example_rel['target_skill']}'. Only add '{example_rel['target_skill']}' to your "
            f"resume once you have genuine hands-on work with it."
        )

    if not missing_required and not missing_preferred:
        portfolio_improvements.append(
            "All extracted technical skills from this job description were detected in your resume. "
            "Focus on sharpening concrete engineering impact metrics, system design depth, and public code quality."
        )

    edu_reqs = list(job_structured.get("education_requirements", []) or [])
    if edu_reqs and not list(resume_sections.get("education", []) or []):
        portfolio_improvements.append(
            "No education section was clearly detected. Ensure your degree, institution, and graduation year "
            "use a standard heading so parsers capture them reliably."
        )

    return {
        "study_topics": study_topics,
        "suggested_projects": suggested_projects,
        "technologies_to_explore": technologies_to_explore,
        "portfolio_improvements": portfolio_improvements,
        "integrity_note": (
            "Recommendations are strictly for genuine learning and clearer presentation of demonstrated skills. "
            "Never add unverified skills or claim experience you do not possess."
        ),
    }
