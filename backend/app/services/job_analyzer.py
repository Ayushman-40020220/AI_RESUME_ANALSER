"""Job description analyzer producing structured JSON requirements and skill importance."""

import re
from typing import Dict, List, Optional, Tuple

from backend.app.services.skill_extractor import get_skill_extractor
from backend.app.utils.text_utils import normalize_unicode, split_sentences


_JD_SECTION_PATTERNS: Dict[str, List[str]] = {
    "responsibilities": [
        r"responsibilities", r"what\s+you(?:'ll|\s+will)\s+do", r"key\s+responsibilities",
        r"role\s+and\s+responsibilities", r"duties", r"your\s+impact", r"day\s+to\s+day",
    ],
    "required": [
        r"required\s+(?:skills|qualifications|experience)", r"requirements?",
        r"must\s+have", r"minimum\s+qualifications", r"basic\s+qualifications",
        r"what\s+we(?:'re|\s+are)\s+looking\s+for", r"skills\s+required",
        r"qualifications?", r"essential\s+skills",
    ],
    "preferred": [
        r"preferred\s+(?:skills|qualifications|experience)", r"nice\s+to\s+have",
        r"bonus(?:\s+skills|\s+points)?", r"plus", r"good\s+to\s+have",
        r"desired\s+(?:skills|qualifications)", r"optional", r"stand\s+out",
    ],
    "education": [
        r"education(?:\s+requirements?)?", r"academic\s+requirements?",
    ],
}

_PREFERRED_LINE_RE = re.compile(
    r"\b(preferred|nice\s+to\s+have|good\s+to\s+have|bonus|a\s+plus|plus:|ideally|desirable|optional)\b",
    re.IGNORECASE,
)
_EXPERIENCE_YEARS_RE = re.compile(
    r"(\d+)\s*(?:\+|to|\-)?\s*(\d+)?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+[\w\-]+){0,3}\s+experience",
    re.IGNORECASE,
)
_EDUCATION_LINE_RE = re.compile(
    r"\b(bachelor|master|ph\.?\s?d\.?|b\.?\s?tech|m\.?\s?tech|b\.?\s?sc?|m\.?\s?sc?|degree\s+in|computer\s+science|equivalent\s+experience)\b",
    re.IGNORECASE,
)
_TITLE_PREFIX_RE = re.compile(r"^(?:job\s+title|role|position)\s*[:\-]\s*(.+)$", re.IGNORECASE)
_COMPANY_PREFIX_RE = re.compile(r"^(?:company|organization|employer)\s*[:\-]\s*(.+)$", re.IGNORECASE)


def _match_jd_heading(line: str) -> Optional[str]:
    candidate = line.strip(" :|-_\t#").strip()
    if not candidate or len(candidate) > 58 or len(candidate.split()) > 7:
        return None
    for sec, patterns in _JD_SECTION_PATTERNS.items():
        for pat in patterns:
            if re.fullmatch(pat, candidate, flags=re.IGNORECASE):
                return sec
    return None


def _segment_jd(text: str) -> Dict[str, List[str]]:
    sections: Dict[str, List[str]] = {"overview": []}
    current = "overview"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        inline_match = re.match(r"^([A-Za-z &'/-]{3,45}):\s+(.+)$", line)
        if inline_match:
            sec = _match_jd_heading(inline_match.group(1))
            if sec:
                current = sec
                sections.setdefault(current, []).append(inline_match.group(2).strip())
                continue
        sec = _match_jd_heading(line)
        if sec:
            current = sec
            sections.setdefault(current, [])
            continue
        sections.setdefault(current, []).append(line)
    return sections


def _infer_title_and_company(text: str, provided_title: Optional[str], provided_company: str) -> Tuple[str, str]:
    title = (provided_title or "").strip()
    company = (provided_company or "").strip()

    for line in text.splitlines()[:10]:
        clean = line.strip(" -*#")
        if not clean:
            continue
        if not title:
            m = _TITLE_PREFIX_RE.match(clean)
            if m:
                title = m.group(1).strip()
                continue
        if not company:
            m = _COMPANY_PREFIX_RE.match(clean)
            if m:
                company = m.group(1).strip()
                continue

    if not title:
        for line in text.splitlines()[:5]:
            clean = line.strip(" -*#:")
            if 4 <= len(clean) <= 80 and not _match_jd_heading(clean):
                title = clean
                break
    return title or "Untitled Role", company


def _extract_experience_requirements(text: str) -> Dict[str, object]:
    matches = []
    min_years: Optional[int] = None
    max_years: Optional[int] = None

    for m in _EXPERIENCE_YEARS_RE.finditer(text):
        low = int(m.group(1))
        high = int(m.group(2)) if m.group(2) else None
        if min_years is None or low < min_years:
            min_years = low
        if high is not None:
            max_years = high if max_years is None else max(max_years, high)
        matches.append(m.group(0).strip())

    # Fallback lines mentioning entry-level / senior / internship
    level = "not specified"
    low_text = text.lower()
    if any(k in low_text for k in ("intern", "internship", "entry-level", "entry level", "fresher", "new grad")):
        level = "entry / intern"
    elif min_years is not None:
        if min_years <= 2:
            level = "junior (0-2 yrs)"
        elif min_years <= 5:
            level = "mid-level (3-5 yrs)"
        else:
            level = "senior (5+ yrs)"
    elif "senior" in low_text or "staff" in low_text or "lead" in low_text:
        level = "senior"

    return {
        "min_years": min_years,
        "max_years": max_years,
        "level": level,
        "mentions": list(dict.fromkeys(matches))[:6],
    }


def _clean_bullets(lines: List[str]) -> List[str]:
    result = []
    for line in lines:
        cleaned = re.sub(r"^\s*[-*]\s*", "", line).strip()
        if len(cleaned) >= 6:
            result.append(cleaned)
    return result


def analyze_job_description(
    description: str,
    title: Optional[str] = None,
    company: str = "",
) -> Dict[str, object]:
    """Analyze a job description and return a structured JSON representation."""
    normalized = normalize_unicode(description)
    resolved_title, resolved_company = _infer_title_and_company(normalized, title, company)
    sections = _segment_jd(normalized)
    extractor = get_skill_extractor()

    # Track skill importance by section first, then inline preferred cues
    required_map: Dict[str, Dict[str, object]] = {}
    preferred_map: Dict[str, Dict[str, object]] = {}

    preferred_text = "\n".join(sections.get("preferred", []))
    required_text = "\n".join(sections.get("required", []) + sections.get("overview", []) + sections.get("responsibilities", []))

    for item in extractor.extract_skills(preferred_text):
        name = str(item["skill_name"])
        preferred_map[name] = {**item, "importance": "preferred"}

    for item in extractor.extract_skills(required_text):
        name = str(item["skill_name"])
        evidence = str(item.get("evidence_text", ""))
        if _PREFERRED_LINE_RE.search(evidence):
            preferred_map.setdefault(name, {**item, "importance": "preferred"})
        else:
            required_map[name] = {**item, "importance": "required"}
            # If explicitly required elsewhere, don't duplicate as preferred
            preferred_map.pop(name, None)

    # Also catch any skills only visible in full-text sentence scan
    for item in extractor.extract_skills(normalized):
        name = str(item["skill_name"])
        if name not in required_map and name not in preferred_map:
            importance = "preferred" if _PREFERRED_LINE_RE.search(str(item.get("evidence_text", ""))) else "required"
            target = preferred_map if importance == "preferred" else required_map
            target[name] = {**item, "importance": importance}

    responsibilities = _clean_bullets(sections.get("responsibilities", []))
    qualifications = _clean_bullets(sections.get("required", []) + sections.get("preferred", []))

    education_requirements = _clean_bullets(sections.get("education", []))
    if not education_requirements:
        for sent in split_sentences(normalized):
            if _EDUCATION_LINE_RE.search(sent):
                education_requirements.append(sent)
        education_requirements = education_requirements[:6]

    experience_requirements = _extract_experience_requirements(normalized)

    all_skills = sorted(
        list(required_map.values()) + list(preferred_map.values()),
        key=lambda x: (0 if x["importance"] == "required" else 1, str(x["skill_name"]).lower()),
    )
    technical_keywords = [str(s["skill_name"]) for s in all_skills]

    return {
        "job_title": resolved_title,
        "company": resolved_company,
        "required_skills": sorted(required_map.values(), key=lambda x: str(x["skill_name"]).lower()),
        "preferred_skills": sorted(preferred_map.values(), key=lambda x: str(x["skill_name"]).lower()),
        "all_skills": all_skills,
        "responsibilities": responsibilities[:20],
        "qualifications": qualifications[:20],
        "education_requirements": education_requirements,
        "experience_requirements": experience_requirements,
        "technical_keywords": technical_keywords,
    }
