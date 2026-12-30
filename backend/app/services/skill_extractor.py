"""Context-aware AI skill extraction engine with normalization and evidence retention."""

import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple

from backend.app.utils.skill_taxonomy import (
    NEGATIVE_CONTEXT_PATTERNS,
    SKILL_TAXONOMY,
    TECHNICAL_CONTEXT_TERMS,
)
from backend.app.utils.text_utils import split_sentences, truncate_text


def _compile_alias_pattern(alias: str, case_sensitive: bool = False) -> re.Pattern:
    """Compile a boundary-safe regex that handles punctuation-rich names like C++, C#, Node.js."""
    escaped = re.escape(alias)
    pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_+#])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(pattern, flags)


class SkillExtractor:
    """Extracts, normalizes, categorizes, and verifies technical skills with evidence sentences."""

    def __init__(self) -> None:
        self._compiled: List[Tuple[str, str, List[Tuple[re.Pattern, bool, bool]]]] = []
        self._negative_compiled: Dict[str, List[re.Pattern]] = {
            skill: [re.compile(p, re.IGNORECASE) for p in patterns]
            for skill, patterns in NEGATIVE_CONTEXT_PATTERNS.items()
        }

        for canonical, meta in SKILL_TAXONOMY.items():
            category = meta["category"]
            context_req_aliases = {a.lower() for a in meta.get("context_required_aliases", [])}
            case_sensitive_aliases = set(meta.get("case_sensitive_aliases", []))

            patterns: List[Tuple[re.Pattern, bool, bool]] = []
            # Match canonical name
            cs_canonical = canonical in case_sensitive_aliases
            patterns.append((_compile_alias_pattern(canonical, case_sensitive=cs_canonical), False, cs_canonical))

            # Match aliases/synonyms
            for alias in meta.get("aliases", []):
                if alias.lower() == canonical.lower():
                    continue
                is_cs = alias in case_sensitive_aliases
                needs_ctx = alias.lower() in context_req_aliases
                patterns.append((_compile_alias_pattern(alias, case_sensitive=is_cs), needs_ctx, is_cs))

            for cs_alias in case_sensitive_aliases:
                if cs_alias != canonical:
                    patterns.append((_compile_alias_pattern(cs_alias, case_sensitive=True), True, True))

            self._compiled.append((canonical, category, patterns))

    @staticmethod
    def _has_technical_context(sentence: str) -> bool:
        """Check whether a sentence contains technical vocabulary supporting an ambiguous alias."""
        tokens = set(re.findall(r"[a-zA-Z+#.]+", sentence.lower()))
        if tokens & TECHNICAL_CONTEXT_TERMS:
            return True
        # Lists separated by commas, slashes, or pipes (e.g. "Skills: Python, Go, C, SQL")
        if len(re.findall(r"[,/|]", sentence)) >= 2:
            return True
        return False

    def _scrub_negative_context(self, skill_name: str, sentence: str) -> str:
        """Mask known false-positive idioms before testing ambiguous skill patterns."""
        patterns = self._negative_compiled.get(skill_name)
        if not patterns:
            return sentence
        scrubbed = sentence
        for pat in patterns:
            scrubbed = pat.sub(" ", scrubbed)
        return scrubbed

    @staticmethod
    def _special_disambiguate(skill_name: str, sentence: str) -> bool:
        """Extra guardrails for single-letter or heavily overloaded tokens."""
        if skill_name in {"C", "R", "Go"}:
            # Avoid matching middle initials or isolated single words outside tech lists/sentences
            if not SkillExtractor._has_technical_context(sentence):
                return False
            # Reject "R & D" or "Section C"
            if skill_name == "C" and re.search(r"\b(section|option|part|appendix|class|suite|building)\s+C\b", sentence):
                return False
            if skill_name == "C" and re.search(r"\b[A-Z][a-z]+\s+C\.\s+[A-Z]", sentence):
                return False
        if skill_name == "Computer Vision":
            if re.fullmatch(r"\s*cv\s*", sentence, re.IGNORECASE):
                return False
        return True

    def extract_skills(self, text: str) -> List[Dict[str, object]]:
        """Extract normalized skills with category, confidence, and supporting evidence sentence."""
        if not text or not text.strip():
            return []

        sentences = split_sentences(text)
        found: Dict[str, Dict[str, object]] = {}

        for sentence in sentences:
            has_tech_ctx = self._has_technical_context(sentence)
            for canonical, category, patterns in self._compiled:
                scrubbed = self._scrub_negative_context(canonical, sentence)
                matched = False
                matched_confidence = 0.0

                for pat, needs_ctx, is_case_sensitive in patterns:
                    if not pat.search(scrubbed):
                        continue
                    if needs_ctx and not has_tech_ctx:
                        continue
                    if not self._special_disambiguate(canonical, scrubbed):
                        continue
                    # Canonical/multi-char exact matches get higher confidence than short aliases
                    confidence = 0.96 if not needs_ctx and not is_case_sensitive else 0.84
                    if has_tech_ctx:
                        confidence = min(0.99, confidence + 0.03)
                    matched = True
                    matched_confidence = max(matched_confidence, confidence)
                    break

                if matched:
                    evidence = truncate_text(sentence, max_chars=220)
                    existing = found.get(canonical)
                    if existing is None:
                        found[canonical] = {
                            "skill_name": canonical,
                            "category": category,
                            "evidence_text": evidence,
                            "confidence": round(matched_confidence, 2),
                            "mentions": 1,
                        }
                    else:
                        existing["mentions"] = int(existing["mentions"]) + 1
                        # Prefer richer evidence sentence if current evidence is very short
                        if len(str(existing["evidence_text"])) < 35 and len(evidence) > len(str(existing["evidence_text"])):
                            existing["evidence_text"] = evidence
                        existing["confidence"] = round(min(0.99, max(float(existing["confidence"]), matched_confidence)), 2)

        results = sorted(
            found.values(),
            key=lambda item: (str(item["category"]), str(item["skill_name"]).lower()),
        )
        return results

    @staticmethod
    def group_by_category(skills: List[Dict[str, object]]) -> Dict[str, List[str]]:
        """Group extracted skill dicts into category -> sorted canonical skill names."""
        grouped: Dict[str, List[str]] = defaultdict(list)
        for item in skills:
            grouped[str(item["category"])].append(str(item["skill_name"]))
        return {k: sorted(v) for k, v in sorted(grouped.items())}

    @staticmethod
    def extract_skill_names(text: str) -> Set[str]:
        """Convenience wrapper returning only canonical skill names."""
        extractor = SkillExtractor()
        return {str(item["skill_name"]) for item in extractor.extract_skills(text)}


_DEFAULT_EXTRACTOR: SkillExtractor | None = None


def get_skill_extractor() -> SkillExtractor:
    """Return a singleton SkillExtractor instance."""
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = SkillExtractor()
    return _DEFAULT_EXTRACTOR
