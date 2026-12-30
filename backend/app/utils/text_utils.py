"""Text normalization, sentence segmentation, and deduplication utilities."""

import re
import unicodedata
from typing import List


_BULLET_CHARS = "\u2022\u2023\u25e6\u2043\u2219\u25aa\u25ab\u25cf\u25cb\uf0b7\uf0a7"
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'`])")

_SPACY_NLP = None
_SPACY_CHECKED = False


def get_spacy_nlp():
    """Lazily load spaCy English model if installed; return None otherwise."""
    global _SPACY_NLP, _SPACY_CHECKED
    if _SPACY_CHECKED:
        return _SPACY_NLP
    _SPACY_CHECKED = True
    try:
        import spacy

        for model_name in ("en_core_web_sm", "en_core_web_md"):
            try:
                _SPACY_NLP = spacy.load(model_name)
                return _SPACY_NLP
            except OSError:
                continue
        # Lightweight blank pipeline with sentencizer if model isn't downloaded
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        _SPACY_NLP = nlp
    except Exception:
        _SPACY_NLP = None
    return _SPACY_NLP


def is_spacy_available() -> bool:
    """Return True if spaCy pipeline can be loaded."""
    return get_spacy_nlp() is not None


def normalize_unicode(text: str) -> str:
    """Normalize unicode characters, dashes, quotes, and bullet glyphs."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\r\n": "\n",
        "\r": "\n",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    for bullet in _BULLET_CHARS:
        text = text.replace(bullet, "- ")
    return text


def deduplicate_lines(lines: List[str]) -> List[str]:
    """Remove duplicate non-empty lines while preserving order and structure."""
    seen = set()
    result: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if result and result[-1] != "":
                result.append("")
            continue
        key = re.sub(r"\s+", " ", stripped).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(stripped)
    while result and result[-1] == "":
        result.pop()
    return result


def split_sentences(text: str) -> List[str]:
    """Split text into clean sentences using spaCy when available, with regex fallback."""
    if not text or not text.strip():
        return []

    raw_chunks: List[str] = []
    nlp = get_spacy_nlp()
    if nlp is not None and len(text) < 100_000:
        try:
            doc = nlp(text)
            for sent in doc.sents:
                raw_chunks.extend(sent.text.splitlines())
        except Exception:
            raw_chunks = []

    if not raw_chunks:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            raw_chunks.extend(_SENTENCE_SPLIT_RE.split(line))

    sentences: List[str] = []
    seen = set()
    for chunk in raw_chunks:
        cleaned = re.sub(r"\s+", " ", chunk).strip(" -|\t")
        if len(cleaned) < 4:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            sentences.append(cleaned)
    return sentences


def truncate_text(text: str, max_chars: int = 240) -> str:
    """Truncate text neatly on a word boundary."""
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rsplit(" ", 1)[0] + "..."
