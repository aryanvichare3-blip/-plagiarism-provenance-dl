"""KeyBERT neural query generator sharing the loaded Bi-Encoder (Cookbook I1-04)."""

from __future__ import annotations

import re
from typing import Any, Protocol

from backend.app.config.settings import settings

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']+")


class KeyphraseExtractorLike(Protocol):
    def extract_keywords(
        self,
        docs: str,
        *,
        keyphrase_ngram_range: tuple[int, int],
        stop_words: str,
        use_mmr: bool,
        diversity: float,
        top_n: int,
    ) -> list[tuple[str, float]]: ...


def sample_document_sections(text: str, *, section_chars: int = 1200) -> list[str]:
    """Sample start, middle, and end sections to keep query generation fast and diverse."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= section_chars * 1.5:
        return [cleaned]

    start = cleaned[:section_chars]
    mid_center = len(cleaned) // 2
    mid_start = max(0, mid_center - section_chars // 2)
    middle = cleaned[mid_start : mid_start + section_chars]
    end = cleaned[-section_chars:]

    sections = [start]
    if middle != start:
        sections.append(middle)
    if end != middle and end != start:
        sections.append(end)
    return sections


def _build_keybert(model: Any | None = None, model_name: str | None = None) -> KeyphraseExtractorLike:
    """Instantiate KeyBERT reusing an already-loaded SentenceTransformer if provided."""
    from keybert import KeyBERT

    if model is not None:
        return KeyBERT(model=model)
    target_model = model_name or settings.bi_encoder_model
    return KeyBERT(model=target_model)


def _dedupe_phrases(candidates: list[tuple[str, float]], *, max_queries: int) -> list[str]:
    """Sort by score descending and drop case-insensitive / contained duplicates."""
    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)
    selected: list[str] = []
    seen_lower: list[str] = []

    for phrase, _score in ordered:
        clean = " ".join(phrase.strip().split())
        lower = clean.lower()
        if len(lower) < 4:
            continue
        if lower in seen_lower:
            continue
        # Skip near-identical phrases where one fully contains the other.
        if any(lower in existing or existing in lower for existing in seen_lower):
            continue
        selected.append(clean)
        seen_lower.append(lower)
        if len(selected) >= max_queries:
            break
    return selected


def _fallback_query(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text)
    if not tokens:
        return []
    return [" ".join(tokens[:6])]


def generate_queries(
    text: str,
    *,
    bi_encoder: Any | None = None,
    kw_model: KeyphraseExtractorLike | None = None,
    model_name: str | None = None,
    min_queries: int = 3,
    max_queries: int = 5,
    keyphrase_ngram_range: tuple[int, int] = (2, 4),
    diversity: float = 0.6,
) -> list[str]:
    """Generate 3–5 diverse search queries from start, middle, and end sections.

    Pass Intern 2's loaded BAAI/bge-small-en-v1.5 instance via ``bi_encoder`` to
    prevent KeyBERT from loading a second transformer model into RAM.
    """
    sections = sample_document_sections(text)
    if not sections:
        return []

    target_max = max(1, min(max_queries, settings.max_search_queries if max_queries == 5 else max_queries))
    extractor = kw_model or _build_keybert(model=bi_encoder, model_name=model_name)

    per_section_top_n = max(min_queries, target_max)
    collected: list[tuple[str, float]] = []

    for section in sections:
        try:
            phrases = extractor.extract_keywords(
                section,
                keyphrase_ngram_range=keyphrase_ngram_range,
                stop_words="english",
                use_mmr=True,
                diversity=diversity,
                top_n=per_section_top_n,
            )
            collected.extend(phrases)
        except Exception:
            # Very short or punctuation-heavy sections can fail sklearn vectorizer checks.
            continue

    queries = _dedupe_phrases(collected, max_queries=target_max)
    if not queries:
        return _fallback_query(text)
    return queries
