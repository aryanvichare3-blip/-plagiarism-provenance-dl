"""Offset-preserving Unicode NFC normalizer and sentence/chunk splitter (Cookbook I1-03)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Literal

import pysbd
from pydantic import BaseModel, Field

_SEGMENTER = pysbd.Segmenter(language="en", clean=False, char_span=True)
_WORD_RE = re.compile(r"\S+")


class SpanUnit(BaseModel):
    granularity: Literal["sentence", "chunk"]
    seq_index: int = Field(..., ge=0)
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., ge=0)
    text: str
    text_hash: str
    word_count: int = Field(..., ge=0)


class ChunkedDocument(BaseModel):
    normalized_text: str
    word_count: int
    sentences: list[SpanUnit]
    chunks: list[SpanUnit]


def normalize_text(raw_text: str) -> str:
    """Return canonical NFC text with standardized LF line endings.

    This output string is the single immutable coordinate space for all
    [start_offset, end_offset) character spans across backend and frontend.
    """
    nfc = unicodedata.normalize("NFC", raw_text)
    return nfc.replace("\r\n", "\n").replace("\r", "\n")


def light_normalize_for_hash(text: str) -> str:
    """Case- and whitespace-normalized form strictly for exact hash comparison."""
    cleaned = text.replace("\u00ad", "")  # soft hyphen
    cleaned = re.sub(r"\s+", " ", cleaned.strip().lower())
    return cleaned


def sha256_normalized(text: str) -> str:
    return hashlib.sha256(light_normalize_for_hash(text).encode("utf-8")).hexdigest()


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def split_sentences_with_offsets(normalized_text: str) -> list[SpanUnit]:
    """Split canonical text into trimmed sentences preserving exact offsets."""
    if not normalized_text or not normalized_text.strip():
        return []

    raw_spans = _SEGMENTER.segment(normalized_text)
    sentences: list[SpanUnit] = []
    search_cursor = 0

    for raw in raw_spans:
        if hasattr(raw, "start") and hasattr(raw, "end"):
            s_start, s_end = int(raw.start), int(raw.end)
        else:
            sent_str = str(raw)
            pos = normalized_text.find(sent_str, search_cursor)
            if pos == -1:
                continue
            s_start, s_end = pos, pos + len(sent_str)

        # Clamp and advance past leading/trailing whitespace so spans are tight.
        s_start = max(s_start, search_cursor)
        s_end = min(s_end, len(normalized_text))
        while s_start < s_end and normalized_text[s_start].isspace():
            s_start += 1
        while s_end > s_start and normalized_text[s_end - 1].isspace():
            s_end -= 1
        if s_start >= s_end:
            continue

        search_cursor = s_end
        slice_text = normalized_text[s_start:s_end]
        sentences.append(
            SpanUnit(
                granularity="sentence",
                seq_index=len(sentences),
                start_offset=s_start,
                end_offset=s_end,
                text=slice_text,
                text_hash=sha256_normalized(slice_text),
                word_count=count_words(slice_text),
            )
        )

    return sentences


def _split_long_sentence_by_words(
    normalized_text: str,
    sentence: SpanUnit,
    *,
    max_words: int,
    overlap_words: int,
) -> list[tuple[int, int]]:
    """Fallback splitter for pathological single sentences exceeding max_words."""
    word_spans = [
        (sentence.start_offset + m.start(), sentence.start_offset + m.end())
        for m in _WORD_RE.finditer(sentence.text)
    ]
    if len(word_spans) <= max_words:
        return [(sentence.start_offset, sentence.end_offset)]

    step = max(1, max_words - overlap_words)
    ranges: list[tuple[int, int]] = []
    idx = 0
    while idx < len(word_spans):
        end_idx = min(len(word_spans), idx + max_words)
        ranges.append((word_spans[idx][0], word_spans[end_idx - 1][1]))
        if end_idx >= len(word_spans):
            break
        idx += step
    return ranges


def chunk_text(
    raw_text: str,
    *,
    min_words: int = 150,
    max_words: int = 250,
    overlap_words: int = 40,
) -> ChunkedDocument:
    """Normalize text and produce offset-exact sentences and overlapping chunks.

    Guarantees normalized_text[u.start_offset:u.end_offset] == u.text for every
    returned sentence and chunk.
    """
    if not (0 < min_words <= max_words):
        raise ValueError("Require 0 < min_words <= max_words.")
    if not (0 <= overlap_words < max_words):
        raise ValueError("Require 0 <= overlap_words < max_words.")

    normalized = normalize_text(raw_text)
    sentences = split_sentences_with_offsets(normalized)
    total_words = count_words(normalized)

    if not sentences:
        return ChunkedDocument(
            normalized_text=normalized,
            word_count=total_words,
            sentences=[],
            chunks=[],
        )

    chunks: list[SpanUnit] = []
    n = len(sentences)
    start_idx = 0

    while start_idx < n:
        # Handle a single sentence that exceeds max_words on its own.
        if sentences[start_idx].word_count > max_words:
            sub_ranges = _split_long_sentence_by_words(
                normalized,
                sentences[start_idx],
                max_words=max_words,
                overlap_words=min(overlap_words, max_words // 2),
            )
            for s_off, e_off in sub_ranges:
                chunk_str = normalized[s_off:e_off]
                chunks.append(
                    SpanUnit(
                        granularity="chunk",
                        seq_index=len(chunks),
                        start_offset=s_off,
                        end_offset=e_off,
                        text=chunk_str,
                        text_hash=sha256_normalized(chunk_str),
                        word_count=count_words(chunk_str),
                    )
                )
            start_idx += 1
            continue

        end_idx = start_idx
        running_words = 0
        while end_idx < n:
            next_wc = sentences[end_idx].word_count
            if running_words > 0 and running_words + next_wc > max_words:
                break
            running_words += next_wc
            end_idx += 1
            if running_words >= min_words and end_idx < n:
                # Look ahead: only add another sentence if we stay within max_words.
                if running_words + sentences[end_idx].word_count > max_words:
                    break

        s_off = sentences[start_idx].start_offset
        e_off = sentences[end_idx - 1].end_offset
        chunk_str = normalized[s_off:e_off]
        chunks.append(
            SpanUnit(
                granularity="chunk",
                seq_index=len(chunks),
                start_offset=s_off,
                end_offset=e_off,
                text=chunk_str,
                text_hash=sha256_normalized(chunk_str),
                word_count=count_words(chunk_str),
            )
        )

        if end_idx >= n:
            break

        # Walk backward from end_idx to collect ~overlap_words of trailing sentences.
        if overlap_words == 0:
            next_start = end_idx
        else:
            back_idx = end_idx - 1
            ov_words = 0
            while back_idx > start_idx:
                candidate_wc = sentences[back_idx].word_count
                if ov_words > 0 and ov_words + candidate_wc > overlap_words + 15:
                    break
                ov_words += candidate_wc
                back_idx -= 1
                if ov_words >= overlap_words:
                    break
            next_start = max(start_idx + 1, back_idx + 1 if ov_words >= overlap_words and back_idx > start_idx else back_idx)
            # Guarantee forward progress.
            if next_start <= start_idx:
                next_start = start_idx + 1
        start_idx = next_start

    return ChunkedDocument(
        normalized_text=normalized,
        word_count=total_words,
        sentences=sentences,
        chunks=chunks,
    )
