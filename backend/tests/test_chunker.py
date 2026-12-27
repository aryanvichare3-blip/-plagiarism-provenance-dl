"""Unit tests for backend/app/ingestion/chunker.py."""

from __future__ import annotations

import unicodedata

from backend.app.ingestion.chunker import chunk_text, normalize_text


def _build_prose(sentence_count: int = 35) -> str:
    templates = [
        "Dr. Smith noted that neural retrieval improves semantic recall across academic papers.",
        "Dense bi-encoders compress passages into normalized vectors for fast approximate search.",
        "Cross-encoder rerankers jointly attend to token pairs and filter topical false positives.",
        "Character offsets must remain exact after Unicode normalization and sentence splitting.",
        "Researchers evaluate overlap carefully before drawing any provenance hypothesis.",
    ]
    return " ".join(templates[i % len(templates)] for i in range(sentence_count))


def test_offset_invariant_holds_with_unicode_and_crlf() -> None:
    # Decomposed 'e\u0301' (NFD) normalizes to 'é' (NFC), shifting raw indices.
    raw = (
        "Cafe\u0301 re\u0301sume\u0301 — Dr. Adams published v2.0 findings.\r\n\r\n"
        + _build_prose(40)
    )
    result = chunk_text(raw, min_words=150, max_words=250, overlap_words=40)

    assert result.normalized_text == normalize_text(raw)
    assert unicodedata.is_normalized("NFC", result.normalized_text)
    assert "\r" not in result.normalized_text
    assert len(result.sentences) >= 40
    assert len(result.chunks) >= 2

    for sent in result.sentences:
        assert result.normalized_text[sent.start_offset:sent.end_offset] == sent.text
        assert sent.start_offset < sent.end_offset

    for chunk in result.chunks:
        assert result.normalized_text[chunk.start_offset:chunk.end_offset] == chunk.text
        assert chunk.start_offset < chunk.end_offset

    # Verify non-final chunks are within the 150-250 word window.
    for chunk in result.chunks[:-1]:
        assert 150 <= chunk.word_count <= 250


def test_chunks_overlap_without_skipping_content() -> None:
    prose = _build_prose(45)
    result = chunk_text(prose, min_words=150, max_words=250, overlap_words=40)
    assert len(result.chunks) >= 3
    for prev_chunk, next_chunk in zip(result.chunks, result.chunks[1:]):
        assert next_chunk.start_offset < prev_chunk.end_offset, "Adjacent chunks must overlap"
        assert next_chunk.start_offset > prev_chunk.start_offset, "Chunks must move forward"
        overlap_text = result.normalized_text[next_chunk.start_offset:prev_chunk.end_offset]
        overlap_words = len(overlap_text.split())
        assert overlap_words >= 10


def test_short_text_single_chunk() -> None:
    short = "Neural embeddings capture semantic similarity. Exact checks catch verbatim spans."
    result = chunk_text(short)
    assert len(result.chunks) == 1
    assert result.normalized_text[result.chunks[0].start_offset:result.chunks[0].end_offset] == short


def test_very_long_single_sentence_splits_safely() -> None:
    long_sent = " ".join(f"word{i}" for i in range(420)) + "."
    result = chunk_text(long_sent, min_words=150, max_words=200, overlap_words=30)
    assert len(result.chunks) >= 2
    for chunk in result.chunks:
        assert result.normalized_text[chunk.start_offset:chunk.end_offset] == chunk.text
        assert chunk.word_count <= 200


def test_empty_input() -> None:
    result = chunk_text("   \r\n  ")
    assert result.sentences == []
    assert result.chunks == []
    assert result.word_count == 0
