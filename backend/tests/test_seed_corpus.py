"""Tests for evaluation/seed_corpus.py verifying counts, offsets, and ChromaDB category filters."""

from __future__ import annotations

from pathlib import Path

import chromadb

from backend.app.config.categories import load_categories
from evaluation.seed_corpus import (
    COLLECTION_NAME,
    build_seed_documents,
    deterministic_hash_embedder,
    seed_local_corpus,
)


def test_seed_documents_cover_all_categories_15_each() -> None:
    docs = build_seed_documents()
    expected_categories = set(load_categories().keys())
    assert len(docs) == len(expected_categories) * 15
    counts = {cat: 0 for cat in expected_categories}
    for doc in docs:
        counts[doc["category"]] += 1
        assert doc["date_type"] == "published"
        assert doc["published_at"]
    assert all(c == 15 for c in counts.values())


def test_seed_local_corpus_upserts_and_filters_by_category(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    export_path = tmp_path / "seed_corpus.jsonl"
    embed_fn = deterministic_hash_embedder(dim=16)

    summary = seed_local_corpus(
        chroma_dir=chroma_dir,
        embed_fn=embed_fn,
        reset=True,
        export_jsonl=export_path,
    )

    assert summary["documents_indexed"] == 90
    assert summary["passages_upserted"] >= 90
    assert summary["collection_count"] == summary["passages_upserted"]
    assert export_path.exists()

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(name=COLLECTION_NAME)

    query_vec = embed_fn(["dense bi-encoders approximate search"])[0]
    res = collection.query(
        query_embeddings=[query_vec],
        n_results=5,
        where={"category": "cs_ai"},
    )
    metadatas = res["metadatas"][0]
    assert len(metadatas) == 5
    for meta in metadatas:
        assert meta["category"] == "cs_ai"
        assert meta["scan_id"] == "local_corpus"
        assert meta["start_offset"] < meta["end_offset"]
        assert meta["source_id"].startswith("seed-cs_ai-")
