"""End-to-end Intern 1 integration test chaining extraction -> chunking -> query gen -> discovery -> fetch -> ChromaDB."""

from __future__ import annotations

from pathlib import Path

import chromadb
import httpx
import pytest

from backend.app.discovery.adapters import CROSSREF_ENDPOINT, OPENALEX_ENDPOINT, discover_candidates
from backend.app.discovery.fetcher import fetch_and_deduplicate
from backend.app.discovery.query_gen import generate_queries
from backend.app.ingestion.chunker import chunk_text
from backend.app.ingestion.extractor import extract_text
from evaluation.seed_corpus import COLLECTION_NAME, deterministic_hash_embedder, seed_local_corpus


class _StubKeyBERT:
    def extract_keywords(self, docs: str, **kwargs) -> list[tuple[str, float]]:
        return [
            ("dense passage retrieval", 0.91),
            ("cross encoder reranking", 0.84),
            ("approximate nearest neighbor", 0.77),
        ]


def _public_resolver(host: str) -> list[str]:
    return ["93.184.216.34"]


@pytest.mark.asyncio
async def test_intern1_end_to_end_pipeline(tmp_path: Path) -> None:
    # 1. Seed local ChromaDB corpus.
    chroma_dir = tmp_path / "chroma"
    embed_fn = deterministic_hash_embedder(dim=32)
    seed_summary = seed_local_corpus(chroma_dir=chroma_dir, embed_fn=embed_fn, reset=True)
    assert seed_summary["documents_indexed"] == 90

    # 2. Extract submitted UTF-8 document.
    raw_draft = (
        "Dense passage retrieval maps academic documents into compact vectors for fast recall.\r\n"
        "Cross encoder reranking jointly evaluates submitted and candidate text pairs to reduce false positives. "
        "Character offsets must remain exact after Unicode NFC normalization across Cafe\u0301 examples.\n\n"
        + ("Approximate nearest neighbor search scales local vector lookup without external cloud fees. " * 18)
    )
    extracted = extract_text(raw_draft.encode("utf-8"), "draft.txt")
    assert extracted.file_type == "txt"
    assert not extracted.warnings

    # 3. Chunk with exact offset guarantee.
    chunked = chunk_text(extracted.text, min_words=150, max_words=250, overlap_words=40)
    assert len(chunked.chunks) >= 2
    for unit in (*chunked.sentences, *chunked.chunks):
        assert chunked.normalized_text[unit.start_offset:unit.end_offset] == unit.text

    # 4. Generate search queries.
    queries = generate_queries(chunked.normalized_text, kw_model=_StubKeyBERT(), max_queries=3)
    assert queries == [
        "dense passage retrieval",
        "cross encoder reranking",
        "approximate nearest neighbor",
    ]

    # 5. Discover candidates (OpenAlex + Crossref mocked; Brave skipped cleanly).
    async def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith(OPENALEX_ENDPOINT):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "display_name": "Dense Passage Retrieval Study",
                            "doi": "https://doi.org/10.1000/dpr1",
                            "publication_date": "2023-04-01",
                            "open_access": {"oa_url": "https://example.org/dpr1"},
                            "abstract_inverted_index": {"Dense": [0], "passage": [1], "retrieval": [2]},
                        }
                    ]
                },
            )
        if url.startswith(CROSSREF_ENDPOINT):
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "title": ["Duplicate DPR Study"],
                                "DOI": "10.1000/dpr1",
                                "URL": "https://example.org/dpr1-mirror",
                                "issued": {"date-parts": [[2023, 4, 1]]},
                            },
                            {
                                "title": ["Undated Web Article"],
                                "URL": "https://example.org/undated",
                                "DOI": "10.1000/undated",
                            },
                        ]
                    }
                },
            )
        if url == "https://example.org/dpr1":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    "<html><head><meta property='article:published_time' content='2023-04-01'/></head>"
                    "<body><article><p>Dense passage retrieval maps academic documents into compact vectors for fast recall across research corpora.</p></article></body></html>"
                ),
            )
        if url == "https://example.org/undated":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    "<html><body><article><p>This article provides background on semantic search systems without declaring any publication date metadata.</p></article></body></html>"
                ),
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        discovery = await discover_candidates(
            "cs_ai",
            queries[:1],
            include_web=True,
            brave_api_key="",
            client=client,
            retry_base_delay=0.0,
        )
        assert any(w.code == "brave_not_configured" for w in discovery.warnings)
        fetched = await fetch_and_deduplicate(
            discovery.candidates,
            max_sources=5,
            client=client,
            resolver=_public_resolver,
        )

    # Duplicate DOI collapsed cleanly: 3 raw candidates -> 2 fetched sources.
    assert len(fetched) == 2
    by_doi = {f.doi: f for f in fetched}
    assert by_doi["10.1000/dpr1"].retrieval_status == "success"
    assert by_doi["10.1000/dpr1"].published_at == "2023-04-01"
    assert by_doi["10.1000/dpr1"].date_type == "published"
    assert by_doi["10.1000/undated"].published_at is None
    assert by_doi["10.1000/undated"].date_type == "unknown"

    # 6. Verify fetched source chunks cleanly with exact offsets and local ChromaDB stays isolated.
    src_chunked = chunk_text(by_doi["10.1000/dpr1"].text)
    assert src_chunked.chunks
    for c in src_chunked.chunks:
        assert src_chunked.normalized_text[c.start_offset:c.end_offset] == c.text

    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    col = chroma_client.get_collection(name=COLLECTION_NAME)
    hits = col.query(
        query_embeddings=[embed_fn([chunked.chunks[0].text])[0]],
        n_results=3,
        where={"category": "cs_ai"},
    )
    assert len(hits["metadatas"][0]) == 3
    assert all(m["category"] == "cs_ai" for m in hits["metadatas"][0])
