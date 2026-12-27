"""Tests for KeyBERT query generation and category-scoped discovery adapters."""

from __future__ import annotations

import json

import httpx
import pytest

from backend.app.discovery.adapters import (
    BRAVE_ENDPOINT,
    CROSSREF_ENDPOINT,
    OPENALEX_ENDPOINT,
    build_brave_query,
    discover_candidates,
    reconstruct_openalex_abstract,
)
from backend.app.discovery.query_gen import generate_queries, sample_document_sections


class _FakeKeyBERT:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def extract_keywords(self, docs: str, **kwargs) -> list[tuple[str, float]]:
        self.calls.append({"docs_len": len(docs), **kwargs})
        return [
            ("neural retrieval", 0.85),
            ("semantic search", 0.78),
            ("neural retrieval", 0.70),  # duplicate
            ("dense neural retrieval", 0.65),  # contains existing
            ("cross encoder reranking", 0.72),
            ("provenance graph", 0.68),
        ]


def test_sample_document_sections_splits_long_doc() -> None:
    long_doc = "A" * 1300 + "B" * 1300 + "C" * 1300
    sections = sample_document_sections(long_doc, section_chars=1000)
    assert len(sections) == 3
    assert sections[0].startswith("A")
    assert sections[2].endswith("C")


def test_generate_queries_uses_mmr_and_deduplicates() -> None:
    fake_kw = _FakeKeyBERT()
    queries = generate_queries("Long text about neural retrieval " * 100, kw_model=fake_kw, max_queries=4)
    assert len(queries) == 4
    assert queries[0] == "neural retrieval"
    assert "dense neural retrieval" not in queries
    assert all(call["use_mmr"] is True and call["diversity"] == 0.6 for call in fake_kw.calls)


def test_brave_query_or_filters() -> None:
    q = build_brave_query("dense passage retrieval", ["site:arxiv.org", "site:aclanthology.org"])
    assert q == "(site:arxiv.org OR site:aclanthology.org) dense passage retrieval"
    assert build_brave_query("single", ["site:github.com"]) == "site:github.com single"
    assert build_brave_query("plain", []) == "plain"


def test_reconstruct_openalex_abstract() -> None:
    inv = {"Neural": [0], "search": [1], "improves": [2], "recall.": [3]}
    assert reconstruct_openalex_abstract(inv) == "Neural search improves recall."
    assert reconstruct_openalex_abstract(None) is None


@pytest.mark.asyncio
async def test_discover_candidates_cs_ai_routing_and_retry() -> None:
    seen_requests: list[httpx.Request] = []
    openalex_attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal openalex_attempts
        seen_requests.append(request)
        url_str = str(request.url)

        if url_str.startswith(OPENALEX_ENDPOINT):
            openalex_attempts += 1
            if openalex_attempts == 1:
                return httpx.Response(429, json={"error": "rate limited"})
            assert request.url.params.get("filter") == "concepts.id:C41008148"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W123",
                            "display_name": "Dense Retrieval Paper",
                            "doi": "https://doi.org/10.1000/ABC",
                            "publication_date": "2023-05-10",
                            "open_access": {"oa_url": "https://arxiv.org/abs/2305.00001"},
                            "abstract_inverted_index": {"Dense": [0], "vectors": [1]},
                            "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                        }
                    ]
                },
            )

        if url_str.startswith(CROSSREF_ENDPOINT):
            assert "mailto:test@college.edu" in request.headers.get("User-Agent", "")
            return httpx.Response(
                200,
                json={
                    "message": {
                        "items": [
                            {
                                "title": ["Crossref Study"],
                                "DOI": "10.2000/XYZ",
                                "URL": "https://doi.org/10.2000/XYZ",
                                "issued": {"date-parts": [[2022, 11]]},
                                "abstract": "<jats:p>Sample abstract.</jats:p>",
                                "author": [{"given": "Grace", "family": "Hopper"}],
                            }
                        ]
                    }
                },
            )

        if url_str.startswith(BRAVE_ENDPOINT):
            q = request.url.params.get("q", "")
            assert "(site:arxiv.org OR site:aclanthology.org OR site:github.com)" in q
            return httpx.Response(
                200,
                json={
                    "web": {
                        "results": [
                            {
                                "title": "ACL Anthology Result",
                                "url": "https://aclanthology.org/2024.acl-long.1/",
                                "description": "<b>Paper</b> snippet.",
                            }
                        ]
                    }
                },
            )

        return httpx.Response(404, text=json.dumps({"error": "unexpected url"}))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        res = await discover_candidates(
            "cs_ai",
            ["dense retrieval"],
            include_web=True,
            brave_api_key="test-brave-key",
            openalex_email="test@college.edu",
            crossref_email="test@college.edu",
            client=client,
            retry_base_delay=0.0,
        )

    assert res.providers_queried == ["openalex", "crossref", "brave"]
    assert openalex_attempts == 2  # retried once after 429
    assert len(res.candidates) == 3
    assert res.warnings == []

    oa_item = next(c for c in res.candidates if c.provider == "openalex")
    assert oa_item.doi == "10.1000/abc"
    assert oa_item.abstract == "Dense vectors"
    assert oa_item.published_at == "2023-05-10"

    cr_item = next(c for c in res.candidates if c.provider == "crossref")
    assert cr_item.published_at == "2022-11"
    assert cr_item.abstract == "Sample abstract."

    br_item = next(c for c in res.candidates if c.provider == "brave")
    assert br_item.date_type == "unknown"
    assert br_item.published_at is None


@pytest.mark.asyncio
async def test_general_web_skips_scholarly_and_handles_missing_brave_key() -> None:
    transport = httpx.MockTransport(lambda req: httpx.Response(500))
    async with httpx.AsyncClient(transport=transport) as client:
        res = await discover_candidates(
            "general_web",
            ["breaking news"],
            brave_api_key="",
            client=client,
        )
    assert res.providers_queried == []
    assert res.candidates == []
    assert len(res.warnings) == 1
    assert res.warnings[0].code == "brave_not_configured"


@pytest.mark.asyncio
async def test_provider_failure_does_not_crash_other_providers() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).startswith(OPENALEX_ENDPOINT):
            return httpx.Response(503, text="unavailable")
        if str(request.url).startswith(CROSSREF_ENDPOINT):
            return httpx.Response(
                200,
                json={"message": {"items": [{"title": ["Surviving Result"], "DOI": "10.9999/ok"}]}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        res = await discover_candidates(
            "cs_ai",
            ["transformers"],
            include_web=False,
            client=client,
            retry_base_delay=0.0,
        )

    assert len(res.candidates) == 1
    assert res.candidates[0].title == "Surviving Result"
    assert any(w.provider == "openalex" for w in res.warnings)
