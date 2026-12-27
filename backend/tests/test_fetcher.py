"""Tests for SSRF-hardened fetcher, deduplication, and date handling."""

from __future__ import annotations

import httpx
import pytest

from backend.app.discovery.adapters import CandidateSource
from backend.app.discovery.fetcher import (
    SSRFError,
    canonicalize_url,
    deduplicate_candidates,
    fetch_and_deduplicate,
    fetch_candidate,
    validate_url_safe,
)


def _public_resolver(host: str) -> list[str]:
    if host == "internal.local":
        return ["127.0.0.1"]
    if host == "metadata.example":
        return ["169.254.169.254"]
    if host == "ipv6-mapped.example":
        return ["::ffff:127.0.0.1"]
    return ["93.184.216.34"]


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "http://user:pass@example.com/secret",
        "http://127.0.0.1:8000/admin",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://internal.local/secret",
        "http://metadata.example/token",
        "http://ipv6-mapped.example/loop",
    ],
)
def test_validate_url_safe_blocks_ssrf(bad_url: str) -> None:
    with pytest.raises(SSRFError):
        validate_url_safe(bad_url, resolver=_public_resolver)


def test_validate_url_safe_allows_public_https() -> None:
    validate_url_safe("https://arxiv.org/abs/2301.00001", resolver=_public_resolver)


def test_canonicalize_url_strips_tracking_and_fragment() -> None:
    url = "HTTPS://Example.COM:443/paper/?b=2&utm_source=x&fbclid=abc&a=1#section"
    assert canonicalize_url(url) == "https://example.com/paper?a=1&b=2"


@pytest.mark.asyncio
async def test_fetch_blocks_redirect_to_loopback() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://example.org/redir":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1:8000/api/v1/health"})
        return httpx.Response(200, text="should never reach here")

    cand = CandidateSource(
        provider="brave",
        title="Redirect Trap",
        url="https://example.org/redir",
        abstract="Safe abstract fallback text.",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetched = await fetch_candidate(client, cand, resolver=_public_resolver)

    assert fetched.retrieval_status == "blocked"
    assert "SSRF" in (fetched.error or "")
    assert fetched.used_abstract_fallback is True
    assert fetched.text == "Safe abstract fallback text."
    assert fetched.date_type == "unknown"
    assert fetched.published_at is None


@pytest.mark.asyncio
async def test_fetch_extracts_html_article_and_preserves_unknown_date() -> None:
    html = """
    <html>
      <head>
        <title>Neural Provenance Notes</title>
        <meta property="article:published_time" content="2024-06-15" />
      </head>
      <body>
        <article>
          <h1>Neural Provenance Notes</h1>
          <p>Dense bi-encoders compress passages into compact semantic vectors for approximate nearest neighbor search across large document collections.</p>
          <p>Cross-encoder reranking compares query and candidate passages jointly using self-attention to suppress topical false positives effectively.</p>
        </article>
      </body>
    </html>
    """
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, text=html)

    cand = CandidateSource(provider="brave", title="Neural Provenance Notes", url="https://example.org/article")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fetched = await fetch_candidate(client, cand, resolver=_public_resolver)

    assert fetched.retrieval_status == "success"
    assert "Dense bi-encoders" in fetched.text
    assert fetched.published_at == "2024-06-15"
    assert fetched.date_type == "published"

    # Without any date metadata, published_at stays None and NEVER copies retrieved_at.
    undated_html = "<html><body><article><p>A plain article without publication date tags for strict testing purposes in our research workbench.</p></article></body></html>"
    async def handler_undated(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text=undated_html)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_undated)) as client:
        undated = await fetch_candidate(client, cand, resolver=_public_resolver)

    assert undated.published_at is None
    assert undated.date_type == "unknown"
    assert undated.retrieved_at


@pytest.mark.asyncio
async def test_fetch_enforces_max_bytes_and_mime_allowlist() -> None:
    import pymupdf

    async def big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain"},
            content=b"x" * 2048,
        )

    async def binary_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/octet-stream"},
            content=b"\x00\x01\x02",
        )

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Open access PDF passage about dense retrieval.")
    pdf_bytes = doc.tobytes()
    doc.close()

    async def pdf_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=pdf_bytes,
        )

    cand = CandidateSource(
        provider="openalex",
        title="Limit Test",
        url="https://example.org/item",
        published_at="2023-01-01",
        date_type="published",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(big_handler)) as client:
        res_big = await fetch_candidate(client, cand, max_bytes=512, resolver=_public_resolver)
    assert res_big.retrieval_status == "unsupported_content"

    async with httpx.AsyncClient(transport=httpx.MockTransport(binary_handler)) as client:
        res_bin = await fetch_candidate(client, cand, resolver=_public_resolver)
    assert res_bin.retrieval_status == "unsupported_content"

    async with httpx.AsyncClient(transport=httpx.MockTransport(pdf_handler)) as client:
        res_pdf = await fetch_candidate(client, cand, resolver=_public_resolver)
    assert res_pdf.retrieval_status == "success"
    assert "Open access PDF passage" in res_pdf.text
    assert res_pdf.published_at == "2023-01-01"


def test_deduplicate_candidates_by_doi_and_url() -> None:
    cands = [
        CandidateSource(provider="openalex", title="A", url="https://example.org/p?utm_source=1", doi="10.1000/XYZ"),
        CandidateSource(provider="crossref", title="A dup DOI", url="https://other.org/p", doi="https://doi.org/10.1000/xyz"),
        CandidateSource(provider="brave", title="A dup URL", url="https://example.org/p"),
        CandidateSource(provider="brave", title="B", url="https://example.org/b"),
    ]
    deduped = deduplicate_candidates(cands)
    assert [c.title for c in deduped] == ["A", "B"]


@pytest.mark.asyncio
async def test_fetch_and_deduplicate_collapses_identical_content_hash() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="Identical mirror article body text.")

    cands = [
        CandidateSource(provider="brave", title="Mirror 1", url="https://mirror1.org/post"),
        CandidateSource(provider="brave", title="Mirror 2", url="https://mirror2.org/post"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        results = await fetch_and_deduplicate(cands, client=client, resolver=_public_resolver)

    assert len(results) == 1
