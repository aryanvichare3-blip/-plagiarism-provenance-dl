"""SSRF-hardened async web fetcher, deduplicator, and date extractor (Cookbook I1-06–I1-09)."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import socket
import uuid
from datetime import datetime, timezone
from typing import Callable, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx
import trafilatura
from pydantic import BaseModel, Field

from backend.app.config.settings import settings
from backend.app.discovery.adapters import CandidateSource, normalize_doi
from backend.app.ingestion.chunker import count_words, normalize_text
from backend.app.schemas.scan import DateType, RetrievalStatus

_ALLOWED_SCHEMES = {"http", "https"}
_ALLOWED_CONTENT_TYPES = {"text/html", "application/xhtml+xml", "text/plain", "application/pdf"}
_MAX_FETCH_PDF_PAGES = 40
_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = {"fbclid", "gclid", "mc_cid", "mc_eid"}

ResolverFn = Callable[[str], list[str]]


class SSRFError(ValueError):
    """Raised when a URL fails scheme, credential, or IP-range SSRF checks."""


class FetchedSource(BaseModel):
    source_id: str
    provider: str
    title: str
    url: Optional[str] = None
    canonical_url: Optional[str] = None
    doi: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    venue: Optional[str] = None
    published_at: Optional[str] = None
    date_type: DateType = "unknown"
    retrieved_at: str
    retrieval_status: RetrievalStatus
    text: str = ""
    content_hash: Optional[str] = None
    word_count: int = 0
    used_abstract_fallback: bool = False
    error: Optional[str] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def canonicalize_url(raw_url: str) -> str:
    """Normalize scheme/host case, strip default ports, fragments, and tracking params."""
    parsed = urlparse(raw_url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc = f"{netloc}:{port}"

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _TRACKING_PARAMS
        and not any(k.lower().startswith(p) for p in _TRACKING_PARAM_PREFIXES)
    ]
    filtered_params.sort()
    query = urlencode(filtered_params)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _is_forbidden_ip(ip_str: str) -> bool:
    """Return True if an IP (IPv4/IPv6/IPv4-mapped) is private, loopback, or non-routable."""
    addr = ipaddress.ip_address(ip_str)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _default_resolve_host(hostname: str) -> list[str]:
    infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if sockaddr and sockaddr[0]:
            ips.append(sockaddr[0])
    return ips


def validate_url_safe(url: str, *, resolver: ResolverFn | None = None) -> None:
    """Validate that ``url`` is public HTTP(S) and does not resolve to internal IPs."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise SSRFError(f"Forbidden URL scheme: {parsed.scheme or '(none)'}")
    if parsed.username or parsed.password:
        raise SSRFError("URLs with embedded credentials are forbidden.")
    host = parsed.hostname
    if not host:
        raise SSRFError("URL is missing a valid hostname.")

    # Direct IP literal check (avoids DNS call).
    try:
        ipaddress.ip_address(host)
    except ValueError:
        resolve_fn = resolver or _default_resolve_host
        try:
            resolved_ips = resolve_fn(host)
        except OSError as exc:
            raise SSRFError(f"DNS resolution failed for '{host}': {exc}") from exc
        if not resolved_ips:
            raise SSRFError(f"Hostname '{host}' did not resolve to any IP address.")
    else:
        resolved_ips = [host]

    for ip_str in resolved_ips:
        try:
            if _is_forbidden_ip(ip_str):
                raise SSRFError(f"Blocked forbidden IP address {ip_str} for host '{host}'.")
        except ValueError as exc:
            raise SSRFError(f"Invalid IP '{ip_str}' for host '{host}'.") from exc


def _extract_mime_type(content_type_header: str) -> str:
    return content_type_header.split(";", 1)[0].strip().lower()


def _extract_pdf_bytes_safely(raw_bytes: bytes, *, max_pages: int = _MAX_FETCH_PDF_PAGES) -> str:
    """Extract text from fetched open-access PDF bytes with strict page cap."""
    import pymupdf

    if not raw_bytes.lstrip().startswith(b"%PDF-"):
        return ""
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        if getattr(doc, "needs_pass", False):
            return ""
        limit = min(doc.page_count, max_pages)
        parts: list[str] = []
        for idx in range(limit):
            txt = doc[idx].get_text("text")
            if txt:
                parts.append(txt)
        return "\n\n".join(parts).strip()


def _extract_html_text_and_date(html: str, url: str) -> tuple[str, Optional[str], DateType]:
    """Extract clean article text and optional publication date from HTML meta tags."""
    extracted = trafilatura.extract(
        html,
        url=url,
        include_comments=False,
        include_tables=True,
        favor_precision=False,
    )
    meta = trafilatura.extract_metadata(html, default_url=url)
    pub_date: Optional[str] = None
    date_type: DateType = "unknown"
    if meta is not None and meta.date:
        raw_date = str(meta.date).strip()
        if raw_date:
            pub_date = raw_date
            date_type = "published"
    return (extracted or "").strip(), pub_date, date_type


def _resolve_best_date(
    candidate: CandidateSource,
    html_date: Optional[str],
    html_date_type: DateType,
) -> tuple[Optional[str], DateType]:
    """Prefer upstream scholarly date, then HTML metadata; NEVER substitute retrieved_at."""
    if candidate.published_at and candidate.date_type != "unknown":
        return candidate.published_at, candidate.date_type
    if html_date and html_date_type != "unknown":
        return html_date, html_date_type
    return None, "unknown"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _fallback_to_abstract(
    candidate: CandidateSource,
    *,
    retrieved_at: str,
    status: RetrievalStatus,
    error: str,
) -> FetchedSource:
    """Use candidate abstract when full-text fetching fails, preserving honest metadata."""
    canon_url = canonicalize_url(candidate.url) if candidate.url else None
    source_id = str(uuid.uuid4())
    if candidate.abstract and candidate.abstract.strip():
        norm_text = normalize_text(candidate.abstract)
        return FetchedSource(
            source_id=source_id,
            provider=candidate.provider,
            title=candidate.title,
            url=candidate.url,
            canonical_url=canon_url,
            doi=normalize_doi(candidate.doi),
            authors=candidate.authors,
            venue=candidate.venue,
            published_at=candidate.published_at if candidate.date_type != "unknown" else None,
            date_type=candidate.date_type if candidate.published_at else "unknown",
            retrieved_at=retrieved_at,
            retrieval_status=status,
            text=norm_text,
            content_hash=_sha256_text(norm_text),
            word_count=count_words(norm_text),
            used_abstract_fallback=True,
            error=error,
        )
    return FetchedSource(
        source_id=source_id,
        provider=candidate.provider,
        title=candidate.title,
        url=candidate.url,
        canonical_url=canon_url,
        doi=normalize_doi(candidate.doi),
        authors=candidate.authors,
        venue=candidate.venue,
        published_at=candidate.published_at if candidate.date_type != "unknown" else None,
        date_type=candidate.date_type if candidate.published_at else "unknown",
        retrieved_at=retrieved_at,
        retrieval_status=status,
        error=error,
    )


async def fetch_candidate(
    client: httpx.AsyncClient,
    candidate: CandidateSource,
    *,
    timeout_seconds: float | None = None,
    max_bytes: int | None = None,
    max_redirects: int = 3,
    resolver: ResolverFn | None = None,
) -> FetchedSource:
    """Safely fetch and parse a single CandidateSource with hop-by-hop SSRF validation."""
    retrieved_at = _utc_now_iso()
    timeout = timeout_seconds if timeout_seconds is not None else settings.fetch_timeout_seconds
    byte_cap = max_bytes if max_bytes is not None else settings.fetch_max_bytes

    if not candidate.url:
        return _fallback_to_abstract(
            candidate,
            retrieved_at=retrieved_at,
            status="empty_text",
            error="Candidate has no URL.",
        )

    current_url = candidate.url
    try:
        for hop in range(max_redirects + 1):
            validate_url_safe(current_url, resolver=resolver)

            async with client.stream(
                "GET",
                current_url,
                timeout=timeout,
                follow_redirects=False,
                headers={"User-Agent": "PlagiarismProvenancePrototype/1.0"},
            ) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if not location or hop >= max_redirects:
                        return _fallback_to_abstract(
                            candidate,
                            retrieved_at=retrieved_at,
                            status="blocked",
                            error=f"Too many or invalid redirects (status {response.status_code}).",
                        )
                    current_url = urljoin(current_url, location)
                    continue

                if response.status_code >= 400:
                    return _fallback_to_abstract(
                        candidate,
                        retrieved_at=retrieved_at,
                        status="blocked",
                        error=f"Remote server returned HTTP {response.status_code}.",
                    )

                mime = _extract_mime_type(response.headers.get("content-type", ""))
                if mime and mime not in _ALLOWED_CONTENT_TYPES:
                    return _fallback_to_abstract(
                        candidate,
                        retrieved_at=retrieved_at,
                        status="unsupported_content",
                        error=f"Unsupported content-type '{mime}'.",
                    )

                cl_header = response.headers.get("content-length")
                if cl_header and cl_header.isdigit() and int(cl_header) > byte_cap:
                    return _fallback_to_abstract(
                        candidate,
                        retrieved_at=retrieved_at,
                        status="unsupported_content",
                        error=f"Response exceeded {byte_cap} byte limit.",
                    )

                chunks: list[bytes] = []
                total = 0
                async for chunk in response.aiter_bytes():
                    total += len(chunk)
                    if total > byte_cap:
                        return _fallback_to_abstract(
                            candidate,
                            retrieved_at=retrieved_at,
                            status="unsupported_content",
                            error=f"Streamed body exceeded {byte_cap} byte limit.",
                        )
                    chunks.append(chunk)

                raw_bytes = b"".join(chunks)

                if mime == "application/pdf":
                    extracted_text = _extract_pdf_bytes_safely(raw_bytes)
                    html_date, html_date_type = None, "unknown"
                elif mime == "text/plain":
                    encoding = response.encoding or "utf-8"
                    extracted_text = raw_bytes.decode(encoding, errors="replace").strip()
                    html_date, html_date_type = None, "unknown"
                else:
                    encoding = response.encoding or "utf-8"
                    body_text = raw_bytes.decode(encoding, errors="replace")
                    extracted_text, html_date, html_date_type = _extract_html_text_and_date(
                        body_text, current_url
                    )

                if not extracted_text:
                    return _fallback_to_abstract(
                        candidate,
                        retrieved_at=retrieved_at,
                        status="empty_text",
                        error="No readable article text extracted.",
                    )

                norm_text = normalize_text(extracted_text)
                pub_at, date_type = _resolve_best_date(candidate, html_date, html_date_type)
                return FetchedSource(
                    source_id=str(uuid.uuid4()),
                    provider=candidate.provider,
                    title=candidate.title,
                    url=current_url,
                    canonical_url=canonicalize_url(current_url),
                    doi=normalize_doi(candidate.doi),
                    authors=candidate.authors,
                    venue=candidate.venue,
                    published_at=pub_at,
                    date_type=date_type,
                    retrieved_at=retrieved_at,
                    retrieval_status="success",
                    text=norm_text,
                    content_hash=_sha256_text(norm_text),
                    word_count=count_words(norm_text),
                )

        # Should not reach here due to loop return on hop >= max_redirects.
        return _fallback_to_abstract(
            candidate,
            retrieved_at=retrieved_at,
            status="blocked",
            error="Exceeded redirect limit.",
        )
    except SSRFError as exc:
        return _fallback_to_abstract(
            candidate,
            retrieved_at=retrieved_at,
            status="blocked",
            error=f"SSRF check blocked URL: {exc}",
        )
    except httpx.TimeoutException as exc:
        return _fallback_to_abstract(
            candidate,
            retrieved_at=retrieved_at,
            status="timeout",
            error=f"Fetch timed out: {exc}",
        )
    except Exception as exc:
        return _fallback_to_abstract(
            candidate,
            retrieved_at=retrieved_at,
            status="blocked",
            error=f"Fetch error: {exc}",
        )


def deduplicate_candidates(candidates: list[CandidateSource]) -> list[CandidateSource]:
    """Deduplicate discovery candidates by normalized DOI and canonical URL."""
    seen_dois: set[str] = set()
    seen_urls: set[str] = set()
    unique: list[CandidateSource] = []

    for cand in candidates:
        doi = normalize_doi(cand.doi)
        canon_url = canonicalize_url(cand.url) if cand.url else None
        if doi and doi in seen_dois:
            continue
        if canon_url and canon_url in seen_urls:
            continue
        if doi:
            seen_dois.add(doi)
        if canon_url:
            seen_urls.add(canon_url)
        unique.append(cand)
    return unique


async def fetch_and_deduplicate(
    candidates: list[CandidateSource],
    *,
    max_sources: int | None = None,
    concurrency: int = 5,
    timeout_seconds: float | None = None,
    max_bytes: int | None = None,
    client: httpx.AsyncClient | None = None,
    resolver: ResolverFn | None = None,
) -> list[FetchedSource]:
    """Fetch candidate URLs concurrently, deduplicating by DOI, URL, and text SHA-256."""
    limit = max_sources if max_sources is not None else settings.max_sources_per_scan
    deduped = deduplicate_candidates(candidates)[:limit]
    if not deduped:
        return []

    semaphore = asyncio.Semaphore(max(1, concurrency))
    owns_client = client is None
    active_client = client or httpx.AsyncClient(follow_redirects=False)

    async def _bounded_fetch(cand: CandidateSource) -> FetchedSource:
        async with semaphore:
            return await fetch_candidate(
                active_client,
                cand,
                timeout_seconds=timeout_seconds,
                max_bytes=max_bytes,
                resolver=resolver,
            )

    try:
        fetched = await asyncio.gather(*(_bounded_fetch(c) for c in deduped))
    finally:
        if owns_client:
            await active_client.aclose()

    # Final pass: deduplicate identical extracted texts by SHA-256 content hash.
    seen_hashes: set[str] = set()
    unique_fetched: list[FetchedSource] = []
    for item in fetched:
        if item.content_hash:
            if item.content_hash in seen_hashes:
                continue
            seen_hashes.add(item.content_hash)
        unique_fetched.append(item)
    return unique_fetched
