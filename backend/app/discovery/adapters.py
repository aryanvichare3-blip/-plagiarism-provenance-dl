"""Category-scoped discovery adapters for Brave, OpenAlex, and Crossref (Cookbook I1-05)."""

from __future__ import annotations

import asyncio
import re
from typing import Literal, Optional

import httpx
from pydantic import BaseModel, Field

from backend.app.config.categories import CategoryConfig, CategoryId, get_category
from backend.app.config.settings import settings
from backend.app.schemas.scan import DateType

_XML_TAG_RE = re.compile(r"<[^>]+>")
_DOI_PREFIX_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.IGNORECASE)

BRAVE_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
OPENALEX_ENDPOINT = "https://api.openalex.org/works"
CROSSREF_ENDPOINT = "https://api.crossref.org/works"

_PLACEHOLDER_KEYS = {"", "your_free_brave_key_here", "changeme"}


class CandidateSource(BaseModel):
    provider: Literal["brave", "openalex", "crossref"]
    external_id: Optional[str] = None
    title: str
    url: Optional[str] = None
    doi: Optional[str] = None
    abstract: Optional[str] = None
    authors: list[str] = Field(default_factory=list)
    venue: Optional[str] = None
    published_at: Optional[str] = None
    date_type: DateType = "unknown"
    query: str = ""


class ProviderWarning(BaseModel):
    code: str
    provider: str
    message: str


class DiscoveryResult(BaseModel):
    category: CategoryId
    providers_queried: list[str] = Field(default_factory=list)
    candidates: list[CandidateSource] = Field(default_factory=list)
    warnings: list[ProviderWarning] = Field(default_factory=list)


def normalize_doi(raw_doi: Optional[str]) -> Optional[str]:
    if not raw_doi:
        return None
    cleaned = _DOI_PREFIX_RE.sub("", raw_doi.strip()).strip().lower()
    return cleaned or None


def build_brave_query(query: str, site_filters: list[str]) -> str:
    """Append category Brave site: filters using OR grouping."""
    base = query.strip()
    filters = [f.strip() for f in site_filters if f.strip()]
    if not filters:
        return base
    if len(filters) == 1:
        return f"{filters[0]} {base}"
    return f"({' OR '.join(filters)}) {base}"


def reconstruct_openalex_abstract(inverted_index: Optional[dict[str, list[int]]]) -> Optional[str]:
    """Reconstruct readable abstract text from OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return None
    positions: dict[int, str] = {}
    for token, idxs in inverted_index.items():
        for idx in idxs:
            if isinstance(idx, int) and idx >= 0:
                positions[idx] = token
    if not positions:
        return None
    return " ".join(positions[i] for i in sorted(positions.keys()))


def _strip_xml_tags(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    cleaned = re.sub(r"\s+", " ", _XML_TAG_RE.sub(" ", raw)).strip()
    return cleaned or None


def _parse_crossref_date(item: dict) -> tuple[Optional[str], DateType]:
    for key in ("published-print", "published-online", "issued"):
        block = item.get(key)
        if not isinstance(block, dict):
            continue
        date_parts = block.get("date-parts")
        if not (isinstance(date_parts, list) and date_parts and isinstance(date_parts[0], list)):
            continue
        parts = date_parts[0]
        if not parts:
            continue
        try:
            year = int(parts[0])
            if len(parts) >= 3:
                return f"{year:04d}-{int(parts[1]):02d}-{int(parts[2]):02d}", "published"
            if len(parts) == 2:
                return f"{year:04d}-{int(parts[1]):02d}", "published"
            return f"{year:04d}", "published"
        except (TypeError, ValueError):
            continue
    return None, "unknown"


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, str | int],
    headers: dict[str, str] | None = None,
    max_retries: int = 2,
    base_delay: float = 0.25,
) -> dict:
    """GET JSON with exponential backoff on HTTP 429 / 5xx and network timeouts."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = await client.get(url, params=params, headers=headers)
            if response.status_code in (429, 500, 502, 503, 504):
                if attempt < max_retries:
                    await asyncio.sleep(base_delay * (2**attempt))
                    continue
                response.raise_for_status()
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            if exc.response.status_code not in (429, 500, 502, 503, 504) or attempt >= max_retries:
                raise
            await asyncio.sleep(base_delay * (2**attempt))
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            await asyncio.sleep(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc


class BraveSearchAdapter:
    """Brave Web Search API adapter with category site: OR filtering."""

    def __init__(self, api_key: str | None = None, *, base_delay: float = 0.25) -> None:
        raw_key = settings.brave_api_key if api_key is None else api_key
        self.api_key = raw_key.strip()
        self.base_delay = base_delay

    @property
    def is_configured(self) -> bool:
        return self.api_key.lower() not in _PLACEHOLDER_KEYS

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        category_cfg: CategoryConfig,
        *,
        count: int = 5,
    ) -> list[CandidateSource]:
        scoped_query = build_brave_query(query, category_cfg.brave_site_filters)
        data = await _get_json_with_retry(
            client,
            BRAVE_ENDPOINT,
            params={"q": scoped_query, "count": count},
            headers={"X-Subscription-Token": self.api_key, "Accept": "application/json"},
            base_delay=self.base_delay,
        )
        results = (data.get("web") or {}).get("results") or []
        candidates: list[CandidateSource] = []
        for item in results:
            url = item.get("url")
            title = (item.get("title") or "").strip()
            if not url or not title:
                continue
            age_date = item.get("page_age")
            pub_at = age_date if isinstance(age_date, str) and len(age_date) >= 4 else None
            date_type: DateType = "published" if pub_at else "unknown"
            candidates.append(
                CandidateSource(
                    provider="brave",
                    title=title,
                    url=url,
                    abstract=_strip_xml_tags(item.get("description")),
                    published_at=pub_at,
                    date_type=date_type,
                    query=scoped_query,
                )
            )
        return candidates


class OpenAlexAdapter:
    """Zero-key OpenAlex scholarly API adapter with optional concept filter."""

    def __init__(self, email: str | None = None, *, base_delay: float = 0.25) -> None:
        self.email = (settings.openalex_email if email is None else email).strip()
        self.base_delay = base_delay

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        category_cfg: CategoryConfig,
        *,
        per_page: int = 5,
    ) -> list[CandidateSource]:
        params: dict[str, str | int] = {"search": query, "per-page": per_page}
        if self.email:
            params["mailto"] = self.email
        if category_cfg.openalex_concept_id:
            params["filter"] = f"concepts.id:{category_cfg.openalex_concept_id}"

        data = await _get_json_with_retry(
            client,
            OPENALEX_ENDPOINT,
            params=params,
            headers={"Accept": "application/json"},
            base_delay=self.base_delay,
        )
        items = data.get("results") or []
        candidates: list[CandidateSource] = []
        for item in items:
            title = (item.get("display_name") or item.get("title") or "").strip()
            if not title:
                continue
            doi = normalize_doi(item.get("doi"))
            primary_loc = item.get("primary_location") or {}
            oa_info = item.get("open_access") or {}
            url = (
                oa_info.get("oa_url")
                or primary_loc.get("landing_page_url")
                or (f"https://doi.org/{doi}" if doi else None)
            )
            authors = [
                a["author"]["display_name"]
                for a in (item.get("authorships") or [])
                if isinstance(a, dict) and isinstance(a.get("author"), dict) and a["author"].get("display_name")
            ]
            pub_date = item.get("publication_date")
            if not pub_date and item.get("publication_year"):
                pub_date = str(item["publication_year"])
            date_type: DateType = "published" if pub_date else "unknown"
            source_obj = primary_loc.get("source") or {}
            venue = source_obj.get("display_name") if isinstance(source_obj, dict) else None
            candidates.append(
                CandidateSource(
                    provider="openalex",
                    external_id=item.get("id"),
                    title=title,
                    url=url,
                    doi=doi,
                    abstract=reconstruct_openalex_abstract(item.get("abstract_inverted_index")),
                    authors=authors,
                    venue=venue,
                    published_at=pub_date,
                    date_type=date_type,
                    query=query,
                )
            )
        return candidates


class CrossrefAdapter:
    """Zero-key Crossref REST API adapter sending a polite User-Agent header."""

    def __init__(self, email: str | None = None, *, base_delay: float = 0.25) -> None:
        self.email = (settings.crossref_email if email is None else email).strip()
        self.base_delay = base_delay

    def polite_headers(self) -> dict[str, str]:
        contact = self.email or "research-prototype@example.edu"
        return {
            "User-Agent": f"PlagiarismProvenancePrototype/1.0 (mailto:{contact})",
            "Accept": "application/json",
        }

    async def search(
        self,
        client: httpx.AsyncClient,
        query: str,
        category_cfg: CategoryConfig,
        *,
        rows: int = 5,
    ) -> list[CandidateSource]:
        del category_cfg  # Crossref routing is controlled at provider selection level.
        data = await _get_json_with_retry(
            client,
            CROSSREF_ENDPOINT,
            params={"query": query, "rows": rows},
            headers=self.polite_headers(),
            base_delay=self.base_delay,
        )
        items = (data.get("message") or {}).get("items") or []
        candidates: list[CandidateSource] = []
        for item in items:
            titles = item.get("title") or []
            title = (titles[0] if titles else "").strip()
            if not title:
                continue
            doi = normalize_doi(item.get("DOI"))
            url = item.get("URL") or (f"https://doi.org/{doi}" if doi else None)
            authors = []
            for author in item.get("author") or []:
                given = (author.get("given") or "").strip()
                family = (author.get("family") or "").strip()
                full = " ".join(p for p in (given, family) if p)
                if full:
                    authors.append(full)
            pub_date, date_type = _parse_crossref_date(item)
            venues = item.get("container-title") or []
            candidates.append(
                CandidateSource(
                    provider="crossref",
                    external_id=doi,
                    title=title,
                    url=url,
                    doi=doi,
                    abstract=_strip_xml_tags(item.get("abstract")),
                    authors=authors,
                    venue=venues[0] if venues else None,
                    published_at=pub_date,
                    date_type=date_type,
                    query=query,
                )
            )
        return candidates


async def discover_candidates(
    category_id: CategoryId,
    queries: list[str],
    *,
    include_web: bool = True,
    max_results_per_query: int = 5,
    brave_api_key: str | None = None,
    openalex_email: str | None = None,
    crossref_email: str | None = None,
    client: httpx.AsyncClient | None = None,
    retry_base_delay: float = 0.25,
) -> DiscoveryResult:
    """Query all external providers configured for ``category_id`` without crashing on failures."""
    category_cfg = get_category(category_id)
    result = DiscoveryResult(category=category_id)
    clean_queries = [q.strip() for q in queries if q.strip()]
    if not clean_queries or category_id == "local_only":
        return result

    brave = BraveSearchAdapter(api_key=brave_api_key, base_delay=retry_base_delay)
    openalex = OpenAlexAdapter(email=openalex_email, base_delay=retry_base_delay)
    crossref = CrossrefAdapter(email=crossref_email, base_delay=retry_base_delay)

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=settings.fetch_timeout_seconds)

    try:
        for provider in category_cfg.providers:
            if provider == "local_chroma":
                continue

            if provider == "brave":
                if not include_web:
                    continue
                if not brave.is_configured:
                    result.warnings.append(
                        ProviderWarning(
                            code="brave_not_configured",
                            provider="brave",
                            message="BRAVE_API_KEY is not configured; skipped Brave Search.",
                        )
                    )
                    continue

            result.providers_queried.append(provider)

            for query in clean_queries:
                try:
                    if provider == "brave":
                        found = await brave.search(
                            active_client, query, category_cfg, count=max_results_per_query
                        )
                    elif provider == "openalex":
                        found = await openalex.search(
                            active_client, query, category_cfg, per_page=max_results_per_query
                        )
                    elif provider == "crossref":
                        found = await crossref.search(
                            active_client, query, category_cfg, rows=max_results_per_query
                        )
                    else:
                        found = []
                    result.candidates.extend(found)
                except httpx.HTTPStatusError as exc:
                    status = exc.response.status_code
                    code = f"{provider}_rate_limited" if status == 429 else f"{provider}_error"
                    result.warnings.append(
                        ProviderWarning(
                            code=code,
                            provider=provider,
                            message=f"{provider} returned HTTP {status} for query '{query}'.",
                        )
                    )
                except Exception as exc:
                    result.warnings.append(
                        ProviderWarning(
                            code=f"{provider}_error",
                            provider=provider,
                            message=f"{provider} failed for query '{query}': {exc}",
                        )
                    )
    finally:
        if owns_client:
            await active_client.aclose()

    return result
