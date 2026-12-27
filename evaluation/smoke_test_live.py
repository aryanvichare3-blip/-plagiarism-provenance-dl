"""Live smoke test for zero-key OpenAlex, Crossref, and SSRF-safe web fetcher."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.discovery.adapters import discover_candidates
from backend.app.discovery.fetcher import fetch_and_deduplicate


async def main() -> None:
    print("=== 1. OPENALEX + CROSSREF (cs_ai) ===")
    res_cs = await discover_candidates(
        "cs_ai",
        ["dense passage retrieval"],
        include_web=False,
        max_results_per_query=3,
    )
    print("providers_queried:", res_cs.providers_queried)
    print("candidate_count:", len(res_cs.candidates))
    print("warnings:", [w.model_dump() for w in res_cs.warnings])
    for c in res_cs.candidates:
        abs_len = len(c.abstract or "")
        print(
            f"  [{c.provider}] {c.title[:65]} | date={c.published_at} ({c.date_type}) "
            f"| doi={c.doi} | abs_len={abs_len} | url={c.url}"
        )

    print("\n=== 2. OPENALEX + CROSSREF (biomedical) ===")
    res_bio = await discover_candidates(
        "biomedical",
        ["mRNA lipid nanoparticle"],
        include_web=False,
        max_results_per_query=2,
    )
    print("candidate_count:", len(res_bio.candidates))
    print("warnings:", [w.model_dump() for w in res_bio.warnings])
    for c in res_bio.candidates:
        abs_len = len(c.abstract or "")
        print(
            f"  [{c.provider}] {c.title[:65]} | date={c.published_at} ({c.date_type}) "
            f"| doi={c.doi} | abs_len={abs_len}"
        )

    if res_cs.candidates:
        print("\n=== 3. SSRF-SAFE FETCH & DEDUPLICATE (top 4 cs_ai) ===")
        fetched = await fetch_and_deduplicate(
            res_cs.candidates[:4],
            max_sources=4,
            concurrency=2,
            timeout_seconds=10.0,
        )
        for f in fetched:
            print(
                f"  [{f.provider}] status={f.retrieval_status} fallback={f.used_abstract_fallback} "
                f"words={f.word_count} date={f.published_at} ({f.date_type}) err={f.error}"
            )


if __name__ == "__main__":
    asyncio.run(main())
