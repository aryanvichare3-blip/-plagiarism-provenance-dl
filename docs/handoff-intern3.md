# Engineering Handoff: Intern 1 → Intern 3
**Topic:** FastAPI Orchestration, Error/Status Mapping, Category UI, Provenance Rules & Deployment

Everything in **Intern 1's vertical slice** and the **Day-0 frontend/backend scaffold** is complete and verified (**44/44 backend tests passing**, **frontend `tsc -b && vite build` exit 0**, **live OpenAlex/Crossref/PDF fetch verified**). This document summarizes every module, contract, error code, and environment quirk you need to wire up the FastAPI backend, SQLite models, provenance graph, React UI, and Docker Compose.

---

## 1. Ready-to-Wire Modules From Intern 1

| Step in Orchestrator | Module & Function | Output |
|---|---|---|
| **0. Category lookup** | `backend.app.config.categories.get_category(category_id)` | `CategoryConfig` (`label`, `providers`, `thresholds`) |
| **1. File extraction** | `backend.app.ingestion.extractor.extract_text(file_bytes, filename)` | `ExtractionResult(text, file_type, page_count, warnings, sanitized_filename)` |
| **2. Canonical text & chunking** | `backend.app.ingestion.chunker.chunk_text(raw_text, min_words=150, max_words=250, overlap_words=40)` | `ChunkedDocument(normalized_text, word_count, sentences, chunks)` |
| **3. Query generation** | `backend.app.discovery.query_gen.generate_queries(text, bi_encoder=bge_model, max_queries=5)` | `list[str]` (3–5 diverse queries) |
| **4. Candidate discovery** | `await backend.app.discovery.adapters.discover_candidates(category_id, queries, include_web=opts.include_web)` | `DiscoveryResult(category, providers_queried, candidates, warnings)` |
| **5. Safe fetch & dedup** | `await backend.app.discovery.fetcher.fetch_and_deduplicate(discovery.candidates, max_sources=settings.max_sources_per_scan)` | `list[FetchedSource]` |

Also already in place for you:
- [settings.py](file:///e:/AnyTrack/backend/app/config/settings.py) — Pydantic Settings reading `.env`.
- [scan.py](file:///e:/AnyTrack/backend/app/schemas/scan.py) — Cookbook §3.1 frozen Pydantic v2 contracts (`CategoryId`, `MatchType`, `DateType`, `RetrievalStatus`, `ScanOptions`, `ScanCreateRequest`, `TextSpan`, `MatchScores`, `MatchRecord`, `SourceRecord`, `ProvenanceEdge`, `ScanResultResponse`).
- [categories.yaml](file:///e:/AnyTrack/backend/app/config/categories.yaml) — single source of truth for the **6 UI Category Selector options**.

---

## 2. Exact API & Error-Mapping Contracts

### 2.1 Mapping `ExtractionError` → HTTP Status
`extract_text()` raises `ExtractionError` with `.code` and `.status_code` already populated:
```python
from backend.app.ingestion.extractor import ExtractionError, extract_text

try:
    result = extract_text(file_bytes, upload.filename or "upload.txt")
except ExtractionError as exc:
    raise HTTPException(
        status_code=exc.status_code,  # 400 | 413 | 422
        detail={"code": exc.code, "message": str(exc)},
    ) from exc
```
- **Check `result.warnings`:** If a scanned/image-only PDF is uploaded, `result.text` is empty/whitespace and `result.warnings` contains `"Scanned/image PDFs without OCR are not supported"` — return HTTP **422** with that message (do not queue a 0-chunk scan).
- **Persist `result.sanitized_filename`**, never the raw client filename.
- **Persist `chunked.normalized_text`** as the immutable document text used by both backend matching and the frontend `SpanViewer` so `[start_offset, end_offset)` highlights always align identically.

### 2.2 Mapping `DiscoveryResult.warnings` & `FetchedSource` → `coverage` / `SourceRecord`
- **`DiscoveryResult.warnings`** items have `{code, provider, message}`. Notable codes:
  - `brave_not_configured` (informational — Brave is optional when `BRAVE_API_KEY` is blank/placeholder)
  - `brave_rate_limited`, `openalex_error`, `crossref_error` (mark coverage as `partial` and show banner)
- **`FetchedSource`** maps 1:1 to `SourceRecord`:
  - `retrieval_status`: already uses the frozen enum (`"success" | "blocked" | "timeout" | "unsupported_content" | "empty_text"`).
  - `date_type`: already uses `"published" | "updated" | "archive_capture" | "unknown"`.
  - **Strict provenance rule:** When `published_at` is `None` (`date_type == "unknown"`), **never** copy `retrieved_at` into `published_at` or orient a chronology edge using `retrieved_at`.
  - **Abstract fallback:** Check `fetched.used_abstract_fallback`. If `True`, `fetched.text` contains the OpenAlex/Crossref abstract (useful evidence even when full text was blocked/paywalled), so include it in matching and surface a small UI badge like *"Abstract only (full text unavailable)"*.
  - **Live note:** `fetcher.py` now supports **open-access `application/pdf`** fetching (capped at **5 MB** and **40 pages** via `pymupdf`) in addition to HTML (`trafilatura`) and plain text — live smoke test extracted full text from ACL Anthology PDFs (6,995–8,908 words)!

### 2.3 Async / Threadpool Concurrency Warning
Do **not** run `extract_text`, `chunk_text`, `generate_queries`, or PyTorch inference directly inside an `async def` FastAPI handler without offloading:
- `discover_candidates` & `fetch_and_deduplicate` are **async I/O** (`await`).
- CPU-bound stages (`extract_text`, `chunk_text`, `generate_queries`, Bi-Encoder, Cross-Encoder, span alignment) should run via `asyncio.to_thread(...)` or a single-worker `ThreadPoolExecutor` so `GET /api/v1/scans/{scan_id}` polling and `/health` stay responsive on CPU laptops.

### 2.4 Deletion & SQLite Cascade Checklist
- Enable on **every** SQLite connection: `PRAGMA foreign_keys = ON;`, `PRAGMA journal_mode = WAL;`.
- Inside `DELETE /api/v1/scans/{scan_id}`, purge **both** ChromaDB `scan_passages` (via Intern 2's `delete_scan_vectors(scan_id)`) **and** the SQLite `Scan` row, returning `204 No Content`. Never delete from `local_corpus_passages`.

---

## 3. Frontend Scaffold Notes (`e:\AnyTrack\frontend`)
Preserved **upstream `origin/intern-1` `frontend/` files untouched** so there is zero merge churn on your Day-0 setup:
- **React 19.3.1 · Vite 8.4.3 · TypeScript ~7.0.2 · Tailwind v4.3.5 (`@tailwindcss/vite`)**
- **Heads-up on `reactflow` vs `@xyflow/react`:** Upstream `frontend/package.json` currently lists `reactflow: "^11.11.4"` alongside `react: "^19.3.1"`. If React 19 peer-dependency warnings/errors appear when wiring `ProvenanceGraph.tsx`, upgrade to `@xyflow/react` (`npm install @xyflow/react`).
- **Note for Windows PowerShell:** Run `npm.cmd` (not `npm`) because PowerShell execution policy blocks `npm.ps1`.
- **UI copy / ethical guardrail:** Always display the non-verdict disclaimer (`ScanResultResponse.disclaimer`) and use neutral terms (*"Exact verbatim overlap"*, *"Near-verbatim overlap"*, *"Semantic candidate — human review required"*, *"Chronology hypothesis"*).

---

## 4. Docker Compose Notes
When authoring `docker-compose.yml`:
- Mount `./data/hf_cache:/data/hf_cache` and set `HF_HOME=/data/hf_cache` so models are not re-downloaded on every container restart.
- Mount `./data/sqlite` and `./data/chroma`.
- Install PyTorch CPU wheel in `backend/Dockerfile` (`--index-url https://download.pytorch.org/whl/cpu`) to avoid pulling 2+ GB CUDA layers.
- Proxy `/api` from Nginx (port `3000`) to `backend:8000` (and keep `FRONTEND_ORIGIN` CORS configured for local Vite dev on `http://localhost:5173`).

---

## 5. Useful Commands
```powershell
# Run backend tests (44 passing)
.\.venv\Scripts\python.exe -m pytest -v

# Check frontend build (exit 0)
cd frontend; npm.cmd run build; cd ..

# Run live discovery + PDF/HTML fetcher smoke test
.\.venv\Scripts\python.exe -u evaluation\smoke_test_live.py
```
