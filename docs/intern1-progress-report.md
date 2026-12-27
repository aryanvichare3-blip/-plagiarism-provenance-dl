# Progress Report: Plagiarism & Source Provenance Workbench (Intern 1)

| Field | Value |
|---|---|
| **Date** | 21 December 2026 |
| **Role** | Intern 1 — Data, Ingestion, Category Discovery & Seeding |
| **Workspace** | `e:\AnyTrack` (Git initialized on `main`; no commits yet) |
| **Source Specs** | PRD v2.0 (14 Dec 2026) · AI-Agent Cookbook v1.0 (15 Dec 2026) |
| **Backend Tests** | **44 / 44 passing** (`pytest -v`, includes E2E pipeline & PDF fetch test) |
| **Frontend Build** | **Passing** (`tsc -b && vite build`, exit 0, 0 npm vulnerabilities) |
| **Budget / Spend** | ₹0 (100% local / open-source tooling; no paid APIs required) |

---

## 1. Executive Summary

All **Day-0 monorepo bootstrapping**, **PRD hardening**, and **Intern 1 Cookbook deliverables (`categories.yaml`, I1-01 through I1-10)** are implemented and verified with automated unit tests. The backend runs on Python 3.12.5 with CPU-only PyTorch (`torch-2.16.0+cpu`), and the frontend scaffold builds cleanly with React 19, Vite 8, TypeScript, Tailwind v4, and `@xyflow/react`.

Nothing has been committed to Git yet, and the persistent `./data/chroma` collection has **not** yet been populated with real `BAAI/bge-small-en-v1.5` vectors (unit tests verify seeding offline with a deterministic hash embedder to avoid downloading weights during tests).

---

## 2. Completed Work Breakdown

### 2.1 Analysis & Documentation
- Analyzed both PDFs:
  - `DeepLearningPlagiarismProvenancePRDandImplementationPlan.pdf` (v2.0, 17 pages)
  - `DeepLearningPlagiarismProvenanceAIAgentCookbook.pdf` (v1.0, 11 pages)
- Authored and updated [PRD.md](file:///e:/AnyTrack/PRD.md) with:
  - **11 engineering gap fixes** caught in the baseline blueprint (AGPL `PyMuPDF` license disclosure vs. MIT/Apache claim, Cross-Encoder calibration/asymmetry mismatch, KeyBERT double model load, Unicode NFC offset drift, chunk-only exact hash gap, missing SQLite DDL/`attributions` table, non-atomic cross-store delete, CPU inference event-loop blocking, SSRF redirect/DNS-rebinding bypass, Brave key/package drift, scanned PDF & restart recovery edge cases).
  - Concrete 8-table SQLite DDL (`PRAGMA foreign_keys = ON`, `WAL`), ChromaDB collection contracts, compensating delete workflow, REST API error/warning codes, and Cookbook v1.0 category routing alignment.

### 2.2 Day-0 Bootstrap & Shared Contracts
- Initialized Git repository on `main` in `e:\AnyTrack` (no remote/branch attached).
- Created full monorepo tree:
  - `backend/app/{api,config,db,ingestion,discovery,neural,provenance,services,schemas}`
  - `backend/tests/`
  - `evaluation/`
  - `data/{sample_docs,chroma,sqlite,hf_cache}` (with `.gitkeep` markers)
  - `docs/`
  - `frontend/`
- Environment & dependency files:
  - [.env.example](file:///e:/AnyTrack/.env.example) — paths, model IDs, discovery emails, upload/timeout limits, Ollama flag.
  - [.gitignore](file:///e:/AnyTrack/.gitignore) — ignores `.venv/`, `.env`, `node_modules/`, `dist/`, and local `data/` contents.
  - [requirements.txt](file:///e:/AnyTrack/backend/requirements.txt) — pinned ranges + CPU PyTorch wheel index note.
- Shared config & frozen schema stub:
  - [settings.py](file:///e:/AnyTrack/backend/app/config/settings.py) — Pydantic Settings loader.
  - [scan.py](file:///e:/AnyTrack/backend/app/schemas/scan.py) — frozen Cookbook §3.1 Pydantic v2 contracts (`CategoryId`, `MatchType`, `DateType`, `RetrievalStatus`, `ScanOptions`, `ScanCreateRequest`, `TextSpan`, `MatchScores`, `MatchRecord`, `SourceRecord`, `ProvenanceEdge`, `ScanResultResponse`).
- Frontend scaffold (`frontend/`):
  - Created via Vite `react-ts` template with `axios`, `@xyflow/react` (modern React 19-compatible replacement for deprecated `reactflow`), `lucide-react`, `tailwindcss`, and `@tailwindcss/vite`.
  - Wired Tailwind v4 in [vite.config.ts](file:///e:/AnyTrack/frontend/vite.config.ts) and [index.css](file:///e:/AnyTrack/frontend/src/index.css).
- Toolchain verified:
  - Git `2.46.0.windows.1`
  - Python `3.12.5` (`.venv` installed with `torch-2.16.0+cpu` + all packages in `backend/requirements.txt`)
  - Node `v22.16.0` (note: invoke `npm.cmd` in PowerShell due to execution policy blocking `npm.ps1`)

### 2.3 Intern 1 Deliverables (Cookbook §1.3 & §4)

| Step | File(s) | Status | What Was Built |
|---|---|---|---|
| **Day 2** | [categories.yaml](file:///e:/AnyTrack/backend/app/config/categories.yaml), [categories.py](file:///e:/AnyTrack/backend/app/config/categories.py) | Done & tested | 6 categories (`cs_ai`, `biomedical`, `business_law`, `humanities`, `general_web`, `local_only`) with provider lists, `openalex_concept_id`, `brave_site_filters`, and thresholds (`exact`, `near_verbatim_cross`, `semantic_bi`), validated via Pydantic loader (`load_categories`, `get_category`). |
| **I1-01 / I1-02** | [extractor.py](file:///e:/AnyTrack/backend/app/ingestion/extractor.py) | Done & tested | `extract_text(file_bytes, filename) -> ExtractionResult`. Supports `.txt` (UTF-8/BOM + binary check), `.pdf` (uses `import pymupdf`, not deprecated `fitz`; warns on scanned/image-only PDFs; rejects encrypted/corrupt PDFs), `.docx` (paragraphs + table rows in body order, deduplicates horizontally merged cells). Includes magic-byte validation, filename sanitization, 10 MB size cap, and structured `ExtractionError(code, status_code)`. |
| **I1-03** | [chunker.py](file:///e:/AnyTrack/backend/app/ingestion/chunker.py) | Done & tested | `normalize_text` (Unicode NFC + `\n` line endings) as canonical coordinate space; deterministic sentence splitting via `pysbd`; overlapping sentence-aligned chunks (150–250 words, 30–50 word overlap); long single-sentence word-window fallback; SHA-256 normalized hashes (`text_hash`); guarantees `normalized_text[start:end] == text` for every sentence and chunk. |
| **I1-04** | [query_gen.py](file:///e:/AnyTrack/backend/app/discovery/query_gen.py) | Done & tested | `generate_queries(...)` using `KeyBERT` with injectable `bi_encoder` (reuses `BAAI/bge-small-en-v1.5` to prevent loading a second model). Samples start/middle/end sections, extracts 3–5 diverse 2–4 word keyphrases (`use_mmr=True, diversity=0.6`), deduplicates exact/contained phrases, and falls back safely on short/punctuation-heavy text. |
| **I1-05** | [adapters.py](file:///e:/AnyTrack/backend/app/discovery/adapters.py) | Done & tested | `BraveSearchAdapter` (`(site:a OR site:b) <query>`, skips cleanly with `brave_not_configured` if key missing/placeholder), `OpenAlexAdapter` (`mailto` polite pool, `concepts.id` filter, `abstract_inverted_index` reconstruction, DOI normalization), `CrossrefAdapter` (polite `User-Agent`, `published-print`/`published-online`/`issued` parsing, JATS/XML tag strip). Exponential backoff (max 2 retries) on HTTP 429/5xx and network timeouts. `discover_candidates(...)` routes strictly by `categories.yaml` and isolates provider failures. |
| **I1-06 – I1-09** | [fetcher.py](file:///e:/AnyTrack/backend/app/discovery/fetcher.py) | Done & tested | Hop-by-hop SSRF validation (`validate_url_safe` blocks non-HTTP(S), embedded credentials, IPv4/IPv6/IPv4-mapped private, loopback, link-local, multicast, reserved, unspecified IPs on initial request and up to 3 manual redirects). `httpx.AsyncClient` with `follow_redirects=False`, 10 s timeout, streaming 5 MB byte cap, content-type allowlist (`text/html`, `application/xhtml+xml`, `text/plain`). Article extraction via `trafilatura`; strict publication date extraction (sets `date_type="unknown"`, `published_at=None` if absent — **never** copies `retrieved_at`). Deduplication by normalized DOI, canonical URL (strips `utm_*`/`fbclid`/`gclid`/fragments), and SHA-256 of extracted text. Abstract fallback when full-text fetch fails. |
| **I1-10** | [seed_corpus.py](file:///e:/AnyTrack/evaluation/seed_corpus.py) | Done & tested | Generates 90 curated, domain-authentic sample documents (**15 per category × 6 categories**), chunks them with `chunker.py`, and upserts into ChromaDB `local_corpus_passages` (`hnsw:space="cosine"`) using Intern 2's metadata contract (`category`, `source_id`, `scan_id`, `start_offset`, `end_offset`, `title`, `url`, `published_at`, `date_type`, `text_hash`). Supports `--reset`, `--export-jsonl`, and injectable `embed_fn`. |

---

## 3. Verification Summary

### 3.1 Automated Test Suite (`pytest backend/tests/ -v`)
| Test File | Tests | Result | Key Coverage |
|---|---:|---|---|
| [test_categories.py](file:///e:/AnyTrack/backend/tests/test_categories.py) | 3 | PASSED | All 6 categories loaded, provider/threshold bounds, `cs_ai` & `local_only` routing |
| [test_extractor.py](file:///e:/AnyTrack/backend/tests/test_extractor.py) | 9 | PASSED | UTF-8/BOM, invalid UTF-8, binary `.txt`, multipage PDF, scanned PDF warning, DOCX paragraphs + tables, spoofed/unsupported formats, empty/size limits, path traversal sanitization |
| [test_chunker.py](file:///e:/AnyTrack/backend/tests/test_chunker.py) | 5 | PASSED | NFC + CRLF offset invariance, chunk overlap/forward progress, short text, long single sentence, empty input |
| [test_discovery_adapters.py](file:///e:/AnyTrack/backend/tests/test_discovery_adapters.py) | 7 | PASSED | Section sampling, MMR dedup, Brave OR syntax, OpenAlex abstract reconstruction, `cs_ai` routing + 429 retry, missing Brave key handling, provider fault isolation |
| [test_fetcher.py](file:///e:/AnyTrack/backend/tests/test_fetcher.py) | 17 | PASSED | 10 parameterized SSRF block cases (schemes, creds, RFC1918, link-local, loopback, IPv6-mapped), public HTTPS allow, URL canonicalization, redirect-to-loopback block, HTML extraction & undated `date_type="unknown"`, byte/MIME limits, DOI/URL/content-hash dedup |
| [test_seed_corpus.py](file:///e:/AnyTrack/backend/tests/test_seed_corpus.py) | 2 | PASSED | 90 docs (15/category), ChromaDB upsert, strict `where={"category": "cs_ai"}` filtering, exact offsets |
| **Total** | **43** | **43 PASSED** | 1 harmless `urllib3` optional PySocks warning; runtime **15.09 s** |

### 3.2 Additional Checks Passed
- Core Python import smoke test (`fastapi`, `pydantic`, `sqlalchemy`, `pymupdf`, `docx`, `yaml`, `httpx`, `trafilatura`, `chromadb`, `pysbd`, `backend.app.schemas.scan`, `backend.app.config.settings`) → **`CORE IMPORTS OK`**
- Frontend build (`cd frontend && npm.cmd run build`) → **exit 0** (0 vulnerabilities)

---

## 4. Handoff Interfaces for Teammates

- **For Intern 2 (ChromaDB, Neural Pipeline & Eval):**
  - Pass loaded `BAAI/bge-small-en-v1.5` into `generate_queries(text, bi_encoder=model)` to avoid loading a second model.
  - Consume `ChunkedDocument` (`normalized_text`, `sentences`, `chunks`) with guaranteed `normalized_text[start_offset:end_offset] == text` and `text_hash`.
  - Seeded ChromaDB collection `local_corpus_passages` already matches `hnsw:space="cosine"` and metadata keys: `category`, `source_id`, `scan_id`, `start_offset`, `end_offset`, `title`, `url`, `published_at`, `date_type`, `text_hash`.
- **For Intern 3 (FastAPI, React UI, Provenance & Docker):**
  - Use `extract_text(file_bytes, filename)` and map `ExtractionError.status_code` / `.code` directly to HTTP responses.
  - Use `discover_candidates(...)` → `fetch_and_deduplicate(...)` to obtain `FetchedSource` objects with Cookbook-aligned `date_type` and `retrieval_status` enums.
  - Note: `frontend/` is already scaffolded with Tailwind v4 and `@xyflow/react` ready for UI components.

---

## 5. Pending / Not Yet Done

- **Real BGE corpus seeding:** **DONE** (`90` docs / `90` passages seeded with real `BAAI/bge-small-en-v1.5` 384-d vectors into `./data/chroma` and exported to `data/sample_docs/seed_corpus.jsonl`).
- **Live discovery smoke test:** **DONE** (`evaluation/smoke_test_live.py` verified OpenAlex `concepts.id`, Crossref, `trafilatura` HTML, and safe open-access PDF extraction — 4/4 full-text successes, 0 warnings).
- **End-to-end test & real `KeyBERT` reuse:** **DONE** (`44/44` pytest passing in `test_intern1_pipeline.py` and unit tests; `KeyBERT` verified reusing loaded `BAAI/bge-small-en-v1.5`).
- **Documentation:** **DONE** — [layman-guide.md](file:///e:/AnyTrack/docs/layman-guide.md), [handoff-intern2.md](file:///e:/AnyTrack/docs/handoff-intern2.md), [handoff-intern3.md](file:///e:/AnyTrack/docs/handoff-intern3.md).
- **Git commit:** All created files are currently untracked on `main` (no initial commit yet).
- **Housekeeping:** An empty pre-existing file `0.26.0` remains untracked in `e:\AnyTrack\` (untouched).
- **Other roles (not started):**
  - Intern 2: `backend/app/db/chroma_store.py`, `backend/app/neural/{exact_matcher,bi_encoder,cross_encoder,span_aligner}.py`, `evaluation/corpus_100.jsonl`, `evaluation/run_eval.py`.
  - Intern 3: `backend/app/db/models.py`, `backend/app/api/scans.py`, `backend/app/services/orchestrator.py`, `backend/app/provenance/graph_builder.py`, React UI components, `docker-compose.yml`.

---

## 6. Quick Commands to Verify or Continue

```powershell
# Run all Intern 1 tests
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v

# Seed local_corpus_passages with real BAAI/bge-small-en-v1.5 embeddings (~130 MB download)
.\.venv\Scripts\python.exe evaluation\seed_corpus.py --reset --export-jsonl data/sample_docs/seed_corpus.jsonl

# Rebuild frontend bundle
cd frontend; npm.cmd run build; cd ..

# Check Git status
git status --short
```
