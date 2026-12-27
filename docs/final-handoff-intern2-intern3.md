# Final Handoff Document: Intern 1 → Intern 2 & Intern 3

| Field | Value |
|---|---|
| **Repository** | `https://github.com/aryanvichare3-blip/-plagiarism-provenance-dl.git` |
| **Branch** | `intern-1` (based on Day-0 commit `84b8cc1`) |
| **Status** | **Intern 1 complete & verified** — ready to pull, merge, and build on |
| **Tests** | **44 / 44 passing** (`pytest -v`, offline, zero network needed) |
| **Frontend Build** | **Passing** (`tsc -b && vite build`, exit 0, upstream `frontend/` untouched) |
| **Live Checks** | Real `BAAI/bge-small-en-v1.5` (384-d) seeding + `KeyBERT` reuse + live OpenAlex/Crossref/PDF fetch **all passed** |
| **Companion Docs** | [layman-guide.md](layman-guide.md) · [handoff-intern2.md](handoff-intern2.md) · [handoff-intern3.md](handoff-intern3.md) · [intern1-progress-report.md](intern1-progress-report.md) · [PRD.md](../PRD.md) |

---

## 1. Quick Start After Pulling `intern-1`

```powershell
# 1. Pull latest branch
git fetch origin
git checkout intern-1
git pull origin intern-1

# 2. Backend venv (Python 3.11+, install CPU torch first to avoid 2+ GB CUDA wheels)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r backend\requirements.txt

# 3. Verify all Intern 1 tests (44/44, no downloads or API keys needed)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Seed local ChromaDB corpus with real BAAI/bge-small-en-v1.5 vectors (~130 MB download first time)
$env:HF_HOME = ".\data\hf_cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
.\.venv\Scripts\python.exe -u evaluation\seed_corpus.py --reset --export-jsonl data/sample_docs/seed_corpus.jsonl

# 5. Optional: Live zero-key OpenAlex + Crossref + PDF/HTML fetch smoke test
.\.venv\Scripts\python.exe -u evaluation\smoke_test_live.py
```

*(Note: `data/chroma/` and `data/hf_cache/` are gitignored, so each teammate runs Step 4 once locally. `data/sample_docs/seed_corpus.jsonl` **is** committed in the repo for easy inspection and eval fixture creation.)*

---

## 2. What Intern 1 Delivered

| Area | Files | What It Provides |
|---|---|---|
| **Category Routing** | `backend/app/config/categories.yaml`, `backend/app/config/categories.py`, `backend/app/config/settings.py` | 6 categories (`cs_ai`, `biomedical`, `business_law`, `humanities`, `general_web`, `local_only`) with provider routing, OpenAlex concept IDs, Brave `site:` filters, and tuned starting thresholds. |
| **Shared Schemas (stub)** | `backend/app/schemas/scan.py` | Cookbook §3.1 frozen Pydantic v2 contracts (`CategoryId`, `MatchType`, `DateType`, `RetrievalStatus`, `ScanOptions`, `ScanCreateRequest`, `TextSpan`, `MatchScores`, `MatchRecord`, `SourceRecord`, `ProvenanceEdge`, `ScanResultResponse`). |
| **Document Extraction** | `backend/app/ingestion/extractor.py` | `extract_text(file_bytes, filename) -> ExtractionResult`. `.txt` (UTF-8/BOM + binary check), `.pdf` (`import pymupdf`, scanned-PDF warning, encrypted/corrupt checks), `.docx` (paragraphs + tables in body order, merged-cell dedup), magic-byte checks, filename sanitization, 10 MB limit, structured `ExtractionError(code, status_code)`. |
| **Offset-Safe Chunking** | `backend/app/ingestion/chunker.py` | `chunk_text(raw_text, min_words=150, max_words=250, overlap_words=40) -> ChunkedDocument`. Canonical NFC + `\n`, `pysbd` sentences, overlapping chunks, long-sentence fallback, normalized SHA-256 hashes, exact `normalized_text[start:end] == text` invariant. |
| **Query Generation** | `backend/app/discovery/query_gen.py` | `generate_queries(text, bi_encoder=loaded_model, max_queries=5)`. Start/middle/end sampling, KeyBERT MMR (`diversity=0.6`), dedup, short-text fallback. **Reuses Intern 2's loaded BGE model.** |
| **Category Discovery** | `backend/app/discovery/adapters.py` | `discover_candidates(category_id, queries, include_web=True)`. OpenAlex (`concepts.id`, abstract reconstruction), Crossref (polite `User-Agent`, date parsing), optional Brave (`(site:a OR site:b)` OR grouping, skips cleanly if key unset), exponential backoff (max 2 retries), fault isolation. |
| **SSRF-Safe Fetcher** | `backend/app/discovery/fetcher.py` | `fetch_and_deduplicate(candidates)`. Hop-by-hop SSRF block (schemes, creds, IPv4/IPv6/IPv4-mapped private/loopback/link-local/reserved + manual redirects max 3 hops), 10 s timeout, streaming 5 MB cap, HTML (`trafilatura`) + plain text + open-access PDF (max 40 pages), URL/DOI/SHA-256 dedup, strict `date_type="unknown"` fallback (never copies `retrieved_at`), abstract fallback. |
| **Offline Corpus Seeder** | `evaluation/seed_corpus.py`, `data/sample_docs/seed_corpus.jsonl` | 90 curated docs (15/category × 6 categories) chunked via `chunker.py` and upserted into ChromaDB `local_corpus_passages` (`hnsw:space="cosine"`). |
| **Tests & Live Check** | `backend/tests/test_*.py` (7 files, 44 tests), `evaluation/smoke_test_live.py`, `pytest.ini` | Full unit + E2E integration coverage (offline) + live API smoke test script. |

---

## 3. Verified Real-World Benchmarks (Already Tested)

- **ChromaDB `local_corpus_passages` (real `BAAI/bge-small-en-v1.5`, 384-d):**
  - `90` documents / `90` passages indexed cleanly.
  - `cs_ai` query (`"dense bi-encoder approximate nearest neighbor retrieval"`): *Dense Passage Retrieval Architectures* = **`0.8366`** (vs `0.7034` / `0.7020`).
  - `biomedical` query (`"lipid nanoparticle mRNA vaccine delivery"`): *mRNA Vaccine Lipid Nanoparticle Delivery* = **`0.8755`** (vs `0.6256` / `0.6243`).
- **Real `KeyBERT` model reuse:** Zero second model download when passing `bi_encoder=encoder`.
- **Live OpenAlex + Crossref + Fetcher (`smoke_test_live.py`, zero API keys):**
  - Both OpenAlex `concepts.id` filters (`C41008148`, `C71924100`) and Crossref returned real papers with **0 warnings**.
  - **4 / 4 full-text fetches succeeded** (ACL Anthology PDFs: **8,908**, **6,995**, **7,213** words + Crossref HTML: **212** words).

---

## 4. Direct Checklist for Intern 2 (ChromaDB, Neural Pipeline & Eval)

Full detail: [handoff-intern2.md](handoff-intern2.md).

1. **Build `backend/app/db/chroma_store.py`** using the exact metadata schema already in `local_corpus_passages`:
   `category`, `source_id`, `scan_id`, `start_offset`, `end_offset`, `title`, `url`, `published_at`, `date_type`, `text_hash` (`hnsw:space="cosine"`). Include `delete_scan_vectors(scan_id)` targeting **only** `scan_passages` (never `local_corpus_passages`).
2. **Always pass your loaded singleton `BAAI/bge-small-en-v1.5` into `generate_queries(..., bi_encoder=encoder)`** — otherwise KeyBERT loads a second model.
3. **Preserve offsets strictly:** Compute all span alignments against `chunked.normalized_text` (never mutate/collapse whitespace before slicing).
4. **Watch these 4 neural gotchas:**
   - `sentence-transformers 6.3.0`: use `encoder.get_embedding_dimension()` (not deprecated `get_sentence_embedding_dimension()`).
   - `bge-small-en-v1.5`: cosine scores cluster in `[0.60, 1.00]`; keep symmetric mode and filter by category.
   - `ms-marco-MiniLM-L6-v2`: trained for asymmetric retrieval — store raw logit + sigmoid and calibrate per category on `PAWS` / `STS-B` / `corpus_100.jsonl`.
   - `exact_matcher.py`: match at **sentence hash + 8-word shingle** granularity (not chunk hashes alone) so short verbatim copies inside edited chunks are caught.
5. **Build `evaluation/corpus_100.jsonl` & `evaluation/run_eval.py`** and tune `categories.yaml` thresholds from false positives.

---

## 5. Direct Checklist for Intern 3 (FastAPI, Provenance, React UI & Docker)

Full detail: [handoff-intern3.md](handoff-intern3.md).

1. **Pipeline wiring order in `orchestrator.py`:**
   `get_category` → `extract_text` → `chunk_text` → `generate_queries(bi_encoder=...)` → `await discover_candidates(...)` → `await fetch_and_deduplicate(...)` → Intern 2's recall/rerank/align → `graph_builder.py`.
2. **Error & warning mapping:**
   - Map `ExtractionError.status_code` (`400`/`413`/`422`) and `.code` directly to HTTP errors.
   - Reject scanned/image-only PDFs (empty text + warning `"Scanned/image PDFs without OCR are not supported"`) with HTTP `422`.
   - Store `result.sanitized_filename` (never raw client filename) and `chunked.normalized_text` as the document text served to `SpanViewer`.
   - `FetchedSource` already uses your frozen `retrieval_status` and `date_type` enums — **never** substitute `retrieved_at` for `published_at`, and badge `used_abstract_fallback=True` honestly (*"Abstract only"*).
3. **Keep FastAPI non-blocking:** Run CPU-bound stages (`extract_text`, `chunk_text`, `generate_queries`, PyTorch inference) via `asyncio.to_thread` / single-worker `ThreadPoolExecutor`, while awaiting `discover_candidates` and `fetch_and_deduplicate`.
4. **SQLite & atomic deletion:** Set `PRAGMA foreign_keys = ON;` and `PRAGMA journal_mode = WAL;` on every connection. `DELETE /api/v1/scans/{scan_id}` must purge both ChromaDB `scan_passages` and SQLite rows (`204 No Content`).
5. **Frontend note (important):** Upstream `origin/intern-1` `frontend/` was preserved **100% untouched** (`reactflow: "^11.11.4"` alongside `react: "^19.3.1"`). If React 19 peer-dep conflicts appear, switch to `@xyflow/react`. On Windows PowerShell, use `npm.cmd` (not `npm`).
6. **Docker Compose:** Mount `./data/hf_cache:/data/hf_cache` (`HF_HOME=/data/hf_cache`), `./data/sqlite`, `./data/chroma`, and install CPU PyTorch wheels inside `backend/Dockerfile`.

---

## 6. Notes on Environment & Housekeeping
- **Windows import speed:** First cold import of `torch` + `transformers` + `sentence_transformers` took ~159 s on this machine (~25.6 s warm). Pre-load models once at FastAPI lifespan startup.
- **No paid APIs needed:** OpenAlex, Crossref, and local ChromaDB run with zero keys; Brave Search is cleanly optional (`brave_not_configured` warning when blank).
- **Pre-existing `0.26.0` empty file:** Removed before committing.
- **Upstream `intern-2` check:** `origin/intern-2` only differed from `origin/intern-1` by a 1-line `test.py`, so merging `intern-1` will be conflict-free.
- **Ethical guardrail (non-negotiable):** Always display `ScanResultResponse.disclaimer` and use neutral phrasing (*"textual overlap"*, *"candidate — human review required"*, *"chronology hypothesis"*), never plagiarism guilt verdicts.
