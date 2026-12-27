# PRD: Plagiarism & Source Provenance Workbench (Deep Learning Edition)

> **Purpose:** Agent-executable Product Requirement Document & Engineering Specification distilled from [DeepLearningPlagiarismProvenancePRDandImplementationPlan.pdf](file:///c:/Users/abbsw/Downloads/DeepLearningPlagiarismProvenancePRDandImplementationPlan.pdf) (v2.0, 14 December 2026) and aligned with [DeepLearningPlagiarismProvenanceAIAgentCookbook.pdf](file:///c:/Users/abbsw/Downloads/DeepLearningPlagiarismProvenanceAIAgentCookbook.pdf) (v1.0, 15 December 2026).
>
> **Active Role:** **Intern 1 — Data, Ingestion, Category Discovery & Seeding**.
>
> **Core Ethical & Scientific Principle (Non-Negotiable):** This system is a local-first research prototype that surfaces *evidence* of textual similarity and *hypothesized* source provenance. It **must never** declare plagiarism guilt, assign accusatory labels (e.g., `"92% plagiarized"`), or present a neural similarity score as an automated verdict.

---

## 0. Cookbook v1.0 Alignment & Intern 1 Execution Scope

The AI-Agent Cookbook introduces **category-scoped routing** (`backend/app/config/categories.yaml`) and splits implementation across 3 interns against shared frozen contracts (`app/schemas/scan.py` & `app/db/models.py`, owned by Intern 3).

### 0.1 Category Routing Config (`categories.yaml`, Owner: Intern 1)
Six required `CategoryId` enum values: `cs_ai`, `biomedical`, `business_law`, `humanities`, `general_web`, `local_only`.
Each category defines: `label`, `providers` (subset of `openalex`, `crossref`, `brave`, `local_chroma`), optional `openalex_concept_id`, `brave_site_filters`, and tuned `thresholds` (`exact`, `near_verbatim_cross`, `semantic_bi`).

> **Cookbook Traps to Watch (Intern 1):**
> - **OpenAlex `concepts.id`:** Legacy Concepts API filter (`C41008148`, `C71924100`); verify live response and fall back gracefully if deprecated/empty.
> - **Brave `site:` OR syntax:** Wrap multi-site filters cleanly as `(site:a OR site:b) <query>` and skip Brave cleanly if `BRAVE_API_KEY` is missing.
> - **Retrieval status enum drift:** Use Cookbook's `retrieval_status` values (`success`, `blocked`, `timeout`, `unsupported_content`, `empty_text`) and `date_type` values (`published`, `updated`, `archive_capture`, `unknown`).
> - **ChromaDB / Bi-Encoder handoff:** Intern 1's `query_gen.py` accepts an injected `SentenceTransformer` instance (from Intern 2), and `evaluation/seed_corpus.py` emits metadata matching Intern 2's `chroma_store.py` (`category`, `source_id`, `scan_id`, `start_offset`, `end_offset`).

### 0.2 Intern 1 Exact Deliverables & Verify Commands
| Step | Deliverable | Test / Verify |
|---|---|---|
| Day 2 | `backend/app/config/categories.yaml` (+ loader/validator) | YAML schema validation test |
| I1-01/02 | `backend/app/ingestion/extractor.py` (`extract_text(file_bytes, filename) -> ExtractionResult`) | `pytest backend/tests/test_extractor.py -v` |
| I1-03 | `backend/app/ingestion/chunker.py` (NFC, `\n`, offset-exact sentences & 150–250w chunks w/ 30–50w overlap) | `pytest backend/tests/test_chunker.py -v` |
| I1-04 | `backend/app/discovery/query_gen.py` (KeyBERT, shared `bge-small-en-v1.5`, MMR `diversity=0.6`, 3–5 queries) | Unit test w/ mock/loaded encoder |
| I1-05 | `backend/app/discovery/adapters.py` (Brave, OpenAlex, Crossref → `CandidateSource`, retry/backoff) | `pytest backend/tests/test_discovery_adapters.py -v` (`httpx.MockTransport`) |
| I1-06–09 | `backend/app/discovery/fetcher.py` (SSRF hop-by-hop guard, `httpx.AsyncClient`, `trafilatura`, 10 s / 5 MB, dedup, date extraction) | `pytest backend/tests/test_fetcher.py -v` |
| I1-10 | `evaluation/seed_corpus.py` (15–20 sample docs/category → ChromaDB `local_corpus_passages`) | `python evaluation/seed_corpus.py` |

**Frozen Interfaces With Teammates:**
- **From Intern 3:** `backend/app/schemas/scan.py` (`CategoryId`, `SourceRecord`, `ScanOptions`, `ScanCreateRequest`) and `backend/app/db/models.py`.
- **To Intern 2:** Offset-verified chunks/sentences (`[start_offset, end_offset)`), fetched canonical source text + `category`, `date_type`, `published_at`, and seeded `local_corpus_passages`.
- **From Intern 2:** Shared `BAAI/bge-small-en-v1.5` encoder instance and `backend/app/db/chroma_store.py` (`upsert_passages`).

---

## 1. Critical Analysis of the Source PDF

The source PDF is a strong conceptual blueprint—replacing five custom classical algorithms (n-gram hashing, Winnowing, BM25, MiniLM, Greedy String Tiling) with a clean two-stage open-source neural pipeline (`KeyBERT` → `BAAI/bge-small-en-v1.5` + `ChromaDB` → `Cross-Encoder` → Sentence Similarity Matrix + exact pass). However, auditing it as an implementation spec reveals **11 concrete gaps, contradictions, and failure traps** that this PRD resolves upfront:

| # | Issue Found in Source PDF | Severity | Resolution in This PRD |
|---|---|---|---|
| 1 | **License contradiction:** Claims "100% MIT / Apache-2.0" (p. 1, NFR-01) while mandating `PyMuPDF` (`fitz`), which is **AGPL-3.0** (also noted on p. 7). | Medium | Flagged in §15. Keep `PyMuPDF` behind a `PDFExtractor` interface; allow drop-in swap to MIT/BSD `pypdf` if strict permissive licensing is required. |
| 2 | **Cross-Encoder objective mismatch:** `cross-encoder/ms-marco-MiniLM-L6-v2` is trained for *asymmetric query→passage relevance*, not *symmetric paraphrase detection*. Raw `sigmoid(logit)` is uncalibrated for plagiarism similarity. | High | Keep reranker behind an abstract interface; calibrate thresholds empirically on STS-B + PAWS + PAN (never hard-code `0.5`); treat `BAAI/bge-reranker-base` (or a paraphrase/NLI cross-encoder) as first-class upgrade; document symmetric encoding (no asymmetric query instruction prefix on `bge-small-en-v1.5` unless benchmarked better). |
| 3 | **Double model load via KeyBERT:** Calling `KeyBERT()` with defaults silently downloads a *second* model (`all-MiniLM-L6-v2`) into RAM instead of reusing `BAAI/bge-small-en-v1.5`. | Medium | Explicitly pass the singleton loaded `SentenceTransformer` instance into `KeyBERT(model=bi_encoder)`. |
| 4 | **Unicode NFC vs. raw offset corruption:** FR-02 asks to normalize Unicode (NFC) *and* keep exact `[start, end)` offsets, without defining which string owns the coordinate system. Normalization and hyphen/whitespace cleanup alter character indices. | High | Store immutable NFC-normalized text (`documents.content`) as the **single canonical coordinate space** returned to the frontend for highlighting and referenced by all backend offsets. |
| 5 | **Chunk-only exact SHA-256 misses short copying:** Hashing 150–250 word chunks alone will miss a copied single sentence or 12-word phrase inside an otherwise original chunk. | High | Run exact matching at **two granularities**: normalized **sentence hashes** + rolling **word n-gram shingles** (default 8–10 words), merged back into contiguous `[start, end)` spans. |
| 6 | **Missing DDL, enums, and `attributions` spec:** PDF names 8 SQLite tables and 7 API routes without column definitions, foreign-key pragmas, JSON envelopes, pagination, or what `attributions` stores. | High | Fully specified in §8 and §9, including explicit `PRAGMA foreign_keys = ON` (off by default in SQLite!) and `WAL` mode. |
| 7 | **Non-atomic cross-store deletion:** FR-08 requires "atomic" deletion across SQLite and ChromaDB, which cannot share a transaction. | High | Define an idempotent, crash-safe compensating delete workflow (`deleting` tombstone → ChromaDB delete → disk file delete → SQLite cascade delete → `204`) plus startup orphan sweep (§8.3). |
| 8 | **Event-loop blocking on CPU inference:** FastAPI `async def` background work calling synchronous PyTorch CPU inference freezes polling (`GET /scans/{id}`) and `/health`. | High | Route CPU-bound stages (extraction, embedding, reranking, alignment) through a dedicated single-worker `ThreadPoolExecutor` / `asyncio.to_thread`, keeping I/O discovery async. |
| 9 | **SSRF redirect & DNS-rebinding bypass:** Pre-checking a URL's IP before `httpx.get()` fails against `302` redirects to `127.0.0.1` or cloud metadata endpoints (`169.254.169.254`). | High | Disable automatic redirects; validate scheme, DNS-resolved IP (all IPv4/IPv6 private, loopback, link-local, multicast, reserved ranges), response size (streaming 5 MB cap), MIME allowlist, and timeout on **every hop** (max 3 redirects). |
| 10 | **Brave Search API dependency & quickstart package drift:** Brave Search API free-tier terms fluctuate, and p. 17 lists `reactflow` (deprecated name; now `@xyflow/react`) and omits Tailwind v4/v3 pinning and CPU-only PyTorch wheel index (avoids 2+ GB CUDA downloads). | Medium | Make **OpenAlex + Crossref + local fixture corpus** the zero-key baseline; treat Brave as optional when `BRAVE_API_KEY` is configured. Pin `@xyflow/react`, explicit Tailwind setup, and `--index-url https://download.pytorch.org/whl/cpu`. |
| 11 | **Human-team structure & missing edge cases:** PDF allocates 6 weeks of intern standups/RACI but omits scanned/empty PDF handling, dual JSON/multipart FastAPI routing, and restart recovery for in-flight scans. | Medium | Convert to sequential agent build phases (§13) with automated gates; define HTTP `422` for image-only/empty PDFs, explicit dual content-type parsing on `POST /api/v1/scans`, and startup recovery marking stuck scans `failed` (`server_restarted`). |

---

## 2. Product Overview, Personas & Scope

### 2.1 Vision & Problem Statement
Build a transparent, zero-cost, local-first workbench that checks an English-language draft against publicly discoverable scholarly/web sources (plus a local offline corpus), highlights aligned passages with verified character offsets, classifies overlap type conservatively, and visualizes *hypothesized* source provenance chronology—with full one-click scan deletion.

### 2.2 Personas
- **Faculty / TA Reviewer:** Inspects side-by-side highlighted passages, verified vs. unknown publication dates, and match evidence before exercising human judgment.
- **Student / Researcher:** Self-checks unpublished drafts locally with zero third-party document retention and instant deletion.
- **ML Engineer / Evaluator:** Runs reproducible, scripted benchmarks (PAN / PAWS / STS-B / 100-case corpus) across swappable Bi-Encoder and Cross-Encoder models.

### 2.3 Scope Definition

| Tier | Capabilities |
|---|---|
| **In-Scope (MVP)** | Pasted UTF-8 text + TXT/PDF/DOCX upload (≤ 10 MB); canonical NFC text + offset-safe sentence/chunk splitting; KeyBERT query extraction (reusing Bi-Encoder); OpenAlex + Crossref + optional Brave discovery; SSRF-hardened `trafilatura` fetching; exact sentence/shingle pass; `bge-small-en-v1.5` + ChromaDB Stage-1 recall; Cross-Encoder Stage-2 verification; sentence similarity matrix span alignment; evidence-backed React Flow (`@xyflow/react`) provenance graph; full scan deletion; evaluation harness + 100-case fixture corpus; Docker Compose packaging. |
| **Stretch (Feature-Flagged)** | Local Ollama 2-sentence grounded explainer (`ENABLE_OLLAMA=false`); Colab/Kaggle T4 LoRA fine-tuning script (only if Week/Phase 5 paraphrase F1 < 0.75); PDF report export. |
| **Explicitly Out of Scope** | Full-web crawling; paywall/CAPTCHA bypassing; training transformers from scratch; OCR for scanned PDFs (flag cleanly instead); multi-tenant SaaS/auth; automated plagiarism verdicts. |

**Scope Protection Cut Order:** If cutting scope is ever necessary: (1) Ollama local explainer, (2) Colab LoRA fine-tuning, (3) React Flow visual polish. **Never cut:** offset accuracy, Cross-Encoder false-positive filtering, honest partial-coverage warnings, SSRF/privacy controls, or the 100-case evaluation suite.

---

## 3. Functional Requirements

| ID | Capability | Exact Requirement & Edge Cases | Priority | Acceptance Criteria |
|---|---|---|---|---|
| **FR-01** | Document Ingestion | Accept `POST /api/v1/scans` via `application/json` (pasted UTF-8 text) or `multipart/form-data` (`TXT`, `PDF`, `DOCX` up to **10 MB** / 10,485,760 bytes). Validate extension **and** magic bytes/MIME. Sanitize filenames (never trust client paths). Reject unsupported types (`400`), oversized payloads (`413`), empty/whitespace-only or image-only scanned PDFs (`422`), and invalid UTF-8 (`400`) with structured JSON error envelopes. | Must Have | Unit & API tests cover valid TXT/PDF/DOCX/JSON, spoofed extension, >10 MB payload, corrupt PDF, and image-only PDF. |
| **FR-02** | Offset-Safe Chunking | Apply Unicode **NFC** normalization once, normalize `\r\n`/`\r` to `\n`, and persist as immutable `documents.content`. Split into sentences using deterministic `pysbd` with exact `[start, end)` offsets into `documents.content`. Build overlapping chunks of **150–250 words** (target 200) with **30–50 word** overlap (sentence-aligned boundaries so chunks never bisect words; track exact chunk `[start, end)`). | Must Have | For every sentence and chunk, `documents.content[start:end] == text` holds identically with zero drift across multi-byte Unicode (em-dashes, curly quotes, accents). |
| **FR-03** | Neural Query Generation | Extract **3–5 distinctive queries** per scan using `KeyBERT` initialized with the **shared Bi-Encoder instance** (`bge-small-en-v1.5`), sampling start, middle, and end document sections. Deduplicate near-identical queries; fall back cleanly for very short documents (< 60 words → 1–2 queries). | Must Have | Zero extra transformer weights loaded in RAM; always emits 1–5 clean queries suitable for scholarly/web APIs. |
| **FR-04** | Source Discovery & Fetch | Query **OpenAlex**, **Crossref**, optional **Brave Search** (only if `BRAVE_API_KEY` set), plus **local ChromaDB corpus** (`local_corpus_passages`). Cap total live fetched sources per scan (`MAX_SOURCES_PER_SCAN`, default `15`). Deduplicate by canonicalized URL (strip tracking params/fragments), normalized DOI (lowercase), and SHA-256 of extracted text. Extract readable text via `trafilatura`. Emit structured `coverage_warnings` on any timeout, rate limit, SSRF block, or extraction failure. | Must Have | Works with **zero API keys** (OpenAlex + Crossref + local corpus). Partial failures never abort the scan; `coverage_status` flips to `partial` with machine-readable warning codes. |
| **FR-05** | Bi-Encoder Vector Recall | Embed submitted chunks and retrieved source chunks with `BAAI/bge-small-en-v1.5` (384-d, L2-normalized). Cache embeddings in-process/DB by `sha256(model_id + normalized_text)`. Index source chunks in ChromaDB `scan_passages` tagged with `scan_id` and `source_id`. Query top-K (`TOP_K_RECALL=10`) candidate pairs per submitted chunk (scoped strictly to `scan_id` + `local_corpus_passages`). | Must Have | Deterministic cosine similarity scores; zero cross-scan leakage between concurrent or sequential scans. |
| **FR-06** | Exact Pass + Cross-Encoder Verification + Alignment | Run (a) exact normalized **sentence hash** + **rolling shingle** check (8–10 words) for 100% verbatim detection, (b) **Cross-Encoder** reranking (`ms-marco-MiniLM-L6-v2` default; `bge-reranker-base` upgrade) on union of top-K Bi-Encoder pairs, (c) **sentence-level cosine similarity matrix** between matched chunks, merging adjacent hits into contiguous `[doc_start, doc_end)` and `[src_start, src_end)` spans. Classify each match as `exact`, `near_verbatim`, or `semantic_candidate` via externalized YAML/JSON threshold config. | Must Have | Verbatim sentence inside a larger edited chunk is caught as `exact`. Non-paraphrase lexical traps (PAWS) are downgraded/filtered by Cross-Encoder. Every span matches exact character slices in both texts. |
| **FR-07** | Provenance Graph & Dates | Strictly separate `published_at` (from scholarly/HTML metadata with explicit `published_at_source` & `date_confidence`) from `retrieved_at`. **Never** substitute `retrieved_at` for `published_at`. Create provenance graph nodes (`submitted_document`, `source`) and edges **only** when backed by ≥ 1 persisted `match_id`. Label directional chronology edges as `"chronology_hypothesis"` (only when both endpoints have verified `published_at` dates with unambiguous ordering); otherwise use undirected/non-causal `"textual_overlap"` edges with `unknown_date` badges. | Must Have | Zero orphan/unsupported graph edges; `retrieved_at` never produces a date ordering claim. |
| **FR-08** | Scan Deletion & Privacy | `DELETE /api/v1/scans/{scan_id}` purges ChromaDB `scan_passages` for `scan_id`, any uploaded temp/raw artifact, and all SQLite rows (cascading) using an idempotent compensating delete (§8.3), returning `204 No Content`. Repeat delete returns `404` (or idempotent state if tombstone retry). Never deletes `local_corpus_passages`. | Must Have | After `204`, `GET` returns `404`, SQLite row counts for `scan_id` across all 8 tables are `0`, and ChromaDB query for `where={"scan_id": scan_id}` returns `0` vectors. |
| **FR-09** | Local LLM Explainer *(Stretch)* | Feature-flagged (`ENABLE_OLLAMA=false`). Produces a strictly grounded 2-sentence neutral explanation comparing two matched spans using a local quantized 3B–4B Ollama model. Fails silently to `null` explanation if Ollama is unavailable. | Stretch | Disabled by default; never alters scores or blocks core scan completion. |

---

## 4. Non-Functional Requirements

| ID | Requirement | Concrete Target & Enforcement |
|---|---|---|
| **NFR-01** | Zero-Cost Budget | **₹0** paid API or cloud spend. All models, DBs, and frameworks runnable locally. No mandatory API keys (OpenAlex, Crossref, and local corpus require no key). License note: see §15 regarding `PyMuPDF` (AGPL-3.0) vs `pypdf` (BSD). |
| **NFR-02** | CPU-First Performance | 1,500-word draft vs. 15 retrieved sources completes in **< 45 s** on an 8 GB RAM, 4-core CPU machine (**< 12 s** on GPU/ONNX). Budget: Ingestion/KeyBERT ≤ 3 s, parallel discovery/fetch ≤ 18 s (hard cap, semaphore=5), Bi-Encoder batching ≤ 8 s, Cross-Encoder ≤ 8 s, alignment/DB ≤ 2 s. Models load **once** at FastAPI lifespan startup. |
| **NFR-03** | Graceful Degradation | If Brave is unconfigured/exhausted, OpenAlex/Crossref time out, or a webpage blocks scraping, scan completes with remaining sources + `local_corpus_passages`, setting `coverage_status="partial"` and listing specific `coverage_warnings`. |
| **NFR-04** | Security, Privacy & SSRF | Reject non-HTTP(S) schemes, credentials in URLs, and private/loopback/link-local/multicast/reserved IPv4 & IPv6 addresses **on initial DNS resolution AND on every redirect hop** (max 3 redirects, auto-redirect disabled). Enforce 10 s HTTP timeout and 5 MB streaming byte limit; allowlist HTML/text MIME types. Never log API keys, auth headers, or full user document text. Configure explicit CORS origins (`FRONTEND_ORIGIN`). |
| **NFR-05** | Reproducibility | Persist `config_snapshot` JSON with every scan: `bi_encoder_model`, `cross_encoder_model`, `keybert_model`, `thresholds_version`, `thresholds`, `chunking_params`, `shingle_size`, `top_k_recall`, and `git_commit` (if available). |
| **NFR-06** | Operational Resilience | On server startup, mark any scans left in `queued`/`running` as `failed` (`error_code="server_restarted"`), run orphan ChromaDB cleanup for tombstoned scans, and expose readiness checks on `GET /api/v1/health`. Single `docker compose up` launches cleanly with pre-cached model volume. |

---

## 5. System Architecture & Concurrency Model

```mermaid
flowchart TB
    subgraph Client["Frontend (React + Vite + TypeScript + Tailwind + @xyflow/react)"]
        UI1["Upload / Paste & Status Polling"]
        UI2["Side-by-Side Offset Span Viewer"]
        UI3["Provenance Graph & Evidence Drawer"]
    end

    subgraph API["FastAPI Backend (Python 3.11+, Modular Monolith)"]
        Router["/api/v1/* Routers + Pydantic v2"]
        Orch["Async Scan Orchestrator"]
        Pool["Single-Worker ThreadPoolExecutor (CPU-Bound DL)"]
        ModReg["ModelRegistry (Lifespan Singletons)"]

        subgraph Pipeline["Pipeline Stages"]
            S1["1. Ingestion & NFC Offsets"]
            S2["2. KeyBERT (Shared Bi-Encoder)"]
            S3["3. Async Discovery & SSRF Fetch"]
            S4["4. Exact Hash + Bi-Encoder Recall"]
            S5["5. Cross-Encoder & Matrix Align"]
            S6["6. Provenance Graph Builder"]
            S7["7. Optional Ollama Explainer (Flag)"]
        end
    end

    subgraph Store["Local Persistent Storage"]
        SQLite[("SQLite (WAL + foreign_keys=ON)")]
        Chroma[("ChromaDB Persistent (2 Collections)")]
        Cache["HF Model Cache Volume"]
    end

    subgraph External["External APIs (Zero-Key Default)"]
        OA["OpenAlex API"]
        CR["Crossref API"]
        BR["Brave Search (Optional Key)"]
        Web["Public Web Pages (trafilatura)"]
    end

    Client -->|HTTP REST| Router
    Router --> Orch
    Orch -->|Async I/O| S3
    S3 --> OA & CR & BR & Web
    Orch -->|to_thread / Pool| Pool
    Pool --> S1 & S2 & S4 & S5 & S6
    S7 -.->|ENABLE_OLLAMA=true| Ollama["Local Ollama :11434"]
    ModReg --- S2 & S4 & S5
    ModReg --- Cache
    Pipeline --> SQLite & Chroma
```

**Concurrency Rule:** FastAPI event loop stays strictly non-blocking. Only one scan executes neural inference at a time on CPU (`MAX_CONCURRENT_SCANS=1` default) via an in-process queue/semaphore so RAM never spikes past 8 GB. Additional submissions remain `queued` in SQLite and respond immediately with `202 Accepted`.

---

## 6. Deep Learning Pipeline Specification

```mermaid
flowchart LR
    A["Canonical NFC Text"] --> B["pysbd Sentences + 150-250w Chunks"]
    B --> C["Exact Pass: Sentence SHA-256 + 8-10w Shingles"]
    B --> D["Stage 1: bge-small-en-v1.5 + ChromaDB Top-K=10"]
    C --> E["Merge Candidate Pairs"]
    D --> E
    E --> F["Stage 2: Cross-Encoder Rerank"]
    F --> G["Sentence Cosine Matrix + Span Merge"]
    G --> H["Match Classification + Neutral Labels"]
```

### 6.1 Stage Details & Threshold Configuration
1. **Exact Pass (Zero False Negatives on Verbatim):**
   - Lightly normalize tokens for matching *only* (lowercase, collapse whitespace, strip soft hyphens) **while mapping each token back to exact character `[start, end)` offsets in canonical `documents.content`**.
   - Check exact sentence SHA-256 hashes and rolling 8-word shingles (configurable `EXACT_SHINGLE_SIZE=8`).
   - Expand adjacent matching shingles into maximal contiguous exact spans.
2. **Bi-Encoder Recall (`BAAI/bge-small-en-v1.5`, 384-d):**
   - Symmetric document-to-document comparison: do **not** prepend asymmetric retrieval query prompts unless ablation proves higher Recall@10.
   - L2-normalize vectors; cosine similarity lives in `[0.60, 1.00]` for typical English prose—tune `BI_ENCODER_MIN_SCORE` empirically (initial starting band: `0.78–0.85`).
   - Retrieve `TOP_K_RECALL=10` source chunks per submitted chunk across `scan_passages` (`where={"scan_id": scan_id}`) and `local_corpus_passages`.
3. **Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L6-v2` default; `BAAI/bge-reranker-base` upgrade):**
   - Score `(submitted_chunk_text, source_chunk_text)` pairs jointly.
   - Store **both** raw logit (`cross_encoder_raw_score`) and normalized sigmoid (`cross_encoder_score` in `[0, 1]`) for auditability.
   - Apply calibrated cutoffs stored in `backend/app/neural/thresholds.json` (never hard-coded inline).
4. **Sentence-Level Similarity Matrix & Span Alignment:**
   - For surviving candidate chunk pairs, reuse cached/batched sentence embeddings to compute the `M × N` cosine matrix (`M` submitted sentences × `N` source sentences).
   - Select sentence pairs above `SENTENCE_ALIGN_MIN_SCORE` (or matched by exact pass), preferring strong monotonic/near-diagonal runs while allowing reordered clauses.
   - Merge contiguous matched sentences separated by at most `MAX_SENTENCE_GAP=1` (if bridged span retains threshold validity) into exact `[doc_start, doc_end)` and `[src_start, src_end)` spans.
5. **Conservative Match-Type Classification:**
   - `exact`: `exact_overlap_ratio >= 0.90` (or maximal contiguous exact shingle run ≥ 8 words covering matched span). Display label: *"Exact verbatim overlap"*.
   - `near_verbatim`: Not `exact`, and (`exact_overlap_ratio >= 0.45` OR normalized edit/token overlap ≥ `0.65`) AND `cross_encoder_score >= NEAR_VERBATIM_CE_MIN`. Display label: *"Near-verbatim overlap"*.
   - `semantic_candidate`: Passes calibrated Bi-Encoder + Cross-Encoder paraphrase threshold without high lexical overlap. Display label: *"Possible paraphrased/semantic overlap (candidate — human review required)"*.
   - Pairs failing Cross-Encoder calibration are **discarded** (or logged only in eval/debug mode, never surfaced as plagiarism hits).

---

## 7. Model Matrix & Runtime Options

| Role | Default (CPU, 8 GB RAM) | Upgrade (GPU / 16 GB Server) | Params / Disk | Key Engineering Note |
|---|---|---|---|---|
| **Query Extractor** | `KeyBERT` (reuses Bi-Encoder) | Same | 0 MB extra | Must pass `model=bi_encoder` to avoid double download. |
| **Bi-Encoder** | `BAAI/bge-small-en-v1.5` | `BAAI/bge-m3` | 33.4M (~130 MB) / 568M (~2.2 GB) | L2-normalized; symmetric mode; tune cutoff ~0.78–0.88. |
| **Cross-Encoder** | `cross-encoder/ms-marco-MiniLM-L6-v2` | `BAAI/bge-reranker-base` (or ONNX) | 22.7M (~90 MB) / 278M (~1.1 GB) | Store raw logit + sigmoid; calibrate on PAWS/STS-B/PAN. |
| **Explainer (Stretch)** | Disabled (`ENABLE_OLLAMA=false`) | Ollama 3B–4B quantized | ~2–3 GB RAM | Strict evidence-only system prompt; max 2 sentences. |

---

## 8. Concrete Data Model & Storage Design

### 8.1 SQLite Configuration
- File: `./data/sqlite/plagiarism.db`
- Required on **every connection**:
  ```sql
  PRAGMA foreign_keys = ON;
  PRAGMA journal_mode = WAL;
  PRAGMA busy_timeout = 5000;
  ```

### 8.2 Relational Schema (8 Tables)

```sql
CREATE TABLE scans (
    id                TEXT PRIMARY KEY,              -- opaque UUIDv4
    status            TEXT NOT NULL,                 -- queued|running|completed|partial|failed|deleting
    stage             TEXT NOT NULL DEFAULT 'queued',-- queued|ingesting|querying|discovering|embedding|reranking|aligning|provenance|completed|failed
    progress_pct      INTEGER NOT NULL DEFAULT 0,    -- 0..100
    coverage_status   TEXT NOT NULL DEFAULT 'pending',-- pending|complete|partial|offline_only
    coverage_warnings TEXT NOT NULL DEFAULT '[]',    -- JSON array of {code, provider, message}
    config_snapshot   TEXT NOT NULL DEFAULT '{}',    -- JSON model IDs, thresholds, params
    error_code        TEXT,
    error_message     TEXT,
    created_at        TEXT NOT NULL,                 -- UTC ISO-8601
    updated_at        TEXT NOT NULL,
    completed_at      TEXT
);

CREATE TABLE documents (
    id                TEXT PRIMARY KEY,
    scan_id           TEXT NOT NULL UNIQUE REFERENCES scans(id) ON DELETE CASCADE,
    source_type       TEXT NOT NULL,                 -- paste|txt|pdf|docx
    original_filename TEXT,                          -- sanitized basename only
    mime_type         TEXT,
    size_bytes        INTEGER NOT NULL,
    sha256_hash       TEXT NOT NULL,
    content           TEXT NOT NULL,                 -- IMMUTABLE canonical NFC text (offset space)
    word_count        INTEGER NOT NULL,
    created_at        TEXT NOT NULL
);

CREATE TABLE passages (
    id                TEXT PRIMARY KEY,
    scan_id           TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    document_id       TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    granularity       TEXT NOT NULL,                 -- sentence|chunk
    seq_index         INTEGER NOT NULL,
    start_offset      INTEGER NOT NULL,              -- zero-based, inclusive, in documents.content
    end_offset        INTEGER NOT NULL,              -- zero-based, exclusive
    text              TEXT NOT NULL,
    text_hash         TEXT NOT NULL,                 -- SHA-256 of lightly normalized text
    word_count        INTEGER NOT NULL
);
CREATE INDEX idx_passages_scan ON passages(scan_id, granularity, seq_index);

CREATE TABLE sources (
    id                   TEXT PRIMARY KEY,
    scan_id              TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    provider             TEXT NOT NULL,              -- openalex|crossref|brave|local_corpus
    external_id          TEXT,                       -- OpenAlex ID / local fixture ID
    doi                  TEXT,                       -- normalized lowercase
    canonical_url        TEXT,
    title                TEXT NOT NULL,
    authors_json         TEXT NOT NULL DEFAULT '[]',
    venue                TEXT,
    published_at         TEXT,                       -- ISO-8601 date/datetime, NULL if unknown
    published_at_source  TEXT,                       -- openalex|crossref|html_meta|fixture|null
    date_confidence      TEXT NOT NULL DEFAULT 'unknown', -- verified|partial_year|unknown
    retrieved_at         TEXT NOT NULL,              -- NEVER substituted for published_at
    fetch_status         TEXT NOT NULL,              -- ok|abstract_only|failed|ssrf_blocked|timeout|skipped_limit
    fetch_error          TEXT,
    content              TEXT,                       -- canonical NFC extracted text (offset space)
    content_hash         TEXT,
    word_count           INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_sources_scan ON sources(scan_id);

CREATE TABLE source_passages (
    id                TEXT PRIMARY KEY,
    scan_id           TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    source_id         TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    granularity       TEXT NOT NULL,                 -- sentence|chunk
    seq_index         INTEGER NOT NULL,
    start_offset      INTEGER NOT NULL,              -- in sources.content
    end_offset        INTEGER NOT NULL,
    text              TEXT NOT NULL,
    text_hash         TEXT NOT NULL,
    word_count        INTEGER NOT NULL
);
CREATE INDEX idx_src_passages_scan ON source_passages(scan_id, source_id, granularity);

CREATE TABLE matches (
    id                      TEXT PRIMARY KEY,
    scan_id                 TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    source_id               TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    doc_start_offset        INTEGER NOT NULL,
    doc_end_offset          INTEGER NOT NULL,
    doc_excerpt             TEXT NOT NULL,
    src_start_offset        INTEGER NOT NULL,
    src_end_offset          INTEGER NOT NULL,
    src_excerpt             TEXT NOT NULL,
    match_type              TEXT NOT NULL,           -- exact|near_verbatim|semantic_candidate
    bi_encoder_score        REAL,                    -- [0,1] cosine similarity (NULL if exact-only)
    cross_encoder_raw_score REAL,                    -- raw logit
    cross_encoder_score     REAL,                    -- sigmoid(raw) in [0,1]
    exact_overlap_ratio     REAL NOT NULL,           -- [0,1] token/shingle exact ratio
    explanation             TEXT,                    -- optional Ollama 2-sentence note (nullable)
    model_version           TEXT NOT NULL,
    created_at              TEXT NOT NULL
);
CREATE INDEX idx_matches_scan ON matches(scan_id, match_type);

CREATE TABLE attributions (
    id                  TEXT PRIMARY KEY,
    scan_id             TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    source_id           TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    match_count         INTEGER NOT NULL,
    matched_word_count  INTEGER NOT NULL,
    best_match_type     TEXT NOT NULL,               -- exact|near_verbatim|semantic_candidate
    max_ce_score        REAL,
    max_bi_score        REAL,
    coverage_share      REAL NOT NULL,               -- share of doc words covered (non-verdict metric)
    rank                INTEGER NOT NULL
);

CREATE TABLE provenance_edges (
    id                   TEXT PRIMARY KEY,
    scan_id              TEXT NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    from_node_id         TEXT NOT NULL,              -- "doc:<doc_id>" or "source:<source_id>"
    to_node_id           TEXT NOT NULL,
    edge_kind            TEXT NOT NULL,              -- textual_overlap|chronology_hypothesis
    chronology_direction TEXT NOT NULL,              -- source_precedes_doc|unknown_order|same_date_uncertain
    evidence_match_ids   TEXT NOT NULL,              -- non-empty JSON array of match IDs
    weight               REAL NOT NULL,              -- matched word count or max calibrated score
    uncertainty_note     TEXT NOT NULL
);
```

### 8.3 ChromaDB Collections & Deletion Workflow
- Path: `./data/chromadb`
- **`local_corpus_passages`**: Seeded public-domain & fixture passages (`metadata`: `corpus_id`, `source_id`, `granularity`, `published_at`, `title`, `url`). Never deleted by scan deletion.
- **`scan_passages`**: Transient scan-scoped source chunk embeddings (`metadata`: `scan_id`, `source_id`, `source_passage_id`, `granularity`, `text_hash`). Cosine distance space (`{"hnsw:space": "cosine"}`).
- **Compensating Delete Sequence (`DELETE /api/v1/scans/{scan_id}`):**
  1. Verify scan exists (`404` if absent).
  2. Set `scans.status = 'deleting'` and commit in SQLite.
  3. Delete from ChromaDB `scan_passages` with `where={"scan_id": scan_id}` (idempotent if empty).
  4. Delete any scan-scoped temporary files on disk (if any).
  5. `DELETE FROM scans WHERE id = ?` (cascades to all 7 child tables).
  6. Return `204 No Content`.
  7. *Crash recovery on startup:* Query any rows with `status = 'deleting'` and finish steps 3–5.

---

## 9. REST API Contract (`/api/v1`)

All timestamps are UTC ISO-8601. All character spans are zero-based half-open `[start_offset, end_offset)`.

| Method & Path | Purpose | Status & Contract |
|---|---|---|
| `POST /api/v1/scans` | Submit pasted text (`application/json`: `{"text": "...", "title": "...", "use_web_discovery": true}`) **or** multipart file (`file`: TXT/PDF/DOCX, `use_web_discovery`: bool). Single FastAPI handler inspects `Content-Type` header and validates manually. | `202 Accepted` → `{"scan_id": "...", "status": "queued", "created_at": "..."}` |
| `GET /api/v1/scans/{scan_id}` | Poll pipeline stage & progress. | `200 OK` → `scan_id`, `status`, `stage`, `progress_pct`, `coverage_status`, `coverage_warnings`, `error_code`, `error_message`, `created_at`, `updated_at`, `completed_at`. |
| `GET /api/v1/scans/{scan_id}/results` | Full report payload for UI viewer & graph. | `200 OK` → `scan`, `document` (incl. canonical `content`), `summary` (counts by `match_type`, unique matched words, neutral disclaimer), `attributions`, `matches`, `sources`, `provenance_graph: {nodes, edges}`, `config_snapshot`. Returns `409 Conflict` if scan not finished. |
| `GET /api/v1/scans/{scan_id}/sources` | Paginated source list (`limit=20&offset=0`). | `200 OK` → `{items: [...], total, limit, offset}` with explicit `published_at`, `published_at_source`, `date_confidence`, `retrieved_at`, `fetch_status`. |
| `GET /api/v1/scans/{scan_id}/matches` | Paginated match pairs (`limit=50&offset=0&match_type=&source_id=`). | `200 OK` → `{items: [...], total, limit, offset}` with offsets, excerpts, `match_type`, `bi_encoder_score`, `cross_encoder_score`, `exact_overlap_ratio`, `explanation`. |
| `DELETE /api/v1/scans/{scan_id}` | Purge scan across ChromaDB, disk, and SQLite. | `204 No Content` (or `404`). |
| `GET /api/v1/health` | Readiness probe. | `200 OK` → `{status, sqlite_ok, chromadb_ok, local_corpus_count, loaded_models: {bi_encoder, cross_encoder, keybert_shared}, ollama_enabled}`. |

**Standard Error Envelope:**
```json
{
  "error": {
    "code": "unsupported_media_type",
    "message": "Only TXT, PDF, DOCX, and UTF-8 JSON text inputs are supported.",
    "details": {}
  }
}
```

**Standardized `coverage_warnings` Codes:**
`brave_not_configured` · `brave_rate_limited` · `openalex_error` · `crossref_error` · `fetch_timeout` · `ssrf_blocked` · `fetch_too_large` · `extraction_failed` · `abstract_only_fallback` · `no_web_sources_found` · `ollama_unavailable`

---

## 10. Discovery, SSRF Hardening & Provenance Rules

### 10.1 Discovery Order & Zero-Key Resilience
1. Always query `local_corpus_passages` (offline/fixture baseline).
2. If `use_web_discovery=true`:
   - Query **OpenAlex** (`mailto` polite pool header via `OPENALEX_EMAIL` env var, no key required) — extracts title, DOI, authors, `publication_date`, abstract (reconstructed from inverted index), and OA URL.
   - Query **Crossref** (`User-Agent` with contact email, no key required) — extracts title, DOI, authors, `published-print`/`published-online`/`issued` date parts, abstract, and URL.
   - Query **Brave Search** *only if* `BRAVE_API_KEY` is non-empty; otherwise emit informational `brave_not_configured` warning (does *not* fail scan).
3. Deduplicate candidate records by normalized DOI → canonical URL → text SHA-256.
4. Fetch readable page text via async `httpx` + `trafilatura` (bounded concurrency semaphore = `5`, overall discovery cap = `18 s`). If full-text fetch fails but OpenAlex/Crossref supplied an abstract, retain abstract with `fetch_status="abstract_only"` and warn `abstract_only_fallback`.

### 10.2 SSRF Validation Algorithm (Every Hop)
- Reject schemes not in `{"http", "https"}` or URLs containing embedded `user:pass@`.
- Resolve hostname via `socket.getaddrinfo`; reject if **any** returned IP falls into `is_private`, `is_loopback`, `is_link_local`, `is_multicast`, `is_reserved`, or `is_unspecified` (IPv4 or IPv6, including IPv4-mapped IPv6 `::ffff:127.0.0.1`).
- Set `follow_redirects=False`; handle `301/302/303/307/308` manually up to **3 hops**, re-validating every `Location` target.
- Stream body with a hard **5 MB** cap; abort immediately if exceeded. Accept only `text/html`, `application/xhtml+xml`, or `text/plain`.

### 10.3 Provenance Graph Rules
- Nodes: 1 `submitted_document` node + 1 `source` node per source that has **at least one persisted `match_id`**.
- Edges: Created **exclusively** when `evidence_match_ids` is non-empty.
  - If source has `published_at` (`date_confidence == "verified"` or `"partial_year"`): edge_kind = `"chronology_hypothesis"`, `uncertainty_note = "Publication date precedes scan time; earliest retrieved source is a chronology hypothesis, not proof of original authorship."`
  - If source has no `published_at`: edge_kind = `"textual_overlap"`, `chronology_direction = "unknown_order"`, `uncertainty_note = "Publication date unavailable; retrieval timestamp cannot establish authorship order."`
- UI strictly forbids words like `"copied from"`, `"plagiarized"`, or `"guilty"`.

---

## 11. Evaluation & Verification Strategy

### 11.1 Benchmark Datasets & Target Metrics
- **External Benchmarks (Calibration Scripts in `evaluation/`):**
  - `PAN-PC-09/10/11` & `PAN25/26` (span alignment & paraphrase/LLM-obfuscation evaluation)
  - `PAWS / PAWS-X` (high-lexical-overlap adversarial non-paraphrase hard negatives)
  - `STS-B` (`sentence-transformers/stsb`) (Bi-Encoder recall vs. Cross-Encoder precision calibration)
- **Local 100-Case Fixture Corpus (`evaluation/fixtures/corpus_100/`):**
  - `20` Exact copy · `20` Minor edits · `20` Paraphrased · `20` Unrelated (incl. topically close hard negatives) · `20` Multi-source composite.
  - Runnable offline in CI/pytest against `local_corpus_passages` with zero network access.

| Metric | Definition | Target |
|---|---|---|
| Exact-Match Precision / Recall | Verbatim span accuracy & completeness | **≥ 0.90 / ≥ 0.85** |
| Paraphrase Detection F1 | Cross-Encoder F1 on paraphrased vs. PAWS hard negatives | **≥ 0.78** |
| Passage Alignment F1 | Character-offset IoU/overlap between predicted & truth spans | **≥ 0.75** |
| Source Recall@10 | True source present in Stage-1 top-10 candidates | **≥ 0.70** |
| Provenance Edge Precision | Displayed graph edges backed by valid `match_id` evidence | **≥ 0.80** (structural invariant: **1.00** for valid linkage) |

### 11.2 Automated Test Matrix (`backend/tests/`)
- `test_ingestion_offsets.py`: TXT/PDF/DOCX extraction, NFC offset invariant, image-only PDF → `422`, >10 MB → `413`, spoofed MIME → `400`.
- `test_ssrf_guard.py`: Loopback, RFC1918, link-local (`169.254.169.254`), IPv6 mapped loopback, `file://`, redirect chain SSRF → blocked.
- `test_discovery_adapters.py`: Mocked OpenAlex, Crossref, Brave, timeout/429 fallback, deduplication, `abstract_only` fallback.
- `test_neural_pipeline.py`: Single-model KeyBERT reuse, exact short sentence inside larger chunk, Bi-Encoder recall isolation per `scan_id`, Cross-Encoder filtering on PAWS-like pair, span slice exactness.
- `test_provenance_graph.py`: No edge without `match_id`, `retrieved_at` never copied into `published_at`, unknown dates labeled honestly.
- `test_api_lifecycle.py`: Submit JSON & multipart → poll → results → paginated sources/matches → `DELETE` purges SQLite + ChromaDB → `404` on follow-up `GET`.
- `test_eval_fixtures.py`: Runs 100-case fixture corpus and prints JSON/Markdown scorecard against §11.1 targets.

---

## 12. Repository Layout & Pinned Tech Stack

```text
e:\AnyTrack\
├── PRD.md                          # This specification
├── docker-compose.yml              # frontend (3000) + backend (8000) + optional ollama profile
├── .env.example
├── README.md
├── backend/
│   ├── Dockerfile                  # CPU PyTorch wheel index; pre-mounted /data/hf_cache
│   ├── requirements.txt            # Pinned versions
│   ├── app/
│   │   ├── main.py                 # FastAPI app, lifespan ModelRegistry, recovery sweep, CORS
│   │   ├── config.py               # Pydantic Settings (.env)
│   │   ├── api/                    # v1/scans.py, v1/health.py
│   │   ├── schemas/                # Shared Pydantic v2 contracts
│   │   ├── db/                     # sqlite.py (WAL + FK ON), models.py, chroma.py
│   │   ├── ingestion/              # extractors.py (TXT/PDF/DOCX), normalize.py, chunker.py (pysbd)
│   │   ├── discovery/              # keybert_queries.py, openalex.py, crossref.py, brave.py, fetcher.py (SSRF + trafilatura)
│   │   ├── neural/                 # registry.py, exact.py, bi_encoder.py, cross_encoder.py, aligner.py, thresholds.json
│   │   ├── provenance/             # builder.py, ollama_explainer.py
│   │   └── services/               # orchestrator.py (ThreadPool + queue), delete_service.py
│   └── tests/
├── frontend/
│   ├── Dockerfile                  # Build Vite bundle → Nginx static serve
│   ├── package.json                # React 18/19, Vite, TS, Tailwind, @xyflow/react, axios
│   └── src/
│       ├── api/client.ts           # Typed API client matching /api/v1/*
│       ├── components/             # UploadForm, ScanProgress, CoverageBanner, SpanViewer, SourceCards, ProvenanceGraph, EvidenceDrawer, DeleteScanButton
│       └── App.tsx
├── evaluation/
│   ├── fixtures/corpus_100/        # 100-case labelled local benchmark
│   ├── calibrate_thresholds.py     # STS-B / PAWS / PAN sweep → updates thresholds.json
│   └── run_eval.py                 # Reproducible scorecard report generator
└── data/                           # gitignored persistent volumes (sqlite/, chromadb/, hf_cache/)
```

**Package Corrections vs. Source PDF:**
- Use `@xyflow/react` (modern React Flow package) instead of deprecated `reactflow`.
- Use `pysbd` (MIT, zero model download) for deterministic offset-preserving sentence splitting.
- Install CPU PyTorch via `--index-url https://download.pytorch.org/whl/cpu` inside non-GPU Docker/local setups to avoid 2+ GB CUDA downloads.
- Pin `tailwindcss` + `@tailwindcss/vite` (or v3 `postcss` config) explicitly to prevent config mismatch.

---

## 13. Phased Agent Execution Roadmap & Gates

| Phase | Deliverables | Exit Gate (Automated Verification) |
|---|---|---|
| **Phase 0: Scaffold & Contracts** | Repo structure, `.env.example`, `config.py`, Pydantic v2 schemas, SQLite DDL (`WAL` + `foreign_keys=ON`), ChromaDB wrapper, `GET /api/v1/health`, empty React + Vite shell. | Backend & frontend start cleanly; schema & health tests pass. |
| **Phase 1: Ingestion & Local Exact Baseline** | TXT/PDF/DOCX extractors, NFC canonical text, `pysbd` sentence/chunk splitter, exact sentence + 8-word shingle matcher, local corpus seed loader, `POST`/`GET`/`DELETE /api/v1/scans` (local mode). | All offset invariants pass; image-only PDF → `422`; delete clears SQLite + ChromaDB. |
| **Phase 2: Discovery & Stage-1 Neural Recall** | Singleton `ModelRegistry` (`bge-small-en-v1.5` shared with `KeyBERT`), embedding hash cache, OpenAlex + Crossref + optional Brave adapters, SSRF-hardened `trafilatura` fetcher, deduplication, `coverage_warnings`. | SSRF unit tests pass; live/mocked discovery + Bi-Encoder top-K recall works with zero API keys. |
| **Phase 3: Cross-Encoder & Span Alignment** | `ms-marco-MiniLM-L6-v2` reranker (adapter supports `bge-reranker-base`), sentence similarity matrix + contiguous span merger, match-type classifier (`thresholds.json`), async orchestrator with `ThreadPoolExecutor`. | Verbatim, edited, and paraphrased fixtures align to exact `[start, end)` slices; non-paraphrase hard negatives filtered; polling stays responsive during CPU inference. |
| **Phase 4: Provenance Graph & Frontend UI** | Provenance edge builder (`published_at` vs. `retrieved_at` enforced), full React UI (upload/paste, progress polling, coverage banner, side-by-side offset highlight viewer, source cards, `@xyflow/react` graph + evidence drawer, one-click delete). | Full browser walkthrough passes (upload → inspect spans → click edge drawer → delete scan → confirm purged). |
| **Phase 5: Evaluation & Threshold Calibration** | 100-case fixture corpus, `calibrate_thresholds.py` (STS-B/PAWS/PAN), `run_eval.py` scorecard, latency profiling (< 45 s target on CPU), optional stretch (`ENABLE_OLLAMA=true`). | All §11.1 target metrics measured & documented with explicit limitations. |
| **Phase 6: Packaging & Clean-Room Verification** | `docker-compose.yml` (frontend + backend + persistent volumes + optional `ollama` profile), `README.md`, API docs verification, full pytest + frontend build check. | `docker compose build` / clean run succeeds; full test suite green; neutral non-accusatory UI copy audited. |

---

## 14. Configuration (`.env.example`)

```dotenv
# Server & Storage
APP_ENV=development
FRONTEND_ORIGIN=http://localhost:5173
SQLITE_PATH=./data/sqlite/plagiarism.db
CHROMA_PATH=./data/chromadb
HF_HOME=./data/hf_cache
MAX_UPLOAD_BYTES=10485760
MAX_CONCURRENT_SCANS=1

# Neural Models
BI_ENCODER_MODEL=BAAI/bge-small-en-v1.5
CROSS_ENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2
TOP_K_RECALL=10
EXACT_SHINGLE_SIZE=8
THRESHOLDS_PATH=./app/neural/thresholds.json

# Discovery (OpenAlex & Crossref work with zero API keys)
OPENALEX_EMAIL=research-prototype@example.edu
CROSSREF_EMAIL=research-prototype@example.edu
BRAVE_API_KEY=
MAX_SOURCES_PER_SCAN=15
FETCH_TIMEOUT_SECONDS=10
FETCH_MAX_BYTES=5242880
DISCOVERY_BUDGET_SECONDS=18

# Optional Stretch Feature Flag
ENABLE_OLLAMA=false
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
```

---

## 15. Open Decisions Before Scaffolding

1. **PDF Extractor License:** Keep `PyMuPDF` (AGPL-3.0, best PDF extraction quality—fine for research/local use) or switch to `pypdf`/`pdfplumber` (BSD/MIT, strictly matching the PDF's "MIT/Apache-2.0" headline)?
2. **Brave Search API:** Confirm whether you have a `BRAVE_API_KEY` or want to run strictly on zero-key **OpenAlex + Crossref + local corpus** by default (recommended).
3. **Target Runtime First:** Build and test directly in a local **Windows Python 3.11+ venv + Node 20+** first (faster iteration), then wrap with `docker-compose.yml` in Phase 6—or Docker-only from Phase 0?
4. **Workspace Layout:** Initialize `backend/`, `frontend/`, `evaluation/` directly inside `e:\AnyTrack\` (recommended) or inside a nested `e:\AnyTrack\plagiarism-provenance-dl\` folder?
5. **Cross-Encoder Default:** Start with fast CPU `cross-encoder/ms-marco-MiniLM-L6-v2` (90 MB) or heavier paraphrase-stronger `BAAI/bge-reranker-base` (1.1 GB, slower on CPU)?
