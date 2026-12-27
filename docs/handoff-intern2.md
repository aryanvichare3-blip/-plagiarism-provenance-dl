# Engineering Handoff: Intern 1 → Intern 2
**Topic:** ChromaDB, Neural Pipeline (`bge-small-en-v1.5` + Cross-Encoder), Span Alignment & Evaluation

Everything in **Intern 1's vertical slice** is implemented and verified (**44/44 pytest tests passing**, plus live OpenAlex/Crossref/PDF fetch smoke test verified). This document gives you the exact code contracts, schemas, cache paths, and gotchas you need to build `chroma_store.py`, `backend/app/neural/*`, and `evaluation/run_eval.py` without friction.

---

## 1. What You Receive From Intern 1

| Artifact | Path | Key Function / Contract |
|---|---|---|
| Category config & thresholds | [categories.yaml](file:///e:/AnyTrack/backend/app/config/categories.yaml), [categories.py](file:///e:/AnyTrack/backend/app/config/categories.py) | `get_category(category_id)` → `CategoryConfig(label, providers, openalex_concept_id, brave_site_filters, thresholds)` |
| Canonical text & chunking | [chunker.py](file:///e:/AnyTrack/backend/app/ingestion/chunker.py) | `chunk_text(raw_text, min_words=150, max_words=250, overlap_words=40) -> ChunkedDocument` |
| Shared-model query gen | [query_gen.py](file:///e:/AnyTrack/backend/app/discovery/query_gen.py) | `generate_queries(text, bi_encoder=loaded_bge_model, max_queries=5) -> list[str]` |
| Fetched source records | [fetcher.py](file:///e:/AnyTrack/backend/app/discovery/fetcher.py) | `FetchedSource` (canonical NFC `text`, `content_hash`, `published_at`, `date_type`, `retrieval_status`, `used_abstract_fallback`) |
| Offline sample corpus (90 docs) | [seed_corpus.py](file:///e:/AnyTrack/evaluation/seed_corpus.py) | Populates ChromaDB `local_corpus_passages` (15 docs × 6 categories, cosine space) |
| Live discovery smoke test | [smoke_test_live.py](file:///e:/AnyTrack/evaluation/smoke_test_live.py) | Verifies zero-key OpenAlex + Crossref + PDF/HTML fetching live |
| Frozen schemas (Intern 3 stub) | [scan.py](file:///e:/AnyTrack/backend/app/schemas/scan.py) | `CategoryId`, `MatchType`, `TextSpan`, `MatchScores`, `MatchRecord`, `SourceRecord` |

---

## 2. Exact Data Contracts You Consume

### 2.1 `ChunkedDocument` & `SpanUnit` (`backend/app/ingestion/chunker.py`)
```python
chunked = chunk_text(raw_text, min_words=150, max_words=250, overlap_words=40)
# Guaranteed invariant for EVERY unit in chunked.sentences and chunked.chunks:
assert chunked.normalized_text[u.start_offset : u.end_offset] == u.text
```
Fields on each `SpanUnit`:
- `granularity`: `"sentence" | "chunk"`
- `seq_index`: `int` (0-based)
- `start_offset`: `int` (inclusive, in `chunked.normalized_text`)
- `end_offset`: `int` (exclusive, in `chunked.normalized_text`)
- `text`: `str`
- `text_hash`: `str` (SHA-256 of lightly normalized form: soft hyphens stripped, lowercased, whitespace collapsed)
- `word_count`: `int`

> **Rule:** **Never** re-normalize or collapse whitespace in `normalized_text` before slicing or returning `TextSpan` offsets, or frontend highlights will shift. Use `light_normalize_for_hash(text)` / `sha256_normalized(text)` only for exact-match hash comparisons.

### 2.2 `local_corpus_passages` ChromaDB Contract (`evaluation/seed_corpus.py`)
- **Persist dir:** `settings.chroma_persist_dir` (`./data/chroma`) — **already seeded with real `BAAI/bge-small-en-v1.5` (384-d) vectors!**
- **Verified live count:** `90` documents / `90` passages (`collection_count == 90`)
- **Verified live JSONL export:** `data/sample_docs/seed_corpus.jsonl`
- **Verified live cosine scores:**
  - `cs_ai` (`"dense bi-encoder approximate nearest neighbor retrieval"`): **`Dense Passage Retrieval Architectures` = `0.8366`** (#2 = `0.7034`, #3 = `0.7020`)
  - `biomedical` (`"lipid nanoparticle mRNA vaccine delivery"`): **`mRNA Vaccine Lipid Nanoparticle Delivery` = `0.8755`** (#2 = `0.6256`, #3 = `0.6243`)
- **Collection name:** `local_corpus_passages`
- **Distance metric:** `metadata={"hnsw:space": "cosine"}`
- **Document ID format:** `seed-{category}-{idx:02d}-c{chunk_seq:02d}`
- **Metadata keys (every vector):**
  ```json
  {
    "category": "cs_ai",
    "source_id": "seed-cs_ai-01",
    "scan_id": "local_corpus",
    "start_offset": 0,
    "end_offset": 1024,
    "title": "Dense Passage Retrieval Architectures",
    "url": "https://corpus.local/cs_ai/01",
    "published_at": "2023-03-14",
    "date_type": "published",
    "text_hash": "<sha256>"
  }
  ```
- **Query isolation filter:** Always pass `where={"category": category_id}` when querying `local_corpus_passages`, and `where={"$and": [{"category": category_id}, {"scan_id": scan_id}]}` when querying `scan_passages`.

### 2.3 Preventing Double Model Download in `KeyBERT`
In `query_gen.py`, **always inject your loaded singleton Bi-Encoder**:
```python
from backend.app.discovery.query_gen import generate_queries

queries = generate_queries(
    chunked.normalized_text,
    bi_encoder=bi_encoder_model,  # reuse BAAI/bge-small-en-v1.5!
    max_queries=5,
)
```
If you omit `bi_encoder`, `KeyBERT` will try to load a separate model into RAM.

### 2.4 Category Thresholds (`categories.yaml`)
`get_category(category_id).thresholds` exposes:
- `exact` (currently `0.98`)
- `near_verbatim_cross` (range `0.76`–`0.84` by category)
- `semantic_bi` (range `0.80`–`0.85` by category)

> **Important tuning notes from PRD analysis:**
> 1. `BAAI/bge-small-en-v1.5` cosine scores cluster in `[0.60, 1.00]` — use symmetric mode (no asymmetric query instruction prefix unless your eval beats symmetric Recall@10).
> 2. `cross-encoder/ms-marco-MiniLM-L6-v2` is trained for *asymmetric query→passage relevance*, not symmetric paraphrase detection. Store **both** raw logit and `sigmoid(logit)`, and calibrate per-category cutoffs empirically on **PAWS / STS-B / `corpus_100.jsonl`**.
> 3. For `exact_matcher.py`, do **not** hash only 150–250 word chunks — combine sentence-level `text_hash` + rolling **8-word shingles** so a single verbatim sentence inside an edited chunk is still caught as `exact`.

---

## 3. Environment & Runtime Notes (Windows)
- **Python venv:** `e:\AnyTrack\.venv\Scripts\python.exe` (Python 3.12.5, `torch-2.16.0+cpu`, `transformers-5.27.1`, `sentence-transformers-6.3.0`, `keybert-0.9.0`, `chromadb-1.5.9`).
- **HF cache:** Set `HF_HOME=e:\AnyTrack\data\hf_cache` (matches `.env.example` and Docker mount). `BAAI/bge-small-en-v1.5` (384-d) is **already cached** here.
- **Warm vs. cold import time:** Cold first import of `torch`/`transformers`/`sentence_transformers` on this drive took ~159 s; warm import took **25.6 s** (model load from cache ~23 s). Load Bi-Encoder + Cross-Encoder **once** at FastAPI lifespan startup as singletons (never per request) and keep a fake/injected embedder for fast pytest unit tests (see `deterministic_hash_embedder` in `seed_corpus.py`).
- **API rename warning (`sentence-transformers 6.3.0`):** Use `encoder.get_embedding_dimension()` instead of deprecated `get_sentence_embedding_dimension()`.
- **Real `KeyBERT` reuse verified:** `generate_queries(..., bi_encoder=encoder, max_queries=5)` ran with zero second model download and produced `['semantic recall standard cpu', 'dense passage', 'nearest neighbor search hnsw', 'pairs suppress topical', 'false positives character offset']`.
- **Windows symlink warning:** Setting `HF_HUB_DISABLE_SYMLINKS_WARNING=1` silences Hugging Face's Developer Mode hint.
- **Test config:** `pytest.ini` already sets `asyncio_default_fixture_loop_scope = function` and `testpaths = backend/tests`.

---

## 4. Recommended Next Steps for Intern 2
1. Implement `backend/app/db/chroma_store.py` matching the metadata schema in §2.2 (plus `delete_scan_vectors(scan_id)`).
2. Implement `backend/app/neural/{exact_matcher,bi_encoder,cross_encoder,span_aligner}.py`.
3. Build `evaluation/corpus_100.jsonl` and `evaluation/run_eval.py` (target metrics: Exact P/R ≥ 0.90/0.85, Paraphrase F1 ≥ 0.78, Alignment F1 ≥ 0.75, Recall@10 ≥ 0.70) and tune `categories.yaml` thresholds based on the top-5 false positives report.
4. Notice `seed_corpus.py` exports `data/sample_docs/seed_corpus.jsonl` so you can also seed or build evaluation pairs directly from those 90 docs.

## 5. Useful Commands
```powershell
# Run existing suite (44 tests, zero network needed)
.\.venv\Scripts\python.exe -m pytest -v

# Seed local ChromaDB with real BAAI/bge-small-en-v1.5 vectors
$env:HF_HOME="e:\AnyTrack\data\hf_cache"
.\.venv\Scripts\python.exe -u evaluation\seed_corpus.py --reset --export-jsonl data/sample_docs/seed_corpus.jsonl

# Live zero-key OpenAlex + Crossref + PDF/HTML fetcher smoke test
.\.venv\Scripts\python.exe -u evaluation\smoke_test_live.py
```
