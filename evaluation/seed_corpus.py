"""Seed ChromaDB local_corpus_passages with 15 sample documents per category (Cookbook I1-10).

Usage:
    python evaluation/seed_corpus.py
    python evaluation/seed_corpus.py --reset --export-jsonl data/sample_docs/seed_corpus.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Callable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chromadb

from backend.app.config.categories import CategoryId, load_categories
from backend.app.config.settings import settings
from backend.app.ingestion.chunker import chunk_text

COLLECTION_NAME = "local_corpus_passages"
EmbedFn = Callable[[list[str]], list[list[float]]]

# Curated, original domain-authentic sample records (15 per category = 90 docs).
# URLs and dates are representative open-access/fixture metadata for offline demos.
_CATEGORY_TOPICS: dict[CategoryId, list[tuple[str, str, str, str]]] = {
    "cs_ai": [
        ("Dense Passage Retrieval Architectures", "dense bi-encoders", "approximate nearest neighbor indexing", "2023-03-14"),
        ("Cross-Encoder Reranking Tradeoffs", "cross-encoder attention", "topical false positive suppression", "2023-06-22"),
        ("Hierarchical Navigable Small World Graphs", "HNSW vector search", "sub-linear cosine recall", "2022-11-05"),
        ("Transformer Positional Encoding Schemes", "rotary position embeddings", "long-context extrapolation", "2024-01-18"),
        ("Parameter-Efficient LoRA Adaptation", "low-rank adapter matrices", "frozen pretrained backbone tuning", "2023-09-09"),
        ("Contrastive Sentence Representation Learning", "symmetric similarity pooling", "hard negative mining batches", "2022-08-30"),
        ("Sparse and Dense Hybrid Search", "lexical term matching", "semantic vector score fusion", "2024-04-02"),
        ("Quantized Neural Inference on CPUs", "INT8 weight quantization", "ONNX Runtime graph optimization", "2023-12-11"),
        ("Evaluation of Text Alignment Systems", "character offset intersection", "paraphrase detection robustness", "2024-02-27"),
        ("Keyphrase Extraction with MMR", "maximal marginal relevance", "query diversity regularization", "2021-10-19"),
        ("Offset-Preserving Unicode Tokenization", "canonical NFC normalization", "deterministic sentence boundaries", "2022-05-16"),
        ("Benchmarking Adversarial Paraphrase Pairs", "high lexical overlap traps", "semantic equivalence judgment", "2023-07-08"),
        ("Retrieval-Augmented Generation Grounding", "evidence span attribution", "citation hallucination reduction", "2024-05-21"),
        ("Distributed Vector Index Sharding", "metadata-filtered queries", "tenant isolation guarantees", "2022-09-25"),
        ("Reproducible ML Experiment Pipelines", "versioned threshold snapshots", "deterministic seed evaluation", "2023-11-12"),
    ],
    "biomedical": [
        ("mRNA Vaccine Lipid Nanoparticle Delivery", "cationic lipid formulation", "endosomal escape efficiency", "2023-02-10"),
        ("CRISPR Base Editing Specificity", "off-target deamination profiling", "guide RNA design constraints", "2023-08-14"),
        ("Protein Structure Prediction Benchmarks", "multiple sequence alignment", "confidence score calibration", "2022-12-03"),
        ("Antimicrobial Resistance Genomic Surveillance", "efflux pump mutation panels", "rapid diagnostic sequencing", "2024-03-07"),
        ("Single-Cell RNA Transcriptomics Clustering", "batch effect correction", "rare cell-type annotation", "2023-05-19"),
        ("Clinical Trial Randomization Protocols", "double-blind allocation concealment", "interim futility analysis", "2022-07-28"),
        ("Neuroimaging Biomarkers in Aging", "functional connectivity matrices", "longitudinal cohort tracking", "2024-01-29"),
        ("Gut Microbiome Metabolic Pathways", "short-chain fatty acid synthesis", "host immune modulation", "2023-10-04"),
        ("Cardiovascular Risk Stratification Models", "biomarker calibration curves", "external validation cohorts", "2022-09-17"),
        ("Pharmacokinetic Dose Optimization", "clearance rate variability", "therapeutic window modeling", "2023-04-25"),
        ("Immunotherapy Checkpoint Resistance", "tumor microenvironment profiling", "T-cell exhaustion markers", "2024-06-11"),
        ("Sepsis Early Warning Algorithms", "vital sign time series", "alert fatigue mitigation", "2022-11-30"),
        ("Medical Imaging Segmentation Accuracy", "Dice similarity evaluation", "cross-scanner generalization", "2023-07-21"),
        ("Rare Disease Variant Interpretation", "pathogenicity scoring guidelines", "pedigree segregation evidence", "2024-02-09"),
        ("Epidemiological Transmission Modeling", "effective reproduction estimation", "reporting delay adjustments", "2021-12-15"),
    ],
    "business_law": [
        ("Corporate Fiduciary Duty Standards", "business judgment protection", "conflict-of-interest disclosure", "2022-04-12"),
        ("Algorithmic Pricing and Antitrust", "tacit collusion detection", "competition enforcement guidance", "2024-01-08"),
        ("Cross-Border Data Privacy Compliance", "data minimization obligations", "lawful processing basis", "2023-05-29"),
        ("Supply Chain Force Majeure Clauses", "unforeseen disruption allocation", "mitigation notice deadlines", "2022-10-03"),
        ("Open-Source Licensing Obligations", "copyleft disclosure triggers", "permissive attribution notices", "2023-09-18"),
        ("AI Transparency in Public Procurement", "auditability requirements", "vendor accountability clauses", "2024-05-06"),
        ("Central Bank Inflation Targeting", "forward policy guidance", "liquidity transmission lags", "2022-08-19"),
        ("Intellectual Property Fair Use Factors", "transformative purpose analysis", "market substitution impact", "2023-11-02"),
        ("ESG Disclosure Verification Frameworks", "materiality threshold definitions", "third-party assurance audits", "2024-03-15"),
        ("Commercial Arbitration Enforcement", "jurisdictional award review", "public policy exceptions", "2022-06-27"),
        ("Employment Classification Legal Tests", "economic dependence criteria", "statutory benefit eligibility", "2023-07-14"),
        ("Cybersecurity Incident Notification Laws", "breach severity assessments", "statutory reporting windows", "2024-02-20"),
        ("Financial Risk Capital Requirements", "stress testing scenarios", "countercyclical buffer design", "2022-12-09"),
        ("Merger Review Market Definition", "horizontal concentration metrics", "remedy divestiture oversight", "2023-03-23"),
        ("Public Sector Records Retention", "archival compliance schedules", "freedom of information access", "2021-11-07"),
    ],
    "humanities": [
        ("Oral History Preservation Methods", "community archive stewardship", "transcription fidelity ethics", "2022-05-04"),
        ("Digital Humanities Text Encoding", "TEI XML scholarly markup", "diplomatic edition workflows", "2023-02-18"),
        ("Urban Memory and Public Monuments", "commemorative landscape shifts", "civic discourse interpretation", "2024-01-22"),
        ("Translation Theory and Cultural Idiom", "equivalence versus domestication", "reader reception contexts", "2022-09-11"),
        ("Renaissance Print Culture Networks", "early pamphlet circulation", "marginalia provenance tracking", "2023-06-07"),
        ("Comparative Folklore Motif Indexing", "narrative variant clustering", "regional transmission paths", "2022-11-16"),
        ("Colonial Archive Critical Readings", "silenced perspective recovery", "metadata bias interrogation", "2023-10-28"),
        ("Philosophy of Scientific Explanation", "deductive-nomological critique", "causal mechanism accounts", "2021-09-30"),
        ("Documentary Film Ethics and Consent", "editorial framing responsibility", "participant representation norms", "2024-04-14"),
        ("Linguistic Landscape Urban Studies", "multilingual signage mapping", "language policy visibility", "2023-04-09"),
        ("Classical Rhetoric in Modern Media", "ethos and audience framing", "argumentative trope analysis", "2022-07-05"),
        ("History of Academic Citation Practices", "footnote convention evolution", "intellectual attribution norms", "2023-12-01"),
        ("Museum Provenance Research Standards", "ownership chain documentation", "restitution dialogue frameworks", "2024-03-26"),
        ("Postwar Literary Periodical Networks", "small press correspondence", "transnational aesthetic exchange", "2022-03-19"),
        ("Qualitative Interview Coding Rigor", "thematic saturation checks", "reflexive researcher memos", "2023-08-03"),
    ],
    "general_web": [
        ("Renewable Grid Storage Expansion", "utility-scale battery parks", "peak demand balancing", "2024-02-12"),
        ("High-Speed Rail Electrification Plans", "intercity corridor upgrades", "emissions reduction estimates", "2023-11-24"),
        ("Municipal Recycling Sorting Advances", "optical sensor separation", "contamination rate reduction", "2024-04-09"),
        ("Public Library Digital Lending Trends", "e-book licensing costs", "equitable patron access", "2023-07-17"),
        ("Urban Canopy Heat Island Mitigation", "native shade tree planting", "summer surface temperature drops", "2024-06-03"),
        ("Open Civic Data Portals", "standardized transit feeds", "transparent budget dashboards", "2023-05-08"),
        ("Community Solar Subscription Programs", "shared rooftop arrays", "low-income utility savings", "2022-10-27"),
        ("Floodplain Resilience Infrastructure", "permeable pavement retrofits", "stormwater runoff attenuation", "2024-01-11"),
        ("Consumer Right-to-Repair Legislation", "replacement part availability", "diagnostic manual access", "2023-09-13"),
        ("Satellite Broadband Rural Connectivity", "low-earth orbit latency", "regional backhaul economics", "2024-03-04"),
        ("Vertical Farming Energy Efficiency", "LED spectrum optimization", "closed-loop water reuse", "2022-12-19"),
        ("Electric Ferry Maritime Trials", "shoreline fast charging", "harbor noise reduction", "2023-08-29"),
        ("Independent Local Journalism Funding", "nonprofit reader memberships", "investigative reporting partnerships", "2024-05-15"),
        ("Smart Building HVAC Scheduling", "occupancy sensor feedback", "off-peak thermal pre-cooling", "2023-03-06"),
        ("Accessible Web Design Standards", "keyboard navigation contrast", "screen-reader semantic landmarks", "2022-08-14"),
    ],
    "local_only": [
        ("Internal Lab Safety Handbook", "chemical storage segregation", "emergency eyewash inspection", "2024-01-05"),
        ("Capstone Report Formatting Guide", "margin and citation templates", "figure accessibility captions", "2024-02-01"),
        ("Department Compute Cluster Policy", "batch job queue limits", "shared scratch storage cleanup", "2023-10-12"),
        ("IRB Research Ethics Checklist", "informed consent anonymization", "minimal-risk review timelines", "2024-03-10"),
        ("Open-Source Contribution Guidelines", "branch naming conventions", "automated pull-request checks", "2023-11-28"),
        ("Dataset Documentation Card Template", "collection provenance notes", "known coverage limitations", "2024-04-18"),
        ("Peer Review Calibration Rubric", "evidence quality scoring", "constructive revision feedback", "2023-09-04"),
        ("Seminar Presentation Timing Guide", "problem statement framing", "live demo fallback plans", "2024-01-25"),
        ("Lab Notebook Archival Procedure", "timestamped experiment logs", "reproducible environment locks", "2023-06-15"),
        ("Student Travel Reimbursement Rules", "itemized receipt retention", "pre-approval submission deadlines", "2023-08-22"),
        ("Equipment Checkout Responsibility", "calibration log updates", "damage reporting procedures", "2022-11-11"),
        ("Software Security Review Baseline", "input validation checklists", "secret rotation verification", "2024-05-02"),
        ("Thesis Defense Scheduling Checklist", "committee availability tracking", "draft deposit deadlines", "2023-12-06"),
        ("Data Backup Retention Policy", "encrypted snapshot verification", "disaster recovery drills", "2024-02-24"),
        ("Accessibility Audit Internal Guide", "color contrast thresholds", "caption accuracy verification", "2023-07-09"),
    ],
}


def build_seed_documents(category_ids: Optional[list[CategoryId]] = None) -> list[dict]:
    """Generate 15 structured, domain-authentic sample documents per category."""
    targets = category_ids or list(load_categories().keys())
    docs: list[dict] = []

    for category in targets:
        topics = _CATEGORY_TOPICS[category]
        for idx, (title, focus_a, focus_b, pub_date) in enumerate(topics, start=1):
            source_id = f"seed-{category}-{idx:02d}"
            text = (
                f"{title} examines practical methods for evaluating {focus_a} alongside {focus_b} "
                f"in modern {category.replace('_', ' ')} workflows. "
                f"Researchers consistently emphasize that reliable evaluation depends on transparent "
                f"documentation, reproducible benchmarks, and explicit reporting of scope limitations. "
                f"When teams study {focus_a}, they observe meaningful differences between controlled "
                f"fixture experiments and messy real-world collections containing incomplete metadata. "
                f"Integrating {focus_b} further improves interpretability by helping human reviewers "
                f"distinguish strong primary evidence from incidental topical similarity. "
                f"A disciplined engineering checklist requires recording input normalization rules, "
                f"separating original publication timestamps from later retrieval dates, and retaining "
                f"clear audit trails for every analytical claim. "
                f"Future work on {title.lower()} focuses on lightweight local execution, robust error "
                f"handling under partial data availability, and careful calibration across diverse "
                f"document lengths and domain vocabularies. "
                f"Overall, treating automated similarity outputs as reviewable evidence rather than "
                f"definitive verdicts remains central to responsible analysis."
            )
            docs.append(
                {
                    "source_id": source_id,
                    "category": category,
                    "title": title,
                    "url": f"https://corpus.local/{category}/{idx:02d}",
                    "doi": None,
                    "published_at": pub_date,
                    "date_type": "published",
                    "text": text,
                }
            )
    return docs


def _default_bge_embedder(model_name: str) -> EmbedFn:
    print(f"[seed] Loading SentenceTransformer '{model_name}' (first import/download can take several minutes on CPU)...", flush=True)
    os.environ.setdefault("HF_HOME", settings.hf_home)
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(model_name)
    print(f"[seed] Model '{model_name}' ready.", flush=True)

    def _embed(texts: list[str]) -> list[list[float]]:
        vectors = encoder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()

    return _embed


def seed_local_corpus(
    *,
    chroma_dir: str | Path | None = None,
    collection_name: str = COLLECTION_NAME,
    model_name: str | None = None,
    embed_fn: EmbedFn | None = None,
    reset: bool = False,
    batch_size: int = 32,
    export_jsonl: str | Path | None = None,
) -> dict[str, int]:
    """Chunk and upsert sample documents per category into ChromaDB."""
    target_dir = Path(chroma_dir or settings.chroma_persist_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    docs = build_seed_documents()

    if export_jsonl is not None:
        out_path = Path(export_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for doc in docs:
                fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    client = chromadb.PersistentClient(path=str(target_dir))
    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    passages: list[str] = []
    metadatas: list[dict] = []

    for doc in docs:
        chunked = chunk_text(doc["text"], min_words=100, max_words=250, overlap_words=30)
        for chunk in chunked.chunks:
            chunk_id = f"{doc['source_id']}-c{chunk.seq_index:02d}"
            ids.append(chunk_id)
            passages.append(chunk.text)
            metadatas.append(
                {
                    "category": doc["category"],
                    "source_id": doc["source_id"],
                    "scan_id": "local_corpus",
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                    "title": doc["title"],
                    "url": doc["url"],
                    "published_at": doc["published_at"],
                    "date_type": doc["date_type"],
                    "text_hash": chunk.text_hash,
                }
            )

    encoder_fn = embed_fn or _default_bge_embedder(model_name or settings.bi_encoder_model)

    total_batches = (len(passages) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(passages), batch_size), start=1):
        end = start + batch_size
        batch_texts = passages[start:end]
        batch_embeddings = encoder_fn(batch_texts)
        collection.upsert(
            ids=ids[start:end],
            documents=batch_texts,
            embeddings=batch_embeddings,
            metadatas=metadatas[start:end],
        )
        if embed_fn is None:
            print(f"[seed] Upserted batch {b_idx}/{total_batches} ({min(end, len(passages))}/{len(passages)} passages)", flush=True)

    return {
        "documents_indexed": len(docs),
        "passages_upserted": len(ids),
        "collection_count": collection.count(),
    }


def deterministic_hash_embedder(dim: int = 384) -> EmbedFn:
    """Zero-download unit-test embedder producing normalized pseudo-vectors."""

    def _embed(texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(dim)]
            norm = sum(v * v for v in raw) ** 0.5 or 1.0
            vectors.append([v / norm for v in raw])
        return vectors

    return _embed


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local_corpus_passages in ChromaDB.")
    parser.add_argument("--chroma-dir", default=settings.chroma_persist_dir)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--model", default=settings.bi_encoder_model)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--export-jsonl", default=None)
    args = parser.parse_args()

    summary = seed_local_corpus(
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        model_name=args.model,
        reset=args.reset,
        batch_size=args.batch_size,
        export_jsonl=args.export_jsonl,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
