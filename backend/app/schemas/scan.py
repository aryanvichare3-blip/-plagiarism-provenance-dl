"""Shared frozen Pydantic v2 contracts (Cookbook §3.1)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

CategoryId = Literal[
    "cs_ai",
    "biomedical",
    "business_law",
    "humanities",
    "general_web",
    "local_only",
]
MatchType = Literal["exact", "near_verbatim", "semantic_candidate"]
DateType = Literal["published", "updated", "archive_capture", "unknown"]
RetrievalStatus = Literal[
    "success",
    "blocked",
    "timeout",
    "unsupported_content",
    "empty_text",
]


class ScanOptions(BaseModel):
    depth: Literal["fast", "standard"] = "standard"
    include_web: bool = True
    include_explanation: bool = False


class ScanCreateRequest(BaseModel):
    text: str = Field(..., min_length=200)
    category: CategoryId
    options: ScanOptions = Field(default_factory=ScanOptions)


class TextSpan(BaseModel):
    text: str
    start_offset: int
    end_offset: int


class MatchScores(BaseModel):
    exact_overlap_ratio: float
    bi_encoder: float
    cross_encoder: Optional[float] = None


class MatchRecord(BaseModel):
    match_id: str
    source_id: str
    match_type: MatchType
    submitted_span: TextSpan
    source_span: TextSpan
    scores: MatchScores
    evidence: list[str]
    explanation: Optional[str] = None


class SourceRecord(BaseModel):
    source_id: str
    title: str
    url: Optional[str] = None
    doi: Optional[str] = None
    published_at: Optional[str] = None
    date_type: DateType = "unknown"
    retrieved_at: str
    retrieval_status: RetrievalStatus


class ProvenanceEdge(BaseModel):
    from_source_id: str
    to_source_id: str
    relationship: str = "textual_overlap"
    confidence: Literal["high", "medium", "low"]
    evidence_match_ids: list[str]
    chronology_note: str


class ScanResultResponse(BaseModel):
    scan_id: str
    category: CategoryId
    status: str
    disclaimer: str = (
        "Evidence of textual similarity and possible provenance only; "
        "not a plagiarism verdict."
    )
    summary: dict
    coverage: dict
    matches: list[MatchRecord]
    sources: list[SourceRecord]
    provenance_edges: list[ProvenanceEdge]
