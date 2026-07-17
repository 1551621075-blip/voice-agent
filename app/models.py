"""Pydantic data models for the analyzer pipeline."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idx: int
    start: float
    end: float
    text: str
    text_normalized: str
    lang: str


class Transcript(BaseModel):
    model_config = ConfigDict(extra="forbid")
    full_text: str
    full_text_normalized: str
    dominant_lang: str
    segments: list[Segment]
    duration_sec: float


class Keyword(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idx: int
    raw: str
    normalized: str
    translations: dict[str, str] = Field(default_factory=dict)
    lang: str


class MatchSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seg_idx: int
    start_sec: float
    end_sec: float
    matched_text: str
    distance: int


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seg_idx: int
    start_sec: float
    end_sec: float
    quote: str
    reason: str


class KeywordResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    keyword: Keyword
    precision_hit: bool
    precision_matches: list[MatchSpan] = Field(default_factory=list)
    semantic_hit: bool
    semantic_confidence: float
    semantic_evidence: list[Evidence] = Field(default_factory=list)


class ReportMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    started_at: datetime
    finished_at: datetime
    asr_model: str
    llm_model: str
    total_llm_calls: int
    approx_cost_usd: float
    notes: Optional[str] = None


class AnalysisReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio_file: str
    duration_sec: float
    dominant_lang: str
    keywords_count: int
    precision_score: float
    semantic_score: float
    per_keyword: list[KeywordResult]
    transcript: Transcript
    meta: ReportMeta
