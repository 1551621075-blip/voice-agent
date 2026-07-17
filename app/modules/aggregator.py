"""Merge precision + semantic per-keyword results and compute scores."""
from __future__ import annotations

from typing import Sequence

from app.models import (AnalysisReport, Keyword, KeywordResult,
                        ReportMeta, Transcript)


def merge_precision_semantic(
    keywords: Sequence[Keyword],
    precision: Sequence[KeywordResult],
    semantic: Sequence[KeywordResult],
) -> list[KeywordResult]:
    p_by_idx = {r.keyword.idx: r for r in precision}
    s_by_idx = {r.keyword.idx: r for r in semantic}
    merged: list[KeywordResult] = []
    for kw in keywords:
        p = p_by_idx.get(kw.idx)
        s = s_by_idx.get(kw.idx)
        merged.append(KeywordResult(
            keyword=kw,
            precision_hit=bool(p and p.precision_hit),
            precision_matches=list(p.precision_matches) if p else [],
            semantic_hit=bool(s and s.semantic_hit),
            semantic_confidence=float(s.semantic_confidence) if s else 0.0,
            semantic_evidence=list(s.semantic_evidence) if s else [],
        ))
    return merged


def _pct(hits: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round(100.0 * hits / total, 2)


def aggregate(
    keywords: Sequence[Keyword],
    precision: Sequence[KeywordResult],
    semantic: Sequence[KeywordResult],
    transcript: Transcript,
    meta: ReportMeta,
    *,
    audio_file: str = "",
) -> AnalysisReport:
    merged = merge_precision_semantic(keywords, precision, semantic)
    p_hits = sum(1 for r in merged if r.precision_hit)
    s_hits = sum(1 for r in merged if r.semantic_hit)
    return AnalysisReport(
        audio_file=audio_file,
        duration_sec=transcript.duration_sec,
        dominant_lang=transcript.dominant_lang,
        keywords_count=len(merged),
        precision_score=_pct(p_hits, len(merged)),
        semantic_score=_pct(s_hits, len(merged)),
        per_keyword=merged,
        transcript=transcript,
        meta=meta,
    )
