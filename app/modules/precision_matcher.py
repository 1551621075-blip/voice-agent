"""Precision (literal-touch) matcher: substring + edit-distance fallback
against normalized segment text. Uses translations when transcript language
differs from keyword language."""
from __future__ import annotations

from typing import Sequence

from rapidfuzz.distance import Levenshtein

from app.models import Keyword, KeywordResult, MatchSpan, Segment, Transcript
from app.modules.normalizer import normalize


def _candidates(kw: Keyword) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in [kw.normalized, *kw.translations.values()]:
        c_n = normalize(c)
        if c_n and c_n not in seen:
            seen.add(c_n)
            out.append(c_n)
    return out


def _find_match(cand: str, seg: Segment,
                max_edit_distance: int) -> MatchSpan | None:
    hay = seg.text_normalized
    if not cand or not hay:
        return None
    # Exact substring
    idx = hay.find(cand)
    if idx >= 0:
        return MatchSpan(seg_idx=seg.idx, start_sec=seg.start, end_sec=seg.end,
                         matched_text=hay[idx:idx + len(cand)], distance=0)
    # Fuzzy sliding window (only for candidates of length >= 3)
    if len(cand) < 3:
        return None
    allowed = max(max_edit_distance, len(cand) // 5)
    L = len(cand)
    # try windows of length L-1 .. L+1 to allow small length diffs
    for wlen in (L, L - 1, L + 1):
        if wlen < 1 or wlen > len(hay):
            continue
        best: tuple[int, int] | None = None  # (distance, start_idx)
        for start in range(0, len(hay) - wlen + 1):
            span = hay[start:start + wlen]
            d = Levenshtein.distance(cand, span, score_cutoff=allowed)
            if d <= allowed:
                if best is None or d < best[0]:
                    best = (d, start)
                    if d == 0:
                        break
        if best is not None:
            d, start = best
            return MatchSpan(seg_idx=seg.idx, start_sec=seg.start,
                             end_sec=seg.end,
                             matched_text=hay[start:start + wlen],
                             distance=d)
    return None


def match_precision(
    transcript: Transcript,
    keywords: Sequence[Keyword],
    *,
    max_edit_distance: int = 1,
) -> list[KeywordResult]:
    results: list[KeywordResult] = []
    for kw in keywords:
        matches: list[MatchSpan] = []
        for cand in _candidates(kw):
            for seg in transcript.segments:
                m = _find_match(cand, seg, max_edit_distance)
                if m is not None:
                    matches.append(m)
        # Dedup by (seg_idx, matched_text)
        seen: set[tuple[int, str]] = set()
        unique: list[MatchSpan] = []
        for m in matches:
            k = (m.seg_idx, m.matched_text)
            if k not in seen:
                seen.add(k)
                unique.append(m)
        results.append(KeywordResult(
            keyword=kw,
            precision_hit=bool(unique),
            precision_matches=unique,
            semantic_hit=False,           # filled later
            semantic_confidence=0.0,
            semantic_evidence=[],
        ))
    return results
