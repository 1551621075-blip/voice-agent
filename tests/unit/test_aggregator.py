from datetime import datetime

from app.models import (Evidence, Keyword, KeywordResult, MatchSpan,
                        Segment, Transcript, ReportMeta)
from app.modules.aggregator import aggregate, merge_precision_semantic


def _kw(idx: int, raw: str) -> Keyword:
    return Keyword(idx=idx, raw=raw, normalized=raw, lang="en")


def _t() -> Transcript:
    return Transcript(full_text="", full_text_normalized="",
                      dominant_lang="en", segments=[], duration_sec=0.0)


def _meta() -> ReportMeta:
    return ReportMeta(started_at=datetime(2026, 1, 1),
                      finished_at=datetime(2026, 1, 1),
                      asr_model="x", llm_model="y",
                      total_llm_calls=0, approx_cost_usd=0.0)


def test_merge_combines_two_result_lists():
    kws = [_kw(0, "a"), _kw(1, "b")]
    p = [
        KeywordResult(keyword=kws[0], precision_hit=True,
                      precision_matches=[MatchSpan(seg_idx=0, start_sec=0,
                                                    end_sec=1,
                                                    matched_text="a",
                                                    distance=0)],
                      semantic_hit=False, semantic_confidence=0.0),
        KeywordResult(keyword=kws[1], precision_hit=False,
                      semantic_hit=False, semantic_confidence=0.0),
    ]
    s = [
        KeywordResult(keyword=kws[0], precision_hit=False,
                      semantic_hit=True, semantic_confidence=0.9,
                      semantic_evidence=[Evidence(seg_idx=0, start_sec=0,
                                                   end_sec=1, quote="a",
                                                   reason="r")]),
        KeywordResult(keyword=kws[1], precision_hit=False,
                      semantic_hit=True, semantic_confidence=0.7),
    ]
    merged = merge_precision_semantic(kws, p, s)
    assert merged[0].precision_hit is True
    assert merged[0].semantic_hit is True
    assert merged[0].semantic_confidence == 0.9
    assert merged[1].precision_hit is False
    assert merged[1].semantic_hit is True


def test_aggregate_scores():
    kws = [_kw(0, "a"), _kw(1, "b"), _kw(2, "c"), _kw(3, "d")]
    p = [KeywordResult(keyword=kws[i], precision_hit=(i < 2),
                       semantic_hit=False, semantic_confidence=0.0)
         for i in range(4)]
    s = [KeywordResult(keyword=kws[i], precision_hit=False,
                       semantic_hit=(i < 3), semantic_confidence=0.9)
         for i in range(4)]
    r = aggregate(kws, p, s, _t(), _meta())
    assert r.precision_score == 50.0
    assert r.semantic_score == 75.0
    assert r.keywords_count == 4


def test_aggregate_empty_keywords_scores_zero():
    r = aggregate([], [], [], _t(), _meta())
    assert r.precision_score == 0.0
    assert r.semantic_score == 0.0
    assert r.keywords_count == 0
