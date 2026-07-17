from app.models import (
    Segment, Transcript, Keyword, MatchSpan, Evidence,
    KeywordResult, ReportMeta, AnalysisReport,
)
from datetime import datetime


def test_transcript_roundtrip():
    seg = Segment(idx=0, start=0.0, end=1.5, text="hi",
                  text_normalized="hi", lang="en")
    t = Transcript(full_text="hi", full_text_normalized="hi",
                   dominant_lang="en", segments=[seg], duration_sec=1.5)
    assert t.segments[0].text == "hi"
    assert t.model_dump()["segments"][0]["idx"] == 0


def test_keyword_defaults():
    kw = Keyword(idx=0, raw="退款", normalized="退款", lang="zh")
    assert kw.translations == {}


def test_report_scores_bounded():
    kw = Keyword(idx=0, raw="a", normalized="a", lang="en")
    kr = KeywordResult(
        keyword=kw, precision_hit=True, precision_matches=[],
        semantic_hit=False, semantic_confidence=0.2, semantic_evidence=[],
    )
    meta = ReportMeta(started_at=datetime(2026, 1, 1),
                      finished_at=datetime(2026, 1, 1),
                      asr_model="x", llm_model="y",
                      total_llm_calls=0, approx_cost_usd=0.0)
    t = Transcript(full_text="", full_text_normalized="",
                   dominant_lang="en", segments=[], duration_sec=0.0)
    r = AnalysisReport(
        audio_file="a.mp3", duration_sec=0.0, dominant_lang="en",
        keywords_count=1, precision_score=100.0, semantic_score=0.0,
        per_keyword=[kr], transcript=t, meta=meta,
    )
    assert 0 <= r.precision_score <= 100
