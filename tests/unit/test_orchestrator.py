import asyncio

from app.llm.client import FakeLLM
from app.models import Segment, Transcript
from app.orchestrator import analyze_with_deps


class _FakeASR:
    def __init__(self, transcript: Transcript):
        self._t = transcript

    def transcribe(self, path, hint_lang=None):
        return self._t


def _tx() -> Transcript:
    segs = [
        Segment(idx=0, start=0, end=2, text="hello",
                text_normalized="hello", lang="en"),
        Segment(idx=1, start=2, end=5, text="our refund policy is 30 days",
                text_normalized="our refund policy is 30 days", lang="en"),
    ]
    return Transcript(full_text="hello our refund policy is 30 days",
                      full_text_normalized="hello our refund policy is 30 days",
                      dominant_lang="en", segments=segs, duration_sec=5.0)


def test_analyze_end_to_end_with_fakes():
    asr = _FakeASR(_tx())
    llm = FakeLLM(scripted=[
        # Semantic batch (1 batch: 2 keywords)
        {"results": [
            {"idx": 0, "keyword": "refund policy",
             "mentioned": True, "confidence": 0.95,
             "evidence": [{"seg_idx": 1,
                           "quote": "our refund policy is 30 days",
                           "reason": "direct"}]},
            {"idx": 1, "keyword": "shipping",
             "mentioned": False, "confidence": 0.1, "evidence": []},
        ]},
    ])
    report = asyncio.run(analyze_with_deps(
        audio_path="fake.mp3",
        keywords_raw="refund policy\nshipping",
        asr=asr, llm=llm,
        batch_size=15, concurrency=2,
        max_edit_distance=1, enable_recall=False,
    ))
    assert report.keywords_count == 2
    assert report.precision_score == 50.0  # only "refund policy" literal
    assert report.semantic_score == 50.0
    assert report.per_keyword[0].precision_hit is True
    assert report.per_keyword[0].semantic_hit is True
    assert report.per_keyword[1].precision_hit is False


def test_parse_keywords_splits_lines_and_commas():
    from app.orchestrator import parse_keywords_raw
    kws = parse_keywords_raw("退款政策, 免费试用\nAI, CRM")
    assert [k.raw for k in kws] == ["退款政策", "免费试用", "AI", "CRM"]
    assert all(k.idx == i for i, k in enumerate(kws))


def test_parse_keywords_enforces_max():
    import pytest as _p
    from app.orchestrator import parse_keywords_raw
    raw = ",".join(f"k{i}" for i in range(101))
    with _p.raises(ValueError):
        parse_keywords_raw(raw, max_keywords=100)
