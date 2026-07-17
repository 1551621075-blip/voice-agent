import asyncio

from app.llm.client import FakeLLM
from app.models import Keyword, Segment, Transcript
from app.modules.semantic_matcher import match_semantic


def _t() -> Transcript:
    segs = [
        Segment(idx=0, start=0, end=2, text="hello everyone",
                text_normalized="hello everyone", lang="en"),
        Segment(idx=1, start=2, end=5, text="our refund policy is 30 days",
                text_normalized="our refund policy is 30 days", lang="en"),
    ]
    return Transcript(full_text="hello everyone our refund policy is 30 days",
                      full_text_normalized="hello everyone our refund policy is 30 days",
                      dominant_lang="en", segments=segs, duration_sec=5.0)


def _kw(idx: int, raw: str) -> Keyword:
    return Keyword(idx=idx, raw=raw, normalized=raw.lower(), lang="en")


def test_semantic_hit_with_valid_quote():
    t = _t()
    kws = [_kw(0, "refund policy")]
    fake = FakeLLM(scripted=[{
        "results": [{
            "idx": 0, "keyword": "refund policy",
            "mentioned": True, "confidence": 0.95,
            "evidence": [{"seg_idx": 1,
                          "quote": "our refund policy is 30 days",
                          "reason": "explicit mention"}],
        }]
    }])
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=2, enable_recall=False))
    assert out[0].semantic_hit is True
    assert out[0].semantic_confidence == 0.95
    assert out[0].semantic_evidence[0].seg_idx == 1


def test_semantic_downgrades_on_hallucinated_quote():
    t = _t()
    kws = [_kw(0, "refund policy")]
    fake = FakeLLM(scripted=[{
        "results": [{
            "idx": 0, "keyword": "refund policy",
            "mentioned": True, "confidence": 0.95,
            "evidence": [{"seg_idx": 1,
                          "quote": "we absolutely never mentioned this",
                          "reason": "made up"}],
        }]
    }])
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=2, enable_recall=False))
    # Hallucinated quote → downgraded
    assert out[0].semantic_hit is False


def test_semantic_downgrades_below_threshold():
    t = _t()
    kws = [_kw(0, "refund policy")]
    fake = FakeLLM(scripted=[{
        "results": [{
            "idx": 0, "keyword": "refund policy",
            "mentioned": True, "confidence": 0.3,
            "evidence": [{"seg_idx": 1,
                          "quote": "our refund policy is 30 days",
                          "reason": "weak"}],
        }]
    }])
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=2, enable_recall=False,
                                     confidence_threshold=0.5))
    assert out[0].semantic_hit is False


def test_semantic_batches_correctly():
    t = _t()
    kws = [_kw(i, f"kw{i}") for i in range(35)]
    scripted = []
    # Three batches of 15/15/5
    for start in (0, 15, 30):
        batch = kws[start:start + 15]
        scripted.append({"results": [
            {"idx": k.idx, "keyword": k.raw,
             "mentioned": False, "confidence": 0.0, "evidence": []}
            for k in batch
        ]})
    fake = FakeLLM(scripted=scripted)
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=3, enable_recall=False))
    assert fake.calls == 3
    assert len(out) == 35
    assert all(r.semantic_hit is False for r in out)
