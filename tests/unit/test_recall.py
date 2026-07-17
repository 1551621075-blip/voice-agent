from app.models import Keyword, Segment, Transcript
from app.modules.recall import recall_top_segments


def _make_t(texts: list[str]) -> Transcript:
    segs = [Segment(idx=i, start=i, end=i + 1, text=t,
                    text_normalized=t.lower(), lang="en")
            for i, t in enumerate(texts)]
    return Transcript(full_text=" ".join(texts),
                      full_text_normalized=" ".join(texts).lower(),
                      dominant_lang="en", segments=segs,
                      duration_sec=float(len(texts)))


def test_recall_prefers_segments_containing_keyword():
    t = _make_t(["today weather is nice",
                 "our refund policy is 30 days",
                 "have a good day"])
    kws = [Keyword(idx=0, raw="refund policy",
                   normalized="refund policy", lang="en")]
    out = recall_top_segments(t, kws, top_k=1)
    assert out[0] == [1]


def test_recall_returns_top_k_for_each_keyword():
    t = _make_t(["a b c", "b c d", "c d e", "x y z"])
    kws = [Keyword(idx=0, raw="c d", normalized="c d", lang="en"),
           Keyword(idx=1, raw="unknown", normalized="unknown", lang="en")]
    out = recall_top_segments(t, kws, top_k=2)
    assert len(out[0]) == 2
    # Even for missing keyword, we return top_k best-guess segments (never empty
    # so the LLM still has a hint).
    assert len(out[1]) == 2
