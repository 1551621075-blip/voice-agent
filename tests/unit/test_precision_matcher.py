from app.models import Keyword, Segment, Transcript
from app.modules.precision_matcher import match_precision


def _t(*seg_texts: str, lang: str = "zh") -> Transcript:
    segs = [Segment(idx=i, start=i, end=i + 1, text=s,
                    text_normalized=s.lower(), lang=lang)
            for i, s in enumerate(seg_texts)]
    return Transcript(full_text=" ".join(seg_texts),
                      full_text_normalized=" ".join(seg_texts).lower(),
                      dominant_lang=lang, segments=segs,
                      duration_sec=float(len(seg_texts)))


def _kw(raw: str, lang: str = "zh", translations: dict | None = None) -> Keyword:
    return Keyword(idx=0, raw=raw, normalized=raw.lower(),
                   lang=lang, translations=translations or {})


def test_exact_substring_hits_with_distance_zero():
    t = _t("我们的退款政策是30天")
    res = match_precision(t, [_kw("退款政策")])
    r = res[0]
    assert r.precision_hit is True
    assert r.precision_matches[0].distance == 0


def test_no_hit_when_absent():
    t = _t("today weather is nice", lang="en")
    res = match_precision(t, [_kw("refund policy", lang="en")])
    assert res[0].precision_hit is False


def test_edit_distance_tolerates_asr_typo():
    # ASR error: 五险一金 → 五险一斤 (distance 1)
    t = _t("公司提供五险一斤")
    res = match_precision(t, [_kw("五险一金")], max_edit_distance=1)
    assert res[0].precision_hit is True
    assert res[0].precision_matches[0].distance == 1


def test_short_keyword_no_fuzzy():
    # length < 3 — only exact substring, no fuzzy
    t = _t("he said ai is amazing", lang="en")
    res = match_precision(t, [_kw("ai", lang="en")])
    assert res[0].precision_hit is True


def test_translation_matches_when_transcript_other_language():
    t = _t("our refund policy is generous", lang="en")
    kw = _kw("退款政策", lang="zh",
             translations={"en": "refund policy"})
    res = match_precision(t, [kw])
    assert res[0].precision_hit is True
