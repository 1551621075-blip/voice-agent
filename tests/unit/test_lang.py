from app.modules.lang import detect_lang, dominant_lang


def test_detect_zh():
    assert detect_lang("退款政策") == "zh"


def test_detect_en():
    assert detect_lang("refund policy") == "en"


def test_detect_ja():
    assert detect_lang("これはテストです") == "ja"


def test_dominant_lang_mixed():
    segs = [("zh", 10.0), ("en", 3.0), ("zh", 5.0)]
    assert dominant_lang(segs) == "zh"


def test_dominant_lang_empty_defaults_en():
    assert dominant_lang([]) == "en"


def test_short_ascii_defaults_to_en():
    # langdetect misclassifies short ASCII as tl/other; we override.
    assert detect_lang("shipping") == "en"
    assert detect_lang("refund") == "en"
