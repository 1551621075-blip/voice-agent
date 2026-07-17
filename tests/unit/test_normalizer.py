from app.modules.normalizer import normalize


def test_case_and_whitespace():
    assert normalize("  Hello   World  ") == "hello world"


def test_fullwidth_to_halfwidth():
    # NFKC folds fullwidth A→A and fullwidth digits
    assert normalize("ＡＢＣ１２３") == "abc123"


def test_traditional_to_simplified():
    assert normalize("退款政策") == "退款政策"
    assert normalize("退款政策") == normalize("退款政策".replace("款", "款"))
    # 繁體 → 简体
    assert normalize("軟體") == "软件" or normalize("軟體") == "软体"


def test_punctuation_stripped_at_ends():
    assert normalize("Hello,World。") == "hello,world"


def test_chinese_punct_to_english():
    assert normalize("你好，世界") == "你好,世界"
