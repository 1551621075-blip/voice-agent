from app.config import Config, resolve_provider


def test_resolve_provider_explicit_wins():
    cfg = Config(llm_provider="llama", gemini_api_key="x")
    assert resolve_provider(cfg) == "llama"


def test_resolve_provider_auto_picks_gemini_when_key_set():
    cfg = Config(llm_provider="auto", gemini_api_key="x")
    assert resolve_provider(cfg) == "gemini"


def test_resolve_provider_auto_falls_back_to_llama():
    cfg = Config(llm_provider="auto", gemini_api_key="")
    assert resolve_provider(cfg) == "llama"
