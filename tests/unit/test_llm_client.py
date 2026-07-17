import asyncio

from app.llm.client import LLMClient, FakeLLM


def test_fake_llm_returns_scripted_json():
    fake = FakeLLM(scripted=[{"results": [{"idx": 0, "keyword": "a",
                                            "mentioned": True,
                                            "confidence": 0.9, "evidence": []}]}])
    out = asyncio.run(fake.complete_json(
        system="s", user="u", schema={"type": "object"}))
    assert out["results"][0]["mentioned"] is True


def test_fake_llm_call_counter():
    fake = FakeLLM(scripted=[{}, {}])
    asyncio.run(fake.complete_json(system="", user="", schema={}))
    asyncio.run(fake.complete_json(system="", user="", schema={}))
    assert fake.calls == 2


def test_llama_extract_json_direct():
    from app.llm.client import LlamaCppLLM
    assert LlamaCppLLM._extract_json('{"a": 1}') == {"a": 1}


def test_llama_extract_json_from_prose():
    from app.llm.client import LlamaCppLLM
    text = 'Sure!\n```json\n{"a": 2}\n```\nCheers.'
    assert LlamaCppLLM._extract_json(text) == {"a": 2}


def test_llama_extract_json_raises_on_garbage():
    import pytest as _p
    from app.llm.client import LlamaCppLLM
    with _p.raises(ValueError):
        LlamaCppLLM._extract_json("no json here at all")
