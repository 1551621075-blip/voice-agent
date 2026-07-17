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
