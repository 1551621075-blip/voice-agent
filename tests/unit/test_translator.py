import asyncio

from app.llm.client import FakeLLM
from app.models import Keyword
from app.modules.translator import batch_translate


def test_batch_translate_populates_translations():
    kws = [
        Keyword(idx=0, raw="退款政策", normalized="退款政策", lang="zh"),
        Keyword(idx=1, raw="免费试用", normalized="免费试用", lang="zh"),
    ]
    fake = FakeLLM(scripted=[
        {"translations": ["refund policy", "free trial"]}
    ])
    out = asyncio.run(batch_translate(kws, target_lang="en", llm=fake))
    assert out[0].translations["en"] == "refund policy"
    assert out[1].translations["en"] == "free trial"
    assert fake.calls == 1


def test_batch_translate_noop_when_same_language():
    kws = [Keyword(idx=0, raw="hi", normalized="hi", lang="en")]
    fake = FakeLLM(scripted=[])
    out = asyncio.run(batch_translate(kws, target_lang="en", llm=fake))
    assert fake.calls == 0
    assert out == kws
