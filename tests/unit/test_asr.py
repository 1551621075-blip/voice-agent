from types import SimpleNamespace

from app.models import Transcript
from app.modules.asr import build_transcript_from_groq


def test_build_transcript_from_groq_verbose_json():
    fake = SimpleNamespace(
        duration=3.5,
        text="Hello world. 你好.",
        segments=[
            {"id": 0, "start": 0.0, "end": 1.8, "text": "Hello world."},
            {"id": 1, "start": 1.8, "end": 3.5, "text": " 你好."},
        ],
        language="en",
    )
    t: Transcript = build_transcript_from_groq(fake)
    assert t.duration_sec == 3.5
    assert len(t.segments) == 2
    assert t.segments[0].text_normalized == "hello world"
    assert t.segments[1].lang in ("zh", "en")  # detect per segment
    assert t.dominant_lang in ("en", "zh")
