from app.llm.prompts import (
    SEMANTIC_SYSTEM_PROMPT, build_semantic_user_prompt,
    TRANSLATE_SYSTEM_PROMPT, build_translate_user_prompt,
)
from app.llm.schemas import SEMANTIC_SCHEMA, TRANSLATE_SCHEMA
from app.models import Segment, Transcript, Keyword


def test_semantic_system_covers_rules():
    for anchor in ["LANGUAGE-AGNOSTIC", "CONSERVATIVE", "EVIDENCE-REQUIRED",
                   "NO HALLUCINATION", "NEGATION", "PARTIAL OVERLAP"]:
        assert anchor in SEMANTIC_SYSTEM_PROMPT


def test_semantic_user_prompt_contains_transcript_and_batch():
    seg = Segment(idx=0, start=0, end=1, text="hi",
                  text_normalized="hi", lang="en")
    t = Transcript(full_text="hi", full_text_normalized="hi",
                   dominant_lang="en", segments=[seg], duration_sec=1)
    kws = [Keyword(idx=0, raw="退款", normalized="退款", lang="zh")]
    user = build_semantic_user_prompt(
        transcript=t, keywords=kws, batch_idx=1, total_batches=1,
        recall_hints={0: [0]},
    )
    assert "[0 | 0.0-1.0]" in user
    assert '"退款"' in user
    assert "batch 1/1" in user


def test_schemas_are_valid_json_schema_shape():
    assert SEMANTIC_SCHEMA["type"] == "object"
    assert "results" in SEMANTIC_SCHEMA["properties"]
    assert TRANSLATE_SCHEMA["properties"]["translations"]["type"] == "array"


def test_translate_prompt_roundtrip():
    kws = [Keyword(idx=0, raw="退款政策", normalized="退款政策", lang="zh")]
    p = build_translate_user_prompt(kws, target_language="en")
    assert "退款政策" in p and "en" in p.lower()
    assert "TRANSLATE" in TRANSLATE_SYSTEM_PROMPT.upper() or \
           "translate" in TRANSLATE_SYSTEM_PROMPT
