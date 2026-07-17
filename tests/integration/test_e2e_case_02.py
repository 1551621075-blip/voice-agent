"""End-to-end integration test for case_02 (English training).

Skipped if audio or GEMINI_API_KEY missing.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from app.orchestrator import analyze


CASE = Path("tests/data/cases/case_02_en_training")


def _skip_reason() -> str | None:
    if not (CASE / "audio.mp3").exists():
        return "audio not generated; run scripts.gen_test_audio"
    if os.getenv("GEMINI_API_KEY"):
        return None
    try:
        import llama_cpp  # noqa: F401
        return None
    except ImportError:
        return "no LLM available: set GEMINI_API_KEY or pip install llama-cpp-python"


@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_case_02_en_training_meets_targets():
    keywords = json.loads((CASE / "keywords.json").read_text("utf-8"))
    gt = json.loads((CASE / "ground_truth.json").read_text("utf-8"))["keywords"]
    kw_text = "\n".join(keywords)

    report = asyncio.run(analyze(str(CASE / "audio.mp3"), kw_text))
    by_raw = {k.keyword.raw: k for k in report.per_keyword}
    tp_p = fp_p = fn_p = tp_s = fp_s = fn_s = 0
    for exp in gt:
        got = by_raw[exp["raw"]]
        if exp["precision_expected"] and got.precision_hit:      tp_p += 1
        if not exp["precision_expected"] and got.precision_hit:  fp_p += 1
        if exp["precision_expected"] and not got.precision_hit:  fn_p += 1
        if exp["semantic_expected"] and got.semantic_hit:        tp_s += 1
        if not exp["semantic_expected"] and got.semantic_hit:    fp_s += 1
        if exp["semantic_expected"] and not got.semantic_hit:    fn_s += 1

    def _f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0
        r = tp / (tp + fn) if (tp + fn) else 0
        return (2 * p * r / (p + r)) if (p + r) else 0

    f1_p = _f1(tp_p, fp_p, fn_p)
    f1_s = _f1(tp_s, fp_s, fn_s)
    print(f"case_02 f1_precision={f1_p:.2f} f1_semantic={f1_s:.2f}")
    assert f1_p >= 0.90
    assert f1_s >= 0.87
