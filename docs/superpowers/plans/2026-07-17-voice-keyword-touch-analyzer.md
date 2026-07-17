# Voice Keyword Touch Analyzer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a public Gradio-based AI workflow that analyzes ≤30-min audio against ≤100 user-supplied keywords, producing two scores: **Precision Touch** (rule-based fuzzy literal match) and **Semantic Mention** (LLM concept-level judgment), multilingual, evidence-backed, exportable as JSON/HTML/Excel/Markdown.

**Architecture:** Gradio UI → Orchestrator → (ASR: Groq Whisper w/ faster-whisper fallback) → parallel (Precision rule engine, Semantic LLM in batches of 15 w/ BM25 recall hints) → Aggregator → Exporter. All LLM calls use structured JSON schemas, evidence quotes are verified verbatim against the transcript.

**Tech Stack:** Python 3.11, Gradio 4.x, google-genai (Gemini 2.5 Flash), groq (Whisper), faster-whisper, rank-bm25, rapidfuzz, opencc, langdetect, pydantic v2, jinja2, openpyxl, edge-tts (test data), pytest.

**Spec:** `docs/superpowers/specs/2026-07-17-voice-keyword-touch-analyzer-design.md`

---

## Task Map (MVP → V1)

| # | Task | Depends on |
|---|---|---|
| 1 | Project scaffold + tooling | — |
| 2 | Pydantic data models (`app/models.py`) | 1 |
| 3 | Text normalizer (`app/modules/normalizer.py`) | 2 |
| 4 | Language detector helper (`app/modules/lang.py`) | 3 |
| 5 | ASR module: Groq + faster-whisper fallback | 2 |
| 6 | LLM client (Gemini w/ structured output) | 2 |
| 7 | Prompts module (system/user/schemas) | 6 |
| 8 | Keyword translator (batch) | 6, 7 |
| 9 | BM25 recall helper | 3 |
| 10 | Precision matcher (rule engine) | 3, 4 |
| 11 | Semantic matcher (LLM, batched, verified) | 6, 7, 9 |
| 12 | Aggregator + scoring | 10, 11 |
| 13 | Report exporter (JSON/HTML/Excel/Markdown) | 12 |
| 14 | Orchestrator | 5, 8, 10, 11, 12, 13 |
| 15 | Gradio UI | 14 |
| 16 | Test-audio generator (edge-tts) | 1 |
| 17 | Ground-truth cases 01 + 02 | 16 |
| 18 | End-to-end integration test | 14, 17 |
| 19 | Eval harness + baseline report | 17, 18 |
| 20 | HuggingFace Spaces deployment | 15 |
| **V1 begins →** | | |
| 21 | Cases 03/04/05/06 | 16 |
| 22 | Cache layer | 14 |
| 23 | HTML report time-jump interactivity | 13, 15 |
| 24 | README (中英双语) + Dockerfile | 20 |

---

## Task 1: Project scaffold + tooling

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `tests/__init__.py`
- Create: `tests/unit/__init__.py`
- Create: `tests/integration/__init__.py`

- [ ] **Step 1: Create `.gitignore`**

```gitignore
__pycache__/
*.pyc
.venv/
.env
.pytest_cache/
.ruff_cache/
.mypy_cache/
dist/
build/
*.egg-info/
tests/data/cases/*/audio.mp3
tests/data/cases/*/audio.wav
.cache/
node_modules/
```

- [ ] **Step 2: Create `requirements.txt`**

```
gradio>=4.44,<5
google-genai>=1.0
groq>=0.11
faster-whisper>=1.0
rank-bm25>=0.2.2
rapidfuzz>=3.9
opencc-python-reimplemented>=0.1.7
langdetect>=1.0.9
pydantic>=2.7
python-dotenv>=1.0
openpyxl>=3.1
jinja2>=3.1
edge-tts>=6.1
pytest>=8.0
pytest-asyncio>=0.23
```

- [ ] **Step 3: Create `.env.example`**

```
# Copy to .env and fill in
GROQ_API_KEY=
GEMINI_API_KEY=
# Optional: HF Spaces token for auto-deploy
HF_TOKEN=
```

- [ ] **Step 4: Create `pyproject.toml`**

```toml
[project]
name = "voice-keyword-analyzer"
version = "0.1.0"
description = "Analyze whether a voice recording touches on given keywords, by literal match and semantic mention."
requires-python = ">=3.11"
readme = "README.md"
license = { text = "MIT" }

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 5: Create empty `__init__.py` files**

For each of `app/__init__.py`, `tests/__init__.py`, `tests/unit/__init__.py`, `tests/integration/__init__.py`: empty file.

- [ ] **Step 6: Create `app/config.py`**

```python
"""Central configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # API keys
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))

    # Model IDs
    asr_model: str = "whisper-large-v3-turbo"
    llm_model: str = "gemini-2.5-flash"
    local_asr_model: str = "large-v3"  # for faster-whisper fallback

    # Analysis knobs
    batch_size: int = 15
    concurrency: int = 5
    max_edit_distance: int = 1
    enable_recall: bool = True
    max_audio_seconds: int = 1800  # 30 minutes
    max_keywords: int = 100

    # Semantic thresholds
    semantic_confidence_threshold: float = 0.5


def get_config() -> Config:
    return Config()
```

- [ ] **Step 7: Verify scaffold**

Run: `python -c "from app.config import get_config; print(get_config().llm_model)"`
Expected output: `gemini-2.5-flash`

- [ ] **Step 8: Commit**

```bash
git init
git add .
git commit -m "chore: project scaffold with config, deps, and tooling"
```

---

## Task 2: Pydantic data models

**Files:**
- Create: `app/models.py`
- Test: `tests/unit/test_models.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_models.py
from app.models import (
    Segment, Transcript, Keyword, MatchSpan, Evidence,
    KeywordResult, ReportMeta, AnalysisReport,
)
from datetime import datetime


def test_transcript_roundtrip():
    seg = Segment(idx=0, start=0.0, end=1.5, text="hi",
                  text_normalized="hi", lang="en")
    t = Transcript(full_text="hi", full_text_normalized="hi",
                   dominant_lang="en", segments=[seg], duration_sec=1.5)
    assert t.segments[0].text == "hi"
    assert t.model_dump()["segments"][0]["idx"] == 0


def test_keyword_defaults():
    kw = Keyword(idx=0, raw="退款", normalized="退款", lang="zh")
    assert kw.translations == {}


def test_report_scores_bounded():
    kw = Keyword(idx=0, raw="a", normalized="a", lang="en")
    kr = KeywordResult(
        keyword=kw, precision_hit=True, precision_matches=[],
        semantic_hit=False, semantic_confidence=0.2, semantic_evidence=[],
    )
    meta = ReportMeta(started_at=datetime(2026, 1, 1),
                      finished_at=datetime(2026, 1, 1),
                      asr_model="x", llm_model="y",
                      total_llm_calls=0, approx_cost_usd=0.0)
    t = Transcript(full_text="", full_text_normalized="",
                   dominant_lang="en", segments=[], duration_sec=0.0)
    r = AnalysisReport(
        audio_file="a.mp3", duration_sec=0.0, dominant_lang="en",
        keywords_count=1, precision_score=100.0, semantic_score=0.0,
        per_keyword=[kr], transcript=t, meta=meta,
    )
    assert 0 <= r.precision_score <= 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app.models'` (or similar import error).

- [ ] **Step 3: Create `app/models.py`**

```python
"""Pydantic data models for the analyzer pipeline."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, ConfigDict


class Segment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idx: int
    start: float
    end: float
    text: str
    text_normalized: str
    lang: str


class Transcript(BaseModel):
    model_config = ConfigDict(extra="forbid")
    full_text: str
    full_text_normalized: str
    dominant_lang: str
    segments: list[Segment]
    duration_sec: float


class Keyword(BaseModel):
    model_config = ConfigDict(extra="forbid")
    idx: int
    raw: str
    normalized: str
    translations: dict[str, str] = Field(default_factory=dict)
    lang: str


class MatchSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seg_idx: int
    start_sec: float
    end_sec: float
    matched_text: str
    distance: int


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seg_idx: int
    start_sec: float
    end_sec: float
    quote: str
    reason: str


class KeywordResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    keyword: Keyword
    precision_hit: bool
    precision_matches: list[MatchSpan] = Field(default_factory=list)
    semantic_hit: bool
    semantic_confidence: float
    semantic_evidence: list[Evidence] = Field(default_factory=list)


class ReportMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    started_at: datetime
    finished_at: datetime
    asr_model: str
    llm_model: str
    total_llm_calls: int
    approx_cost_usd: float
    notes: Optional[str] = None


class AnalysisReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    audio_file: str
    duration_sec: float
    dominant_lang: str
    keywords_count: int
    precision_score: float
    semantic_score: float
    per_keyword: list[KeywordResult]
    transcript: Transcript
    meta: ReportMeta
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_models.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/models.py tests/unit/test_models.py
git commit -m "feat(models): pydantic data contracts for pipeline"
```

---

## Task 3: Text normalizer

**Files:**
- Create: `app/modules/__init__.py` (empty)
- Create: `app/modules/normalizer.py`
- Test: `tests/unit/test_normalizer.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_normalizer.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_normalizer.py -v`
Expected: FAIL with ModuleNotFoundError.

- [ ] **Step 3: Create `app/modules/__init__.py`**

Empty file.

- [ ] **Step 4: Create `app/modules/normalizer.py`**

```python
"""Text normalization for consistent literal matching across
languages, scripts, and punctuation variants."""
from __future__ import annotations

import re
import unicodedata

from opencc import OpenCC

_CC_T2S = OpenCC("t2s")  # Traditional → Simplified

# Common CJK-to-ASCII punctuation folds NFKC doesn't handle.
_PUNCT_MAP = str.maketrans({
    "，": ",", "。": ".", "！": "!", "？": "?",
    "：": ":", "；": ";", "、": ",",
    "「": '"', "」": '"', "『": '"', "』": '"',
    "（": "(", "）": ")", "【": "[", "】": "]",
    "《": "<", "》": ">",
    "—": "-", "–": "-", "…": "...",
})

_TRAILING_PUNCT = re.compile(r"[\s\.,!?;:\-'\"()]+$")
_LEADING_PUNCT = re.compile(r"^[\s\.,!?;:\-'\"()]+")
_MULTI_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    if not text:
        return ""
    # 1. Unicode NFKC (fullwidth → halfwidth, compat chars)
    text = unicodedata.normalize("NFKC", text)
    # 2. Traditional → Simplified Chinese
    text = _CC_T2S.convert(text)
    # 3. Lowercase
    text = text.lower()
    # 4. CJK punctuation → ASCII
    text = text.translate(_PUNCT_MAP)
    # 5. Collapse whitespace
    text = _MULTI_SPACE.sub(" ", text)
    # 6. Trim leading/trailing punctuation & whitespace
    text = _TRAILING_PUNCT.sub("", text)
    text = _LEADING_PUNCT.sub("", text)
    return text.strip()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/unit/test_normalizer.py -v`
Expected: 5 PASSED. If `test_traditional_to_simplified` output is `软体`, that's the OpenCC default and still acceptable — the `or` covers both.

- [ ] **Step 6: Commit**

```bash
git add app/modules/__init__.py app/modules/normalizer.py tests/unit/test_normalizer.py
git commit -m "feat(normalizer): NFKC + traditional→simplified + punct fold"
```

---

## Task 4: Language detector helper

**Files:**
- Create: `app/modules/lang.py`
- Test: `tests/unit/test_lang.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_lang.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_lang.py -v`
Expected: FAIL with ModuleNotFoundError.

- [ ] **Step 3: Create `app/modules/lang.py`**

```python
"""Language detection helpers.

We use langdetect for its speed and stability on short strings, and we
map its ISO codes to our simplified {zh, en, ja, ko, es, fr, de, ...}.
"""
from __future__ import annotations

from typing import Iterable

from langdetect import DetectorFactory, detect

DetectorFactory.seed = 0  # deterministic

_ISO_MAP = {
    "zh-cn": "zh", "zh-tw": "zh", "zh": "zh",
    "en": "en", "ja": "ja", "ko": "ko",
    "es": "es", "fr": "fr", "de": "de",
    "ru": "ru", "pt": "pt", "it": "it",
    "vi": "vi", "th": "th", "ar": "ar",
}


def detect_lang(text: str, default: str = "en") -> str:
    text = (text or "").strip()
    if not text:
        return default
    try:
        code = detect(text).lower()
    except Exception:
        return default
    return _ISO_MAP.get(code, code.split("-")[0] or default)


def dominant_lang(pairs: Iterable[tuple[str, float]], default: str = "en") -> str:
    """Given (lang, weight) pairs (weight in seconds or char count),
    return the highest-weight language."""
    totals: dict[str, float] = {}
    for lang, w in pairs:
        totals[lang] = totals.get(lang, 0.0) + max(0.0, w)
    if not totals:
        return default
    return max(totals.items(), key=lambda kv: kv[1])[0]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_lang.py -v`
Expected: 5 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/modules/lang.py tests/unit/test_lang.py
git commit -m "feat(lang): detect language + weighted dominant language"
```

---

## Task 5: ASR module (Groq + faster-whisper fallback)

**Files:**
- Create: `app/modules/asr.py`
- Test: `tests/unit/test_asr.py`

- [ ] **Step 1: Write the failing test (fake client, no network)**

```python
# tests/unit/test_asr.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_asr.py -v`
Expected: FAIL — missing `app.modules.asr`.

- [ ] **Step 3: Create `app/modules/asr.py`**

```python
"""ASR module: Groq Whisper API (primary) with faster-whisper local fallback.

Both backends return the same `Transcript` shape."""
from __future__ import annotations

import os
from typing import Any, Optional

from app.config import get_config
from app.models import Segment, Transcript
from app.modules.lang import detect_lang, dominant_lang
from app.modules.normalizer import normalize


def build_transcript_from_groq(resp: Any) -> Transcript:
    """Convert a Groq verbose_json response object into our Transcript.

    Groq's response has attributes: duration, text, segments (list of dicts
    with id/start/end/text), language.
    """
    raw_segments = getattr(resp, "segments", None) or resp["segments"]
    duration = float(getattr(resp, "duration", None) or resp["duration"])
    full_text = getattr(resp, "text", None) or resp["text"]

    segments: list[Segment] = []
    for i, s in enumerate(raw_segments):
        text = (s.get("text") if isinstance(s, dict) else s.text).strip()
        start = float(s["start"] if isinstance(s, dict) else s.start)
        end = float(s["end"] if isinstance(s, dict) else s.end)
        segments.append(Segment(
            idx=i, start=start, end=end,
            text=text, text_normalized=normalize(text),
            lang=detect_lang(text),
        ))

    dom = dominant_lang([(s.lang, s.end - s.start) for s in segments])
    return Transcript(
        full_text=full_text,
        full_text_normalized=normalize(full_text),
        dominant_lang=dom,
        segments=segments,
        duration_sec=duration,
    )


def build_transcript_from_faster_whisper(segments_iter, info) -> Transcript:
    """Convert faster-whisper output. `segments_iter` yields objects with
    .start .end .text; `info` has .duration and .language."""
    segments: list[Segment] = []
    full_parts: list[str] = []
    for i, s in enumerate(segments_iter):
        text = s.text.strip()
        full_parts.append(text)
        segments.append(Segment(
            idx=i, start=float(s.start), end=float(s.end),
            text=text, text_normalized=normalize(text),
            lang=detect_lang(text),
        ))
    full_text = " ".join(full_parts)
    dom = dominant_lang([(s.lang, s.end - s.start) for s in segments])
    return Transcript(
        full_text=full_text,
        full_text_normalized=normalize(full_text),
        dominant_lang=dom,
        segments=segments,
        duration_sec=float(info.duration),
    )


def transcribe(audio_path: str, hint_lang: Optional[str] = None) -> Transcript:
    """Try Groq first, fall back to faster-whisper on any error / no key."""
    cfg = get_config()
    if cfg.groq_api_key:
        try:
            from groq import Groq
            client = Groq(api_key=cfg.groq_api_key)
            with open(audio_path, "rb") as f:
                resp = client.audio.transcriptions.create(
                    file=(os.path.basename(audio_path), f.read()),
                    model=cfg.asr_model,
                    response_format="verbose_json",
                    language=hint_lang,
                )
            return build_transcript_from_groq(resp)
        except Exception as e:  # noqa: BLE001
            print(f"[asr] Groq failed, falling back to faster-whisper: {e}")

    from faster_whisper import WhisperModel
    model = WhisperModel(cfg.local_asr_model, device="auto", compute_type="auto")
    segments_iter, info = model.transcribe(audio_path, language=hint_lang, vad_filter=True)
    return build_transcript_from_faster_whisper(segments_iter, info)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_asr.py -v`
Expected: 1 PASSED. (The live `transcribe()` isn't unit-tested; it's exercised in the integration test in Task 18.)

- [ ] **Step 5: Commit**

```bash
git add app/modules/asr.py tests/unit/test_asr.py
git commit -m "feat(asr): groq whisper primary, faster-whisper fallback"
```

---

## Task 6: LLM client (Gemini with structured output)

**Files:**
- Create: `app/llm/__init__.py` (empty)
- Create: `app/llm/client.py`
- Test: `tests/unit/test_llm_client.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_llm_client.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_llm_client.py -v`
Expected: FAIL — missing module.

- [ ] **Step 3: Create `app/llm/__init__.py`**

Empty file.

- [ ] **Step 4: Create `app/llm/client.py`**

```python
"""Unified LLM client interface. Concrete impls: Gemini (production),
FakeLLM (unit tests).

All completions return validated JSON dicts.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Protocol


class LLMClient(Protocol):
    """Every implementation MUST expose an async `complete_json` returning
    a dict validated against the provided JSON schema."""
    calls: int

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        temperature: float = 0.0,
        max_retries: int = 1,
    ) -> dict: ...


class FakeLLM:
    """In-memory scripted client for unit tests."""

    def __init__(self, scripted: list[dict]):
        self._scripted = list(scripted)
        self.calls = 0
        self.last_prompts: list[tuple[str, str]] = []

    async def complete_json(self, *, system, user, schema,
                            temperature=0.0, max_retries=1) -> dict:
        self.calls += 1
        self.last_prompts.append((system, user))
        if not self._scripted:
            return {}
        return self._scripted.pop(0)


class GeminiLLM:
    """Google Gemini via google-genai SDK, using response_schema for
    strict JSON output."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.calls = 0

    async def complete_json(self, *, system, user, schema,
                            temperature=0.0, max_retries=1) -> dict:
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                # google-genai's sync call in a thread keeps us async-friendly
                resp = await asyncio.to_thread(
                    self._client.models.generate_content,
                    model=self._model,
                    contents=user,
                    config=cfg,
                )
                self.calls += 1
                text = resp.text or "{}"
                return json.loads(text)
            except Exception as e:  # noqa: BLE001
                last_err = e
                await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Gemini call failed after retries: {last_err}")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/unit/test_llm_client.py -v`
Expected: 2 PASSED.

- [ ] **Step 6: Commit**

```bash
git add app/llm/__init__.py app/llm/client.py tests/unit/test_llm_client.py
git commit -m "feat(llm): unified client with Gemini impl + FakeLLM"
```

---

## Task 7: Prompts and JSON schemas

**Files:**
- Create: `app/llm/prompts.py`
- Create: `app/llm/schemas.py`
- Test: `tests/unit/test_prompts.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_prompts.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_prompts.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/llm/schemas.py`**

```python
"""JSON schemas passed to LLMs as response_schema."""

SEMANTIC_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["idx", "keyword", "mentioned",
                             "confidence", "evidence"],
                "properties": {
                    "idx": {"type": "integer"},
                    "keyword": {"type": "string"},
                    "mentioned": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["seg_idx", "quote", "reason"],
                            "properties": {
                                "seg_idx": {"type": "integer"},
                                "quote": {"type": "string"},
                                "reason": {"type": "string"},
                            },
                        },
                    },
                },
            },
        }
    },
}

TRANSLATE_SCHEMA = {
    "type": "object",
    "required": ["translations"],
    "properties": {
        "translations": {
            "type": "array",
            "items": {"type": "string"},
        }
    },
}
```

- [ ] **Step 4: Create `app/llm/prompts.py`**

```python
"""System / user prompts. Keep in one place so evaluation can version them."""
from __future__ import annotations

import json

from app.models import Keyword, Transcript


SEMANTIC_SYSTEM_PROMPT = """\
You are a rigorous semantic-mention analyst. For each given keyword, decide
whether the CONCEPT the keyword expresses is mentioned anywhere in the
transcript — regardless of language, wording, synonym, paraphrase, or
indirect reference.

Rules:
1. LANGUAGE-AGNOSTIC: Transcript and keywords may be in different languages.
   A keyword's CONCEPT counts as mentioned whenever the same idea appears,
   even in another language or different words.
2. SEMANTIC, NOT LITERAL: Exact wording is NOT required. Paraphrases,
   synonyms, and indirect references count.
3. CONSERVATIVE: If the transcript only vaguely alludes to the concept
   without clear reference, mark as NOT mentioned. When in doubt, prefer
   "not mentioned".
4. EVIDENCE-REQUIRED: For every "mentioned=true" decision, quote the exact
   span from the transcript (verbatim, in the ORIGINAL language) and give a
   one-sentence reason in English.
5. CONFIDENCE: 0.9+ = clear direct mention; 0.7-0.9 = paraphrase; 0.5-0.7 =
   indirect but recognizable; <0.5 = do NOT mark as mentioned.
6. NO HALLUCINATION: Never invent quotes. If you cannot find a verbatim
   quote in the transcript, set mentioned=false.
7. NEGATION IS STILL MENTION: A negated discussion of the concept
   (e.g. "we do NOT offer discounts") still counts as mentioned — the topic
   was discussed. Downstream systems handle positive/negative framing.
8. PARTIAL OVERLAP: A keyword like "苹果手机" is NOT mentioned by "苹果"
   alone, unless context clearly disambiguates to the same concept.

Output STRICT JSON matching the provided schema. No prose outside JSON.
"""


TRANSLATE_SYSTEM_PROMPT = """\
You translate short keyword strings between languages. Return SHORT and
NATURAL translations — how a native speaker would actually phrase the same
concept, not word-for-word. Preserve proper nouns and commonly untranslated
technical acronyms (AI, CRM, API, GPU, IoT, SaaS, etc.) as-is.

Output STRICT JSON matching the provided schema. No prose outside JSON.
"""


def build_semantic_user_prompt(
    *,
    transcript: Transcript,
    keywords: list[Keyword],
    batch_idx: int,
    total_batches: int,
    recall_hints: dict[int, list[int]] | None = None,
) -> str:
    seg_lines = []
    for s in transcript.segments:
        seg_lines.append(f"[{s.idx} | {s.start:.1f}-{s.end:.1f}] {s.text}")
    transcript_block = "\n".join(seg_lines) if seg_lines else "(empty)"

    hints_block = ""
    if recall_hints:
        pairs = []
        for kw in keywords:
            hs = recall_hints.get(kw.idx, [])
            if hs:
                pairs.append(f"  kw#{kw.idx} likely in segments {hs}")
        if pairs:
            hints_block = ("\n# LIKELY RELEVANT SEGMENTS (soft BM25 hint)\n"
                           + "\n".join(pairs) + "\n")

    kw_payload = [{"idx": k.idx, "keyword": k.raw,
                   "translations": list(k.translations.values())}
                  for k in keywords]

    return (
        f"# TRANSCRIPT (dominant language: {transcript.dominant_lang}, "
        f"duration: {transcript.duration_sec:.1f}s)\n\n"
        "Each line is prefixed with [seg_idx | start_sec-end_sec].\n\n"
        f"{transcript_block}\n"
        f"{hints_block}\n"
        f"# KEYWORDS TO ANALYZE (batch {batch_idx}/{total_batches}, "
        f"{len(keywords)} keywords)\n\n"
        "For each keyword, decide if its CONCEPT is mentioned above.\n\n"
        f"{json.dumps(kw_payload, ensure_ascii=False, indent=2)}\n\n"
        "# OUTPUT\n\n"
        "Return exactly one result per keyword, same order as input.\n"
        "If mentioned=false, evidence MUST be an empty array.\n"
    )


def build_translate_user_prompt(
    keywords: list[Keyword], target_language: str,
) -> str:
    payload = [k.raw for k in keywords]
    return (
        f"Translate each keyword below to language code '{target_language}'.\n"
        "Return JSON: {\"translations\": [...]} — same length and order.\n\n"
        f"Keywords:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
    )
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/unit/test_prompts.py -v`
Expected: 4 PASSED.

- [ ] **Step 6: Commit**

```bash
git add app/llm/prompts.py app/llm/schemas.py tests/unit/test_prompts.py
git commit -m "feat(llm): system/user prompts and json schemas"
```

---

## Task 8: Keyword translator (batch)

**Files:**
- Create: `app/modules/translator.py`
- Test: `tests/unit/test_translator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_translator.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_translator.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/modules/translator.py`**

```python
"""Batch-translate keywords into transcript's dominant language.
Skips keywords already in target language. Populates `Keyword.translations`.
"""
from __future__ import annotations

from typing import Sequence

from app.llm.client import LLMClient
from app.llm.prompts import TRANSLATE_SYSTEM_PROMPT, build_translate_user_prompt
from app.llm.schemas import TRANSLATE_SCHEMA
from app.models import Keyword
from app.modules.normalizer import normalize


async def batch_translate(
    keywords: Sequence[Keyword],
    *,
    target_lang: str,
    llm: LLMClient,
) -> list[Keyword]:
    need = [k for k in keywords if k.lang != target_lang
            and target_lang not in k.translations]
    if not need:
        return list(keywords)

    prompt = build_translate_user_prompt(need, target_language=target_lang)
    resp = await llm.complete_json(
        system=TRANSLATE_SYSTEM_PROMPT, user=prompt,
        schema=TRANSLATE_SCHEMA, temperature=0.0,
    )
    translations = resp.get("translations", [])
    if len(translations) != len(need):
        # length mismatch: fill what we can, log missing
        translations = translations + [""] * (len(need) - len(translations))

    for kw, tr in zip(need, translations):
        if tr:
            kw.translations[target_lang] = normalize(tr)
    return list(keywords)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_translator.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/modules/translator.py tests/unit/test_translator.py
git commit -m "feat(translator): batch keyword translation via LLM"
```

---

## Task 9: BM25 recall helper

**Files:**
- Create: `app/modules/recall.py`
- Test: `tests/unit/test_recall.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_recall.py
from app.models import Keyword, Segment, Transcript
from app.modules.recall import recall_top_segments


def _make_t(texts: list[str]) -> Transcript:
    segs = [Segment(idx=i, start=i, end=i + 1, text=t,
                    text_normalized=t.lower(), lang="en")
            for i, t in enumerate(texts)]
    return Transcript(full_text=" ".join(texts),
                      full_text_normalized=" ".join(texts).lower(),
                      dominant_lang="en", segments=segs,
                      duration_sec=float(len(texts)))


def test_recall_prefers_segments_containing_keyword():
    t = _make_t(["today weather is nice",
                 "our refund policy is 30 days",
                 "have a good day"])
    kws = [Keyword(idx=0, raw="refund policy",
                   normalized="refund policy", lang="en")]
    out = recall_top_segments(t, kws, top_k=1)
    assert out[0] == [1]


def test_recall_returns_top_k_for_each_keyword():
    t = _make_t(["a b c", "b c d", "c d e", "x y z"])
    kws = [Keyword(idx=0, raw="c d", normalized="c d", lang="en"),
           Keyword(idx=1, raw="unknown", normalized="unknown", lang="en")]
    out = recall_top_segments(t, kws, top_k=2)
    assert len(out[0]) == 2
    # Even for missing keyword, we return top_k best-guess segments (never empty
    # so the LLM still has a hint).
    assert len(out[1]) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_recall.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/modules/recall.py`**

```python
"""BM25 recall of transcript segments per keyword. Used as a soft hint
in the semantic prompt to reduce miss rate on long transcripts."""
from __future__ import annotations

import re
from typing import Sequence

from rank_bm25 import BM25Okapi

from app.models import Keyword, Transcript

_CJK = re.compile(r"[一-鿿぀-ゟ゠-ヿ]")


def _tokenize(text: str) -> list[str]:
    """Whitespace tokens + per-char CJK tokens. Good enough for BM25 recall."""
    text = text.lower()
    tokens: list[str] = []
    for w in re.split(r"\s+", text):
        if not w:
            continue
        if _CJK.search(w):
            # split CJK char-by-char, keep latin runs
            buf = ""
            for ch in w:
                if _CJK.match(ch):
                    if buf:
                        tokens.append(buf)
                        buf = ""
                    tokens.append(ch)
                else:
                    buf += ch
            if buf:
                tokens.append(buf)
        else:
            tokens.append(w)
    return tokens


def recall_top_segments(
    transcript: Transcript,
    keywords: Sequence[Keyword],
    *,
    top_k: int = 3,
) -> list[list[int]]:
    """Return top_k segment indices for each keyword (order preserved)."""
    corpus = [_tokenize(s.text_normalized) for s in transcript.segments]
    if not corpus:
        return [[] for _ in keywords]
    bm25 = BM25Okapi(corpus)
    out: list[list[int]] = []
    for kw in keywords:
        query_terms = _tokenize(kw.normalized)
        for t in kw.translations.values():
            query_terms.extend(_tokenize(t))
        if not query_terms:
            out.append([])
            continue
        scores = bm25.get_scores(query_terms)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        out.append(top)
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_recall.py -v`
Expected: 2 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/modules/recall.py tests/unit/test_recall.py
git commit -m "feat(recall): BM25 top-k segment retrieval per keyword"
```

---

## Task 10: Precision matcher

**Files:**
- Create: `app/modules/precision_matcher.py`
- Test: `tests/unit/test_precision_matcher.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_precision_matcher.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_precision_matcher.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/modules/precision_matcher.py`**

```python
"""Precision (literal-touch) matcher: substring + edit-distance fallback
against normalized segment text. Uses translations when transcript language
differs from keyword language."""
from __future__ import annotations

from typing import Sequence

from rapidfuzz.distance import Levenshtein

from app.models import Keyword, KeywordResult, MatchSpan, Segment, Transcript
from app.modules.normalizer import normalize


def _candidates(kw: Keyword) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in [kw.normalized, *kw.translations.values()]:
        c_n = normalize(c)
        if c_n and c_n not in seen:
            seen.add(c_n)
            out.append(c_n)
    return out


def _find_match(cand: str, seg: Segment,
                max_edit_distance: int) -> MatchSpan | None:
    hay = seg.text_normalized
    if not cand or not hay:
        return None
    # Exact substring
    idx = hay.find(cand)
    if idx >= 0:
        return MatchSpan(seg_idx=seg.idx, start_sec=seg.start, end_sec=seg.end,
                         matched_text=hay[idx:idx + len(cand)], distance=0)
    # Fuzzy sliding window (only for candidates of length >= 3)
    if len(cand) < 3:
        return None
    allowed = max(max_edit_distance, len(cand) // 5)
    L = len(cand)
    # try windows of length L-1 .. L+1 to allow small length diffs
    for wlen in (L, L - 1, L + 1):
        if wlen < 1 or wlen > len(hay):
            continue
        best: tuple[int, int] | None = None  # (distance, start_idx)
        for start in range(0, len(hay) - wlen + 1):
            span = hay[start:start + wlen]
            d = Levenshtein.distance(cand, span, score_cutoff=allowed)
            if d <= allowed:
                if best is None or d < best[0]:
                    best = (d, start)
                    if d == 0:
                        break
        if best is not None:
            d, start = best
            return MatchSpan(seg_idx=seg.idx, start_sec=seg.start,
                             end_sec=seg.end,
                             matched_text=hay[start:start + wlen],
                             distance=d)
    return None


def match_precision(
    transcript: Transcript,
    keywords: Sequence[Keyword],
    *,
    max_edit_distance: int = 1,
) -> list[KeywordResult]:
    results: list[KeywordResult] = []
    for kw in keywords:
        matches: list[MatchSpan] = []
        for cand in _candidates(kw):
            for seg in transcript.segments:
                m = _find_match(cand, seg, max_edit_distance)
                if m is not None:
                    matches.append(m)
        # Dedup by (seg_idx, matched_text)
        seen: set[tuple[int, str]] = set()
        unique: list[MatchSpan] = []
        for m in matches:
            k = (m.seg_idx, m.matched_text)
            if k not in seen:
                seen.add(k)
                unique.append(m)
        results.append(KeywordResult(
            keyword=kw,
            precision_hit=bool(unique),
            precision_matches=unique,
            semantic_hit=False,           # filled later
            semantic_confidence=0.0,
            semantic_evidence=[],
        ))
    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_precision_matcher.py -v`
Expected: 5 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/modules/precision_matcher.py tests/unit/test_precision_matcher.py
git commit -m "feat(precision): substring + fuzzy edit-distance matcher"
```

---

## Task 11: Semantic matcher (batched, verified)

**Files:**
- Create: `app/modules/semantic_matcher.py`
- Test: `tests/unit/test_semantic_matcher.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_semantic_matcher.py
import asyncio

from app.llm.client import FakeLLM
from app.models import Keyword, Segment, Transcript
from app.modules.semantic_matcher import match_semantic


def _t() -> Transcript:
    segs = [
        Segment(idx=0, start=0, end=2, text="hello everyone",
                text_normalized="hello everyone", lang="en"),
        Segment(idx=1, start=2, end=5, text="our refund policy is 30 days",
                text_normalized="our refund policy is 30 days", lang="en"),
    ]
    return Transcript(full_text="hello everyone our refund policy is 30 days",
                      full_text_normalized="hello everyone our refund policy is 30 days",
                      dominant_lang="en", segments=segs, duration_sec=5.0)


def _kw(idx: int, raw: str) -> Keyword:
    return Keyword(idx=idx, raw=raw, normalized=raw.lower(), lang="en")


def test_semantic_hit_with_valid_quote():
    t = _t()
    kws = [_kw(0, "refund policy")]
    fake = FakeLLM(scripted=[{
        "results": [{
            "idx": 0, "keyword": "refund policy",
            "mentioned": True, "confidence": 0.95,
            "evidence": [{"seg_idx": 1,
                          "quote": "our refund policy is 30 days",
                          "reason": "explicit mention"}],
        }]
    }])
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=2, enable_recall=False))
    assert out[0].semantic_hit is True
    assert out[0].semantic_confidence == 0.95
    assert out[0].semantic_evidence[0].seg_idx == 1


def test_semantic_downgrades_on_hallucinated_quote():
    t = _t()
    kws = [_kw(0, "refund policy")]
    fake = FakeLLM(scripted=[{
        "results": [{
            "idx": 0, "keyword": "refund policy",
            "mentioned": True, "confidence": 0.95,
            "evidence": [{"seg_idx": 1,
                          "quote": "we absolutely never mentioned this",
                          "reason": "made up"}],
        }]
    }])
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=2, enable_recall=False))
    # Hallucinated quote → downgraded
    assert out[0].semantic_hit is False


def test_semantic_downgrades_below_threshold():
    t = _t()
    kws = [_kw(0, "refund policy")]
    fake = FakeLLM(scripted=[{
        "results": [{
            "idx": 0, "keyword": "refund policy",
            "mentioned": True, "confidence": 0.3,
            "evidence": [{"seg_idx": 1,
                          "quote": "our refund policy is 30 days",
                          "reason": "weak"}],
        }]
    }])
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=2, enable_recall=False,
                                     confidence_threshold=0.5))
    assert out[0].semantic_hit is False


def test_semantic_batches_correctly():
    t = _t()
    kws = [_kw(i, f"kw{i}") for i in range(35)]
    scripted = []
    # Three batches of 15/15/5
    for start in (0, 15, 30):
        batch = kws[start:start + 15]
        scripted.append({"results": [
            {"idx": k.idx, "keyword": k.raw,
             "mentioned": False, "confidence": 0.0, "evidence": []}
            for k in batch
        ]})
    fake = FakeLLM(scripted=scripted)
    out = asyncio.run(match_semantic(t, kws, llm=fake, batch_size=15,
                                     concurrency=3, enable_recall=False))
    assert fake.calls == 3
    assert len(out) == 35
    assert all(r.semantic_hit is False for r in out)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_semantic_matcher.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/modules/semantic_matcher.py`**

```python
"""Semantic-mention matcher. Splits keywords into batches, runs each
batch through the LLM with structured JSON output, then VERIFIES every
evidence quote is a real substring of the transcript. Hallucinated quotes
downgrade `mentioned` to False."""
from __future__ import annotations

import asyncio
from typing import Sequence

from app.llm.client import LLMClient
from app.llm.prompts import SEMANTIC_SYSTEM_PROMPT, build_semantic_user_prompt
from app.llm.schemas import SEMANTIC_SCHEMA
from app.models import Evidence, Keyword, KeywordResult, Segment, Transcript
from app.modules.normalizer import normalize
from app.modules.recall import recall_top_segments


def _verify_quote(quote: str, seg: Segment) -> bool:
    """Quote must appear as a substring in the segment (normalized)."""
    q = normalize(quote)
    return bool(q) and q in seg.text_normalized


async def _run_batch(
    *,
    transcript: Transcript,
    batch: list[Keyword],
    batch_idx: int,
    total: int,
    llm: LLMClient,
    recall_hints: dict[int, list[int]] | None,
    confidence_threshold: float,
) -> dict[int, tuple[bool, float, list[Evidence]]]:
    user = build_semantic_user_prompt(
        transcript=transcript, keywords=batch,
        batch_idx=batch_idx, total_batches=total,
        recall_hints=recall_hints,
    )
    try:
        resp = await llm.complete_json(
            system=SEMANTIC_SYSTEM_PROMPT, user=user,
            schema=SEMANTIC_SCHEMA, temperature=0.0, max_retries=1,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[semantic] batch {batch_idx} failed: {e}")
        return {k.idx: (False, 0.0, []) for k in batch}

    by_seg: dict[int, Segment] = {s.idx: s for s in transcript.segments}
    out: dict[int, tuple[bool, float, list[Evidence]]] = {}
    for item in resp.get("results", []):
        idx = item.get("idx")
        if idx is None:
            continue
        mentioned = bool(item.get("mentioned", False))
        confidence = float(item.get("confidence", 0.0))
        evidence_in = item.get("evidence", []) or []
        verified: list[Evidence] = []
        for ev in evidence_in:
            seg_idx = ev.get("seg_idx")
            quote = ev.get("quote", "")
            reason = ev.get("reason", "")
            seg = by_seg.get(seg_idx)
            if seg is None or not _verify_quote(quote, seg):
                continue
            verified.append(Evidence(
                seg_idx=seg_idx, start_sec=seg.start, end_sec=seg.end,
                quote=quote, reason=reason,
            ))
        # Anti-hallucination: mentioned only if we retained ≥1 verified quote
        # AND confidence clears threshold.
        final_hit = (mentioned and confidence >= confidence_threshold
                     and len(verified) >= 1)
        out[idx] = (final_hit, confidence, verified)

    # Fill defaults for missing keywords in this batch
    for k in batch:
        out.setdefault(k.idx, (False, 0.0, []))
    return out


async def match_semantic(
    transcript: Transcript,
    keywords: Sequence[Keyword],
    *,
    llm: LLMClient,
    batch_size: int = 15,
    concurrency: int = 5,
    enable_recall: bool = True,
    confidence_threshold: float = 0.5,
) -> list[KeywordResult]:
    kws = list(keywords)
    if not kws:
        return []

    recall_hints: dict[int, list[int]] | None = None
    if enable_recall:
        hints = recall_top_segments(transcript, kws, top_k=3)
        recall_hints = {kws[i].idx: hints[i] for i in range(len(kws))}

    batches = [kws[i:i + batch_size] for i in range(0, len(kws), batch_size)]
    total = len(batches)
    sem = asyncio.Semaphore(concurrency)

    async def _run(bidx: int, b: list[Keyword]):
        async with sem:
            # Only pass hints for keywords in this batch to keep prompt small.
            sub_hints = ({k.idx: recall_hints[k.idx] for k in b}
                         if recall_hints else None)
            return await _run_batch(
                transcript=transcript, batch=b, batch_idx=bidx + 1,
                total=total, llm=llm, recall_hints=sub_hints,
                confidence_threshold=confidence_threshold,
            )

    batch_results = await asyncio.gather(*[_run(i, b)
                                           for i, b in enumerate(batches)])
    merged: dict[int, tuple[bool, float, list[Evidence]]] = {}
    for br in batch_results:
        merged.update(br)

    results: list[KeywordResult] = []
    for k in kws:
        hit, conf, ev = merged.get(k.idx, (False, 0.0, []))
        results.append(KeywordResult(
            keyword=k,
            precision_hit=False,          # filled by aggregator merge
            precision_matches=[],
            semantic_hit=hit,
            semantic_confidence=conf,
            semantic_evidence=ev,
        ))
    return results
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_semantic_matcher.py -v`
Expected: 4 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/modules/semantic_matcher.py tests/unit/test_semantic_matcher.py
git commit -m "feat(semantic): batched LLM matcher with quote verification"
```

---

## Task 12: Aggregator + scoring

**Files:**
- Create: `app/modules/aggregator.py`
- Test: `tests/unit/test_aggregator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_aggregator.py
from datetime import datetime

from app.models import (Evidence, Keyword, KeywordResult, MatchSpan,
                        Segment, Transcript, ReportMeta)
from app.modules.aggregator import aggregate, merge_precision_semantic


def _kw(idx: int, raw: str) -> Keyword:
    return Keyword(idx=idx, raw=raw, normalized=raw, lang="en")


def _t() -> Transcript:
    return Transcript(full_text="", full_text_normalized="",
                      dominant_lang="en", segments=[], duration_sec=0.0)


def _meta() -> ReportMeta:
    return ReportMeta(started_at=datetime(2026, 1, 1),
                      finished_at=datetime(2026, 1, 1),
                      asr_model="x", llm_model="y",
                      total_llm_calls=0, approx_cost_usd=0.0)


def test_merge_combines_two_result_lists():
    kws = [_kw(0, "a"), _kw(1, "b")]
    p = [
        KeywordResult(keyword=kws[0], precision_hit=True,
                      precision_matches=[MatchSpan(seg_idx=0, start_sec=0,
                                                    end_sec=1,
                                                    matched_text="a",
                                                    distance=0)],
                      semantic_hit=False, semantic_confidence=0.0),
        KeywordResult(keyword=kws[1], precision_hit=False,
                      semantic_hit=False, semantic_confidence=0.0),
    ]
    s = [
        KeywordResult(keyword=kws[0], precision_hit=False,
                      semantic_hit=True, semantic_confidence=0.9,
                      semantic_evidence=[Evidence(seg_idx=0, start_sec=0,
                                                   end_sec=1, quote="a",
                                                   reason="r")]),
        KeywordResult(keyword=kws[1], precision_hit=False,
                      semantic_hit=True, semantic_confidence=0.7),
    ]
    merged = merge_precision_semantic(kws, p, s)
    assert merged[0].precision_hit is True
    assert merged[0].semantic_hit is True
    assert merged[0].semantic_confidence == 0.9
    assert merged[1].precision_hit is False
    assert merged[1].semantic_hit is True


def test_aggregate_scores():
    kws = [_kw(0, "a"), _kw(1, "b"), _kw(2, "c"), _kw(3, "d")]
    p = [KeywordResult(keyword=kws[i], precision_hit=(i < 2),
                       semantic_hit=False, semantic_confidence=0.0)
         for i in range(4)]
    s = [KeywordResult(keyword=kws[i], precision_hit=False,
                       semantic_hit=(i < 3), semantic_confidence=0.9)
         for i in range(4)]
    r = aggregate(kws, p, s, _t(), _meta())
    assert r.precision_score == 50.0
    assert r.semantic_score == 75.0
    assert r.keywords_count == 4


def test_aggregate_empty_keywords_scores_zero():
    r = aggregate([], [], [], _t(), _meta())
    assert r.precision_score == 0.0
    assert r.semantic_score == 0.0
    assert r.keywords_count == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_aggregator.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/modules/aggregator.py`**

```python
"""Merge precision + semantic per-keyword results and compute scores."""
from __future__ import annotations

from typing import Sequence

from app.models import (AnalysisReport, Keyword, KeywordResult,
                        ReportMeta, Transcript)


def merge_precision_semantic(
    keywords: Sequence[Keyword],
    precision: Sequence[KeywordResult],
    semantic: Sequence[KeywordResult],
) -> list[KeywordResult]:
    p_by_idx = {r.keyword.idx: r for r in precision}
    s_by_idx = {r.keyword.idx: r for r in semantic}
    merged: list[KeywordResult] = []
    for kw in keywords:
        p = p_by_idx.get(kw.idx)
        s = s_by_idx.get(kw.idx)
        merged.append(KeywordResult(
            keyword=kw,
            precision_hit=bool(p and p.precision_hit),
            precision_matches=list(p.precision_matches) if p else [],
            semantic_hit=bool(s and s.semantic_hit),
            semantic_confidence=float(s.semantic_confidence) if s else 0.0,
            semantic_evidence=list(s.semantic_evidence) if s else [],
        ))
    return merged


def _pct(hits: int, total: int) -> float:
    if total == 0:
        return 0.0
    return round(100.0 * hits / total, 2)


def aggregate(
    keywords: Sequence[Keyword],
    precision: Sequence[KeywordResult],
    semantic: Sequence[KeywordResult],
    transcript: Transcript,
    meta: ReportMeta,
    *,
    audio_file: str = "",
) -> AnalysisReport:
    merged = merge_precision_semantic(keywords, precision, semantic)
    p_hits = sum(1 for r in merged if r.precision_hit)
    s_hits = sum(1 for r in merged if r.semantic_hit)
    return AnalysisReport(
        audio_file=audio_file,
        duration_sec=transcript.duration_sec,
        dominant_lang=transcript.dominant_lang,
        keywords_count=len(merged),
        precision_score=_pct(p_hits, len(merged)),
        semantic_score=_pct(s_hits, len(merged)),
        per_keyword=merged,
        transcript=transcript,
        meta=meta,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_aggregator.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/modules/aggregator.py tests/unit/test_aggregator.py
git commit -m "feat(aggregator): merge results + compute scores"
```

---

## Task 13: Report exporter (JSON/HTML/Excel/Markdown)

**Files:**
- Create: `app/modules/exporter.py`
- Create: `app/ui/__init__.py` (empty)
- Create: `app/ui/report_html.py`
- Test: `tests/unit/test_exporter.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_exporter.py
import json
from datetime import datetime
from pathlib import Path

from openpyxl import load_workbook

from app.models import (AnalysisReport, Evidence, Keyword, KeywordResult,
                        MatchSpan, ReportMeta, Segment, Transcript)
from app.modules.exporter import export_report


def _sample_report() -> AnalysisReport:
    seg = Segment(idx=0, start=0, end=2, text="hello refund policy",
                  text_normalized="hello refund policy", lang="en")
    t = Transcript(full_text="hello refund policy",
                   full_text_normalized="hello refund policy",
                   dominant_lang="en", segments=[seg], duration_sec=2.0)
    kw = Keyword(idx=0, raw="refund policy", normalized="refund policy",
                 lang="en")
    kr = KeywordResult(
        keyword=kw, precision_hit=True,
        precision_matches=[MatchSpan(seg_idx=0, start_sec=0, end_sec=2,
                                     matched_text="refund policy",
                                     distance=0)],
        semantic_hit=True, semantic_confidence=0.95,
        semantic_evidence=[Evidence(seg_idx=0, start_sec=0, end_sec=2,
                                    quote="refund policy",
                                    reason="direct mention")],
    )
    meta = ReportMeta(started_at=datetime(2026, 1, 1),
                      finished_at=datetime(2026, 1, 1),
                      asr_model="w", llm_model="g",
                      total_llm_calls=1, approx_cost_usd=0.0)
    return AnalysisReport(
        audio_file="demo.mp3", duration_sec=2.0, dominant_lang="en",
        keywords_count=1, precision_score=100.0, semantic_score=100.0,
        per_keyword=[kr], transcript=t, meta=meta,
    )


def test_export_json(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "json", str(tmp_path / "r.json"))
    data = json.loads(Path(p).read_text())
    assert data["precision_score"] == 100.0
    assert data["per_keyword"][0]["keyword"]["raw"] == "refund policy"


def test_export_markdown(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "md", str(tmp_path / "r.md"))
    text = Path(p).read_text()
    assert "# Voice Keyword Analysis Report" in text
    assert "refund policy" in text
    assert "100.00" in text


def test_export_xlsx(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "xlsx", str(tmp_path / "r.xlsx"))
    wb = load_workbook(p)
    ws = wb["Keywords"]
    # header + 1 keyword row
    assert ws.max_row >= 2
    headers = [c.value for c in ws[1]]
    assert "keyword" in headers
    assert "precision_hit" in headers


def test_export_html(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "html", str(tmp_path / "r.html"))
    text = Path(p).read_text()
    assert "<html" in text.lower()
    assert "refund policy" in text
    assert "100" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_exporter.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/ui/__init__.py`**

Empty file.

- [ ] **Step 4: Create `app/ui/report_html.py`**

```python
"""HTML report template rendered with jinja2."""
from __future__ import annotations

from jinja2 import Template

from app.models import AnalysisReport


_TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Voice Keyword Analysis Report</title>
<style>
  body { font-family: -apple-system, "Segoe UI", "Helvetica Neue", sans-serif;
         max-width: 960px; margin: 24px auto; color: #222; padding: 0 16px; }
  h1 { border-bottom: 2px solid #eee; padding-bottom: 8px; }
  .scores { display: flex; gap: 24px; margin: 16px 0; }
  .score { flex: 1; padding: 16px; border-radius: 12px;
           background: linear-gradient(135deg,#f7fafc,#eef2ff); }
  .score .num { font-size: 40px; font-weight: 700; color: #4f46e5; }
  .score .lbl { color: #6b7280; }
  table { border-collapse: collapse; width: 100%; margin-top: 8px; }
  th, td { border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left;
           vertical-align: top; font-size: 14px; }
  th { background: #f9fafb; }
  .hit  { color: #16a34a; font-weight: 700; }
  .miss { color: #dc2626; }
  .quote { color: #374151; font-style: italic; }
  .ts { color: #4f46e5; font-family: ui-monospace, monospace; }
  small { color: #6b7280; }
</style>
</head>
<body>
<h1>Voice Keyword Analysis Report</h1>
<small>Audio: {{ r.audio_file }} · {{ '%.1f'|format(r.duration_sec) }}s ·
Language: {{ r.dominant_lang }} · Keywords: {{ r.keywords_count }}</small>

<div class="scores">
  <div class="score">
    <div class="lbl">Precision Touch</div>
    <div class="num">{{ '%.2f'|format(r.precision_score) }}</div>
  </div>
  <div class="score">
    <div class="lbl">Semantic Mention</div>
    <div class="num">{{ '%.2f'|format(r.semantic_score) }}</div>
  </div>
</div>

<table>
  <thead>
    <tr><th>#</th><th>Keyword</th><th>Precision</th>
        <th>Semantic (confidence)</th><th>Evidence</th></tr>
  </thead>
  <tbody>
    {% for k in r.per_keyword %}
    <tr>
      <td>{{ loop.index }}</td>
      <td><strong>{{ k.keyword.raw }}</strong></td>
      <td class="{{ 'hit' if k.precision_hit else 'miss' }}">
        {{ '✅' if k.precision_hit else '❌' }}
        {% if k.precision_matches %}
          <br><small>{{ k.precision_matches|length }} match(es)</small>
        {% endif %}
      </td>
      <td class="{{ 'hit' if k.semantic_hit else 'miss' }}">
        {{ '✅' if k.semantic_hit else '❌' }}
        ({{ '%.2f'|format(k.semantic_confidence) }})
      </td>
      <td>
        {% for e in k.semantic_evidence %}
          <div>
            <span class="ts">[{{ '%.1f'|format(e.start_sec) }}-{{ '%.1f'|format(e.end_sec) }}]</span>
            <span class="quote">"{{ e.quote }}"</span>
            <br><small>{{ e.reason }}</small>
          </div>
        {% endfor %}
      </td>
    </tr>
    {% endfor %}
  </tbody>
</table>
<small>Generated at {{ r.meta.finished_at }} · asr={{ r.meta.asr_model }} · llm={{ r.meta.llm_model }} · llm_calls={{ r.meta.total_llm_calls }}</small>
</body>
</html>
""", autoescape=True)


def render_html(report: AnalysisReport) -> str:
    return _TEMPLATE.render(r=report)
```

- [ ] **Step 5: Create `app/modules/exporter.py`**

```python
"""Export AnalysisReport to JSON, HTML, Excel, or Markdown."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from openpyxl import Workbook

from app.models import AnalysisReport
from app.ui.report_html import render_html


Format = Literal["json", "html", "xlsx", "md"]


def _to_markdown(r: AnalysisReport) -> str:
    lines: list[str] = []
    lines.append(f"# Voice Keyword Analysis Report\n")
    lines.append(f"- Audio: `{r.audio_file}`  ")
    lines.append(f"- Duration: {r.duration_sec:.1f}s  ")
    lines.append(f"- Language: {r.dominant_lang}  ")
    lines.append(f"- Keywords: {r.keywords_count}\n")
    lines.append(f"## Scores\n")
    lines.append(f"- **Precision Touch:** {r.precision_score:.2f}")
    lines.append(f"- **Semantic Mention:** {r.semantic_score:.2f}\n")
    lines.append("## Per-keyword results\n")
    lines.append("| # | Keyword | Precision | Semantic (conf) | Evidence |")
    lines.append("|---|---|---|---|---|")
    for i, k in enumerate(r.per_keyword, 1):
        prec = "✅" if k.precision_hit else "❌"
        sem = f"{'✅' if k.semantic_hit else '❌'} ({k.semantic_confidence:.2f})"
        ev = " / ".join(f"[{e.start_sec:.1f}-{e.end_sec:.1f}] \"{e.quote}\""
                        for e in k.semantic_evidence) or "—"
        lines.append(f"| {i} | {k.keyword.raw} | {prec} | {sem} | {ev} |")
    return "\n".join(lines) + "\n"


def _to_xlsx(r: AnalysisReport, path: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["audio_file", r.audio_file])
    ws.append(["duration_sec", r.duration_sec])
    ws.append(["dominant_lang", r.dominant_lang])
    ws.append(["keywords_count", r.keywords_count])
    ws.append(["precision_score", r.precision_score])
    ws.append(["semantic_score", r.semantic_score])

    kws = wb.create_sheet("Keywords")
    kws.append(["idx", "keyword", "lang",
                "precision_hit", "precision_matches_count",
                "semantic_hit", "semantic_confidence",
                "evidence_quotes", "evidence_timestamps"])
    for k in r.per_keyword:
        quotes = " || ".join(e.quote for e in k.semantic_evidence)
        stamps = " || ".join(f"{e.start_sec:.1f}-{e.end_sec:.1f}"
                             for e in k.semantic_evidence)
        kws.append([
            k.keyword.idx, k.keyword.raw, k.keyword.lang,
            "yes" if k.precision_hit else "no",
            len(k.precision_matches),
            "yes" if k.semantic_hit else "no",
            round(k.semantic_confidence, 3),
            quotes, stamps,
        ])
    wb.save(path)


def export_report(report: AnalysisReport, fmt: Format, output_path: str) -> str:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    elif fmt == "html":
        p.write_text(render_html(report), encoding="utf-8")
    elif fmt == "xlsx":
        _to_xlsx(report, str(p))
    elif fmt == "md":
        p.write_text(_to_markdown(report), encoding="utf-8")
    else:
        raise ValueError(f"Unknown format: {fmt}")
    return str(p)
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `pytest tests/unit/test_exporter.py -v`
Expected: 4 PASSED.

- [ ] **Step 7: Commit**

```bash
git add app/modules/exporter.py app/ui/__init__.py app/ui/report_html.py tests/unit/test_exporter.py
git commit -m "feat(exporter): JSON/HTML/Excel/Markdown export"
```

---

## Task 14: Orchestrator

**Files:**
- Create: `app/orchestrator.py`
- Test: `tests/unit/test_orchestrator.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_orchestrator.py
import asyncio

from app.llm.client import FakeLLM
from app.models import Segment, Transcript
from app.orchestrator import analyze_with_deps


class _FakeASR:
    def __init__(self, transcript: Transcript):
        self._t = transcript

    def transcribe(self, path, hint_lang=None):
        return self._t


def _tx() -> Transcript:
    segs = [
        Segment(idx=0, start=0, end=2, text="hello",
                text_normalized="hello", lang="en"),
        Segment(idx=1, start=2, end=5, text="our refund policy is 30 days",
                text_normalized="our refund policy is 30 days", lang="en"),
    ]
    return Transcript(full_text="hello our refund policy is 30 days",
                      full_text_normalized="hello our refund policy is 30 days",
                      dominant_lang="en", segments=segs, duration_sec=5.0)


def test_analyze_end_to_end_with_fakes():
    asr = _FakeASR(_tx())
    llm = FakeLLM(scripted=[
        # Semantic batch (1 batch: 2 keywords)
        {"results": [
            {"idx": 0, "keyword": "refund policy",
             "mentioned": True, "confidence": 0.95,
             "evidence": [{"seg_idx": 1,
                           "quote": "our refund policy is 30 days",
                           "reason": "direct"}]},
            {"idx": 1, "keyword": "shipping",
             "mentioned": False, "confidence": 0.1, "evidence": []},
        ]},
    ])
    report = asyncio.run(analyze_with_deps(
        audio_path="fake.mp3",
        keywords_raw="refund policy\nshipping",
        asr=asr, llm=llm,
        batch_size=15, concurrency=2,
        max_edit_distance=1, enable_recall=False,
    ))
    assert report.keywords_count == 2
    assert report.precision_score == 50.0  # only "refund policy" literal
    assert report.semantic_score == 50.0
    assert report.per_keyword[0].precision_hit is True
    assert report.per_keyword[0].semantic_hit is True
    assert report.per_keyword[1].precision_hit is False


def test_parse_keywords_splits_lines_and_commas():
    from app.orchestrator import parse_keywords_raw
    kws = parse_keywords_raw("退款政策, 免费试用\nAI, CRM")
    assert [k.raw for k in kws] == ["退款政策", "免费试用", "AI", "CRM"]
    assert all(k.idx == i for i, k in enumerate(kws))


def test_parse_keywords_enforces_max():
    import pytest as _p
    from app.orchestrator import parse_keywords_raw
    raw = ",".join(f"k{i}" for i in range(101))
    with _p.raises(ValueError):
        parse_keywords_raw(raw, max_keywords=100)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_orchestrator.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/orchestrator.py`**

```python
"""Top-level analysis pipeline. Exposes `analyze` (uses real ASR + LLM)
and `analyze_with_deps` (dependency injection for tests)."""
from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Protocol

from app.config import Config, get_config
from app.models import AnalysisReport, Keyword, ReportMeta
from app.llm.client import GeminiLLM, LLMClient
from app.modules import asr as asr_module
from app.modules.aggregator import aggregate
from app.modules.lang import detect_lang
from app.modules.normalizer import normalize
from app.modules.precision_matcher import match_precision
from app.modules.semantic_matcher import match_semantic
from app.modules.translator import batch_translate


class ASRProtocol(Protocol):
    def transcribe(self, path: str, hint_lang: str | None = None): ...


def parse_keywords_raw(raw: str, *, max_keywords: int = 100) -> list[Keyword]:
    """Split on newlines and commas. Trim. Dedup preserving order."""
    parts = re.split(r"[,\n]+", raw or "")
    seen: set[str] = set()
    result: list[Keyword] = []
    for p in parts:
        p = p.strip()
        if not p or p in seen:
            continue
        seen.add(p)
        result.append(Keyword(idx=len(result), raw=p,
                              normalized=normalize(p),
                              lang=detect_lang(p)))
    if len(result) > max_keywords:
        raise ValueError(f"Too many keywords: {len(result)} > {max_keywords}")
    return result


async def analyze_with_deps(
    *,
    audio_path: str,
    keywords_raw: str,
    asr: ASRProtocol,
    llm: LLMClient,
    batch_size: int = 15,
    concurrency: int = 5,
    max_edit_distance: int = 1,
    enable_recall: bool = True,
    confidence_threshold: float = 0.5,
    max_keywords: int = 100,
    asr_model_name: str = "whisper-large-v3-turbo",
    llm_model_name: str = "gemini-2.5-flash",
) -> AnalysisReport:
    started = datetime.utcnow()
    keywords = parse_keywords_raw(keywords_raw, max_keywords=max_keywords)

    transcript = await asyncio.to_thread(asr.transcribe, audio_path)

    # Translate keywords whose lang != dominant transcript lang
    target = transcript.dominant_lang
    keywords = await batch_translate(keywords, target_lang=target, llm=llm)

    precision_task = asyncio.to_thread(
        match_precision, transcript, keywords,
        max_edit_distance=max_edit_distance,
    )
    semantic_task = match_semantic(
        transcript, keywords, llm=llm,
        batch_size=batch_size, concurrency=concurrency,
        enable_recall=enable_recall,
        confidence_threshold=confidence_threshold,
    )
    precision_res, semantic_res = await asyncio.gather(
        precision_task, semantic_task)

    finished = datetime.utcnow()
    meta = ReportMeta(
        started_at=started, finished_at=finished,
        asr_model=asr_model_name, llm_model=llm_model_name,
        total_llm_calls=getattr(llm, "calls", 0),
        approx_cost_usd=0.0,
    )
    return aggregate(keywords, precision_res, semantic_res,
                     transcript, meta, audio_file=audio_path)


async def analyze(audio_path: str, keywords_raw: str,
                  cfg: Config | None = None) -> AnalysisReport:
    cfg = cfg or get_config()
    llm = GeminiLLM(api_key=cfg.gemini_api_key, model=cfg.llm_model)

    class _RealASR:
        def transcribe(self, path, hint_lang=None):
            return asr_module.transcribe(path, hint_lang=hint_lang)

    return await analyze_with_deps(
        audio_path=audio_path, keywords_raw=keywords_raw,
        asr=_RealASR(), llm=llm,
        batch_size=cfg.batch_size, concurrency=cfg.concurrency,
        max_edit_distance=cfg.max_edit_distance,
        enable_recall=cfg.enable_recall,
        confidence_threshold=cfg.semantic_confidence_threshold,
        max_keywords=cfg.max_keywords,
        asr_model_name=cfg.asr_model, llm_model_name=cfg.llm_model,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/unit/test_orchestrator.py -v`
Expected: 3 PASSED.

- [ ] **Step 5: Commit**

```bash
git add app/orchestrator.py tests/unit/test_orchestrator.py
git commit -m "feat(orchestrator): end-to-end pipeline w/ DI for tests"
```

---

## Task 15: Gradio UI + main entrypoint

**Files:**
- Create: `app/ui/layout.py`
- Create: `app/main.py`

- [ ] **Step 1: Create `app/ui/layout.py`**

```python
"""Gradio UI layout and event bindings."""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import gradio as gr

from app.config import get_config
from app.models import AnalysisReport
from app.modules.exporter import export_report
from app.orchestrator import analyze
from app.ui.report_html import render_html


CSS = """
#scores .card { padding: 16px; border-radius: 12px;
                background: linear-gradient(135deg,#f7fafc,#eef2ff); }
"""


def _keywords_table(report: AnalysisReport):
    rows = []
    for i, k in enumerate(report.per_keyword, 1):
        ev = " / ".join(f"[{e.start_sec:.1f}s] {e.quote}"
                        for e in k.semantic_evidence) or ""
        rows.append([
            i, k.keyword.raw,
            "✅" if k.precision_hit else "❌",
            f"{'✅' if k.semantic_hit else '❌'} ({k.semantic_confidence:.2f})",
            ev,
        ])
    return rows


async def _run(audio_path: str, keywords_text: str,
               enable_recall: bool, edit_distance: int, batch_size: int,
               progress: gr.Progress = gr.Progress()):
    if not audio_path:
        raise gr.Error("请先上传音频 / please upload audio.")
    if not keywords_text.strip():
        raise gr.Error("请输入至少一个关键词 / provide at least one keyword.")
    progress(0.05, desc="starting")
    cfg = get_config()
    cfg.enable_recall = enable_recall
    cfg.max_edit_distance = int(edit_distance)
    cfg.batch_size = int(batch_size)

    progress(0.15, desc="ASR + analysis")
    report = await analyze(audio_path, keywords_text, cfg=cfg)
    progress(0.90, desc="rendering")

    tmpdir = Path(tempfile.mkdtemp(prefix="vka_"))
    paths = {
        "json": export_report(report, "json", str(tmpdir / "report.json")),
        "html": export_report(report, "html", str(tmpdir / "report.html")),
        "xlsx": export_report(report, "xlsx", str(tmpdir / "report.xlsx")),
        "md":   export_report(report, "md",   str(tmpdir / "report.md")),
    }
    progress(1.0)
    return (
        f"{report.precision_score:.2f}",
        f"{report.semantic_score:.2f}",
        _keywords_table(report),
        render_html(report),
        paths["json"], paths["html"], paths["xlsx"], paths["md"],
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Voice Keyword Analyzer", css=CSS) as demo:
        gr.Markdown("# 🎙️ Voice Keyword Analyzer\n"
                    "上传音频（最长 30 分钟），输入关键词，"
                    "得到「精准触达」与「语义提及」双指标。")
        with gr.Row():
            audio = gr.Audio(type="filepath", label="音频 / Audio")
            keywords = gr.Textbox(
                label="关键词 / Keywords (每行一个或逗号分隔，≤100)",
                lines=8, placeholder="退款政策\n免费试用\nrefund policy")
        with gr.Accordion("⚙️ 高级选项 / Advanced", open=False):
            enable_recall = gr.Checkbox(value=True, label="启用 BM25 召回优化")
            edit_distance = gr.Slider(0, 3, value=1, step=1,
                                      label="精准触达编辑距离容错")
            batch_size = gr.Slider(5, 30, value=15, step=1,
                                   label="语义批大小")
        run_btn = gr.Button("🚀 开始分析 / Analyze", variant="primary")

        with gr.Row(elem_id="scores"):
            with gr.Column():
                gr.Markdown("**Precision Touch**")
                precision_score = gr.Textbox(interactive=False, label="score")
            with gr.Column():
                gr.Markdown("**Semantic Mention**")
                semantic_score = gr.Textbox(interactive=False, label="score")
        table = gr.Dataframe(
            headers=["#", "Keyword", "Precision", "Semantic (conf)", "Evidence"],
            interactive=False, wrap=True, label="Per-keyword")
        html_report = gr.HTML(label="HTML report")
        with gr.Row():
            f_json = gr.File(label="⬇️ JSON")
            f_html = gr.File(label="⬇️ HTML")
            f_xlsx = gr.File(label="⬇️ Excel")
            f_md   = gr.File(label="⬇️ Markdown")

        run_btn.click(
            fn=_run,
            inputs=[audio, keywords, enable_recall, edit_distance, batch_size],
            outputs=[precision_score, semantic_score, table, html_report,
                     f_json, f_html, f_xlsx, f_md],
        )
    return demo
```

- [ ] **Step 2: Create `app/main.py`**

```python
"""CLI entrypoint: `python -m app.main` launches the Gradio server."""
from __future__ import annotations

import os

from app.ui.layout import build_ui


def main() -> None:
    demo = build_ui()
    demo.queue(default_concurrency_limit=2).launch(
        server_name=os.getenv("HOST", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Smoke-test the UI imports**

Run: `python -c "from app.ui.layout import build_ui; build_ui()"`
Expected: no exception; may print gradio warnings only.

- [ ] **Step 4: Commit**

```bash
git add app/ui/layout.py app/main.py
git commit -m "feat(ui): gradio layout + main entrypoint"
```

---

## Task 16: Test-audio generator (edge-tts)

**Files:**
- Create: `scripts/__init__.py` (empty)
- Create: `scripts/gen_test_audio.py`
- Create: `tests/data/scripts/case_01_zh_sales.txt`
- Create: `tests/data/scripts/case_02_en_training.txt`

- [ ] **Step 1: Create `scripts/__init__.py`**

Empty file.

- [ ] **Step 2: Create `tests/data/scripts/case_01_zh_sales.txt`**

```
大家好，欢迎咨询我们的产品。我先介绍一下退款政策：购买后 30 天内不满意可以全额退款。
另外，我们提供为期一个月的免费试用，让您安心体验。
关于价格，我们有多种套餐可以选择，企业客户还能享受折扣。
如果您担心数据安全，我们使用的是符合国家标准的加密方案。
最后，我们不提供任何形式的年度促销赠品，请理性消费。
```

- [ ] **Step 3: Create `tests/data/scripts/case_02_en_training.txt`**

```
Welcome to our onboarding training. Today we will cover three topics.
First, our refund policy — customers can request a full refund within 30 days.
Second, the free trial. Every new user gets one month to try the product without payment.
Third, security. Our system uses industry-standard encryption to protect user data.
We also want to remind you that we do not offer year-end promotional gifts,
so please set the right customer expectations.
```

- [ ] **Step 4: Create `scripts/gen_test_audio.py`**

```python
"""Generate test audio via edge-tts.

Usage:
  python -m scripts.gen_test_audio --case case_01_zh_sales --voice zh-CN-XiaoxiaoNeural
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import edge_tts

VOICE_DEFAULTS = {
    "case_01_zh_sales":  "zh-CN-XiaoxiaoNeural",
    "case_02_en_training": "en-US-GuyNeural",
    "case_03_mixed_zh_en": "zh-CN-XiaoxiaoNeural",
    "case_04_ja_meeting": "ja-JP-NanamiNeural",
    "case_05_edge_cases": "zh-CN-XiaoxiaoNeural",
    "case_06_long_30min": "zh-CN-XiaoxiaoNeural",
}


async def synth(text: str, voice: str, out_path: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True,
                    help="case id, e.g. case_01_zh_sales")
    ap.add_argument("--voice", default=None,
                    help="edge-tts voice, e.g. zh-CN-XiaoxiaoNeural")
    args = ap.parse_args()

    script_path = Path("tests/data/scripts") / f"{args.case}.txt"
    if not script_path.exists():
        raise SystemExit(f"Missing script: {script_path}")

    voice = args.voice or VOICE_DEFAULTS.get(args.case, "en-US-GuyNeural")
    out_dir = Path("tests/data/cases") / args.case
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "audio.mp3"

    text = script_path.read_text(encoding="utf-8")
    asyncio.run(synth(text, voice, out))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Generate audio for cases 01 & 02**

Run:
```bash
python -m scripts.gen_test_audio --case case_01_zh_sales
python -m scripts.gen_test_audio --case case_02_en_training
```
Expected: `tests/data/cases/case_01_zh_sales/audio.mp3` and `case_02/audio.mp3` created (a few hundred KB each). If edge-tts errors on network, retry — it uses Microsoft's free public TTS endpoint.

- [ ] **Step 6: Commit**

```bash
git add scripts/__init__.py scripts/gen_test_audio.py tests/data/scripts/case_01_zh_sales.txt tests/data/scripts/case_02_en_training.txt
git commit -m "feat(test-data): edge-tts audio generator + scripts for case 01/02"
```

(Note: the `.mp3` files themselves are gitignored per Task 1 to keep the repo lean; regenerate via the script.)

---

## Task 17: Ground-truth files for cases 01 + 02

**Files:**
- Create: `tests/data/cases/case_01_zh_sales/keywords.json`
- Create: `tests/data/cases/case_01_zh_sales/ground_truth.json`
- Create: `tests/data/cases/case_02_en_training/keywords.json`
- Create: `tests/data/cases/case_02_en_training/ground_truth.json`

- [ ] **Step 1: Create `case_01_zh_sales/keywords.json`**

```json
[
  "退款政策",
  "免费试用",
  "折扣",
  "赠品",
  "数据安全",
  "区块链",
  "年度促销",
  "全额退款",
  "加密方案",
  "企业客户"
]
```

- [ ] **Step 2: Create `case_01_zh_sales/ground_truth.json`**

```json
{
  "keywords": [
    {"idx": 0, "raw": "退款政策",   "precision_expected": true,  "semantic_expected": true,  "notes": "直接命中"},
    {"idx": 1, "raw": "免费试用",   "precision_expected": true,  "semantic_expected": true,  "notes": "直接命中"},
    {"idx": 2, "raw": "折扣",       "precision_expected": true,  "semantic_expected": true,  "notes": "『企业客户还能享受折扣』"},
    {"idx": 3, "raw": "赠品",       "precision_expected": true,  "semantic_expected": true,  "notes": "否定语境仍算提及"},
    {"idx": 4, "raw": "数据安全",   "precision_expected": true,  "semantic_expected": true,  "notes": "如果 ASR 分词切割不同可能失败"},
    {"idx": 5, "raw": "区块链",     "precision_expected": false, "semantic_expected": false, "notes": "完全未提及"},
    {"idx": 6, "raw": "年度促销",   "precision_expected": true,  "semantic_expected": true,  "notes": "『不提供任何形式的年度促销』"},
    {"idx": 7, "raw": "全额退款",   "precision_expected": true,  "semantic_expected": true,  "notes": "直接命中"},
    {"idx": 8, "raw": "加密方案",   "precision_expected": true,  "semantic_expected": true,  "notes": "直接命中"},
    {"idx": 9, "raw": "企业客户",   "precision_expected": true,  "semantic_expected": true,  "notes": "直接命中"}
  ]
}
```

- [ ] **Step 3: Create `case_02_en_training/keywords.json`**

```json
[
  "refund policy",
  "free trial",
  "encryption",
  "blockchain",
  "promotional gifts",
  "onboarding training",
  "customer expectations",
  "annual discount",
  "user data",
  "one month"
]
```

- [ ] **Step 4: Create `case_02_en_training/ground_truth.json`**

```json
{
  "keywords": [
    {"idx": 0, "raw": "refund policy",         "precision_expected": true,  "semantic_expected": true},
    {"idx": 1, "raw": "free trial",            "precision_expected": true,  "semantic_expected": true},
    {"idx": 2, "raw": "encryption",            "precision_expected": true,  "semantic_expected": true},
    {"idx": 3, "raw": "blockchain",            "precision_expected": false, "semantic_expected": false},
    {"idx": 4, "raw": "promotional gifts",     "precision_expected": true,  "semantic_expected": true, "notes": "negation still counts"},
    {"idx": 5, "raw": "onboarding training",   "precision_expected": true,  "semantic_expected": true},
    {"idx": 6, "raw": "customer expectations", "precision_expected": true,  "semantic_expected": true},
    {"idx": 7, "raw": "annual discount",       "precision_expected": false, "semantic_expected": false, "notes": "only 'year-end promotional gifts' — different concept"},
    {"idx": 8, "raw": "user data",             "precision_expected": true,  "semantic_expected": true},
    {"idx": 9, "raw": "one month",             "precision_expected": true,  "semantic_expected": true}
  ]
}
```

- [ ] **Step 5: Commit**

```bash
git add tests/data/cases/case_01_zh_sales/ tests/data/cases/case_02_en_training/
git commit -m "test(data): ground truth for cases 01 (zh) and 02 (en)"
```

---

## Task 18: End-to-end integration test

**Files:**
- Create: `tests/integration/test_e2e_case_01.py`
- Create: `tests/integration/test_e2e_case_02.py`

- [ ] **Step 1: Create `tests/integration/test_e2e_case_01.py`**

```python
"""End-to-end integration test for case_01 (Chinese sales).

This test requires:
  - GROQ_API_KEY (for ASR) OR faster-whisper installed locally
  - GEMINI_API_KEY (for LLM)
  - The audio file generated by `python -m scripts.gen_test_audio --case case_01_zh_sales`

Skipped automatically if audio or keys are missing.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from app.orchestrator import analyze


CASE = Path("tests/data/cases/case_01_zh_sales")


def _skip_reason() -> str | None:
    if not (CASE / "audio.mp3").exists():
        return "audio not generated; run scripts.gen_test_audio"
    if not os.getenv("GEMINI_API_KEY"):
        return "GEMINI_API_KEY not set"
    return None


@pytest.mark.skipif(_skip_reason() is not None, reason=_skip_reason() or "")
def test_case_01_zh_sales_meets_targets():
    keywords = json.loads((CASE / "keywords.json").read_text("utf-8"))
    gt = json.loads((CASE / "ground_truth.json").read_text("utf-8"))["keywords"]
    kw_text = "\n".join(keywords)

    report = asyncio.run(analyze(str(CASE / "audio.mp3"), kw_text))

    # Match by keyword raw string
    by_raw = {k.keyword.raw: k for k in report.per_keyword}
    tp_p = fp_p = fn_p = 0
    tp_s = fp_s = fn_s = 0
    for exp in gt:
        got = by_raw[exp["raw"]]
        # Precision
        if exp["precision_expected"] and got.precision_hit:      tp_p += 1
        if not exp["precision_expected"] and got.precision_hit:  fp_p += 1
        if exp["precision_expected"] and not got.precision_hit:  fn_p += 1
        # Semantic
        if exp["semantic_expected"] and got.semantic_hit:        tp_s += 1
        if not exp["semantic_expected"] and got.semantic_hit:    fp_s += 1
        if exp["semantic_expected"] and not got.semantic_hit:    fn_s += 1

    def _f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0
        r = tp / (tp + fn) if (tp + fn) else 0
        return (2 * p * r / (p + r)) if (p + r) else 0

    f1_p = _f1(tp_p, fp_p, fn_p)
    f1_s = _f1(tp_s, fp_s, fn_s)
    print(f"case_01 f1_precision={f1_p:.2f} f1_semantic={f1_s:.2f}")
    assert f1_p >= 0.90, f"precision F1 too low: {f1_p}"
    assert f1_s >= 0.87, f"semantic F1 too low: {f1_s}"
```

- [ ] **Step 2: Create `tests/integration/test_e2e_case_02.py`**

Identical structure — copy Step 1 and swap the `CASE` path to `tests/data/cases/case_02_en_training`. Keep both files independent (do NOT import case_01's test) so a single case can be run in isolation.

```python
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
    if not os.getenv("GEMINI_API_KEY"):
        return "GEMINI_API_KEY not set"
    return None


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
```

- [ ] **Step 3: Run integration tests with real API**

Run: `GEMINI_API_KEY=... GROQ_API_KEY=... pytest tests/integration -v -s`
Expected: 2 PASSED (if keys/audio present) or 2 SKIPPED (if not).

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_e2e_case_01.py tests/integration/test_e2e_case_02.py
git commit -m "test(integration): e2e for case 01 (zh) and 02 (en)"
```

---

## Task 19: Eval harness + baseline report

**Files:**
- Create: `tests/eval/__init__.py` (empty)
- Create: `tests/eval/metrics.py`
- Create: `tests/eval/run_eval.py`
- Create: `docs/eval/2026-07-17-baseline.md`

- [ ] **Step 1: Create `tests/eval/__init__.py`**

Empty file.

- [ ] **Step 2: Create `tests/eval/metrics.py`**

```python
"""Precision / Recall / F1 helpers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConfusionMatrix:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, expected: bool, predicted: bool) -> None:
        if expected and predicted:       self.tp += 1
        elif not expected and predicted: self.fp += 1
        elif expected and not predicted: self.fn += 1
        else:                            self.tn += 1

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else 0.0

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def as_row(self) -> dict:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
                "precision": round(self.precision, 3),
                "recall": round(self.recall, 3),
                "f1": round(self.f1, 3)}
```

- [ ] **Step 3: Create `tests/eval/run_eval.py`**

```python
"""Batch eval across all prepared cases.

Usage:
  python -m tests.eval.run_eval [--cases case_01_zh_sales,case_02_en_training]

Writes docs/eval/<date>-eval.md with the aggregated confusion matrices
and per-case failures.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path

from app.orchestrator import analyze
from tests.eval.metrics import ConfusionMatrix


CASES_DIR = Path("tests/data/cases")


def _load_case(case_id: str):
    d = CASES_DIR / case_id
    audio = d / "audio.mp3"
    keywords = json.loads((d / "keywords.json").read_text("utf-8"))
    gt = json.loads((d / "ground_truth.json").read_text("utf-8"))["keywords"]
    return audio, keywords, gt


async def _run_case(case_id: str):
    audio, kws, gt = _load_case(case_id)
    if not audio.exists():
        return None
    report = await analyze(str(audio), "\n".join(kws))
    by_raw = {k.keyword.raw: k for k in report.per_keyword}
    cm_p = ConfusionMatrix()
    cm_s = ConfusionMatrix()
    failures = []
    for exp in gt:
        got = by_raw[exp["raw"]]
        cm_p.add(exp["precision_expected"], got.precision_hit)
        cm_s.add(exp["semantic_expected"], got.semantic_hit)
        if exp["precision_expected"] != got.precision_hit:
            failures.append(f"[P] {exp['raw']}: expected="
                            f"{exp['precision_expected']} got="
                            f"{got.precision_hit}")
        if exp["semantic_expected"] != got.semantic_hit:
            failures.append(f"[S] {exp['raw']}: expected="
                            f"{exp['semantic_expected']} got="
                            f"{got.semantic_hit} "
                            f"(conf={got.semantic_confidence:.2f})")
    return case_id, cm_p, cm_s, failures, report


async def _main(cases: list[str]) -> None:
    lines = [f"# Eval report {datetime.utcnow().date()}\n"]
    lines.append("| case | P.precision | P.recall | P.F1 | "
                 "S.precision | S.recall | S.F1 |")
    lines.append("|---|---|---|---|---|---|---|")
    fail_blocks = []
    for cid in cases:
        r = await _run_case(cid)
        if r is None:
            lines.append(f"| {cid} | *(audio missing)* | | | | | |")
            continue
        _, cm_p, cm_s, failures, _ = r
        lines.append(
            f"| {cid} | {cm_p.precision:.2f} | {cm_p.recall:.2f} | "
            f"{cm_p.f1:.2f} | {cm_s.precision:.2f} | {cm_s.recall:.2f} | "
            f"{cm_s.f1:.2f} |")
        if failures:
            fail_blocks.append(f"## {cid} failures\n\n" +
                               "\n".join(f"- {f}" for f in failures))

    if fail_blocks:
        lines.append("\n---\n")
        lines.extend(fail_blocks)

    out = Path("docs/eval") / f"{datetime.utcnow().date()}-eval.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="case_01_zh_sales,case_02_en_training")
    args = ap.parse_args()
    asyncio.run(_main([c.strip() for c in args.cases.split(",") if c.strip()]))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run the eval**

Run: `GEMINI_API_KEY=... GROQ_API_KEY=... python -m tests.eval.run_eval`
Expected: writes `docs/eval/YYYY-MM-DD-eval.md`. Check per-case F1 meets the §5.5 targets (P F1 ≥ 0.90, S F1 ≥ 0.87). Investigate any failure block; adjust prompts or `max_edit_distance` if needed.

- [ ] **Step 5: Create human-facing baseline note `docs/eval/2026-07-17-baseline.md`**

```markdown
# Baseline eval — 2026-07-17

Cases run: `case_01_zh_sales`, `case_02_en_training`.

- Models: Groq `whisper-large-v3-turbo`, Gemini `gemini-2.5-flash`.
- Settings: `batch_size=15`, `concurrency=5`, `max_edit_distance=1`,
  `enable_recall=true`, `confidence_threshold=0.5`.
- Latest machine-generated report: `docs/eval/<date>-eval.md`.

Targets:

| Indicator          | Target |
|--------------------|--------|
| Precision Touch F1 | ≥ 0.90 |
| Semantic Mention F1| ≥ 0.87 |

Any F1 regression > 2 percentage points on later runs requires a written
explanation in this file (append a section below).
```

- [ ] **Step 6: Commit**

```bash
git add tests/eval/ docs/eval/2026-07-17-baseline.md
git commit -m "test(eval): harness + baseline notes for cases 01/02"
```

---

## Task 20: HuggingFace Spaces deployment

**Files:**
- Create: `README_HF.md`
- Create: `Spacefile` (docs, not required, but referenced)
- Modify: `app/main.py` — no code change; document HF launch behavior
- Create: `.huggingface/` (secret files stay outside git; document via README)

- [ ] **Step 1: Create `README_HF.md` (this content will be the Space's README)**

````markdown
---
title: Voice Keyword Analyzer
emoji: 🎙️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 4.44.0
app_file: app/main.py
pinned: false
license: mit
---

# Voice Keyword Analyzer

Analyze a voice recording (≤30 min) against a set of keywords (≤100) and get:

- **Precision Touch** — fuzzy literal match score
- **Semantic Mention** — LLM concept-level match score, with evidence quotes

Multilingual by design. Bring your own free API keys via Space Secrets:
- `GROQ_API_KEY` — for Whisper ASR
- `GEMINI_API_KEY` — for Gemini 2.5 Flash

Source: <REPO_URL>. License: MIT.
````

- [ ] **Step 2: Deploy — manual steps (documented for the operator)**

The plan documents this rather than automating it, because Spaces creation
happens through the operator's own HF account.

```bash
# 1. Install the HF CLI if needed
pip install "huggingface_hub[cli]"

# 2. Log in (uses HF_TOKEN or interactive prompt)
huggingface-cli login

# 3. Create the Space (one-time)
huggingface-cli repo create --type space --space_sdk gradio voice-keyword-analyzer

# 4. Clone the space, copy repo contents, push
git clone https://huggingface.co/spaces/<user>/voice-keyword-analyzer hf-space
cp -R app scripts tests requirements.txt README_HF.md hf-space/
cd hf-space && mv README_HF.md README.md
git add . && git commit -m "deploy: initial voice-keyword-analyzer"
git push
```

Expected: HF Spaces builds the container (~2 min), then the Space becomes
available at `https://huggingface.co/spaces/<user>/voice-keyword-analyzer`.
Set `GROQ_API_KEY` and `GEMINI_API_KEY` under Space → Settings → Variables
and secrets before running.

- [ ] **Step 3: Commit deployment README**

```bash
git add README_HF.md
git commit -m "docs: HuggingFace Space README + deploy instructions"
```

---

**End of MVP (Tasks 1–20). Tasks 21–24 below are V1 enhancements.**

---

## Task 21: Cases 03/04/05/06 (multilingual + edge + long)

**Files:**
- Create: `tests/data/scripts/case_03_mixed_zh_en.txt`
- Create: `tests/data/scripts/case_04_ja_meeting.txt`
- Create: `tests/data/scripts/case_05_edge_cases.txt`
- Create: `tests/data/scripts/case_06_long_30min.txt`
- Create: matching `tests/data/cases/case_XX/{keywords.json,ground_truth.json}`
- Create: matching `tests/integration/test_e2e_case_XX.py`

- [ ] **Step 1: Author scripts for cases 03/04/05**

For each script, ~4-5 minutes of speech. See §5.3 of the spec for the case
themes; each script MUST include content that exercises the edge conditions
in the spec's edge-case table:

- **case_03_mixed_zh_en**: alternate Chinese sentences and English sentences
  in the same speech; provide keywords in Chinese for concepts stated in English
  and vice versa (tests cross-lingual semantic).
- **case_04_ja_meeting**: Japanese, ~15 keywords including honorific-variant
  concepts.
- **case_05_edge_cases**: hand-craft one utterance per row from the spec's
  edge-case table (word-order inversion, near-synonym, semantic paraphrase,
  ASR-look-alike typo, negation, partial-overlap trap, hallucination trap,
  etc.). Corresponding ground_truth.json must record the *expected*
  precision/semantic outcome per row.
- **case_06_long_30min**: choose a 30-min CC-licensed lecture / podcast
  transcript; do NOT synthesize with TTS (TTS at that length is slow and
  the audio becomes unnatural). Prefer an actual audio clip whose license
  allows redistribution — or reference a URL and instruct users to fetch
  it locally.

- [ ] **Step 2: Generate & label**

```bash
python -m scripts.gen_test_audio --case case_03_mixed_zh_en
python -m scripts.gen_test_audio --case case_04_ja_meeting
python -m scripts.gen_test_audio --case case_05_edge_cases
# case_06 — see step-1 note; either put audio.mp3 manually or add a README
# pointing to a stable URL and a fetch script.
```

Fill `keywords.json` (~20-100 items) and `ground_truth.json` for each case
using the same schema as Task 17. For case_05, annotate `difficulty` and
`notes` liberally — this case exists precisely to catch regressions.

- [ ] **Step 3: Add integration tests mirroring Task 18**

For each new case create `tests/integration/test_e2e_case_XX.py`. Reuse the
Task-18 template verbatim, only swap the `CASE` path. Case 06 additionally
asserts a wall-clock ceiling: `assert (report.meta.finished_at - report.meta.started_at).total_seconds() < 90`.

- [ ] **Step 4: Re-run the eval and update baseline**

```bash
python -m tests.eval.run_eval --cases case_01_zh_sales,case_02_en_training,case_03_mixed_zh_en,case_04_ja_meeting,case_05_edge_cases,case_06_long_30min
```

Verify F1 targets. If any case fails, iterate on prompts / normalization
rules — do NOT lower the target in the baseline doc.

- [ ] **Step 5: Commit**

```bash
git add tests/data/scripts/case_0{3,4,5,6}*.txt tests/data/cases/case_0{3,4,5,6}* tests/integration/test_e2e_case_0{3,4,5,6}.py
git commit -m "test(data): cases 03 (mixed) / 04 (ja) / 05 (edge) / 06 (long)"
```

---

## Task 22: Cache layer

**Files:**
- Create: `app/modules/cache.py`
- Modify: `app/orchestrator.py`
- Test: `tests/unit/test_cache.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/unit/test_cache.py
from pathlib import Path

from datetime import datetime

from app.models import AnalysisReport, ReportMeta, Transcript
from app.modules.cache import ReportCache


def _report(dur: float = 1.0) -> AnalysisReport:
    t = Transcript(full_text="", full_text_normalized="",
                   dominant_lang="en", segments=[], duration_sec=dur)
    m = ReportMeta(started_at=datetime(2026, 1, 1),
                   finished_at=datetime(2026, 1, 1),
                   asr_model="x", llm_model="y",
                   total_llm_calls=0, approx_cost_usd=0.0)
    return AnalysisReport(audio_file="a.mp3", duration_sec=dur,
                          dominant_lang="en", keywords_count=0,
                          precision_score=0, semantic_score=0,
                          per_keyword=[], transcript=t, meta=m)


def test_cache_roundtrip(tmp_path: Path):
    c = ReportCache(root=tmp_path)
    r = _report()
    key = c.key_for(audio_path="a.mp3", keywords_raw="k1\nk2",
                    audio_bytes=b"hello world")
    assert c.get(key) is None
    c.put(key, r)
    got = c.get(key)
    assert got is not None
    assert got.audio_file == "a.mp3"


def test_cache_key_differs_by_audio_and_keywords(tmp_path: Path):
    c = ReportCache(root=tmp_path)
    k1 = c.key_for(audio_path="a.mp3", keywords_raw="k",
                   audio_bytes=b"a")
    k2 = c.key_for(audio_path="a.mp3", keywords_raw="k",
                   audio_bytes=b"b")
    k3 = c.key_for(audio_path="a.mp3", keywords_raw="k2",
                   audio_bytes=b"a")
    assert k1 != k2 and k1 != k3 and k2 != k3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/unit/test_cache.py -v`
Expected: FAIL — module not found.

- [ ] **Step 3: Create `app/modules/cache.py`**

```python
"""Report cache keyed by hash(audio content + keywords text + config knobs).

Stores AnalysisReport as JSON under `.cache/reports/<key>.json`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.models import AnalysisReport


class ReportCache:
    def __init__(self, root: Path | str = ".cache/reports"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key_for(self, *, audio_path: str, keywords_raw: str,
                audio_bytes: bytes,
                extra: dict | None = None) -> str:
        h = hashlib.sha256()
        h.update(b"audio:")
        h.update(audio_bytes)
        h.update(b"|kws:")
        h.update(keywords_raw.encode("utf-8"))
        if extra:
            h.update(b"|extra:")
            h.update(json.dumps(extra, sort_keys=True).encode("utf-8"))
        return h.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> AnalysisReport | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            return AnalysisReport.model_validate_json(p.read_text("utf-8"))
        except Exception:
            return None

    def put(self, key: str, report: AnalysisReport) -> None:
        self._path(key).write_text(report.model_dump_json(indent=2), "utf-8")
```

- [ ] **Step 4: Wire the cache into `app/orchestrator.py`**

Insert at the top of `analyze()` (the real-runtime function), before
constructing `_RealASR`:

```python
    from app.modules.cache import ReportCache
    cache = ReportCache()
    audio_bytes = open(audio_path, "rb").read()
    cache_key = cache.key_for(
        audio_path=audio_path, keywords_raw=keywords_raw,
        audio_bytes=audio_bytes,
        extra={"batch_size": cfg.batch_size,
               "recall": cfg.enable_recall,
               "edit": cfg.max_edit_distance,
               "conf": cfg.semantic_confidence_threshold,
               "llm": cfg.llm_model, "asr": cfg.asr_model},
    )
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
```

And after the `analyze_with_deps(...)` call returns, add:

```python
    cache.put(cache_key, report)
    return report
```

(Restructure `analyze()` accordingly so `report = await analyze_with_deps(...)`
is assigned, cached, and returned.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `pytest tests/unit/test_cache.py -v` — expect 2 PASSED.
Run: `pytest tests/unit -v` — all unit tests still pass.

- [ ] **Step 6: Commit**

```bash
git add app/modules/cache.py app/orchestrator.py tests/unit/test_cache.py
git commit -m "feat(cache): sha256-keyed report cache for repeat runs"
```

---

## Task 23: HTML report time-jump interactivity

**Files:**
- Modify: `app/ui/report_html.py`
- Modify: `app/ui/layout.py`

- [ ] **Step 1: Extend `app/ui/report_html.py`**

Add an audio player and click-to-seek JavaScript. Replace the `<body>`
section of `_TEMPLATE` with the version below (rest of the file unchanged):

```python
_TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Voice Keyword Analysis Report</title>
<style>
  body { font-family: -apple-system, "Segoe UI", "Helvetica Neue", sans-serif;
         max-width: 1024px; margin: 24px auto; color: #222; padding: 0 16px; }
  h1 { border-bottom: 2px solid #eee; padding-bottom: 8px; }
  .scores { display: flex; gap: 24px; margin: 16px 0; }
  .score { flex: 1; padding: 16px; border-radius: 12px;
           background: linear-gradient(135deg,#f7fafc,#eef2ff); }
  .score .num { font-size: 40px; font-weight: 700; color: #4f46e5; }
  .score .lbl { color: #6b7280; }
  audio { width: 100%; margin: 12px 0; }
  table { border-collapse: collapse; width: 100%; margin-top: 8px; }
  th, td { border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left;
           vertical-align: top; font-size: 14px; }
  th { background: #f9fafb; }
  .hit  { color: #16a34a; font-weight: 700; }
  .miss { color: #dc2626; }
  .quote { color: #374151; font-style: italic; }
  .ts { color: #4f46e5; font-family: ui-monospace, monospace; cursor: pointer;
        text-decoration: underline dotted; }
  .ts:hover { color: #7c3aed; }
  small { color: #6b7280; }
</style>
</head>
<body>
<h1>Voice Keyword Analysis Report</h1>
<small>Audio: {{ r.audio_file }} · {{ '%.1f'|format(r.duration_sec) }}s ·
Language: {{ r.dominant_lang }} · Keywords: {{ r.keywords_count }}</small>

<audio id="player" controls preload="metadata"
       {% if audio_data_uri %}src="{{ audio_data_uri }}"{% endif %}></audio>

<div class="scores">
  <div class="score"><div class="lbl">Precision Touch</div>
    <div class="num">{{ '%.2f'|format(r.precision_score) }}</div></div>
  <div class="score"><div class="lbl">Semantic Mention</div>
    <div class="num">{{ '%.2f'|format(r.semantic_score) }}</div></div>
</div>

<table>
  <thead><tr><th>#</th><th>Keyword</th><th>Precision</th>
    <th>Semantic (confidence)</th><th>Evidence</th></tr></thead>
  <tbody>
  {% for k in r.per_keyword %}
    <tr>
      <td>{{ loop.index }}</td>
      <td><strong>{{ k.keyword.raw }}</strong></td>
      <td class="{{ 'hit' if k.precision_hit else 'miss' }}">
        {{ '✅' if k.precision_hit else '❌' }}
      </td>
      <td class="{{ 'hit' if k.semantic_hit else 'miss' }}">
        {{ '✅' if k.semantic_hit else '❌' }}
        ({{ '%.2f'|format(k.semantic_confidence) }})
      </td>
      <td>
        {% for e in k.semantic_evidence %}
          <div>
            <span class="ts" data-t="{{ e.start_sec }}">
              [{{ '%.1f'|format(e.start_sec) }}s]
            </span>
            <span class="quote">"{{ e.quote }}"</span><br>
            <small>{{ e.reason }}</small>
          </div>
        {% endfor %}
      </td>
    </tr>
  {% endfor %}
  </tbody>
</table>
<small>Generated at {{ r.meta.finished_at }} · asr={{ r.meta.asr_model }} ·
llm={{ r.meta.llm_model }} · llm_calls={{ r.meta.total_llm_calls }}</small>

<script>
  document.querySelectorAll('.ts').forEach(el => {
    el.addEventListener('click', () => {
      const p = document.getElementById('player');
      if (!p) return;
      p.currentTime = parseFloat(el.dataset.t || '0');
      p.play();
    });
  });
</script>
</body>
</html>
""", autoescape=True)


def render_html(report: AnalysisReport,
                audio_data_uri: str | None = None) -> str:
    return _TEMPLATE.render(r=report, audio_data_uri=audio_data_uri)
```

- [ ] **Step 2: Pass an audio data URI from the UI**

In `app/ui/layout.py::_run`, after `report = await analyze(...)`, add:

```python
    import base64, mimetypes
    mime = mimetypes.guess_type(audio_path)[0] or "audio/mpeg"
    audio_data_uri = ("data:" + mime + ";base64,"
                      + base64.b64encode(Path(audio_path).read_bytes()).decode())
```

Then replace the existing `render_html(report)` call with
`render_html(report, audio_data_uri=audio_data_uri)`.

Also update the standalone HTML export in `app/modules/exporter.py` — leave
it without an embedded audio URI (a shared file shouldn't leak audio), so
add a keyword argument `embed_audio: bool = False` to `export_report`
plumbing that only fills the URI when explicitly requested.

- [ ] **Step 3: Manual verification**

Run: `python -m app.main`. Analyze a short audio + a few keywords. In the
HTML report panel, click any `[Ns]` timestamp — the embedded player should
seek and start playing.

- [ ] **Step 4: Commit**

```bash
git add app/ui/report_html.py app/ui/layout.py app/modules/exporter.py
git commit -m "feat(ui): clickable timestamp jump-to-audio in HTML report"
```

---

## Task 24: README (中英双语) + Dockerfile

**Files:**
- Create: `README.md`
- Create: `Dockerfile`
- Create: `.dockerignore`

- [ ] **Step 1: Create `.dockerignore`**

```
.git
.venv
.pytest_cache
__pycache__
tests/data/cases/*/audio.*
.cache
docs/eval/*.md
!docs/eval/2026-07-17-baseline.md
```

- [ ] **Step 2: Create `Dockerfile`**

```dockerfile
FROM python:3.11-slim

# faster-whisper needs libgomp; ffmpeg lets Gradio handle assorted audio formats.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY README.md ./

ENV HOST=0.0.0.0 PORT=7860
EXPOSE 7860
CMD ["python", "-m", "app.main"]
```

- [ ] **Step 3: Create `README.md` (bilingual)**

```markdown
# 🎙️ Voice Keyword Analyzer · 语音关键词触达分析器

A public AI workflow that analyzes ≤30-minute audio against ≤100 keywords
and produces two scores:

- **Precision Touch** — fuzzy literal-match score (rule-based, no LLM)
- **Semantic Mention** — LLM concept-level match, evidence-backed, multilingual

一个公开的 AI 工作流：把最长 30 分钟的语音与最多 100 个关键词做匹配，输出
两个得分：**精准触达**（宽松字面匹配，规则引擎）与**语义提及**（LLM 判定，带原文引证）。多语言友好。

## Quick start

```bash
git clone <repo>
cd voice-keyword-analyzer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# then fill GROQ_API_KEY and GEMINI_API_KEY

python -m app.main
# open http://localhost:7860
```

## API keys / 免费 API Key 申请

- **Groq** (Whisper ASR, generous free tier): <https://console.groq.com>
- **Google Gemini** (`gemini-2.5-flash`, generous free tier): <https://aistudio.google.com/app/apikey>

Neither is required to compile the code — but at least Gemini is required
for the semantic pipeline. If Groq is missing, the app falls back to local
`faster-whisper` (slower).

## Docker

```bash
docker build -t voice-analyzer .
docker run --rm -p 7860:7860 --env-file .env voice-analyzer
```

## Development

```bash
pytest tests/unit -v                 # unit tests, no network
pytest tests/integration -v -s       # end-to-end, needs API keys + audio
python -m tests.eval.run_eval        # eval harness -> docs/eval/*.md
python -m scripts.gen_test_audio --case case_01_zh_sales
```

## Design & Plan

- Spec:  `docs/superpowers/specs/2026-07-17-voice-keyword-touch-analyzer-design.md`
- Plan:  `docs/superpowers/plans/2026-07-17-voice-keyword-touch-analyzer.md`
- Baseline eval: `docs/eval/2026-07-17-baseline.md`

## Privacy / 隐私声明

This is a public tool. When you run it on our HuggingFace Space:

- Your audio is uploaded to the Space's ephemeral container and streamed
  to Groq (for ASR) and Google Gemini (for semantic analysis). Neither is
  retained by this app after the request completes.
- Your keyword text goes to Gemini in the same request.
- We do NOT log audio or keywords. The Space filesystem is wiped on restart.

If you have stricter requirements, run the container yourself — no data
leaves your machine except the two upstream API calls, which you control.

## License

MIT.
```

- [ ] **Step 4: Verify Docker build**

Run: `docker build -t voice-analyzer .`
Expected: build succeeds. (Skip if Docker unavailable.)

- [ ] **Step 5: Commit**

```bash
git add README.md Dockerfile .dockerignore
git commit -m "docs+build: bilingual README and Dockerfile"
```

---

## Self-Review

**Spec coverage check** (§X refers to spec sections):

- §2 architecture: modules 1-5 + exporter mapped to Tasks 5, 3, 10, 11, 12, 13.
- §3.1 Pydantic models: Task 2.
- §3.2 module interfaces: Tasks 3-14 each define the exact signature from the spec.
- §3.3 four export formats: Task 13 (all four with tests).
- §4.1/4.2 prompts: Task 7 (system + user templates verbatim from spec).
- §4.3 five design tradeoffs: verbatim-quote verify → Task 11; structured output → Task 6; conservative + threshold → Task 11; BM25 recall → Task 9; batch translate → Task 8.
- §4.4 precision rule: Task 10 (substring + fuzzy sliding window).
- §4.5 concurrency + limits: Task 11 semaphore + Task 1 config knobs.
- §5.1-5.7 test set + eval: Tasks 16-19 (MVP: cases 01+02; Task 21 for 03-06).
- §6.1 directory structure: matches Tasks 1-15 file placements.
- §6.2 dependencies: Task 1 requirements.txt.
- §6.3 UI: Task 15.
- §6.4 orchestrator: Task 14.
- §6.5 deployment: Task 20 (HF), Task 24 (Docker).
- §7 risks: risk 2 (hallucination) → Task 11 quote verify; risk 3 (format drift) → Task 6 retries; risk 5 (limits) → Task 6 backoff + Task 5 fallback; risk 9 (cost) → Task 22 cache.
- §8 phases: MVP = Tasks 1-20, V1 = Tasks 21-24. ✅
- §10 deliverables: all present (code, demo, tests, eval report, README, Docker).

**Placeholder scan:** none.

**Type consistency:** `match_precision` returns `list[KeywordResult]` (Task 10) consumed by aggregator (Task 12). `match_semantic` returns `list[KeywordResult]` (Task 11). `KeywordResult.precision_matches` used in HTML report (Task 13). `Evidence.start_sec`/`end_sec` populated in Task 11 and displayed in Task 13. All aligned.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-07-17-voice-keyword-touch-analyzer.md`. Two execution options:

1. **Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
