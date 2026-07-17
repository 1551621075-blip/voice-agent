"""Language detection helpers.

We use langdetect for its speed and stability on short strings, and we
map its ISO codes to our simplified {zh, en, ja, ko, es, fr, de, ...}.

For short CJK strings, langdetect is unreliable, so we short-circuit
using Unicode script ranges:
  - Hiragana / Katakana  -> ja
  - Hangul               -> ko
  - CJK Unified Ideographs (only) -> zh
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


def _script_hint(text: str) -> str | None:
    has_hiragana_katakana = False
    has_hangul = False
    has_han = False
    for ch in text:
        code = ord(ch)
        if 0x3040 <= code <= 0x30FF:  # Hiragana + Katakana
            has_hiragana_katakana = True
        elif 0xAC00 <= code <= 0xD7AF:  # Hangul Syllables
            has_hangul = True
        elif 0x1100 <= code <= 0x11FF or 0x3130 <= code <= 0x318F:  # Hangul Jamo / Compat
            has_hangul = True
        elif 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:  # CJK Unified Ideographs
            has_han = True
    if has_hiragana_katakana:
        return "ja"
    if has_hangul:
        return "ko"
    if has_han:
        return "zh"
    return None


def detect_lang(text: str, default: str = "en") -> str:
    text = (text or "").strip()
    if not text:
        return default
    hint = _script_hint(text)
    if hint is not None:
        return hint
    # langdetect is unreliable on short ASCII (e.g. "shipping" -> "tl").
    # For any pure-ASCII text without a stronger script signal, default to English.
    if text.isascii():
        return "en"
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
