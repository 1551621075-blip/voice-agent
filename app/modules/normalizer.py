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
