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
