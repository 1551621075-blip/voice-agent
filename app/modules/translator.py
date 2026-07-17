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
