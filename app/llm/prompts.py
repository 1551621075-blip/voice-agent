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
3. DIRECT MATCH: If the keyword (or a translation) appears in the transcript
   verbatim or with only minor wording differences, mentioned=true with
   confidence >= 0.9. Do NOT be conservative in this case.
4. CONSERVATIVE ONLY ON AMBIGUOUS ALLUSIONS: If the transcript only vaguely
   alludes to the concept without any clear reference, mark as NOT mentioned.
5. EVIDENCE-REQUIRED: For every "mentioned=true" decision, quote the exact
   span from the transcript (verbatim, in the ORIGINAL language) and give a
   one-sentence reason in English.
6. CONFIDENCE: 0.9+ = clear direct mention (including verbatim); 0.7-0.9 =
   paraphrase; 0.5-0.7 = indirect but recognizable; <0.5 = do NOT mark as
   mentioned.
7. NO HALLUCINATION: Never invent quotes. If you cannot find a verbatim
   quote in the transcript, set mentioned=false.
8. NEGATION IS STILL MENTION: A negated discussion of the concept
   (e.g. "we do NOT offer discounts") still counts as mentioned — the topic
   was discussed. Downstream systems handle positive/negative framing.
9. PARTIAL OVERLAP: A keyword like "苹果手机" is NOT mentioned by "苹果"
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
