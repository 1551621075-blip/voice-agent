"""Top-level analysis pipeline. Exposes `analyze` (uses real ASR + LLM)
and `analyze_with_deps` (dependency injection for tests)."""
from __future__ import annotations

import asyncio
import re
from datetime import datetime
from typing import Protocol

from app.config import Config, get_config, resolve_provider
from app.models import AnalysisReport, Keyword, ReportMeta
from app.llm.client import GeminiLLM, LLMClient, LlamaCppLLM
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
    provider = resolve_provider(cfg)
    if provider == "gemini":
        llm: LLMClient = GeminiLLM(api_key=cfg.gemini_api_key, model=cfg.llm_model)
        llm_model_name = cfg.llm_model
        concurrency = cfg.concurrency
    else:
        llm = LlamaCppLLM(repo_id=cfg.llama_repo_id, filename=cfg.llama_filename,
                          n_ctx=cfg.llama_n_ctx, n_gpu_layers=cfg.llama_n_gpu_layers)
        llm_model_name = f"llama.cpp:{cfg.llama_filename}"
        concurrency = 1  # local single-tenant

    class _RealASR:
        def transcribe(self, path, hint_lang=None):
            return asr_module.transcribe(path, hint_lang=hint_lang)

    return await analyze_with_deps(
        audio_path=audio_path, keywords_raw=keywords_raw,
        asr=_RealASR(), llm=llm,
        batch_size=cfg.batch_size, concurrency=concurrency,
        max_edit_distance=cfg.max_edit_distance,
        enable_recall=cfg.enable_recall,
        confidence_threshold=cfg.semantic_confidence_threshold,
        max_keywords=cfg.max_keywords,
        asr_model_name=(cfg.asr_model if cfg.groq_api_key else f"faster-whisper:{cfg.local_asr_model}"),
        llm_model_name=llm_model_name,
    )
