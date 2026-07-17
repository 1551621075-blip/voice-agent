"""Central configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

load_dotenv()


LLMProvider = Literal["auto", "gemini", "llama"]


@dataclass
class Config:
    # API keys
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))

    # Provider selection. "auto": gemini if GEMINI_API_KEY else llama (local).
    llm_provider: LLMProvider = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto")  # type: ignore[assignment]
    )

    # Model IDs
    asr_model: str = "whisper-large-v3-turbo"
    llm_model: str = "gemini-2.5-flash"
    llama_repo_id: str = field(default_factory=lambda: os.getenv(
        "LLAMA_REPO_ID", "Qwen/Qwen2.5-3B-Instruct-GGUF"))
    llama_filename: str = field(default_factory=lambda: os.getenv(
        "LLAMA_FILENAME", "qwen2.5-3b-instruct-q4_k_m.gguf"))
    llama_n_ctx: int = field(default_factory=lambda: int(os.getenv("LLAMA_N_CTX", "8192")))
    llama_n_gpu_layers: int = field(default_factory=lambda: int(os.getenv("LLAMA_N_GPU_LAYERS", "-1")))
    local_asr_model: str = field(default_factory=lambda: os.getenv("LOCAL_ASR_MODEL", "small"))

    # Analysis knobs
    batch_size: int = 15
    concurrency: int = 5
    max_edit_distance: int = 1
    enable_recall: bool = True
    max_audio_seconds: int = 1800
    max_keywords: int = 100

    # Semantic thresholds
    semantic_confidence_threshold: float = 0.5


def get_config() -> Config:
    return Config()


def resolve_provider(cfg: Config) -> Literal["gemini", "llama"]:
    if cfg.llm_provider in ("gemini", "llama"):
        return cfg.llm_provider  # type: ignore[return-value]
    return "gemini" if cfg.gemini_api_key else "llama"
