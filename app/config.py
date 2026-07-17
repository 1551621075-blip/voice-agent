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
