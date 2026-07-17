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
    # vad_filter requires onnxruntime; on older macOS the prebuilt onnxruntime
    # wheels are unavailable, so we try VAD and fall back to non-VAD if the
    # onnxruntime import path is broken.
    try:
        segments_iter, info = model.transcribe(
            audio_path, language=hint_lang, vad_filter=True)
    except Exception as e:  # noqa: BLE001
        print(f"[asr] VAD unavailable ({e}); running without VAD")
        segments_iter, info = model.transcribe(
            audio_path, language=hint_lang, vad_filter=False)
    return build_transcript_from_faster_whisper(segments_iter, info)
