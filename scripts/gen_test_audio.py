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
