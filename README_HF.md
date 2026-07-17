---
title: Voice Keyword Analyzer
emoji: 🎙️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 5.50.0
app_file: app/main.py
pinned: false
license: mit
---

# Voice Keyword Analyzer

Analyze a voice recording (≤30 min) against a set of keywords (≤100) and get:

- **Precision Touch** — fuzzy literal match score
- **Semantic Mention** — LLM concept-level match score, with evidence quotes

Multilingual by design. Bring your own free API keys via Space Secrets:
- `GROQ_API_KEY` — for Whisper ASR
- `GEMINI_API_KEY` — for Gemini 2.5 Flash

Source: <REPO_URL>. License: MIT.
