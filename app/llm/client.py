"""Unified LLM client interface. Concrete impls: Gemini (production),
FakeLLM (unit tests).

All completions return validated JSON dicts.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Protocol


class LLMClient(Protocol):
    """Every implementation MUST expose an async `complete_json` returning
    a dict validated against the provided JSON schema."""
    calls: int

    async def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        temperature: float = 0.0,
        max_retries: int = 1,
    ) -> dict: ...


class FakeLLM:
    """In-memory scripted client for unit tests."""

    def __init__(self, scripted: list[dict]):
        self._scripted = list(scripted)
        self.calls = 0
        self.last_prompts: list[tuple[str, str]] = []

    async def complete_json(self, *, system, user, schema,
                            temperature=0.0, max_retries=1) -> dict:
        self.calls += 1
        self.last_prompts.append((system, user))
        if not self._scripted:
            return {}
        return self._scripted.pop(0)


class GeminiLLM:
    """Google Gemini via google-genai SDK, using response_schema for
    strict JSON output."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        from google import genai
        self._client = genai.Client(api_key=api_key)
        self._model = model
        self.calls = 0

    async def complete_json(self, *, system, user, schema,
                            temperature=0.0, max_retries=1) -> dict:
        from google.genai import types

        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                # google-genai's sync call in a thread keeps us async-friendly
                resp = await asyncio.to_thread(
                    self._client.models.generate_content,
                    model=self._model,
                    contents=user,
                    config=cfg,
                )
                self.calls += 1
                text = resp.text or "{}"
                return json.loads(text)
            except Exception as e:  # noqa: BLE001
                last_err = e
                await asyncio.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Gemini call failed after retries: {last_err}")
