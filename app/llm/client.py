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


class LlamaCppLLM:
    """llama.cpp local inference via llama-cpp-python.
    Loads a GGUF model once, uses it for JSON-mode chat completion.

    Uses `response_format={"type": "json_object"}` for schema-adherent output
    without full schema-constrained decoding (llama-cpp-python supports both
    but json_object is fast and sufficient for our anchored prompts).
    """

    _cached: dict = {}  # (repo_id, filename) -> Llama instance

    def __init__(self, repo_id: str, filename: str,
                 n_ctx: int = 8192, n_gpu_layers: int = -1):
        self._repo_id = repo_id
        self._filename = filename
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers
        self.calls = 0

    def _ensure_loaded(self):
        key = (self._repo_id, self._filename)
        if key not in self._cached:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama
            path = hf_hub_download(repo_id=self._repo_id,
                                   filename=self._filename)
            self._cached[key] = Llama(
                model_path=path,
                n_ctx=self._n_ctx,
                n_gpu_layers=self._n_gpu_layers,
                verbose=False,
                chat_format="qwen",  # matches Qwen chat template
            )
        return self._cached[key]

    @staticmethod
    def _extract_json(text: str) -> dict:
        import re
        try:
            return json.loads(text)
        except Exception:
            pass
        s, e = text.find("{"), text.rfind("}")
        if s >= 0 and e > s:
            try:
                return json.loads(text[s:e + 1])
            except Exception:
                pass
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        raise ValueError(f"No parseable JSON in response: {text[:200]!r}")

    async def complete_json(self, *, system, user, schema,
                            temperature=0.0, max_retries=1) -> dict:
        llm = self._ensure_loaded()

        schema_hint = json.dumps(schema, ensure_ascii=False)
        sys_full = (system.rstrip() +
                    "\n\nYou MUST output a single JSON object conforming to this schema:\n"
                    f"{schema_hint}\n"
                    "Output ONLY the JSON. No markdown, no prose.")

        messages = [
            {"role": "system", "content": sys_full},
            {"role": "user", "content": user},
        ]

        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                resp = await asyncio.to_thread(
                    llm.create_chat_completion,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=2048,
                    response_format={"type": "json_object"},
                )
                self.calls += 1
                content = resp["choices"][0]["message"]["content"]
                return self._extract_json(content)
            except Exception as e:  # noqa: BLE001
                last_err = e
                if attempt < max_retries:
                    messages.append({"role": "user",
                                     "content": "Your previous output was not valid JSON. "
                                                "Return ONLY the JSON object."})
        raise RuntimeError(f"llama.cpp call failed after retries: {last_err}")
