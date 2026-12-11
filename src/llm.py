"""LLM client. Default provider: Google Gemini through the google-genai SDK (free tier)."""
from __future__ import annotations

import time
from typing import Protocol

from src import config


class LLMError(RuntimeError):
    """Any failure while calling the LLM (network, quota, empty answer)."""


class LLMConfigError(LLMError):
    """The LLM is not configured (for example a missing API key)."""


class LLMClient(Protocol):
    model: str

    def generate(self, system: str, prompt: str) -> str: ...


def _is_rate_limit(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).upper()
    return code == 429 or "RESOURCE_EXHAUSTED" in text or "RATE LIMIT" in text or "429" in text


def _is_transient(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return _is_rate_limit(exc) or (isinstance(code, int) and 500 <= code < 600)


class GeminiLLM:
    """Thin wrapper: one question in, one grounded answer out. Deterministic (temperature 0)."""

    def __init__(self, api_key: str | None = None, model: str = config.GEMINI_MODEL, client=None,
                 min_interval: float = config.LLM_MIN_INTERVAL, max_retries: int = config.LLM_MAX_RETRIES,
                 max_output_tokens: int = config.LLM_MAX_OUTPUT_TOKENS, sleep=time.sleep, clock=time.monotonic):
        self.model = model
        self.min_interval = max(0.0, min_interval)
        self.max_retries = max(0, max_retries)
        self.max_output_tokens = max_output_tokens
        self._sleep, self._clock = sleep, clock
        self._last_call = None
        if client is not None:  # injected (tests)
            self._client = client
            return
        key = api_key if api_key is not None else config.GEMINI_API_KEY
        if not key:
            raise LLMConfigError("No Gemini API key found. Create a free key at https://aistudio.google.com, "
                                 "then put GEMINI_API_KEY=... in your .env file (never commit it).")
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover
            raise LLMConfigError("google-genai is not installed. Run: pip install -r requirements.txt") from exc
        self._client = genai.Client(api_key=key)

    def _throttle(self) -> None:
        if self._last_call is not None and self.min_interval:
            wait = self.min_interval - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)

    def generate(self, system: str, prompt: str) -> str:
        try:
            from google.genai import types

            cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0,
                                              max_output_tokens=self.max_output_tokens)
        except ImportError:  # injected client without the SDK (tests)
            cfg = {"system_instruction": system, "temperature": 0.0, "max_output_tokens": self.max_output_tokens}
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self._last_call = self._clock()
            try:
                resp = self._client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                text = (getattr(resp, "text", None) or "").strip()
                if not text:
                    raise LLMError("The model returned an empty answer (blocked or truncated). Try again or raise "
                                   "LLM_MAX_OUTPUT_TOKENS.")
                return text
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 - SDK raises several error types
                last_exc = exc
                if _is_transient(exc) and attempt < self.max_retries:
                    self._sleep(min(60.0, 5.0 * (2 ** attempt)))  # exponential backoff
                    continue
                break
        hint = " (rate limit / quota: wait a minute or raise LLM_MIN_INTERVAL)" if last_exc and _is_rate_limit(last_exc) else ""
        raise LLMError(f"Gemini request failed: {str(last_exc)[:300]}{hint}") from last_exc
