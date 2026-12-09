"""Async Gemini JSON client with token accounting, RPM pacing, and 429 retry handling."""

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors, types

from app.config import settings

_RETRY_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"(\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_retry_delay_seconds(exc: errors.APIError) -> float | None:
    """Extract server-suggested cooldown seconds from a Gemini APIError."""
    if exc.message:
        match = _RETRY_IN_RE.search(exc.message)
        if match:
            return float(match.group(1))
    details = exc.details if isinstance(exc.details, dict) else {}
    error_obj = details.get("error", details) if isinstance(details, dict) else {}
    for item in error_obj.get("details", []) or []:
        if isinstance(item, dict) and "retryDelay" in item:
            match = _RETRY_DELAY_RE.search(str(item["retryDelay"]))
            if match:
                return float(match.group(1))
    return None


@dataclass
class LLMResult:
    """Parsed JSON output and token counts returned from a single LLM call."""

    data: dict[str, Any]
    input_tokens: int
    output_tokens: int
    total_tokens: int


class LLMClient:
    """Wrapper around `google.genai.Client` enforcing JSON responses and RPM limits."""

    def __init__(self):
        self.client = genai.Client(
            api_key=settings.gemini_api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=settings.llm_retry_attempts,
                    initial_delay=1.0,
                    max_delay=16.0,
                    exp_base=2.0,
                    jitter=1.0,
                    http_status_codes=[408, 500, 502, 503, 504],
                )
            ),
        )
        self.model = settings.llm_model
        self.rpm_limit = settings.llm_rpm_limit
        self._rate_lock = asyncio.Lock()
        self._last_request_at: float | None = None
        self._use_thinking_config: bool = True

    async def _acquire_slot(self, extra_delay: float = 0.0) -> None:
        """Pace outgoing LLM calls to stay within the configured RPM limit."""
        min_interval = (60.0 / self.rpm_limit) if self.rpm_limit > 0 else 0.0
        if min_interval <= 0 and extra_delay <= 0:
            return
        async with self._rate_lock:
            wait_for = extra_delay
            if self._last_request_at is not None and min_interval > 0:
                elapsed = time.monotonic() - self._last_request_at
                wait_for = max(wait_for, min_interval - elapsed)
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_request_at = time.monotonic()

    def _build_config(self, system_prompt: str) -> types.GenerateContentConfig:
        """Build Gemini generation config, capping thinking tokens when supported."""
        return types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            temperature=0.1,
            thinking_config=(
                types.ThinkingConfig(thinking_budget=0)
                if self._use_thinking_config
                else None
            ),
        )

    async def _generate_once(self, system_prompt: str, user_prompt: str):
        """Execute one generate_content call, disabling thinking_config if unsupported."""
        try:
            return await self.client.aio.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=self._build_config(system_prompt),
            )
        except errors.APIError as exc:
            if exc.code == 400 and self._use_thinking_config:
                # Models without configurable thinking (e.g. gemini-3.5-flash-lite) reject thinking_budget=0.
                self._use_thinking_config = False
                return await self.client.aio.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=self._build_config(system_prompt),
                )
            raise

    async def chat_json(self, system_prompt: str, user_prompt: str) -> LLMResult:
        """Send a structured-JSON prompt to Gemini and return parsed data with token usage."""
        attempts = max(1, settings.llm_retry_attempts)
        extra_delay = 0.0
        resp = None
        for attempt in range(attempts):
            await self._acquire_slot(extra_delay=extra_delay)
            extra_delay = 0.0
            try:
                resp = await self._generate_once(system_prompt, user_prompt)
                break
            except errors.APIError as exc:
                if exc.code != 429 or attempt == attempts - 1:
                    raise
                delay = _extract_retry_delay_seconds(exc)
                fallback_delay = 60.0 / self.rpm_limit if self.rpm_limit > 0 else 15.0
                extra_delay = (delay + 1.0) if delay is not None else fallback_delay

        raw_text = (resp.text or "{}").strip()
        usage = resp.usage_metadata

        input_tokens = (usage.prompt_token_count or 0) if usage else 0
        candidates_tokens = (usage.candidates_token_count or 0) if usage else 0
        thoughts_tokens = (usage.thoughts_token_count or 0) if usage else 0
        output_tokens = candidates_tokens + thoughts_tokens
        total_tokens = (
            (usage.total_token_count or (input_tokens + output_tokens))
            if usage
            else 0
        )

        return LLMResult(
            data=json.loads(raw_text),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )


llm_client = LLMClient()