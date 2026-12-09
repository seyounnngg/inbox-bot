from __future__ import annotations

import asyncio
from typing import Any, Dict, Optional

import httpx

NO_SPEECH_PROB = 0.8


class WhisperUnavailable(Exception):
    """Server down, timed out, or answered with an error."""


class NoSpeech(Exception):
    """The audio was transcribed but contained no speech."""


class Whisper:
    """Client for F1's speech server: POST /v1/audio/transcriptions (multipart, OpenAI-style subset).

    `lock` is shared with the Ollama client: both run on the same CPU, so one job at a time."""

    def __init__(
        self,
        url: str,
        client: httpx.AsyncClient,
        lock: Optional[asyncio.Lock] = None,
        prompt: str = "",
        language: str = "ko",
        timeout: float = 120.0,
        retry_delay: float = 3.0,
    ) -> None:
        self.url = url.rstrip("/")
        self._client = client
        self._lock = lock
        self.prompt = prompt
        self.language = language
        self.timeout = timeout
        self.retry_delay = retry_delay

    async def _post(self, audio: bytes, filename: str, mime: str) -> httpx.Response:
        data: Dict[str, str] = {"language": self.language, "response_format": "verbose_json"}
        if self.prompt:
            data["prompt"] = self.prompt
        try:
            if self._lock is None:
                return await self._client.post(
                    f"{self.url}/v1/audio/transcriptions", files={"file": (filename, audio, mime)}, data=data, timeout=self.timeout
                )
            async with self._lock:
                return await self._client.post(
                    f"{self.url}/v1/audio/transcriptions", files={"file": (filename, audio, mime)}, data=data, timeout=self.timeout
                )
        except httpx.HTTPError as e:
            raise WhisperUnavailable(type(e).__name__) from None

    async def transcribe(self, audio: bytes, filename: str = "voice.ogg", mime: str = "audio/ogg") -> str:
        resp = await self._post(audio, filename, mime)
        if resp.status_code == 429:  # queue full: one retry
            await asyncio.sleep(self.retry_delay)
            resp = await self._post(audio, filename, mime)
        if resp.status_code >= 400:
            raise WhisperUnavailable(f"HTTP {resp.status_code} {_error_code(resp)}".strip())
        try:
            body = resp.json()
        except ValueError:
            raise WhisperUnavailable("response is not JSON") from None
        if not isinstance(body, dict):
            raise WhisperUnavailable("unexpected response")
        text = " ".join(str(body.get("text") or "").split())
        segments = [s for s in body.get("segments") or [] if isinstance(s, dict)]
        if not text or (segments and all(_prob(s) > NO_SPEECH_PROB for s in segments)):
            raise NoSpeech()
        return text


def _prob(segment: Dict[str, Any]) -> float:
    value = segment.get("no_speech_prob")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _error_code(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error") or {}
        return str(err.get("code") or err.get("type") or "")
    except (ValueError, AttributeError):
        return ""
