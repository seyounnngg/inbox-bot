from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List, Optional

import httpx

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLM:
    """Ollama /api/chat client. One request at a time: the F1 runs the model on a small box."""

    def __init__(self, url: str, model: str, client: httpx.AsyncClient, lock: Optional[asyncio.Lock] = None) -> None:
        self.url = url
        self.model = model
        self._client = client
        self._lock = lock or asyncio.Lock()  # shared with Whisper: same CPU, one job at a time

    async def _chat(self, messages: List[Dict[str, str]], fmt: Optional[Dict[str, Any]], timeout: float) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0 if fmt else 0.2},
        }
        if fmt is not None:
            payload["format"] = fmt
        async with self._lock:
            resp = await self._client.post(f"{self.url}/api/chat", json=payload, timeout=timeout)
            if resp.status_code == 400 and "think" in resp.text:
                payload.pop("think")  # older Ollama or a model without a thinking switch
                resp = await self._client.post(f"{self.url}/api/chat", json=payload, timeout=timeout)
        resp.raise_for_status()
        return _THINK_RE.sub("", resp.json()["message"]["content"]).strip()

    async def chat_json(self, system: str, user: str, schema: Dict[str, Any], timeout: float = 120.0) -> Dict[str, Any]:
        content = await self._chat([{"role": "system", "content": system}, {"role": "user", "content": user}], schema, timeout)
        return json.loads(content)

    async def chat_messages(self, messages: List[Dict[str, str]], timeout: float = 300.0) -> str:
        """Free-form chat (system/user/assistant turns)."""
        return await self._chat(messages, None, timeout)

    async def chat_text(self, system: str, user: str, timeout: float = 300.0) -> str:
        return await self._chat([{"role": "system", "content": system}, {"role": "user", "content": user}], None, timeout)
