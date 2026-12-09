from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import httpx

Buttons = Optional[List[List[Tuple[str, str]]]]  # rows of (label, callback_data)


class TelegramError(Exception):
    def __init__(self, description: str, code: Optional[int] = None) -> None:
        super().__init__(description)
        self.code = code


def _markup(buttons: Buttons) -> Optional[Dict[str, Any]]:
    if not buttons:
        return None
    return {"inline_keyboard": [[{"text": t, "callback_data": d} for t, d in row] for row in buttons]}


class Telegram:
    """Thin Bot API client. Never log self._base: it contains the token."""

    def __init__(self, token: str, client: httpx.AsyncClient) -> None:
        self._base = f"https://api.telegram.org/bot{token}"
        self._client = client

    async def call(self, method: str, params: Optional[Dict[str, Any]] = None, http_timeout: float = 20.0) -> Any:
        payload = {k: v for k, v in (params or {}).items() if v is not None}
        resp = await self._client.post(f"{self._base}/{method}", json=payload, timeout=http_timeout)
        try:
            data = resp.json()
        except ValueError:
            raise TelegramError(f"HTTP {resp.status_code}", resp.status_code) from None
        if not data.get("ok"):
            raise TelegramError(str(data.get("description", "unknown error")), data.get("error_code"))
        return data["result"]

    async def get_updates(self, offset: int, wait: int = 50) -> List[Dict[str, Any]]:
        return await self.call(
            "getUpdates",
            {"offset": offset, "timeout": wait, "allowed_updates": ["message", "callback_query"]},
            http_timeout=wait + 10,
        )

    async def send(self, chat_id: int, text: str, buttons: Buttons = None) -> Dict[str, Any]:
        return await self.call(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": text,
                "parse_mode": "HTML",
                "link_preview_options": {"is_disabled": True},
                "reply_markup": _markup(buttons),
            },
        )

    async def edit(self, chat_id: int, message_id: int, text: str, buttons: Buttons = None) -> None:
        try:
            await self.call(
                "editMessageText",
                {
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "link_preview_options": {"is_disabled": True},
                    "reply_markup": _markup(buttons),
                },
            )
        except TelegramError as e:
            if "not modified" not in str(e):
                raise

    async def answer_callback(self, callback_id: str, text: Optional[str] = None) -> None:
        await self.call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})

    async def typing(self, chat_id: int) -> None:
        await self.call("sendChatAction", {"chat_id": chat_id, "action": "typing"})
