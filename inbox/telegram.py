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
        self._file_base = f"https://api.telegram.org/file/bot{token}"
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

    async def download_file(self, file_id: str, max_bytes: int) -> bytes:
        """getFile + download. Errors carry no URL (it contains the token)."""
        info = await self.call("getFile", {"file_id": file_id})
        path = info.get("file_path")
        if not path:
            raise TelegramError("getFile returned no file_path")
        if (info.get("file_size") or 0) > max_bytes:
            raise TelegramError("file too large")
        try:
            resp = await self._client.get(f"{self._file_base}/{path}", timeout=60)
        except httpx.HTTPError as e:
            raise TelegramError(f"download failed: {type(e).__name__}") from None
        if resp.status_code != 200:
            raise TelegramError(f"download HTTP {resp.status_code}", resp.status_code)
        if len(resp.content) > max_bytes:
            raise TelegramError("file too large")
        return resp.content

    async def send_photo(self, chat_id: int, png: bytes, caption: str = "") -> Dict[str, Any]:
        """Multipart sendPhoto (HTML caption). Errors carry no URL (it contains the token)."""
        form = {"chat_id": str(chat_id), "caption": caption[:1024], "parse_mode": "HTML"}
        try:
            resp = await self._client.post(
                f"{self._base}/sendPhoto", data=form, files={"photo": ("graph.png", png, "image/png")}, timeout=60
            )
        except httpx.HTTPError as e:
            raise TelegramError(f"sendPhoto failed: {type(e).__name__}") from None
        try:
            data = resp.json()
        except ValueError:
            raise TelegramError(f"HTTP {resp.status_code}", resp.status_code) from None
        if not data.get("ok"):
            raise TelegramError(str(data.get("description", "unknown error")), data.get("error_code"))
        return data["result"]

    async def answer_callback(self, callback_id: str, text: Optional[str] = None) -> None:
        await self.call("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})

    async def typing(self, chat_id: int) -> None:
        await self.call("sendChatAction", {"chat_id": chat_id, "action": "typing"})
