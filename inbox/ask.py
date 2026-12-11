"""Question answering: Gemini (with Google Search grounding) first, local Ollama as the fallback.

Triggers: text starting with "?", the /ask command, or a voice message whose transcript starts
with the word "질문". Everything else keeps going through the normal capture flow."""
from __future__ import annotations

import re
from datetime import datetime
from html import escape
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

log = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"  # Google's alias for the current Flash model
DEFAULT_LOCAL_MODEL = "qwen3.5:9b"
MAX_LINES = 8
MAX_SOURCES = 2
LOCAL_MARK = "(로컬 AI 답변)"

Turn = Tuple[str, str]            # (question, answer)
Source = Tuple[str, str]          # (title, uri)

_TEXT_MARKS = ("?", "？")
# "질문" as its own word: "질문 서울 날씨", "질문, …", "질문." — but not "질문지 뽑기" or "질문이 있어".
_VOICE_RE = re.compile(r"^\s*질문(?=$|[\s,.:!?·~…])[\s,.:!?·~…]*")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_BULLET_RE = re.compile(r"^(?:[*\-+•·]\s+)")
_HEADING_RE = re.compile(r"^#{1,6}\s*")
# Model names that are not plain text chat models.
_SKIP_MODEL_WORDS = ("lite", "image", "tts", "live", "audio", "embedding", "native", "computer", "exp", "robotics")


class AnswerError(Exception):
    """The model gave no usable answer (HTTP error, quota, timeout, empty or blocked reply)."""


def text_question(text: str) -> Optional[str]:
    """'? 내일 도쿄 날씨' → '내일 도쿄 날씨'. None when the text is not a question ('' when only '?')."""
    stripped = text.strip()
    if not stripped.startswith(_TEXT_MARKS):
        return None
    return stripped.lstrip("?？").strip()


def voice_question(transcript: str) -> Optional[str]:
    """'질문, 서울 날씨 어때?' → '서울 날씨 어때?'. None when the transcript does not start with the word 질문."""
    m = _VOICE_RE.match(transcript)
    if not m:
        return None
    return transcript[m.end():].strip()


def system_prompt(now: datetime, local: bool) -> str:
    base = (
        "너는 텔레그램에서 질문에 답하는 비서다. "
        f"현재 시각은 {now:%Y-%m-%d %H:%M} ({now.tzinfo})이다. "
        "질문이 어떤 언어든 한국어로 답한다. 휴대폰 화면에서 읽기 좋게 5~8줄 이내로 짧게 쓴다. "
        "결론을 첫 줄에 쓰고, 필요하면 '• '로 시작하는 짧은 줄을 덧붙인다. "
        "제목, 표, 코드 블록, 굵은 글씨 같은 마크다운은 쓰지 않는다. 링크 주소는 본문에 쓰지 않는다."
    )
    if local:
        base += (
            " 너는 인터넷 검색을 할 수 없다. 최신 정보(날씨, 뉴스, 가격, 일정 등)가 필요한 질문이면 "
            "아는 범위에서 답하고, 최신 정보는 확인이 필요하다고 한 줄로 밝힌다. 모르는 것은 지어내지 않는다."
        )
    return base


def clean_answer(text: str, max_lines: int = MAX_LINES) -> str:
    """Model markdown → plain lines for Telegram: no headings/bold/links, '• ' bullets, at most max_lines."""
    lines: List[str] = []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        line = _HEADING_RE.sub("", line)
        line = _MD_LINK_RE.sub(r"\1", line)
        line = line.replace("**", "").replace("__", "")
        if _BULLET_RE.match(line):
            line = "• " + _BULLET_RE.sub("", line)
        if line:
            lines.append(line)
    return "\n".join(lines[:max_lines])


def render(answer: str, sources: Sequence[Source] = (), local: bool = False, transcript: Optional[str] = None) -> str:
    """Telegram HTML message for an answer."""
    parts = [escape(answer)]
    if local:
        parts.append(f"<i>{LOCAL_MARK}</i>")
    if sources:
        refs = " · ".join(f'<a href="{escape(uri, quote=True)}">{escape(title)}</a>' for title, uri in sources)
        parts.append(f"출처: {refs}")
    if transcript:
        parts.append(f"🎤 받아쓴 내용: {escape(transcript)}")
    return "\n\n".join(parts)


def pick_flash_model(models: Sequence[Dict[str, Any]]) -> Optional[str]:
    """From a ListModels response, the newest Flash text model that supports generateContent.
    Prefers the 'gemini-flash-latest' alias, then stable over preview, then the highest version."""
    names = []
    for m in models:
        name = str(m.get("name", "")).removeprefix("models/")
        if "generateContent" not in (m.get("supportedGenerationMethods") or []):
            continue
        if not name.startswith("gemini") or "flash" not in name or any(w in name for w in _SKIP_MODEL_WORDS):
            continue
        names.append(name)
    if not names:
        return None
    if "gemini-flash-latest" in names:
        return "gemini-flash-latest"

    def rank(name: str):
        version = tuple(int(x) for x in re.findall(r"\d+", name.split("-flash")[0]))
        return ("preview" not in name, version, -len(name))

    return max(names, key=rank)


class Gemini:
    """generateContent with the google_search tool. The key travels in a header, never in the URL.

    Google retires model names; on a 404 the client asks ListModels for the current Flash model once
    and keeps using it until the process restarts."""

    def __init__(self, api_key: str, model: str, client: httpx.AsyncClient, timeout: float = 40.0) -> None:
        self._key = api_key
        self.model = model
        self._client = client
        self.timeout = timeout
        self._rediscovered = False

    async def _discover(self) -> Optional[str]:
        try:
            resp = await self._client.get(
                f"{GEMINI_BASE}/models", params={"pageSize": 1000},
                headers={"x-goog-api-key": self._key}, timeout=self.timeout,
            )
            if resp.status_code != 200:
                return None
            return pick_flash_model(resp.json().get("models") or [])
        except (httpx.HTTPError, ValueError, AttributeError):
            return None

    async def answer(self, system: str, history: Sequence[Turn], question: str) -> Tuple[str, List[Source]]:
        contents: List[Dict[str, Any]] = []
        for q, a in history:
            contents.append({"role": "user", "parts": [{"text": q}]})
            contents.append({"role": "model", "parts": [{"text": a}]})
        contents.append({"role": "user", "parts": [{"text": question}]})
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"google_search": {}}],
        }
        resp = await self._generate(payload)
        if resp.status_code == 404 and not self._rediscovered:
            self._rediscovered = True
            found = await self._discover()
            if found and found != self.model:
                log.warning("gemini model %s not found; switching to %s", self.model, found)
                self.model = found
                resp = await self._generate(payload)
        if resp.status_code != 200:
            raise AnswerError(f"gemini HTTP {resp.status_code} ({self.model}): {_error_detail(resp)}")  # 429 = quota
        try:
            data = resp.json()
            cand = data["candidates"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            raise AnswerError("gemini: no candidates") from None
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")).strip()
        if not text:
            raise AnswerError(f"gemini: empty answer ({cand.get('finishReason')})")
        return text, grounding_sources(cand)

    async def _generate(self, payload: Dict[str, Any]) -> httpx.Response:
        try:
            return await self._client.post(
                f"{GEMINI_BASE}/models/{self.model}:generateContent",
                json=payload,
                headers={"x-goog-api-key": self._key},
                timeout=self.timeout,
            )
        except httpx.HTTPError as e:
            raise AnswerError(f"gemini {type(e).__name__}") from None


def _error_detail(resp: httpx.Response, limit: int = 300) -> str:
    """Google's error status + message (which quota, which model) for the log. Never contains the key."""
    try:
        err = resp.json().get("error") or {}
        detail = f"{err.get('status', '')} {err.get('message', '')}".strip()
    except (ValueError, AttributeError):
        detail = ""
    detail = " ".join(detail.split())
    return detail[:limit] or "-"


def grounding_sources(candidate: Dict[str, Any], limit: int = MAX_SOURCES) -> List[Source]:
    meta = candidate.get("groundingMetadata") or {}
    out: List[Source] = []
    seen = set()
    for chunk in meta.get("groundingChunks") or []:
        web = (chunk or {}).get("web") or {}
        uri, title = str(web.get("uri") or ""), str(web.get("title") or "").strip()
        if not uri.startswith("https://") or uri in seen:
            continue
        seen.add(uri)
        out.append((title or "링크", uri))
        if len(out) >= limit:
            break
    return out
