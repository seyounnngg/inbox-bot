from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import AsyncIterator, Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from . import web
from .ask import Gemini
from .bot import InboxBot
from .config import load_dotenv, load_settings
from .db import DB
from .llm import LLM
from .telegram import Telegram
from .parcels import Tracker
from .whisper import Whisper

log = logging.getLogger("inbox")

MIN_API_TOKEN_LENGTH = 32  # e.g. `openssl rand -hex 32`


def _same(a: str, b: str) -> bool:
    return compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def create_app() -> FastAPI:
    load_dotenv()
    settings = load_settings()
    api_enabled = len(settings.api_token) >= MIN_API_TOKEN_LENGTH
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its INFO lines include the bot token in the URL

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        client = httpx.AsyncClient()
        db = DB(settings.db_path)
        tg = Telegram(settings.bot_token, client) if settings.bot_token else None
        cpu = asyncio.Lock()  # Ollama and Whisper share F1's CPU: run one job at a time
        llm = LLM(settings.ollama_url, settings.ollama_model, client, lock=cpu) if settings.llm_enabled else None
        whisper = Whisper(settings.whisper_url, client, lock=cpu, prompt=settings.whisper_prompt) if settings.whisper_url else None
        tracker = (
            Tracker(settings.tracker_url, client, settings.tracker_client_id, settings.tracker_client_secret)
            if settings.tracker_enabled else None
        )
        gemini = Gemini(settings.gemini_api_keys, settings.gemini_models, client) if settings.gemini_api_keys else None
        ask_llm = LLM(settings.ollama_url, settings.ask_local_model, client, lock=cpu) if settings.ollama_url else None
        bot = InboxBot(settings, db, tg, llm, client, whisper=whisper, tracker=tracker, gemini=gemini, ask_llm=ask_llm)
        app.state.bot = bot

        tasks = bot.start() if tg else []
        if tg is None:
            log.warning("TELEGRAM_BOT_TOKEN 이 없어 봇을 켜지 않았습니다 (웹/헬스체크만 동작)")
        elif settings.allowed_chat_id is None:
            log.warning("ALLOWED_CHAT_ID 가 없습니다. 봇에게 아무 메시지나 보내면 채팅 ID를 알려줍니다")
        if settings.api_token and not api_enabled:
            log.warning("API_TOKEN 이 %d자보다 짧아 /api/capture 를 껐습니다 (openssl rand -hex 32)", MIN_API_TOKEN_LENGTH)
        log.info(
            "inbox started (instance=%s, tz=%s, llm=%s, whisper=%s, tracker=%s, ask=%s, api=%s, db=%s)",
            bot.instance_id[:8], settings.tz.key, "on" if llm else "off", "on" if whisper else "off",
            "on" if tracker else "off",
            "+".join(x for x, on in (("gemini", gemini), ("local", ask_llm)) if on) or "off",
            "on" if api_enabled else "off", settings.db_path,
        )
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await client.aclose()

    app = FastAPI(title="inbox", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    basic = HTTPBasic(auto_error=False)

    @app.get("/healthz")
    async def healthz(request: Request) -> JSONResponse:
        bot: InboxBot = request.app.state.bot
        return JSONResponse(
            {
                "status": "ok",
                "bot": bot.tg is not None,
                "chat_configured": settings.allowed_chat_id is not None,
                "llm": bot.llm is not None,
                "whisper": bot.whisper is not None,
                "ask": {"gemini_keys": bot.gemini.key_count if bot.gemini else 0, "local": bot.ask_llm is not None},
                "status_file": os.path.exists(settings.status_path),
                "leader": bot.is_leader,
                "instance": bot.instance_id[:8],
                "last_poll_ok": bot.last_poll_ok.isoformat() if bot.last_poll_ok else None,
            }
        )

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request, creds: Optional[HTTPBasicCredentials] = Depends(basic)) -> HTMLResponse:
        if not settings.web_password:
            return HTMLResponse("웹 화면이 꺼져 있습니다. WEB_PASSWORD 를 설정하세요.", status_code=404)
        if creds is None or not (_same(creds.username, settings.web_user) and _same(creds.password, settings.web_password)):
            raise HTTPException(status_code=401, headers={"WWW-Authenticate": 'Basic realm="inbox"'})
        return HTMLResponse(web.render(request.app.state.bot))

    @app.post("/api/capture")
    async def capture(request: Request) -> JSONResponse:
        """For iOS Shortcuts / Siri: POST {"text": "..."} with 'Authorization: Bearer <API_TOKEN>'.
        Off (404) unless API_TOKEN is set and at least MIN_API_TOKEN_LENGTH characters long."""
        if not api_enabled:
            raise HTTPException(status_code=404)
        if not _same(request.headers.get("authorization", ""), f"Bearer {settings.api_token}"):
            raise HTTPException(status_code=401)
        try:
            payload = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="JSON body required") from None
        text = str(payload.get("text", "")).strip() if isinstance(payload, dict) else ""
        if not text:
            raise HTTPException(status_code=400, detail="text is empty")
        bot: InboxBot = request.app.state.bot
        if bot.tg is None or settings.allowed_chat_id is None:
            raise HTTPException(status_code=503, detail="bot is not configured")
        return JSONResponse({"reply": await bot.capture(text)})

    return app
