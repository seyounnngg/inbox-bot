from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import time
from typing import Optional, Tuple
from zoneinfo import ZoneInfo


def load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader for local runs. Real environment variables win."""
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _parse_time(raw: str) -> time:
    h, m = raw.strip().split(":")
    return time(int(h), int(m))


def _csv(raw: str) -> Tuple[str, ...]:
    return tuple(x.strip() for x in raw.split(",") if x.strip())


TRACKER_CLOUD_URL = "https://apis.tracker.delivery/graphql"


@dataclass(frozen=True)
class Settings:
    bot_token: str
    allowed_chat_id: Optional[int]
    tz: ZoneInfo
    data_dir: str
    default_time: time
    briefing_time: Optional[time]
    ollama_url: str
    ollama_model: str
    web_user: str
    web_password: str
    api_token: str
    whisper_url: str = ""
    whisper_prompt: str = ""
    tracker_url: str = ""          # tracker.delivery GraphQL (or a self-hosted delivery-tracker)
    tracker_client_id: str = ""
    tracker_client_secret: str = ""
    gemini_api_keys: Tuple[str, ...] = ()  # GEMINI_API_KEY, GEMINI_API_KEY_2…_9; empty → local model only
    gemini_models: Tuple[str, ...] = ("gemini-3.8-flash", "gemini-3.5-flash-lite")
    ask_local_model: str = "qwen3.5:9b"  # fallback on OLLAMA_URL when Gemini fails or hits its quota

    @property
    def tracker_enabled(self) -> bool:
        """Cloud needs a key; a self-hosted TRACKER_URL may not."""
        if not self.tracker_url:
            return False
        return bool(self.tracker_client_id and self.tracker_client_secret) or self.tracker_url != TRACKER_CLOUD_URL

    @property
    def llm_enabled(self) -> bool:
        return bool(self.ollama_url and self.ollama_model)

    @property
    def db_path(self) -> str:
        return os.path.join(self.data_dir, "inbox.db")

    @property
    def status_path(self) -> str:
        return os.path.join(self.data_dir, "status.json")  # written by F1's root timer

    @property
    def metrics_path(self) -> str:
        return os.path.join(self.data_dir, "metrics.json")  # written by F1's inbox-metrics.timer


def load_settings() -> Settings:
    env = os.getenv
    chat = env("ALLOWED_CHAT_ID", "").strip()
    briefing = env("BRIEFING_TIME", "08:00").strip()
    return Settings(
        bot_token=env("TELEGRAM_BOT_TOKEN", "").strip(),
        allowed_chat_id=int(chat) if chat else None,
        tz=ZoneInfo(env("TIMEZONE", "Asia/Seoul")),
        data_dir=env("DATA_DIR", "/app/data"),
        default_time=_parse_time(env("DEFAULT_REMINDER_TIME", "09:00")),
        briefing_time=_parse_time(briefing) if briefing else None,
        ollama_url=env("OLLAMA_URL", "").strip().rstrip("/"),
        ollama_model=env("OLLAMA_MODEL", "").strip(),
        web_user=env("WEB_USER", "admin"),
        web_password=env("WEB_PASSWORD", ""),
        api_token=env("API_TOKEN", "").strip(),
        whisper_url=env("WHISPER_URL", "").strip().rstrip("/"),
        whisper_prompt=env("WHISPER_PROMPT", "").strip(),
        tracker_url=(env("TRACKER_URL", "").strip() or TRACKER_CLOUD_URL),
        tracker_client_id=env("TRACKER_CLIENT_ID", "").strip(),
        tracker_client_secret=env("TRACKER_CLIENT_SECRET", "").strip(),
        gemini_api_keys=tuple(
            k for k in (env(n, "").strip() for n in ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 10)]) if k
        ),
        gemini_models=_csv(env("GEMINI_MODELS", "") or env("GEMINI_MODEL", "")) or ("gemini-3.8-flash", "gemini-3.5-flash-lite"),
        ask_local_model=env("ASK_LOCAL_MODEL", "").strip() or "qwen3.5:9b",
    )
