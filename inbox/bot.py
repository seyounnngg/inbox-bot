from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, time, timedelta, timezone
from html import escape
from typing import Any, Callable, Dict, List, Optional

import httpx

from . import ask, dday, graph, links, parcels, server_status, timeparse
from .config import Settings
from .db import DB, Row, from_iso, utc_iso as utc
from .fmt import fmt_due, recur_label
from .ask import AnswerError, Gemini
from .llm import LLM
from .parcels import Tracker, TrackerAuthError, TrackerError
from .telegram import Buttons, Telegram, TelegramError
from .timeparse import RECUR_RE, WEEKDAYS, Parsed
from .whisper import NoSpeech, Whisper, WhisperUnavailable

log = logging.getLogger(__name__)

TICK_SECONDS = 20
LATE_AFTER = timedelta(minutes=5)
BRIEFING_WINDOW = timedelta(hours=3)

LEASE_NAME = "bot"
LEASE_BEAT_SECONDS = 10
LEASE_STALE = timedelta(seconds=60)      # a holder silent this long is presumed dead
STUCK_SENDING = timedelta(minutes=2)     # claimed reminder never finished → sender died
POLL_WAIT_SECONDS = 25
LINK_SCAN_SECONDS = 15

SERVER_STATE_KEY = "server_state"
VOICE_MAX_BYTES = 20 * 1024 * 1024        # Bot API download limit (Whisper accepts 25 MB)
VOICE_MAX_SECONDS = 600                   # Whisper limit: 10 minutes
PARCEL_CHECK_EVERY = timedelta(hours=1)
PARCEL_MAX_AGE = timedelta(days=14)
PARCEL_LOOP_SECONDS = 60
PARCEL_FAIL_ALERT = timedelta(hours=24)  # nothing but lookup failures this long → tell the user once
TRACKER_AUTH_ALERT_KEY = "tracker_auth_alert"
VOICE_FAILED = "🎤 음성 인식을 못 했어요. 글로 보내 주세요."
ASK_CONTEXT_WINDOW = timedelta(minutes=10)  # a follow-up within this gap carries the previous Q&As
ASK_CONTEXT_TURNS = 3
ASK_LOCAL_TIMEOUT = 240.0                   # 9B model on F1's CPU
TYPING_EVERY = 4.0                          # Telegram shows "typing…" for ~5 s per call
ASK_EXAMPLE = "예: <code>? 도쿄 12월 평균 기온</code> 또는 <code>/ask 도쿄 12월 평균 기온</code>"

HELP = (
    "<b>📥 인박스</b>\n"
    "그냥 보내면 알아서 분류해요.\n"
    "• <code>내일 3시 치과</code> → 리마인더\n"
    "• <code>매주 월요일 8시 분리수거</code> → 반복 알림\n"
    "• 링크 → 저장 + 요약\n"
    "• 음성 메시지 → 받아써서 위와 같이\n"
    "• 그 외 → 메모\n"
    "• <code>? 질문</code> 또는 음성 \"질문 …\" → AI 답변\n\n"
    "/today 오늘 남은 일정\n"
    "/list 예정된 알림\n"
    "/memos 최근 메모\n"
    "/links 안 읽은 링크\n"
    "/s 검색어 — 검색\n"
    "/r 내용 — 리마인더로 저장\n"
    "/m 내용 — 메모로 저장\n"
    "/server 서버 상태\n"
    "/track 송장번호 [별칭] — 택배 추적 (또는 <code>택배 1234… 키보드</code>)\n"
    "/parcels 추적 중인 택배\n"
    "/dday 다가오는 기념일 (등록: <code>12/25 크리스마스 D-day</code>, <code>매년 3/14 엄마 생일</code>)\n"
    "/graph 최근 24시간 그래프\n"
    "/ask 질문 — AI 답변 (웹 검색)\n"
    "/history 최근 질문 10개"
)

REMINDER_SCHEMA = {
    "type": "object",
    "properties": {
        "is_reminder": {"type": "boolean"},
        "datetime": {"type": "string"},
        "recurrence": {"type": "string"},
        "text": {"type": "string"},
    },
    "required": ["is_reminder", "datetime", "recurrence", "text"],
}

SUMMARY_SYSTEM = (
    "너는 웹페이지 요약기다. 주어진 글을 한국어로 3줄 이내로 요약한다. "
    "각 줄은 '• '로 시작하고, 원문이 일본어나 영어여도 한국어로 쓴다. 요약 외의 말은 하지 않는다. "
    "숫자(금액, 날짜, 시각, 수량, 비율)는 원문에 적힌 숫자를 그대로만 쓴다. "
    "계산, 환산, 반올림, 추정을 하지 않고, 원문에 없는 숫자는 쓰지 않는다. "
    "원문에 한자로 적힌 지명은 한국어 읽기 뒤에 괄호로 원문 한자를 붙인다. 예: 신주쿠(新宿), 교토(京都)."
)


class InboxBot:
    def __init__(
        self,
        settings: Settings,
        db: DB,
        tg: Optional[Telegram],
        llm: Optional[LLM],
        client: Optional[httpx.AsyncClient],
        clock: Optional[Callable[[], datetime]] = None,
        whisper: Optional[Whisper] = None,
        tracker: Optional[Tracker] = None,
        gemini: Optional[Gemini] = None,
        ask_llm: Optional[LLM] = None,
    ) -> None:
        self.s = settings
        self.db = db
        self.tg = tg
        self.llm = llm
        self.client = client
        self._clock = clock
        self.whisper = whisper
        self.tracker = tracker
        self.gemini = gemini      # question answering, first choice (Google Search grounding)
        self.ask_llm = ask_llm    # local fallback (Ollama, ASK_LOCAL_MODEL)
        # Lease identity. During a Hub redeploy two containers share the DB for ~15 s;
        # only the lease holder polls Telegram, sends reminders and summarises links.
        self.instance_id = uuid.uuid4().hex
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        self.is_leader = False
        self._wake_links: Optional[asyncio.Event] = None  # created in start(), inside the loop
        self._wake_reminders: Optional[asyncio.Event] = None
        self.last_poll_ok: Optional[datetime] = None

    # ------------------------------------------------------------ basics

    def now(self) -> datetime:
        if self._clock:
            return self._clock()
        return datetime.now(self.s.tz).replace(microsecond=0)

    def local(self, iso: str) -> datetime:
        return from_iso(iso).astimezone(self.s.tz)

    @property
    def chat(self) -> Optional[int]:
        return self.s.allowed_chat_id

    async def _send(self, text: str, buttons: Buttons = None) -> Optional[Dict[str, Any]]:
        if self.tg is None or self.chat is None:
            return None
        try:
            return await self.tg.send(self.chat, text, buttons)
        except Exception:
            log.exception("sendMessage failed")
            return None

    def start(self) -> List["asyncio.Task[None]"]:
        self._wake_links = asyncio.Event()
        self._wake_reminders = asyncio.Event()
        self.refresh_lease()
        return [
            asyncio.create_task(self._lease_loop()),
            asyncio.create_task(self._poll_loop()),
            asyncio.create_task(self._reminder_loop()),
            asyncio.create_task(self._link_worker()),
            asyncio.create_task(self._parcel_loop()),
        ]

    # ------------------------------------------------------------- lease

    def refresh_lease(self, now: Optional[datetime] = None) -> bool:
        now = now or datetime.now(timezone.utc)
        leader = self.db.try_lease(LEASE_NAME, self.instance_id, self.started_at, now, LEASE_STALE)
        if leader and not self.is_leader:
            log.info("lease acquired (instance %s)", self.instance_id[:8])
            recovered = self.db.recover_stuck_reminders(now - STUCK_SENDING)
            if recovered:
                log.info("recovered %d reminder(s) stuck in 'sending'", recovered)
            self._wake()  # pick up links left at "요약 중…" by a previous process
        elif self.is_leader and not leader:
            log.info("lease lost to a newer instance; standing by")
        self.is_leader = leader
        return leader

    async def _lease_loop(self) -> None:
        while True:
            await asyncio.sleep(LEASE_BEAT_SECONDS)
            try:
                self.refresh_lease()
            except Exception:
                log.exception("lease heartbeat failed")

    def _wake(self) -> None:
        if self._wake_links is not None:
            self._wake_links.set()

    # ----------------------------------------------------------- polling

    async def _poll_loop(self) -> None:
        assert self.tg is not None
        backoff = 1
        while True:
            if not self.is_leader:
                await asyncio.sleep(2)
                continue
            offset = int(self.db.kv_get("tg_offset") or 0)  # re-read: another instance may have advanced it
            try:
                updates = await self.tg.get_updates(offset, wait=POLL_WAIT_SECONDS)
                self.last_poll_ok = datetime.now(timezone.utc)
                backoff = 1
            except TelegramError as e:
                if e.code == 409:
                    log.info("getUpdates conflict (another instance is polling)")
                else:
                    log.warning("getUpdates failed: %s", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            except Exception as e:
                log.warning("getUpdates failed: %r", e)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)
                continue
            for update in updates:
                if not self.is_leader:
                    break  # leave the rest unconfirmed for the new holder
                try:
                    await self.handle_update(update)
                except Exception:
                    log.exception("update %s failed", update.get("update_id"))
                self.db.kv_set_max("tg_offset", update["update_id"] + 1)

    async def handle_update(self, update: Dict[str, Any]) -> None:
        if "callback_query" in update:
            await self.on_callback(update["callback_query"])
            return
        msg = update.get("message")
        if not msg:
            return
        chat_id = msg["chat"]["id"]
        if self.chat is None:
            if self.tg:
                await self.tg.send(chat_id, f"이 채팅의 ID는 <code>{chat_id}</code> 입니다.\nALLOWED_CHAT_ID 에 넣고 재배포하세요.")
            return
        if chat_id != self.chat:
            return  # strangers are ignored silently
        if msg.get("voice"):
            await self.on_voice(msg["voice"])
            return
        text = (msg.get("text") or msg.get("caption") or "").strip()
        if not text:
            await self._send("지금은 글, 링크, 음성 메시지만 받을 수 있어요.")
            return
        if text.startswith("/"):
            await self.on_command(text)
            return
        question = ask.text_question(text)
        if question is not None:
            await self.ask(question)
        else:
            await self.capture(text)

    # ----------------------------------------------------------- capture

    async def on_voice(self, voice: Dict[str, Any]) -> None:
        """Telegram voice (ogg/opus) → Whisper → the normal capture flow, one CPU job at a time."""
        if self.whisper is None or self.tg is None:
            await self._send("🎤 음성 인식이 설정되지 않았어요. 글로 보내 주세요.")
            return
        if (voice.get("duration") or 0) > VOICE_MAX_SECONDS or (voice.get("file_size") or 0) > VOICE_MAX_BYTES:
            await self._send("🎤 음성이 너무 길어요 (최대 10분). 나눠서 보내거나 글로 보내 주세요.")
            return
        try:
            await self.tg.typing(self.chat)  # type: ignore[arg-type]
        except Exception:
            pass
        try:
            audio = await self.tg.download_file(voice["file_id"], VOICE_MAX_BYTES)
        except Exception as e:
            log.warning("voice download failed: %s", type(e).__name__)  # never the URL: it holds the token
            await self._send(VOICE_FAILED)
            return
        try:
            text = await self.whisper.transcribe(audio)
        except NoSpeech:
            await self._send("🎤 인식된 말이 없어요. 다시 보내거나 글로 보내 주세요.")
            return
        except WhisperUnavailable as e:
            log.warning("whisper failed: %s", e)
            await self._send(VOICE_FAILED)
            return
        question = ask.voice_question(text)
        if question is not None:
            await self.ask(question, transcript=text)
        else:
            await self.capture(text, transcript=text)

    # ---------------------------------------------------------- questions

    async def ask(self, question: str, transcript: Optional[str] = None) -> None:
        """Answer with Gemini (+ Google Search); on any failure fall back to the local model."""
        if not question:
            await self._send("질문 내용을 같이 보내 주세요. " + ASK_EXAMPLE)
            return
        if self.gemini is None and self.ask_llm is None:
            await self._send("질문 답변이 설정되지 않았어요 (GEMINI_API_KEY 또는 OLLAMA_URL).")
            return
        assert self.chat is not None
        now = self.now()
        history = self.qa_context(now)
        await self._typing_once()  # shows at once; the loop repeats it while the answer is slow
        typing = asyncio.create_task(self._keep_typing())
        try:
            result = await self._answer(question, history, now)
        finally:
            typing.cancel()
        if result is None:
            await self._send("답변을 못 했어요. 잠시 뒤에 다시 물어봐 주세요.")
            return
        answer, sources, source = result
        self.db.add_qa(self.chat, question, answer, source, json.dumps(sources, ensure_ascii=False), self.now())
        await self._send(ask.render(
            answer, sources, local=source == "local", transcript=transcript, searched=source == "gemini",
        ))

    async def _answer(self, question: str, history: List[ask.Turn], now: datetime):
        if self.gemini is not None:
            try:
                text, sources, searched = await self.gemini.answer(
                    ask.system_prompt(now, local=False), history, question,
                    offline_system=ask.system_prompt(now, local=True),
                )
                answer = ask.clean_answer(text)
                if answer:
                    return answer, sources, "gemini" if searched else "gemini-nosearch"
            except AnswerError as e:
                log.warning("gemini failed, using the local model: %s", e)
            except Exception as e:
                log.warning("gemini failed, using the local model: %r", type(e).__name__)
        if self.ask_llm is not None:
            messages = [{"role": "system", "content": ask.system_prompt(now, local=True)}]
            for q, a in history:
                messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
            messages.append({"role": "user", "content": question})
            try:
                answer = ask.clean_answer(await self.ask_llm.chat_messages(messages, timeout=ASK_LOCAL_TIMEOUT))
            except Exception as e:
                log.warning("local answer failed: %r", e)
                return None
            if answer:
                return answer, [], "local"
        return None

    def qa_context(self, now: datetime) -> List[ask.Turn]:
        """Previous Q&As (oldest first) when this question follows them within 10 minutes each."""
        assert self.chat is not None
        turns: List[ask.Turn] = []
        later = now
        for r in self.db.recent_qa(self.chat, ASK_CONTEXT_TURNS):
            at = from_iso(r["created_at"])
            if later - at > ASK_CONTEXT_WINDOW:
                break
            turns.append((r["question"], r["answer"]))
            later = at
        return turns[::-1]

    async def _keep_typing(self) -> None:
        if self.tg is None or self.chat is None:
            return
        while True:
            await asyncio.sleep(TYPING_EVERY)
            await self._typing_once()

    async def _typing_once(self) -> None:
        if self.tg is None or self.chat is None:
            return
        try:
            await self.tg.typing(self.chat)
        except Exception:
            pass

    def qa_history(self) -> str:
        assert self.chat is not None
        rows = self.db.recent_qa(self.chat, 10)
        if not rows:
            return "아직 질문 기록이 없어요. " + ASK_EXAMPLE
        lines = ["<b>💬 최근 질문</b>"]
        for r in rows:
            d = self.local(r["created_at"])
            mark = " 🏠" if r["source"] == "local" else ""
            first = r["answer"].split("\n", 1)[0]
            lines.append(f"\n{d.month}/{d.day} {d:%H:%M}{mark} <b>{escape(_short(r['question'], 60))}</b>\n→ {escape(_short(first, 90))}")
        return "\n".join(lines)

    async def capture(self, text: str, force: Optional[str] = None, transcript: Optional[str] = None) -> str:
        """Save a message as link / reminder / memo. Returns a one-line plain-text receipt.
        `transcript` (voice input) is echoed in the confirmation so a mishearing is visible."""
        heard = f"\n🎤 받아쓴 내용: {escape(transcript)}" if transcript else ""
        if force is None:
            request = parcels.split_request(text)
            if request:
                await self.track_parcel(*request)
                return f"📦 택배 {request[0]}"
            if dday.looks_like(text):
                receipt = await self.add_dday(text, heard)
                if receipt:
                    return receipt
        urls = links.find_urls(text) if force is None else []
        if urls:
            return await self._capture_links(text, urls, heard)

        parsed: Optional[Parsed] = None
        if force != "memo":
            now = self.now()
            parsed = timeparse.parse(text, now, self.s.default_time)
            if parsed is None and self.llm and (force == "reminder" or timeparse.has_hint(text)):
                if self.tg and self.chat is not None:
                    try:
                        await self.tg.typing(self.chat)
                    except Exception:
                        pass
                parsed = await self._llm_parse(text, now)

        if parsed:
            item_id = self.db.add_reminder(parsed.body, parsed.due, parsed.recur, raw=text)
            if self._wake_reminders is not None:
                self._wake_reminders.set()  # a "30초 뒤" reminder must not wait for the next tick
            when = fmt_due(parsed.due, self.now())
            label = recur_label(parsed.recur)
            head = f"⏰ {when}" + (f" · 🔁 {label}" if label else "")
            await self._send(
                f"{escape(head)}\n{escape(parsed.body)}{heard}",
                [[("취소", f"del:{item_id}"), ("메모로 바꾸기", f"tomemo:{item_id}")]],
            )
            return f"{head} · {parsed.body}"

        if force == "reminder":
            msg = "시간을 못 알아들었어요. 예: /r 내일 15:00 치과"
            await self._send(escape(msg) + heard)
            return msg

        item_id = self.db.add_memo(text)
        note = ""
        if not self.llm and timeparse.has_hint(text):
            note = "\n<i>알림이 필요하면 /r 내일 15:00 치과 처럼 보내 주세요.</i>"
        await self._send(f"📝 메모 #{item_id}{heard}{note}", [[("취소", f"del:{item_id}")]])
        return f"📝 메모 #{item_id}"

    async def _capture_links(self, text: str, urls: List[str], heard: str = "") -> str:
        note = links.URL_RE.sub("", text).strip()
        receipts = []
        for url in urls[:5]:
            item_id = self.db.add_link(url, note, raw=text)
            pending = "\n<i>요약 중…</i>" if self.llm else ""
            msg = await self._send(f"🔗 저장 #{item_id}\n{escape(url)}{heard}{pending}", [[("삭제", f"del:{item_id}")]])
            if msg:
                self.db.set_link_message(item_id, msg["message_id"])
            receipts.append(f"🔗 링크 #{item_id}")
        self._wake()
        return " ".join(receipts)

    async def _llm_parse(self, text: str, now: datetime) -> Optional[Parsed]:
        assert self.llm is not None
        system = (
            "너는 한국어 일정 문장을 해석하는 파서다. "
            f"현재 시각은 {now:%Y-%m-%d %H:%M} ({WEEKDAYS[now.weekday()]}요일)이다. "
            "문장이 특정 시각에 알림을 받고 싶은 할 일이면 is_reminder=true, "
            "datetime은 현지 시각 YYYY-MM-DDTHH:MM 형식(시각이 없으면 09:00). "
            "반복이면 recurrence를 daily, weekdays, weekends, weekly:N(월=0…일=6), monthly:N(일자, 말일=31) 중 하나로, "
            "반복이 아니면 none. text에는 시간 표현을 뺀 할 일만 쓴다. "
            "일정이 아니면 is_reminder=false, datetime과 text는 빈 문자열, recurrence는 none. "
            "날짜와 요일은 직접 계산하지 말고 아래 표에서 찾는다.\n\n"
            f"오늘부터 60일 날짜·요일 표:\n{timeparse.date_table(now.date(), 60)}"
        )
        try:
            data = await self.llm.chat_json(system, text, REMINDER_SCHEMA)
        except Exception as e:
            log.warning("LLM reminder parse failed: %r", e)
            return None
        if not data.get("is_reminder"):
            return None
        try:
            local = datetime.fromisoformat(str(data.get("datetime", "")).strip())
        except ValueError:
            return None
        local = local.replace(tzinfo=self.s.tz) if local.tzinfo is None else local.astimezone(self.s.tz)
        body = str(data.get("text") or "").strip() or text
        recur = str(data.get("recurrence") or "none").strip()
        if RECUR_RE.match(recur):
            clock = time(local.hour, local.minute)
            return Parsed(timeparse.next_occurrence(recur, clock, now), recur, body)
        if not (now < local < now + timedelta(days=730)):
            return None
        return Parsed(local, None, body)

    # ---------------------------------------------------------- commands

    async def on_command(self, text: str) -> None:
        head, _, arg = text.partition(" ")
        cmd = head.split("@")[0].lower()
        if "_" in cmd:  # tappable form: /del_12
            cmd, _, inline_arg = cmd.partition("_")
            arg = inline_arg or arg
        arg = arg.strip()

        if cmd in ("/start", "/help"):
            await self._send(HELP)
        elif cmd == "/today":
            await self._send(self.day_summary("📅 오늘 남은 일정"))
        elif cmd == "/list":
            await self._send(self._list_reminders())
        elif cmd == "/memos":
            await self._send(self._list_memos())
        elif cmd == "/links":
            await self._send(self._list_links())
        elif cmd in ("/s", "/search"):
            await self._send(self._search(arg) if arg else "검색어를 같이 보내 주세요. 예: /s 치과")
        elif cmd == "/r":
            await (self.capture(arg, force="reminder") if arg else self._send("예: /r 내일 15:00 치과"))
        elif cmd == "/m":
            await (self.capture(arg, force="memo") if arg else self._send("예: /m 우유 사기"))
        elif cmd == "/server":
            await self._send(self.server_summary())
        elif cmd == "/ask":
            await self.ask(arg)
        elif cmd == "/history":
            await self._send(self.qa_history())
        elif cmd == "/graph":
            await self.send_graph()
        elif cmd == "/track":
            head_arg, _, alias = arg.partition(" ")
            number = parcels.normalize_number(head_arg) if head_arg else None
            if number:
                await self.track_parcel(number, alias.strip())
            else:
                await self._send("송장번호를 같이 보내 주세요. 예: /track 601234567890 키보드")
        elif cmd == "/parcels":
            text, buttons = self.parcel_list()
            await self._send(text, buttons)
        elif cmd == "/dday":
            if arg:
                if not await self.add_dday(arg, ""):
                    await self._send("날짜를 못 알아들었어요. 예: /dday 12/25 크리스마스")
            else:
                text, buttons = self.dday_list()
                await self._send(text, buttons)
        elif cmd in ("/del", "/read"):
            await self._set_status_command(cmd, arg)
        else:
            await self._send("모르는 명령이에요. /help")

    async def _set_status_command(self, cmd: str, arg: str) -> None:
        if not arg.isdigit() or self.db.get(int(arg)) is None:
            await self._send("번호를 확인해 주세요. 예: /del 12")
            return
        item_id = int(arg)
        if cmd == "/del":
            self.db.set_status(item_id, "deleted")
            await self._send(f"🗑 #{item_id} 삭제했어요.")
        else:
            self.db.set_status(item_id, "done")
            await self._send(f"✅ #{item_id} 읽음 처리했어요.")

    def _list_reminders(self) -> str:
        rows = self.db.upcoming_reminders(30)
        if not rows:
            return "예정된 알림이 없어요."
        now = self.now()
        lines = ["<b>⏰ 예정된 알림</b>"]
        for r in rows:
            label = recur_label(r["recur"])
            extra = f" 🔁{label}" if label else ""
            lines.append(f"{fmt_due(self.local(r['due_at']), now)} {escape(r['body'])}{escape(extra)}  /del_{r['id']}")
        return "\n".join(lines)

    def _list_memos(self) -> str:
        rows = self.db.recent("memo", 15)
        if not rows:
            return "메모가 없어요."
        lines = ["<b>📝 최근 메모</b>"]
        for r in rows:
            d = self.local(r["created_at"])
            lines.append(f"{d.month}/{d.day} {escape(_short(r['body'], 80))}  /del_{r['id']}")
        return "\n".join(lines)

    def _list_links(self) -> str:
        rows = self.db.recent("link", 15)
        if not rows:
            return "안 읽은 링크가 없어요."
        lines = [f"<b>🔗 안 읽은 링크 {self.db.count('link')}개</b>"]
        for r in rows:
            lines.append(f"• {escape(_short(r['title'] or r['url'], 60))}\n  {escape(r['url'])}\n  /read_{r['id']} /del_{r['id']}")
        return "\n".join(lines)

    def _search(self, q: str) -> str:
        rows = self.db.search(q, 15)
        if not rows:
            return f"‘{escape(q)}’ 결과가 없어요."
        icon = {"reminder": "⏰", "memo": "📝", "link": "🔗"}
        lines = [f"<b>🔎 {escape(q)}</b>"]
        for r in rows:
            text = r["title"] or r["body"] or r["url"] or ""
            lines.append(f"{icon[r['kind']]} #{r['id']} {escape(_short(text, 70))}")
        return "\n".join(lines)

    def day_summary(self, title: str) -> str:
        now = self.now()
        end = datetime.combine(now.date() + timedelta(days=1), time(0), tzinfo=self.s.tz)
        reminders = self.db.reminders_between(now, end)
        lines = [f"<b>{escape(title)}</b>"]
        if reminders:
            lines.append(f"\n⏰ 알림 {len(reminders)}개")
            for r in reminders:
                mark = " 🔁" if r["recur"] else ""
                lines.append(f"• {self.local(r['due_at']):%H:%M} {escape(r['body'])}{mark}")
        else:
            lines.append("\n⏰ 남은 알림 없음")
        unread = self.db.count("link")
        if unread:
            lines.append(f"\n🔗 안 읽은 링크 {unread}개")
            for r in self.db.recent("link", 3):
                lines.append(f"• {escape(_short(r['title'] or r['url'], 50))}")
        return "\n".join(lines)

    # --------------------------------------------------------- callbacks

    async def on_callback(self, cq: Dict[str, Any]) -> None:
        assert self.tg is not None
        msg = cq.get("message") or {}
        chat_id = (msg.get("chat") or {}).get("id")
        if chat_id is None or chat_id != self.chat:
            await self.tg.answer_callback(cq["id"])
            return
        message_id = msg["message_id"]
        original = escape(msg.get("text", ""))
        action, *args = str(cq.get("data", "")).split(":")
        if action in ("pcar", "pcancel", "ddel", "dyear"):
            await self.on_extra_callback(cq, action, args, chat_id, message_id, original)
            return
        item = self.db.get(int(args[0])) if args and args[0].isdigit() else None
        if item is None:
            await self.tg.answer_callback(cq["id"], "이미 없는 항목이에요")
            return
        item_id = item["id"]
        toast: Optional[str] = None

        if action == "del":
            self.db.set_status(item_id, "deleted")
            await self.tg.edit(chat_id, message_id, f"<s>{original}</s>\n🗑 취소했어요")
        elif action == "tomemo":
            self.db.to_memo(item_id)
            body = escape(item["raw"] or item["body"])
            await self.tg.edit(chat_id, message_id, f"📝 메모 #{item_id}\n{body}", [[("취소", f"del:{item_id}")]])
        elif action == "snz" and len(args) == 2 and args[1].isdigit():
            due = self.now() + timedelta(minutes=int(args[1]))
            if item["recur"]:  # keep the series; snooze a one-off copy
                self.db.add_reminder(item["body"], due, None, raw=item["raw"])
            else:
                self.db.reschedule(item_id, due)
            await self.tg.edit(chat_id, message_id, f"{original}\n💤 {fmt_due(due, self.now())}에 다시 알려줄게요")
        elif action == "stop":
            self.db.set_status(item_id, "deleted")
            await self.tg.edit(chat_id, message_id, f"{original}\n⏹ 반복을 멈췄어요")
        elif action == "read":
            self.db.set_status(item_id, "done")
            toast = "읽음 처리했어요"
            await self.tg.edit(chat_id, message_id, f"{original}\n✅ 읽음", [[("삭제", f"del:{item_id}")]])
        await self.tg.answer_callback(cq["id"], toast)

    # --------------------------------------------------------- reminders

    async def _reminder_loop(self) -> None:
        while True:
            if self.is_leader:
                try:
                    self.db.recover_stuck_reminders(datetime.now(timezone.utc) - STUCK_SENDING)
                    await self.fire_due()
                    await self.maybe_briefing()
                    await self.check_server()
                    await self.check_ddays()
                except Exception:
                    log.exception("reminder tick failed")
            await self._sleep_until_next_reminder()

    async def _sleep_until_next_reminder(self) -> None:
        """Sleep one tick, or less when a reminder is due sooner (second-level reminders)."""
        assert self._wake_reminders is not None
        self._wake_reminders.clear()  # before reading the DB, so a reminder added meanwhile still wakes us
        wait = float(TICK_SECONDS)
        try:
            nxt = self.db.next_due()
        except Exception:
            nxt = None
        if nxt is not None:
            ahead = (nxt - datetime.now(timezone.utc)).total_seconds()
            if ahead > 0:  # an overdue one that failed to send waits a full tick before retrying
                wait = min(wait, ahead + 0.2)
        try:
            await asyncio.wait_for(self._wake_reminders.wait(), timeout=wait)
        except asyncio.TimeoutError:
            pass

    async def fire_due(self) -> None:
        if self.tg is None or self.chat is None:
            return
        now = self.now()
        for r in self.db.due_reminders(now):
            if not self.db.claim_reminder(r["id"], now):
                continue  # another instance took it
            due = self.local(r["due_at"])
            text = f"⏰ {escape(r['body'])}"
            if now - due > LATE_AFTER:
                text += f"\n<i>늦은 알림 · 원래 {fmt_due(due, now)}</i>"
            snooze = [("10분 뒤", f"snz:{r['id']}:10"), ("1시간 뒤", f"snz:{r['id']}:60"), ("내일", f"snz:{r['id']}:1440")]
            buttons = [snooze, [("반복 멈추기", f"stop:{r['id']}")]] if r["recur"] else [snooze]
            try:
                await self.tg.send(self.chat, text, buttons)
            except Exception:
                log.exception("failed to deliver reminder %s; will retry", r["id"])
                self.db.release_reminder(r["id"])
                return
            if r["recur"]:
                nxt = timeparse.next_occurrence(r["recur"], due.time(), max(now, due))
                self.db.reschedule(r["id"], nxt)
            else:
                self.db.set_status(r["id"], "done")

    async def maybe_briefing(self) -> None:
        if self.s.briefing_time is None or self.chat is None:
            return
        now = self.now()
        start = datetime.combine(now.date(), self.s.briefing_time, tzinfo=self.s.tz)
        if not (start <= now < start + BRIEFING_WINDOW):
            return
        today = now.date().isoformat()
        previous = self.db.kv_claim("briefing_date", today)
        if previous is None:
            return  # already sent today
        d = now.date()
        if not await self._send(self.day_summary(f"☀️ {d.month}/{d.day}({WEEKDAYS[d.weekday()]}) 브리핑")):
            self.db.kv_set("briefing_date", previous)  # retry next tick

    # ---------------------------------------------------- parcels / ddays

    async def on_extra_callback(
        self, cq: Dict[str, Any], action: str, args: List[str], chat_id: int, message_id: int, original: str
    ) -> None:
        assert self.tg is not None
        toast: Optional[str] = None
        target = int(args[0]) if args and args[0].isdigit() else None
        if action in ("pcar", "pcancel"):
            p = self.db.get_parcel(target) if target is not None else None
            if p is None or p["status"] not in ("pending", "active"):
                await self.tg.answer_callback(cq["id"], "이미 끝난 택배예요")
                return
            if action == "pcancel":
                self.db.finish_parcel(p["id"], "cancelled")
                await self.tg.edit(chat_id, message_id, f"<s>{original}</s>\n🗑 {escape(self._parcel_name(p))} 추적을 취소했어요")
            elif len(args) == 2 and p["status"] == "pending":
                self.db.update_parcel(p["id"], carrier=args[1], status="active")
                text, buttons = await self._first_check(self.db.get_parcel(p["id"]))
                await self.tg.edit(chat_id, message_id, text, buttons)
            else:
                toast = "이미 택배사를 골랐어요"
        else:
            d = self.db.get_dday(target) if target is not None else None
            if d is None or d["status"] == "deleted":
                await self.tg.answer_callback(cq["id"], "이미 없는 기념일이에요")
                return
            if action == "ddel":
                self.db.update_dday(d["id"], status="deleted")
                await self.tg.edit(chat_id, message_id, f"<s>{original}</s>\n🗑 {escape(d['title'])} 삭제했어요")
            else:  # dyear: toggle every year / once
                today = self.now().date()
                if d["year"] is None:
                    occ = dday.next_occurrence(d["month"], d["day"], None, today)
                    self.db.update_dday(d["id"], year=occ.year if occ else today.year, status="active")
                else:
                    self.db.update_dday(d["id"], year=None, status="active")
                text, buttons = self._dday_receipt(self.db.get_dday(d["id"]))
                await self.tg.edit(chat_id, message_id, text, buttons)
        await self.tg.answer_callback(cq["id"], toast)

    # parcels

    @staticmethod
    def _parcel_name(p: Row) -> str:
        return p["alias"] or p["number"]

    def _event_line(self, code: Optional[str], desc: Optional[str], at: Optional[str]) -> str:
        when = f"{self.local(at):%m/%d %H:%M} " if at else ""
        icon = parcels.STATUS_ICON.get(code or "", "📦")
        detail = f" · {escape(desc)}" if desc else ""
        return f"{icon} {when}{escape(parcels.status_text(code))}{detail}"

    async def track_parcel(self, number: str, alias: str) -> None:
        if self.tracker is None:
            await self._send("📦 택배 조회가 설정되지 않았어요 (TRACKER_CLIENT_ID / TRACKER_CLIENT_SECRET).")
            return
        existing = self.db.find_tracked_parcel(number)
        if existing is not None:
            await self._send(f"📦 이미 추적 중이에요: {escape(self._parcel_name(existing))}", [[("추적 취소", f"pcancel:{existing['id']}")]])
            return
        carrier, alias = parcels.carrier_in(alias)
        parcel_id = self.db.add_parcel(number, alias, carrier, None, created=self.now())
        p = self.db.get_parcel(parcel_id)
        if carrier:
            text, buttons = await self._first_check(p)
            await self._send(text, buttons)
            return
        try:
            guessed = await self.tracker.guess_carriers(number)
        except TrackerError as e:
            log.info("carrier guess failed: %s", e)
            guessed = []
        options: List[tuple] = []
        for cid, name in guessed + [(c, parcels.carrier_name(c)) for c in parcels.DEFAULT_CANDIDATES]:
            if cid not in [o[0] for o in options] and len(options) < 6:
                options.append((cid, parcels.CARRIER_NAMES.get(cid, name)))
        rows = [[(name, f"pcar:{parcel_id}:{cid}") for cid, name in options[i:i + 2]] for i in range(0, len(options), 2)]
        rows.append([("취소", f"pcancel:{parcel_id}")])
        label = f" ({escape(alias)})" if alias else ""
        await self._send(f"📦 <code>{escape(number)}</code>{label}\n택배사를 골라 주세요.", rows)

    async def _first_check(self, p: Row) -> tuple:
        """Look the parcel up right after its carrier is known; hourly checks follow."""
        assert self.tracker is not None
        now = self.now()
        head = f"📦 <b>{escape(self._parcel_name(p))}</b> · {escape(parcels.carrier_name(p['carrier']))} <code>{escape(p['number'])}</code>"
        cancel = [[("추적 취소", f"pcancel:{p['id']}")]]
        try:
            event = await self.tracker.track(p["carrier"], p["number"])
        except TrackerAuthError:
            self.db.update_parcel(p["id"], next_check=utc(now + PARCEL_CHECK_EVERY))
            return head + "\n⚠️ 택배 조회 키가 맞지 않거나 만료됐어요. 1시간마다 다시 시도해요.", cancel
        except TrackerError as e:
            log.info("first parcel check failed: %s", e)
            self.db.update_parcel(p["id"], next_check=utc(now + PARCEL_CHECK_EVERY), fail_since=utc(now))
            return head + "\n아직 조회되지 않아요 (송장번호·택배사가 맞는지 확인해 주세요). 1시간마다 다시 확인할게요.", cancel
        fields: Dict[str, Any] = {"next_check": utc(now + PARCEL_CHECK_EVERY)}
        if event is None:
            self.db.update_parcel(p["id"], **fields)
            return head + "\n아직 조회되는 정보가 없어요. 1시간마다 확인해서 바뀌면 알려줄게요.", cancel
        fields.update(last_code=event.code, last_desc=event.description, last_time=utc(event.time) if event.time else None)
        self.db.update_parcel(p["id"], **fields)
        line = self._event_line(event.code, event.description, fields["last_time"])
        if event.code == parcels.DELIVERED:
            self.db.finish_parcel(p["id"], "done")
            return f"{head}\n{line}\n이미 배송이 끝났어요.", None
        return f"{head}\n{line}\n상태가 바뀌면 알려줄게요.", cancel

    def parcel_list(self) -> tuple:
        rows = self.db.tracked_parcels()
        if not rows:
            return "추적 중인 택배가 없어요.", None
        lines = [f"<b>📦 추적 중인 택배 {len(rows)}개</b>"]
        buttons = []
        for p in rows:
            name = self._parcel_name(p)
            lines.append(f"\n<b>{escape(name)}</b> · {escape(parcels.carrier_name(p['carrier']))} <code>{escape(p['number'])}</code>")
            if p["status"] == "pending":
                lines.append("택배사를 아직 안 골랐어요")
            else:
                lines.append(self._event_line(p["last_code"], p["last_desc"], p["last_time"]))
            buttons.append([(f"🗑 {_short(name, 20)} 취소", f"pcancel:{p['id']}")])
        return "\n".join(lines), buttons

    async def _parcel_loop(self) -> None:
        while True:
            await asyncio.sleep(PARCEL_LOOP_SECONDS)
            if self.is_leader and self.tracker is not None:
                try:
                    await self.check_parcels()
                except Exception:
                    log.exception("parcel check failed")

    async def check_parcels(self) -> None:
        """Hourly lookup of each tracked parcel; a message only when the status code changes.
        Ends on delivery or after 14 days. The next_check compare-and-set keeps two instances apart."""
        if self.tracker is None or self.chat is None:
            return
        now = self.now()
        for p in self.db.tracked_parcels():
            name = escape(self._parcel_name(p))
            if now - self.local(p["created_at"]) > PARCEL_MAX_AGE:
                if self.db.finish_parcel(p["id"], "expired") and p["status"] == "active":
                    last = self._event_line(p["last_code"], p["last_desc"], p["last_time"])
                    await self._send(f"📦 <b>{name}</b> 14일이 지나 추적을 끝냈어요.\n마지막: {last}")
                continue
            if p["status"] != "active":
                continue
            if p["next_check"] and from_iso(p["next_check"]) > now:
                continue
            if not self.db.claim_parcel_check(p["id"], p["next_check"], now + PARCEL_CHECK_EVERY):
                continue
            try:
                event = await self.tracker.track(p["carrier"], p["number"])
            except TrackerAuthError:
                await self._tracker_auth_alert(now)
                return
            except TrackerError as e:
                log.info("parcel %s check failed: %s", p["id"], e)
                await self._parcel_failed(p, now)
                continue
            if p["fail_since"] or p["fail_alerted"]:
                self.db.update_parcel(p["id"], fail_since=None, fail_alerted=0)
            if event is None or event.code == p["last_code"]:
                continue
            at = utc(event.time) if event.time else None
            self.db.update_parcel(p["id"], last_code=event.code, last_desc=event.description, last_time=at)
            line = self._event_line(event.code, event.description, at)
            if event.code == parcels.DELIVERED:
                self.db.finish_parcel(p["id"], "done")
                await self._send(f"📦 <b>{name}</b>\n{line}\n추적을 끝냈어요.")
            else:
                await self._send(f"📦 <b>{name}</b>\n{line}", [[("추적 취소", f"pcancel:{p['id']}")]])

    async def _parcel_failed(self, p: Row, now: datetime) -> None:
        """Count a failure streak; after PARCEL_FAIL_ALERT of nothing else, say so once."""
        if not p["fail_since"]:
            self.db.update_parcel(p["id"], fail_since=utc(now))
            return
        if p["fail_alerted"] or now - from_iso(p["fail_since"]) < PARCEL_FAIL_ALERT:
            return
        self.db.update_parcel(p["id"], fail_alerted=1)
        await self._send(
            f"📦 <b>{escape(self._parcel_name(p))}</b> 하루째 조회가 안 돼요.\n"
            "송장번호·택배사를 확인해 주세요. 맞다면 택배사 사이트나 조회 서버 문제일 수 있어요. 계속 1시간마다 확인해요.",
            [[("추적 취소", f"pcancel:{p['id']}")]],
        )

    async def _tracker_auth_alert(self, now: datetime) -> None:
        if self.db.kv_claim(TRACKER_AUTH_ALERT_KEY, now.date().isoformat()) is None:
            return  # already told today
        await self._send(
            "⚠️ 택배 조회 키가 맞지 않거나 만료됐어요.\n"
            "console.tracker.delivery 에서 Credentials를 새로 만들어 Hub 환경변수 "
            "TRACKER_CLIENT_ID / TRACKER_CLIENT_SECRET 을 바꿔 주세요. (무료 키는 21일마다 만료)"
        )

    # ddays

    async def add_dday(self, text: str, heard: str) -> Optional[str]:
        parsed = dday.parse(text, self.now())
        if parsed is None:
            return None
        dday_id = self.db.add_dday(parsed.title, parsed.month, parsed.day, parsed.year, raw=text)
        d = self.db.get_dday(dday_id)
        now = self.now()
        occ = dday.next_occurrence(d["month"], d["day"], d["year"], now.date())
        if occ is not None:  # notices whose time already passed are not sent late on registration
            for days in dday.NOTICE_DAYS:
                at = datetime.combine(occ - timedelta(days=days), dday.NOTICE_TIME, tzinfo=self.s.tz)
                if at <= now:
                    self.db.claim_dday_notice(dday_id, occ.isoformat(), days)
        text_out, buttons = self._dday_receipt(d)
        await self._send(text_out + heard, buttons)
        return f"📅 {parsed.title}"

    def _dday_when(self, d: Row) -> tuple:
        today = self.now().date()
        occ = dday.next_occurrence(d["month"], d["day"], d["year"], today)
        if occ is None:
            return None, ""
        return occ, f"{occ.month}/{occ.day}({WEEKDAYS[occ.weekday()]}) {dday.d_label((occ - today).days)}"

    def _dday_receipt(self, d: Row) -> tuple:
        _, when = self._dday_when(d)
        repeat = "🔁 매년" if d["year"] is None else "한 번만"
        toggle = ("한 번만으로 바꾸기" if d["year"] is None else "매년 반복으로 바꾸기", f"dyear:{d['id']}")
        text = f"📅 <b>{escape(d['title'])}</b> · {when} · {repeat}\n7일 전, 1일 전, 당일 09:00에 알려줄게요."
        return text, [[toggle, ("삭제", f"ddel:{d['id']}")]]

    def dday_list(self) -> tuple:
        items = []
        for d in self.db.active_ddays():
            occ, when = self._dday_when(d)
            if occ is not None:
                items.append((occ, d, when))
        if not items:
            return "등록된 기념일이 없어요. 예: <code>12/25 크리스마스 D-day</code>", None
        items.sort(key=lambda x: (x[0], x[1]["id"]))
        lines = ["<b>📅 다가오는 기념일</b>"]
        buttons = []
        for occ, d, when in items[:20]:
            mark = " 🔁" if d["year"] is None else ""
            lines.append(f"• {when} <b>{escape(d['title'])}</b>{mark}")
            buttons.append([(f"🗑 {_short(d['title'], 20)}", f"ddel:{d['id']}")])
        return "\n".join(lines), buttons

    async def check_ddays(self) -> None:
        """7 days before, 1 day before and on the day, from 09:00. Each notice is claimed in
        dday_sent first, so it goes out once even with two instances or a restart."""
        if self.tg is None or self.chat is None:
            return
        now = self.now()
        today = now.date()
        if now.time() < dday.NOTICE_TIME:
            return
        for d in self.db.active_ddays():
            occ = dday.next_occurrence(d["month"], d["day"], d["year"], today)
            if occ is None:
                self.db.update_dday(d["id"], status="done")
                continue
            days = (occ - today).days
            if days not in dday.NOTICE_DAYS:
                continue
            if not self.db.claim_dday_notice(d["id"], occ.isoformat(), days):
                continue
            title = escape(d["title"])
            date_txt = f"{occ.month}/{occ.day}({WEEKDAYS[occ.weekday()]})"
            if days == 0:
                text = f"🎉 오늘은 <b>{title}</b> (D-day)"
            elif days == 1:
                text = f"📅 내일은 <b>{title}</b> · {date_txt} D-1"
            else:
                text = f"📅 <b>{title}</b> 일주일 남았어요 · {date_txt} D-{days}"
            if not await self._send(text):
                self.db.release_dday_notice(d["id"], occ.isoformat(), days)

    # ------------------------------------------------------------ server

    def _server_state(self) -> Dict[str, Any]:
        try:
            state = json.loads(self.db.kv_get(SERVER_STATE_KEY) or "{}")
        except ValueError:
            state = {}
        return state if isinstance(state, dict) else {}

    def server_summary(self) -> str:
        now = self.now()
        status = server_status.load(self.s.status_path, now)
        problems: Dict[str, server_status.Problem] = {}
        if status.exists and not status.error:
            memory = self._server_state().get("containers") or {}
            problems, _ = server_status.evaluate(status, memory, now)
        return server_status.summary_text(status, problems, now, self.s.tz)

    async def send_graph(self) -> None:
        metrics = graph.load(self.s.metrics_path, self.now())
        if metrics.error:
            await self._send(metrics.error)
            return
        if self.tg is None or self.chat is None:
            return
        try:
            png = await asyncio.to_thread(graph.render_png, metrics.data, self.s.tz)
        except Exception:
            log.exception("graph render failed")
            await self._send("⚠️ 그래프를 그리지 못했어요.")
            return
        try:
            await self.tg.send_photo(self.chat, png, graph.caption(metrics, self.s.tz))
        except Exception as e:
            log.error("sendPhoto failed: %s", e)  # TelegramError messages carry no URL
            await self._send("⚠️ 그래프를 보내지 못했어요.")

    async def check_server(self) -> None:
        """Alert on ok→problem and problem→ok transitions only (state kept in the DB).

        A transition is alerted only once two consecutive collections (status.json files
        with different generated_at) agree on it: a Hub build briefly shows a container as
        exited for a second, and one snapshot of that must not page anyone. The collector
        problem itself is the exception: while collection is stopped there is no second
        snapshot to wait for (and it already needs generated_at to be 3 minutes old).
        /server is not debounced; it shows the latest snapshot as is."""
        if self.chat is None:
            return
        now = self.now()
        raw = self.db.kv_get(SERVER_STATE_KEY)
        state = self._server_state()
        seen = bool(state.get("seen"))
        alerted: Dict[str, str] = dict(state.get("problems") or {})       # key → label, as last alerted
        pending_prev: Dict[str, Any] = dict(state.get("pending") or {})   # key → {"bad", "gen"}: seen once
        memory: Dict[str, Any] = dict(state.get("containers") or {})

        status = server_status.load(self.s.status_path, now)
        if not status.exists and not seen:
            return  # collector not set up yet: not an outage
        if status.exists and status.transient and not status.stale:
            return  # unreadable but recent (e.g. caught mid-write): look again next tick

        gen: Optional[str] = None
        if not status.exists or status.stale or status.error:
            # Collection stopped: freeze what we knew (alerts and half-confirmed ones), add the collector problem.
            current = {k: server_status.Problem(k, label, "") for k, label in alerted.items()}
            c = server_status.collector_problem(status)
            current[c.key] = c
            pending = {k: v for k, v in pending_prev.items() if k != server_status.COLLECTOR_KEY}
        else:
            current, memory = server_status.evaluate(status, memory, now)
            assert status.generated_at is not None  # a fresh status always has one
            gen = status.generated_at.astimezone(timezone.utc).isoformat()
            pending = {}

        broken: List[server_status.Problem] = []
        recovered: List[str] = []
        new_alerted = {k: (current[k].label if k in current else label) for k, label in alerted.items()}
        for key in sorted(set(current) ^ set(alerted)):
            bad = key in current
            if gen is None:
                confirmed = key == server_status.COLLECTOR_KEY  # only the collector can change while stopped
            else:
                p = pending_prev.get(key)
                same_way = isinstance(p, dict) and p.get("bad") is bad
                confirmed = same_way and p.get("gen") != gen
                if not confirmed:
                    pending[key] = p if same_way and p.get("gen") == gen else {"bad": bad, "gen": gen}
            if not confirmed:
                continue
            if bad:
                broken.append(current[key])
                new_alerted[key] = current[key].label
            else:
                recovered.append(alerted[key])
                del new_alerted[key]

        new_state = {"seen": True, "problems": new_alerted, "pending": pending, "containers": memory}
        new_raw = json.dumps(new_state, ensure_ascii=False, sort_keys=True)
        if new_raw == (raw or ""):
            return
        if not self.db.kv_cas(SERVER_STATE_KEY, raw, new_raw):
            return  # another instance updated it first
        text = server_status.alert_text(broken, recovered)
        if text and not await self._send(text):
            self.db.kv_cas(SERVER_STATE_KEY, new_raw, raw or "{}")  # retry next tick

    # ------------------------------------------------------------- links

    async def _link_worker(self) -> None:
        """Links are queued in the DB (summary_status = 'pending'), not in memory, so a
        restart or a lease hand-over never loses one stuck at "요약 중…"."""
        assert self._wake_links is not None
        while True:
            try:
                await asyncio.wait_for(self._wake_links.wait(), timeout=LINK_SCAN_SECONDS)
            except asyncio.TimeoutError:
                pass
            self._wake_links.clear()
            if self.is_leader:
                await self.process_pending_links()

    async def process_pending_links(self) -> None:
        for row in self.db.pending_links():
            if not self.is_leader:
                return
            try:
                await self.process_link(row["id"])
            except Exception:
                log.exception("link %s failed", row["id"])
                self.db.update_link(row["id"], None, None, "failed")

    async def process_link(self, item_id: int) -> None:
        row = self.db.get(item_id)
        if row is None or row["status"] == "deleted" or row["summary_status"] != "pending":
            return
        message_id = row["tg_message_id"]
        title, text, description = "", "", ""
        if self.client is not None:
            try:
                title, text, description = await links.fetch(row["url"], self.client)
            except Exception as e:
                log.info("fetch %s failed: %r", item_id, e)
        summary: Optional[str] = None
        if not text:
            status = "failed"
        elif self.llm is None:
            status = "skipped"
        else:
            try:
                source = f"제목: {title}\n\n{text[:6000]}"
                raw = await self.llm.chat_text(SUMMARY_SYSTEM, source)
                kept = links.keep_sourced_numbers(raw, f"{source}\n{description}")
                dropped = sum(1 for x in raw.splitlines() if x.strip()) - sum(1 for x in kept.splitlines() if x.strip())
                if dropped:
                    log.info("summary %s: dropped %d line(s) with numbers not in the page", item_id, dropped)
                summary = kept[:800] or None
                status = "done"
            except Exception as e:
                log.warning("summary %s failed: %r", item_id, e)
                status = "failed"
        if description and description != title:  # the page's own one-line description, untranslated, above the summary
            summary = f"📄 {description}" + (f"\n{summary}" if summary else "")
        self.db.update_link(item_id, title or None, summary, status)

        row = self.db.get(item_id)
        if message_id and self.tg and self.chat is not None and row is not None and row["status"] != "deleted":
            await self.tg.edit(self.chat, message_id, link_text(row), [[("읽음", f"read:{item_id}"), ("삭제", f"del:{item_id}")]])


def link_text(row: Row) -> str:
    parts = [f"🔗 <b>{escape(row['title'] or '제목 없음')}</b> #{row['id']}", escape(row["url"])]
    if row["body"]:
        parts.append(f"📝 {escape(row['body'])}")
    if row["summary"]:
        parts.append("\n" + escape(row["summary"]))
    if row["summary_status"] == "failed":
        parts.append("<i>요약 실패</i>")
    return "\n".join(parts)


def _short(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
