"""Voice messages: Telegram → Whisper (fake server) → normal capture flow."""
import asyncio
import json
from datetime import datetime

import httpx
import pytest

from inbox.bot import VOICE_FAILED
from inbox.telegram import Telegram, TelegramError
from inbox.whisper import NoSpeech, Whisper, WhisperUnavailable

from test_bot import KST, make_bot

OGG = b"OggS\x00fake-opus"


def voice_update(file_id="v1", duration=4, size=len(OGG)):
    return {"update_id": 1, "message": {"chat": {"id": 42}, "voice": {
        "file_id": file_id, "duration": duration, "mime_type": "audio/ogg", "file_size": size}}}


class FakeWhisper:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def transcribe(self, audio):
        self.calls.append(audio)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def voice_bot(tmp_path, result):
    bot, tg, clock = make_bot(tmp_path)
    bot.whisper = FakeWhisper(result)
    tg.files["v1"] = OGG
    return bot, tg


# --------------------------------------------------------------- bot flow


def test_voice_becomes_a_reminder_and_shows_the_transcript(tmp_path):
    bot, tg = voice_bot(tmp_path, "내일 오후 세 시에 치과")
    asyncio.run(bot.handle_update(voice_update()))
    assert bot.whisper.calls == [OGG]
    (row,) = bot.db.upcoming_reminders()
    assert row["body"] == "치과"
    assert bot.local(row["due_at"]) == datetime(2026, 12, 10, 15, 0, tzinfo=KST)
    text = tg.sent[-1][1]
    assert "⏰ 내일 15:00" in text and "🎤 받아쓴 내용: 내일 오후 세 시에 치과" in text


def test_voice_memo_and_link(tmp_path):
    bot, tg = voice_bot(tmp_path, "우유랑 계란 사기")
    asyncio.run(bot.handle_update(voice_update()))
    assert bot.db.recent("memo")[0]["body"] == "우유랑 계란 사기"
    assert "📝 메모" in tg.sent[-1][1] and "🎤 받아쓴 내용: 우유랑 계란 사기" in tg.sent[-1][1]


def test_transcript_is_escaped(tmp_path):
    bot, tg = voice_bot(tmp_path, "<b>메모</b>")
    asyncio.run(bot.handle_update(voice_update()))
    assert "🎤 받아쓴 내용: &lt;b&gt;메모&lt;/b&gt;" in tg.sent[-1][1]


def test_whisper_not_configured(tmp_path):
    bot, tg, _ = make_bot(tmp_path)
    asyncio.run(bot.handle_update(voice_update()))
    assert "음성 인식이 설정되지 않았어요" in tg.sent[-1][1]
    assert tg.downloads == []


def test_whisper_down(tmp_path):
    bot, tg = voice_bot(tmp_path, WhisperUnavailable("ConnectError"))
    asyncio.run(bot.handle_update(voice_update()))
    assert tg.sent[-1][1] == VOICE_FAILED
    assert bot.db.recent("memo") == []


def test_no_speech(tmp_path):
    bot, tg = voice_bot(tmp_path, NoSpeech())
    asyncio.run(bot.handle_update(voice_update()))
    assert "인식된 말이 없어요" in tg.sent[-1][1]


def test_too_long_is_rejected_before_download(tmp_path):
    bot, tg = voice_bot(tmp_path, "x")
    asyncio.run(bot.handle_update(voice_update(duration=601)))
    assert "너무 길어요" in tg.sent[-1][1] and tg.downloads == []


def test_download_failure(tmp_path):
    bot, tg = voice_bot(tmp_path, "x")
    tg.files["v1"] = TelegramError("download HTTP 500", 500)
    asyncio.run(bot.handle_update(voice_update()))
    assert tg.sent[-1][1] == VOICE_FAILED and bot.whisper.calls == []


# --------------------------------------------------- Whisper client (fake server)


def ok_body(text="내일 오후 세 시에 치과", probs=(0.01,)):
    return {"text": text, "language": "ko", "duration": 3.8, "processing_ms": 2140,
            "segments": [{"id": i, "start": 0.0, "end": 3.6, "text": text, "avg_logprob": -0.21, "no_speech_prob": p}
                         for i, p in enumerate(probs)]}


def run_whisper(responses, prompt="", lock=None, **kw):
    """responses: list of (status, json) or Exception, consumed per request."""
    seen = []
    queue = list(responses)

    def handler(request):
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, json=body)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            w = Whisper("http://172.17.0.1:8178/", client, lock=lock, prompt=prompt, retry_delay=0, **kw)
            return await w.transcribe(OGG)

    return go, seen


def test_request_format():
    go, seen = run_whisper([(200, ok_body())], prompt="치과, 분리수거")
    assert asyncio.run(go()) == "내일 오후 세 시에 치과"
    (req,) = seen
    assert req.method == "POST" and str(req.url) == "http://172.17.0.1:8178/v1/audio/transcriptions"
    body = req.read().decode("utf-8", "replace")
    assert req.headers["content-type"].startswith("multipart/form-data")
    assert 'name="language"\r\n\r\nko' in body
    assert 'name="response_format"\r\n\r\nverbose_json' in body
    assert 'name="prompt"\r\n\r\n치과, 분리수거' in body
    assert 'name="file"; filename="voice.ogg"' in body and "Content-Type: audio/ogg" in body


def test_429_is_retried_once():
    busy = (429, {"error": {"message": "queue full", "type": "busy", "code": "queue_full"}})
    go, seen = run_whisper([busy, (200, ok_body())])
    assert asyncio.run(go()) == "내일 오후 세 시에 치과" and len(seen) == 2

    go, seen = run_whisper([busy, busy])
    with pytest.raises(WhisperUnavailable, match="429 queue_full"):
        asyncio.run(go())
    assert len(seen) == 2


@pytest.mark.parametrize("status", [400, 413, 500])
def test_error_statuses(status):
    go, _ = run_whisper([(status, {"error": {"message": "x", "type": "t", "code": "c"}})])
    with pytest.raises(WhisperUnavailable, match=str(status)):
        asyncio.run(go())


def test_server_down():
    go, _ = run_whisper([httpx.ConnectError("refused")])
    with pytest.raises(WhisperUnavailable, match="ConnectError"):
        asyncio.run(go())


def test_no_speech_rules():
    go, _ = run_whisper([(200, ok_body(text="  "))])
    with pytest.raises(NoSpeech):
        asyncio.run(go())
    go, _ = run_whisper([(200, ok_body(probs=(0.9, 0.85)))])
    with pytest.raises(NoSpeech):
        asyncio.run(go())
    go, _ = run_whisper([(200, ok_body(probs=(0.9, 0.5)))])
    assert asyncio.run(go())  # one segment with speech is enough


def test_waits_for_the_shared_cpu_lock():
    order = []

    async def scenario():
        lock = asyncio.Lock()

        def handler(request):
            order.append("whisper")
            return httpx.Response(200, json=ok_body())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            w = Whisper("http://w", client, lock=lock)
            async with lock:  # an Ollama job is running
                task = asyncio.ensure_future(w.transcribe(OGG))
                await asyncio.sleep(0.05)
                order.append("ollama done")
            await task

    asyncio.run(scenario())
    assert order == ["ollama done", "whisper"]


# ------------------------------------------------- Telegram download (fake API)


def test_download_file_and_no_token_in_errors():
    token = "123456:SECRET"
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if request.url.path.endswith("/getFile"):
            assert json.loads(request.content) == {"file_id": "v1"}
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/file_1.oga", "file_size": len(OGG)}})
        if "fail" in calls[0]:
            return httpx.Response(500)
        return httpx.Response(200, content=OGG)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await Telegram(token, client).download_file("v1", 1024)

    assert asyncio.run(go()) == OGG
    assert calls[1] == f"https://api.telegram.org/file/bot{token}/voice/file_1.oga"

    def failing(request):
        if request.url.path.endswith("/getFile"):
            return httpx.Response(200, json={"ok": True, "result": {"file_path": "voice/x.oga"}})
        raise httpx.ConnectError(f"cannot reach {request.url}")

    async def go_fail():
        async with httpx.AsyncClient(transport=httpx.MockTransport(failing)) as client:
            await Telegram(token, client).download_file("v1", 1024)

    with pytest.raises(TelegramError) as exc:
        asyncio.run(go_fail())
    assert "SECRET" not in str(exc.value)
