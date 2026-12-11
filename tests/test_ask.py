"""Question answering: triggers, Gemini → local fallback, context, history, and unchanged capture."""
import asyncio
import json
from datetime import timedelta

import httpx

from inbox import ask
from inbox.ask import AnswerError, Gemini

from test_bot import CHAT, make_bot
from test_voice import FakeWhisper, voice_update


def text_update(text, update_id=1):
    return {"update_id": update_id, "message": {"chat": {"id": CHAT}, "text": text}}


class FakeGemini:
    def __init__(self, result=("서울은 맑아요.", [("weather.go.kr", "https://example.com/r1")])):
        self.result = result
        self.calls = []

    async def answer(self, system, history, question):
        self.calls.append((system, list(history), question))
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class FakeLocal:
    def __init__(self, reply="로컬 답이에요.", fail=False):
        self.reply = reply
        self.fail = fail
        self.calls = []

    async def chat_messages(self, messages, timeout=300.0):
        self.calls.append(messages)
        if self.fail:
            raise httpx.ConnectError("down")
        return self.reply


def ask_bot(tmp_path, gemini=None, local=None):
    bot, tg, clock = make_bot(tmp_path)
    bot.gemini = gemini
    bot.ask_llm = local
    tg.typing_calls = 0

    async def typing(chat_id):
        tg.typing_calls += 1

    tg.typing = typing
    return bot, tg, clock


# ---------------------------------------------------------------- triggers


def test_trigger_parsing():
    assert ask.text_question("? 내일 도쿄 날씨") == "내일 도쿄 날씨"
    assert ask.text_question("？도쿄 날씨") == "도쿄 날씨"
    assert ask.text_question("?") == ""
    assert ask.text_question("내일 3시 치과?") is None
    assert ask.text_question("치과 몇 시였지 ?") is None
    assert ask.voice_question("질문 서울 날씨 어때?") == "서울 날씨 어때?"
    assert ask.voice_question("질문, 서울 날씨 어때?") == "서울 날씨 어때?"
    assert ask.voice_question("질문. 환율 알려줘") == "환율 알려줘"
    assert ask.voice_question("질문") == ""
    assert ask.voice_question("질문지 출력하기") is None
    assert ask.voice_question("질문이 있어 내일 교수님께") is None
    assert ask.voice_question("내일 질문 정리하기") is None


def test_question_mark_text_is_answered_not_saved(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini())
    asyncio.run(bot.handle_update(text_update("? 서울 날씨")))
    assert bot.gemini.calls[0][2] == "서울 날씨"
    text = tg.sent[-1][1]
    assert text.startswith("서울은 맑아요.")
    assert '출처: <a href="https://example.com/r1">weather.go.kr</a>' in text
    assert ask.LOCAL_MARK not in text
    assert bot.db.recent("memo") == [] and bot.db.upcoming_reminders() == []
    (row,) = bot.db.recent_qa(CHAT)
    assert (row["question"], row["source"]) == ("서울 날씨", "gemini")
    assert json.loads(row["sources"]) == [["weather.go.kr", "https://example.com/r1"]]
    assert tg.typing_calls >= 1


def test_ask_command(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini())
    asyncio.run(bot.handle_update(text_update("/ask 서울 날씨")))
    assert bot.gemini.calls[0][2] == "서울 날씨"
    asyncio.run(bot.handle_update(text_update("/ask")))
    assert "질문 내용을 같이" in tg.sent[-1][1]
    asyncio.run(bot.handle_update(text_update("?")))
    assert "질문 내용을 같이" in tg.sent[-1][1]
    assert len(bot.gemini.calls) == 1


def test_voice_question(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini())
    bot.whisper = FakeWhisper("질문 서울 날씨 어때")
    tg.files["v1"] = b"OggS"
    asyncio.run(bot.handle_update(voice_update()))
    assert bot.gemini.calls[0][2] == "서울 날씨 어때"
    assert "🎤 받아쓴 내용: 질문 서울 날씨 어때" in tg.sent[-1][1]
    assert bot.db.recent("memo") == []


# ------------------------------------------------- existing flow unchanged


def test_non_questions_keep_the_old_classification(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini())
    asyncio.run(bot.handle_update(text_update("내일 3시 치과?")))
    asyncio.run(bot.handle_update(text_update("우유 사야 하나?", 2)))
    asyncio.run(bot.handle_update(text_update("https://example.com 읽어볼 것?", 3)))
    assert len(bot.db.upcoming_reminders()) == 1
    assert bot.db.recent("memo")[0]["body"] == "우유 사야 하나?"
    assert bot.db.count("link") == 1
    assert bot.gemini.calls == []
    assert bot.db.recent_qa(CHAT) == []


def test_voice_without_the_keyword_is_captured(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini())
    bot.whisper = FakeWhisper("질문지 출력하기")
    tg.files["v1"] = b"OggS"
    asyncio.run(bot.handle_update(voice_update()))
    assert bot.db.recent("memo")[0]["body"] == "질문지 출력하기"
    assert bot.gemini.calls == []


def test_api_capture_path_does_not_answer(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini())
    asyncio.run(bot.capture("? 이건 메모"))
    assert bot.db.recent("memo")[0]["body"] == "? 이건 메모"
    assert bot.gemini.calls == []


# --------------------------------------------------------------- fallback


def test_gemini_failure_falls_back_to_local_with_mark(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini(AnswerError("gemini HTTP 429")), local=FakeLocal())
    asyncio.run(bot.handle_update(text_update("? 서울 날씨")))
    text = tg.sent[-1][1]
    assert text.startswith("로컬 답이에요.") and text.rstrip().endswith(f"<i>{ask.LOCAL_MARK}</i>")
    assert "출처" not in text
    msgs = bot.ask_llm.calls[0]
    assert msgs[0]["role"] == "system" and "검색을 할 수 없다" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "서울 날씨"}
    assert bot.db.recent_qa(CHAT)[0]["source"] == "local"


def test_no_gemini_key_uses_local(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=None, local=FakeLocal())
    asyncio.run(bot.handle_update(text_update("? 안녕")))
    assert ask.LOCAL_MARK in tg.sent[-1][1]


def test_both_fail(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini(AnswerError("x")), local=FakeLocal(fail=True))
    asyncio.run(bot.handle_update(text_update("? 안녕")))
    assert "답변을 못 했어요" in tg.sent[-1][1]
    assert bot.db.recent_qa(CHAT) == []


def test_not_configured(tmp_path):
    bot, tg, _ = ask_bot(tmp_path)
    asyncio.run(bot.handle_update(text_update("? 안녕")))
    assert "설정되지 않았어요" in tg.sent[-1][1]


# ---------------------------------------------------------------- context


def test_follow_up_within_10_minutes_carries_previous_turns(tmp_path):
    bot, tg, clock = ask_bot(tmp_path, gemini=FakeGemini(("답", [])))
    for i, q in enumerate(["q1", "q2", "q3", "q4"]):
        asyncio.run(bot.ask(q))
        clock.now += timedelta(minutes=4)
    calls = bot.gemini.calls
    assert calls[0][1] == []
    assert calls[1][1] == [("q1", "답")]
    assert calls[3][1] == [("q1", "답"), ("q2", "답"), ("q3", "답")]  # at most 3 turns
    clock.now += timedelta(minutes=7)  # 11 min after q4
    asyncio.run(bot.ask("new"))
    assert calls[4][1] == []


def test_context_chain_breaks_at_a_long_gap(tmp_path):
    bot, tg, clock = ask_bot(tmp_path, gemini=FakeGemini(("답", [])))
    asyncio.run(bot.ask("old"))
    clock.now += timedelta(minutes=30)
    asyncio.run(bot.ask("a"))
    clock.now += timedelta(minutes=5)
    asyncio.run(bot.ask("b"))
    assert bot.gemini.calls[-1][1] == [("a", "답")]


# ---------------------------------------------------------------- history


def test_history_is_separate_from_memos(tmp_path):
    bot, tg, clock = ask_bot(tmp_path, gemini=FakeGemini(("첫 줄\n• 둘째", [])), local=FakeLocal())
    for i in range(12):
        asyncio.run(bot.ask(f"질문{i}"))
        clock.now += timedelta(minutes=1)
    asyncio.run(bot.handle_update(text_update("/history")))
    text = tg.sent[-1][1]
    assert text.startswith("<b>💬 최근 질문</b>")
    assert "질문11" in text and "질문2<" in text and "질문1<" not in text
    assert text.index("질문11") < text.index("질문10")
    assert "→ 첫 줄" in text and "둘째" not in text
    asyncio.run(bot.handle_update(text_update("/memos")))
    assert tg.sent[-1][1] == "메모가 없어요."
    asyncio.run(bot.handle_update(text_update("/s 질문")))
    assert "결과가 없어요" in tg.sent[-1][1]


def test_history_empty(tmp_path):
    bot, tg, _ = ask_bot(tmp_path)
    asyncio.run(bot.handle_update(text_update("/history")))
    assert "아직 질문 기록이 없어요" in tg.sent[-1][1]


# ------------------------------------------------------------- formatting


def test_clean_answer_strips_markdown_and_caps_lines():
    raw = "## 요약\n**서울**은 [기상청](https://kma.go.kr) 기준 맑음\n\n* 최고 5도\n- 최저 -3도\n```\ncode\n```\n" + "\n".join(
        f"줄{i}" for i in range(10)
    )
    out = ask.clean_answer(raw).split("\n")
    assert out[:4] == ["요약", "서울은 기상청 기준 맑음", "• 최고 5도", "• 최저 -3도"]
    assert len(out) == ask.MAX_LINES


def test_render_escapes_html():
    html = ask.render("a < b & c", [("t<x>", "https://e.com/?a=1&b=\"2\"")])
    assert html.startswith("a &lt; b &amp; c")
    assert 'href="https://e.com/?a=1&amp;b=&quot;2&quot;"' in html and ">t&lt;x&gt;</a>" in html


# ------------------------------------------------------- Gemini HTTP client


def gemini_with(handler):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Gemini("secret-key", "gemini-2.5-flash", client), client


def test_gemini_request_and_grounding():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"candidates": [{
            "content": {"parts": [{"text": "생각", "thought": True}, {"text": "답 1줄"}]},
            "groundingMetadata": {"groundingChunks": [
                {"web": {"uri": "https://vertexaisearch.cloud.google.com/a", "title": "kma.go.kr"}},
                {"web": {"uri": "https://vertexaisearch.cloud.google.com/a", "title": "dup"}},
                {"web": {"uri": "https://vertexaisearch.cloud.google.com/b", "title": "naver.com"}},
                {"web": {"uri": "https://vertexaisearch.cloud.google.com/c", "title": "third"}},
            ]},
        }]})

    g, client = gemini_with(handler)
    text, sources = asyncio.run(g.answer("sys", [("q0", "a0")], "q1"))
    assert text == "답 1줄"
    assert sources == [("kma.go.kr", "https://vertexaisearch.cloud.google.com/a"),
                       ("naver.com", "https://vertexaisearch.cloud.google.com/b")]
    assert seen["url"].endswith("/models/gemini-2.5-flash:generateContent") and "secret-key" not in seen["url"]
    assert seen["key"] == "secret-key"
    body = seen["body"]
    assert body["tools"] == [{"google_search": {}}]
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["system_instruction"]["parts"][0]["text"] == "sys"


def test_gemini_errors_raise_answer_error_without_the_key():
    for resp in (httpx.Response(429, json={"error": {"message": "quota"}}),
                 httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]}),
                 httpx.Response(200, json={}),
                 httpx.Response(500, text="oops")):
        g, _ = gemini_with(lambda request, r=resp: r)
        try:
            asyncio.run(g.answer("s", [], "q"))
        except AnswerError as e:
            assert "secret-key" not in str(e)
        else:
            raise AssertionError("expected AnswerError")

    def boom(request):
        raise httpx.ReadTimeout("slow")

    g, _ = gemini_with(boom)
    try:
        asyncio.run(g.answer("s", [], "q"))
    except AnswerError as e:
        assert "ReadTimeout" in str(e)


def test_pick_flash_model():
    def m(name, methods=("generateContent",)):
        return {"name": f"models/{name}", "supportedGenerationMethods": list(methods)}

    models = [m("gemini-2.0-flash"), m("gemini-3.5-flash"), m("gemini-3.8-flash-preview"),
              m("gemini-3.5-flash-lite"), m("gemini-3.8-flash-image"), m("gemini-3.5-flash-tts"),
              m("gemini-3.5-pro"), m("text-embedding-004", ("embedContent",))]
    assert ask.pick_flash_model(models) == "gemini-3.5-flash"  # stable beats a newer preview
    assert ask.pick_flash_model(models + [m("gemini-flash-latest")]) == "gemini-flash-latest"
    assert ask.pick_flash_model([m("gemini-3.8-flash-preview"), m("gemini-3.5-flash-preview")]) == "gemini-3.8-flash-preview"
    assert ask.pick_flash_model([m("gemini-3.5-pro")]) is None


def test_gemini_404_switches_model_once():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        assert request.headers.get("x-goog-api-key") == "secret-key" and "secret-key" not in str(request.url)
        if request.method == "GET":
            return httpx.Response(200, json={"models": [
                {"name": "models/gemini-3.5-flash", "supportedGenerationMethods": ["generateContent"]}]})
        if request.url.path.endswith("/gemini-2.5-flash:generateContent"):
            return httpx.Response(404, json={"error": {"status": "NOT_FOUND"}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    g, _ = gemini_with(handler)
    assert asyncio.run(g.answer("s", [], "q"))[0] == "ok"
    assert g.model == "gemini-3.5-flash"
    assert [c[0] for c in calls] == ["POST", "GET", "POST"]
    asyncio.run(g.answer("s", [], "q2"))
    assert [c[0] for c in calls][3:] == ["POST"]  # no more lookups


def test_gemini_404_without_replacement_raises():
    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    g, _ = gemini_with(handler)
    try:
        asyncio.run(g.answer("s", [], "q"))
    except AnswerError as e:
        assert "404" in str(e)
    else:
        raise AssertionError("expected AnswerError")


def test_gemini_error_message_is_logged_detail():
    body = {"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for metric: generate_content_free_tier_requests, limit: 0"}}
    g, _ = gemini_with(lambda request: httpx.Response(429, json=body))
    try:
        asyncio.run(g.answer("s", [], "q"))
    except AnswerError as e:
        assert "429" in str(e) and "RESOURCE_EXHAUSTED" in str(e) and "limit: 0" in str(e) and "gemini-2.5-flash" in str(e)
