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
    def __init__(self, result=("서울은 맑아요.", [("weather.go.kr", "https://example.com/r1")], True)):
        self.result = result
        self.calls = []

    async def answer(self, system, history, question, offline_system=None):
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
    bot, tg, clock = ask_bot(tmp_path, gemini=FakeGemini(("답", [], True)))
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
    bot, tg, clock = ask_bot(tmp_path, gemini=FakeGemini(("답", [], True)))
    asyncio.run(bot.ask("old"))
    clock.now += timedelta(minutes=30)
    asyncio.run(bot.ask("a"))
    clock.now += timedelta(minutes=5)
    asyncio.run(bot.ask("b"))
    assert bot.gemini.calls[-1][1] == [("a", "답")]


# ---------------------------------------------------------------- history


def test_history_is_separate_from_memos(tmp_path):
    bot, tg, clock = ask_bot(tmp_path, gemini=FakeGemini(("첫 줄\n• 둘째", [], True)), local=FakeLocal())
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


class Tick:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def gemini_with(handler, keys=("k1", "k2", "k3"), models=("m-big", "m-lite"), clock=None):
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return Gemini(list(keys), list(models), client, clock=clock or Tick()), client


def ok(text="답", chunks=()):
    return httpx.Response(200, json={"candidates": [{
        "content": {"parts": [{"text": "생각", "thought": True}, {"text": text}]},
        "groundingMetadata": {"groundingChunks": [{"web": {"uri": u, "title": t}} for t, u in chunks]},
    }]})


def quota():
    return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "You exceeded your current quota"}})


def attempt(request):
    body = json.loads(request.content)
    model = request.url.path.split("/models/")[1].split(":")[0]
    return model, "tools" in body, request.headers.get("x-goog-api-key")


def test_gemini_request_and_grounding():
    seen = []

    def handler(request):
        seen.append((attempt(request), json.loads(request.content), str(request.url)))
        return ok("답 1줄", [("kma.go.kr", "https://v.example/a"), ("dup", "https://v.example/a"),
                            ("naver.com", "https://v.example/b"), ("third", "https://v.example/c")])

    g, _ = gemini_with(handler)
    text, sources, searched = asyncio.run(g.answer("sys", [("q0", "a0")], "q1", offline_system="off"))
    assert (text, searched) == ("답 1줄", True)
    assert sources == [("kma.go.kr", "https://v.example/a"), ("naver.com", "https://v.example/b")]
    (who, body, url), = seen
    assert who == ("m-big", True, "k1") and "k1" not in url
    assert body["tools"] == [{"google_search": {}}]
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["system_instruction"]["parts"][0]["text"] == "sys"


def test_search_quota_on_every_key_falls_back_to_no_search():
    calls = []

    def handler(request):
        who = attempt(request)
        calls.append(who)
        if who[1]:
            return quota()
        return ok("검색 없는 답", [("x", "https://v.example/x")])

    clock = Tick()
    g, _ = gemini_with(handler, clock=clock)
    text, sources, searched = asyncio.run(g.answer("sys", [], "q", offline_system="off"))
    assert (text, sources, searched) == ("검색 없는 답", [], False)
    assert calls == [("m-big", True, "k1"), ("m-big", True, "k2"), ("m-big", True, "k3"),
                     ("m-lite", True, "k1"), ("m-lite", True, "k2"), ("m-lite", True, "k3"),
                     ("m-big", False, "k1")]
    # the 429 slots rest for an hour: the next question goes straight to the no-search call
    calls.clear()
    asyncio.run(g.answer("sys", [], "q2", offline_system="off"))
    assert calls == [("m-big", False, "k1")]
    clock.t += 3601
    calls.clear()
    asyncio.run(g.answer("sys", [], "q3"))
    assert calls[0] == ("m-big", True, "k1")


def test_offline_prompt_is_used_without_search():
    prompts = {}

    def handler(request):
        model, search, key = attempt(request)
        prompts[search] = json.loads(request.content)["system_instruction"]["parts"][0]["text"]
        return quota() if search else ok()

    g, _ = gemini_with(handler, keys=("k1",), models=("m",))
    asyncio.run(g.answer("online", [], "q", offline_system="offline"))
    assert prompts == {True: "online", False: "offline"}


def test_quota_moves_to_next_key_then_next_model():
    calls = []

    def handler(request):
        who = attempt(request)
        calls.append(who)
        model, search, key = who
        if not search:
            raise AssertionError("search should have worked")
        if model == "m-big":
            return quota()
        return ok("lite") if key == "k2" else quota()

    g, _ = gemini_with(handler)
    assert asyncio.run(g.answer("s", [], "q"))[0] == "lite"
    assert calls == [("m-big", True, "k1"), ("m-big", True, "k2"), ("m-big", True, "k3"),
                     ("m-lite", True, "k1"), ("m-lite", True, "k2")]


def test_server_error_skips_to_next_model_not_next_key():
    calls = []

    def handler(request):
        who = attempt(request)
        calls.append(who)
        if who[0] == "m-big":
            return httpx.Response(503, json={"error": {"status": "UNAVAILABLE", "message": "high demand"}})
        return ok()

    g, _ = gemini_with(handler)
    asyncio.run(g.answer("s", [], "q"))
    assert calls == [("m-big", True, "k1"), ("m-lite", True, "k1")]


def test_404_drops_the_model_and_discovers_when_all_are_gone():
    calls = []

    def handler(request):
        if request.method == "GET":
            calls.append("list")
            assert request.headers.get("x-goog-api-key") == "k1"
            return httpx.Response(200, json={"models": [
                {"name": "models/gemini-3.9-flash", "supportedGenerationMethods": ["generateContent"]}]})
        who = attempt(request)
        calls.append(who)
        if who[0] in ("m-big", "m-lite"):
            return httpx.Response(404, json={"error": {"status": "NOT_FOUND"}})
        return ok("new")

    g, _ = gemini_with(handler)
    assert asyncio.run(g.answer("s", [], "q")) == ("new", [], True)
    assert calls == [("m-big", True, "k1"), ("m-lite", True, "k1"), "list", ("gemini-3.9-flash", True, "k1")]
    calls.clear()
    asyncio.run(g.answer("s", [], "q"))
    assert calls == [("gemini-3.9-flash", True, "k1")]


def test_all_fail_raises_with_detail_and_no_key():
    g, _ = gemini_with(lambda request: quota(), keys=("secret-key",), models=("m",))
    try:
        asyncio.run(g.answer("s", [], "q"))
    except AnswerError as e:
        assert "429" in str(e) and "RESOURCE_EXHAUSTED" in str(e) and "secret-key" not in str(e)
    else:
        raise AssertionError("expected AnswerError")
    # every slot is resting now: fail fast without a request
    g._client = None  # would crash if used
    try:
        asyncio.run(g.answer("s", [], "q"))
    except AnswerError as e:
        assert "resting" in str(e)


def test_timeout_moves_on_and_budget_stops_the_chain():
    clock = Tick()
    calls = []

    def handler(request):
        calls.append(attempt(request))
        clock.t += 50
        raise httpx.ReadTimeout("slow")

    g, _ = gemini_with(handler, clock=clock)
    try:
        asyncio.run(g.answer("s", [], "q"))
    except AnswerError as e:
        assert "ReadTimeout" in str(e)
    assert calls == [("m-big", True, "k1"), ("m-lite", True, "k1")]  # 100 s > 75 s budget


def test_blank_and_duplicate_keys_are_ignored():
    g, _ = gemini_with(lambda r: ok(), keys=("k1", " ", "k1", "k2"))
    assert g.key_count == 2


def test_pick_flash_model():
    def m(name, methods=("generateContent",)):
        return {"name": f"models/{name}", "supportedGenerationMethods": list(methods)}

    models = [m("gemini-2.0-flash"), m("gemini-3.5-flash"), m("gemini-3.8-flash-preview"),
              m("gemini-3.5-flash-lite"), m("gemini-3.8-flash-image"), m("gemini-3.5-flash-tts"),
              m("gemini-3.5-pro"), m("text-embedding-004", ("embedContent",))]
    assert ask.pick_flash_model(models) == "gemini-3.5-flash"
    assert ask.pick_flash_model(models + [m("gemini-flash-latest")]) == "gemini-flash-latest"
    assert ask.pick_flash_model([m("gemini-3.5-pro")]) is None


# ------------------------------------------------------------ bot + marks


def test_no_search_answer_is_marked(tmp_path):
    bot, tg, _ = ask_bot(tmp_path, gemini=FakeGemini(("답이에요", [], False)), local=FakeLocal())
    asyncio.run(bot.handle_update(text_update("? 서울 날씨")))
    text = tg.sent[-1][1]
    assert text.startswith("답이에요") and f"<i>{ask.NO_SEARCH_MARK}</i>" in text
    assert ask.LOCAL_MARK not in text and "출처" not in text
    assert bot.db.recent_qa(CHAT)[0]["source"] == "gemini-nosearch"
    system, _, _ = bot.gemini.calls[0]
    assert "검색을 할 수 없다" not in system


def test_settings_read_numbered_keys(monkeypatch):
    from inbox.config import load_settings
    monkeypatch.setenv("GEMINI_API_KEY", "a")
    monkeypatch.setenv("GEMINI_API_KEY_2", "b")
    monkeypatch.setenv("GEMINI_API_KEY_3", " ")
    monkeypatch.setenv("GEMINI_API_KEY_4", "d")
    monkeypatch.delenv("GEMINI_MODELS", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    s = load_settings()
    assert s.gemini_api_keys == ("a", "b", "d")
    assert s.gemini_models == ("gemini-3.8-flash", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_MODELS", "x, y")
    assert load_settings().gemini_models == ("x", "y")
