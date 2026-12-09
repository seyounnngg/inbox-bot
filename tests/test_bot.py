import asyncio
from dataclasses import replace
from datetime import datetime, time, timedelta

from zoneinfo import ZoneInfo

from inbox.bot import InboxBot
from inbox.config import Settings
from inbox.db import DB
from inbox.links import extract, find_urls

KST = ZoneInfo("Asia/Seoul")
CHAT = 42


class FakeTelegram:
    def __init__(self):
        self.sent = []
        self.edits = []
        self._mid = 0
        self.fail_send = False
        self.files = {}  # file_id -> bytes (or an Exception to raise)
        self.downloads = []

    async def send(self, chat_id, text, buttons=None):
        if self.fail_send:
            raise RuntimeError("telegram down")
        self._mid += 1
        self.sent.append((chat_id, text, buttons))
        return {"message_id": self._mid}

    async def edit(self, chat_id, message_id, text, buttons=None):
        self.edits.append((message_id, text, buttons))

    async def answer_callback(self, callback_id, text=None):
        pass

    async def typing(self, chat_id):
        pass

    async def download_file(self, file_id, max_bytes):
        self.downloads.append(file_id)
        data = self.files[file_id]
        if isinstance(data, Exception):
            raise data
        return data


class Clock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def make_bot(tmp_path, now=datetime(2026, 12, 9, 10, 0, tzinfo=KST)):
    settings = Settings(
        bot_token="x",
        allowed_chat_id=CHAT,
        tz=KST,
        data_dir=str(tmp_path),
        default_time=time(9, 0),
        briefing_time=time(8, 0),
        ollama_url="",
        ollama_model="",
        web_user="admin",
        web_password="",
        api_token="",
    )
    clock = Clock(now)
    tg = FakeTelegram()
    bot = InboxBot(settings, DB(settings.db_path), tg, None, None, clock=clock)
    return bot, tg, clock


def run(coro):
    return asyncio.run(coro)


def msg(text, chat=CHAT):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text}}


def callback(data, text="", chat=CHAT):
    return {"update_id": 2, "callback_query": {"id": "cb", "data": data, "message": {"chat": {"id": chat}, "message_id": 7, "text": text}}}


def test_reminder_fires_and_snoozes(tmp_path):
    bot, tg, clock = make_bot(tmp_path)
    run(bot.handle_update(msg("내일 3시 치과")))
    (row,) = bot.db.upcoming_reminders()
    assert row["body"] == "치과"
    assert "내일 15:00" in tg.sent[-1][1]

    clock.now = datetime(2026, 12, 10, 15, 0, 30, tzinfo=KST)
    run(bot.fire_due())
    assert tg.sent[-1][1] == "⏰ 치과"
    assert bot.db.get(row["id"])["status"] == "done"

    run(bot.handle_update(callback(f"snz:{row['id']}:10", "⏰ 치과")))
    again = bot.db.get(row["id"])
    assert again["status"] == "active"
    assert bot.local(again["due_at"]) == clock.now.replace(microsecond=0) + timedelta(minutes=10)


def test_recurring_reschedules_and_snooze_copies(tmp_path):
    bot, tg, clock = make_bot(tmp_path)
    run(bot.capture("매일 22:00 약 먹기"))
    (row,) = bot.db.upcoming_reminders()

    clock.now = datetime(2026, 12, 9, 22, 0, 5, tzinfo=KST)
    run(bot.fire_due())
    assert bot.local(bot.db.get(row["id"])["due_at"]) == datetime(2026, 12, 10, 22, 0, tzinfo=KST)

    run(bot.handle_update(callback(f"snz:{row['id']}:10", "⏰ 약 먹기")))
    assert len(bot.db.upcoming_reminders()) == 2  # series kept + one-off snooze


def test_downtime_sends_late_notice_once(tmp_path):
    bot, tg, clock = make_bot(tmp_path)
    run(bot.capture("30분 뒤 빨래"))
    clock.now = datetime(2026, 12, 9, 13, 0, tzinfo=KST)
    run(bot.fire_due())
    run(bot.fire_due())
    fired = [t for _, t, _ in tg.sent if t.startswith("⏰ 빨래")]
    assert len(fired) == 1 and "늦은 알림" in fired[0]


def test_memo_and_convert(tmp_path):
    bot, tg, _ = make_bot(tmp_path)
    run(bot.handle_update(msg("내일의 나에게: 물 많이 마시기")))
    (row,) = bot.db.upcoming_reminders()  # rules read "내일" as a date…
    run(bot.handle_update(callback(f"tomemo:{row['id']}")))  # …the button fixes it
    memo = bot.db.get(row["id"])
    assert (memo["kind"], memo["body"], memo["due_at"]) == ("memo", "내일의 나에게: 물 많이 마시기", None)

    run(bot.handle_update(msg("우유 사기")))
    assert bot.db.recent("memo")[0]["body"] == "우유 사기"


def test_strangers_are_ignored(tmp_path):
    bot, tg, _ = make_bot(tmp_path)
    run(bot.handle_update(msg("내일 3시 치과", chat=999)))
    assert tg.sent == [] and bot.db.upcoming_reminders() == []


def test_unconfigured_chat_gets_its_id(tmp_path):
    bot, tg, _ = make_bot(tmp_path)
    bot.s = replace(bot.s, allowed_chat_id=None)
    run(bot.handle_update(msg("hi", chat=555)))
    assert tg.sent[-1][0] == 555 and "555" in tg.sent[-1][1]


def test_link_saved_and_listed(tmp_path):
    bot, tg, _ = make_bot(tmp_path)
    run(bot.handle_update(msg("나중에 읽기 https://example.com/post?id=1.")))
    (row,) = bot.db.recent("link")
    assert (row["url"], row["body"]) == ("https://example.com/post?id=1", "나중에 읽기")
    run(bot.handle_update(msg("/links")))
    assert "/read_" in tg.sent[-1][1]
    run(bot.handle_update(msg(f"/read_{row['id']}")))
    assert bot.db.get(row["id"])["status"] == "done"


def test_briefing_once_per_day(tmp_path):
    bot, tg, clock = make_bot(tmp_path, now=datetime(2026, 12, 9, 8, 0, 10, tzinfo=KST))
    run(bot.capture("오후 3시 치과"))
    run(bot.maybe_briefing())
    run(bot.maybe_briefing())
    briefings = [t for _, t, _ in tg.sent if "브리핑" in t]
    assert len(briefings) == 1 and "15:00 치과" in briefings[0]


def test_search_and_html_escape(tmp_path):
    bot, tg, _ = make_bot(tmp_path)
    run(bot.capture("<b>태그</b> 100% 메모"))
    run(bot.handle_update(msg("/s 100%")))
    assert "&lt;b&gt;" in tg.sent[-1][1]


def test_extract_html():
    html = """<html><head><title>T</title><meta property="og:title" content="좋은 글">
    <script>var x=1</script></head><body><nav>메뉴</nav><article><h1>제목</h1><p>본문 &amp; 내용</p></article></body></html>"""
    title, text, description = extract(html)
    assert title == "좋은 글"
    assert "본문 & 내용" in text and "메뉴" not in text and "var x" not in text


def test_find_urls_trims_punctuation():
    assert find_urls("봐봐 https://a.com/x). 그리고 http://b.jp/y") == ["https://a.com/x", "http://b.jp/y"]


def test_seconds_reminder_receipt_shows_seconds(tmp_path):
    bot, tg, clock = make_bot(tmp_path)
    run(bot.capture("30초 뒤 라면"))
    assert "오늘 10:00:30" in tg.sent[-1][1]
    clock.now += timedelta(seconds=30)
    run(bot.fire_due())
    assert "⏰ 라면" in tg.sent[-1][1]


def test_next_due_for_the_reminder_loop(tmp_path):
    bot, _, _ = make_bot(tmp_path)
    assert bot.db.next_due() is None
    run(bot.capture("내일 3시 치과"))
    run(bot.capture("30초 뒤 라면"))
    assert bot.db.next_due() == datetime(2026, 12, 9, 10, 0, 30, tzinfo=KST)


class FakeLLM:
    def __init__(self, text="", data=None):
        self.text = text
        self.data = data or {"is_reminder": False, "datetime": "", "recurrence": "none", "text": ""}
        self.systems = []

    async def chat_text(self, system, user, timeout=300.0):
        self.systems.append(system)
        return self.text

    async def chat_json(self, system, user, schema, timeout=120.0):
        self.systems.append(system)
        return self.data


def test_llm_reminder_prompt_has_60_day_table(tmp_path):
    bot, _, _ = make_bot(tmp_path)
    bot.llm = FakeLLM()
    run(bot.capture("크리스마스 이브 저녁에 케이크 찾기"))  # no rule match, but "저녁" is a hint
    system = bot.llm.systems[-1]
    assert "2026-12-09 수 (오늘)" in system
    assert "2027-02-06 토" in system and "2027-02-07" not in system


def test_link_summary_keeps_description_and_drops_unsourced_numbers(tmp_path, monkeypatch):
    from inbox import links
    from inbox.bot import link_text

    page = ("新宿の新しいカフェ", "新宿駅から徒歩5分。コーヒーは1杯６００円。", "新宿駅近くのカフェ紹介")

    async def fake_fetch(url, client):
        return page

    monkeypatch.setattr(links, "fetch", fake_fetch)
    bot, tg, _ = make_bot(tmp_path)
    bot.client = object()
    bot.llm = FakeLLM("• 신주쿠(新宿)역에서 걸어서 5분 거리의 카페\n• 커피는 한 잔 600엔(약 5,500원)\n• 분위기가 좋다")
    run(bot.capture("https://cafe.example/x"))
    item_id = bot.db.recent("link")[0]["id"]
    run(bot.process_link(item_id))
    row = bot.db.get(item_id)
    assert row["summary_status"] == "done"
    assert row["summary"].splitlines() == [
        "📄 新宿駅近くのカフェ紹介",
        "• 신주쿠(新宿)역에서 걸어서 5분 거리의 카페",
        "• 분위기가 좋다",  # 5,500원 is not in the page → whole line dropped
    ]
    assert "숫자" in bot.llm.systems[-1] and "新宿" in bot.llm.systems[-1]
    assert "📄 新宿駅近くのカフェ紹介" in link_text(row)


def test_keep_sourced_numbers():
    from inbox.links import keep_sourced_numbers

    src = "価格は１,２００円、2026年12月9日発売。"
    assert keep_sourced_numbers("• 1,200엔\n• 2026년 12월 9일 발매", src) == "• 1,200엔\n• 2026년 12월 9일 발매"
    assert keep_sourced_numbers("• 약 11,000원", src) == ""


def test_extract_description():
    html = '<html><head><meta name="description" content="  한 줄\n 설명 "></head><body><p>본문</p></body></html>'
    assert extract(html)[2] == "한 줄 설명"
