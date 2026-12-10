"""Parcel tracking (/track, /parcels) and D-days (/dday)."""
import asyncio
import json
from datetime import date, datetime, timedelta, timezone

import httpx

from inbox import dday, parcels
from inbox.bot import InboxBot
from inbox.parcels import Event, Tracker, TrackerAuthError, TrackerError

from test_bot import KST, callback, make_bot, msg, run


class FakeTracker:
    def __init__(self):
        self.events = {}       # (carrier, number) -> Event | None | Exception
        self.calls = []
        self.guesses = []

    async def track(self, carrier, number):
        self.calls.append((carrier, number))
        e = self.events.get((carrier, number))
        if isinstance(e, Exception):
            raise e
        return e

    async def guess_carriers(self, number):
        return self.guesses


def ev(code, desc="", t="2026-12-10T08:00:00+09:00"):
    return Event(code, "", desc, parcels.parse_time(t))


NOW = datetime(2026, 12, 10, 10, 0, tzinfo=KST)
CJ = ("kr.cjlogistics", "601234567890")


def setup(tmp_path, now=NOW):
    bot, tg, clock = make_bot(tmp_path, now=now)
    bot.tracker = tr = FakeTracker()
    return bot, tg, clock, tr


def last(tg):
    return tg.sent[-1]


# ------------------------------------------------------------------ parcels


def test_parse_requests():
    assert parcels.split_request("택배 6012-3456-7890 키보드") == ("601234567890", "키보드")
    assert parcels.split_request("택배 왔다") is None
    assert parcels.split_request("택배 1234") is None
    assert parcels.carrier_in("CJ 키보드") == ("kr.cjlogistics", "키보드")
    assert parcels.carrier_in("우체국택배") == ("kr.epost", "")
    assert parcels.carrier_in("키보드") == (None, "키보드")


def test_unknown_carrier_asks_with_buttons_then_checks(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.guesses = [("kr.hanjin", "한진택배")]
    tr.events[CJ] = ev("IN_TRANSIT", "옥천HUB 간선상차")
    run(bot.handle_update(msg("택배 6012-3456-7890 키보드")))
    _, text, buttons = last(tg)
    assert "택배사를 골라" in text and "키보드" in text
    flat = [b for row in buttons for b in row]
    assert flat[0] == ("한진택배", "pcar:1:kr.hanjin")  # API guess first
    assert ("CJ대한통운", "pcar:1:kr.cjlogistics") in flat
    run(bot.handle_update(callback("pcar:1:kr.cjlogistics", text="x")))
    edited = tg.edits[-1][1]
    assert "CJ대한통운" in edited and "이동 중 · 옥천HUB 간선상차" in edited and "12/10 08:00" in edited
    assert bot.db.get_parcel(1)["status"] == "active"
    # a second tap does not re-register
    run(bot.handle_update(callback("pcar:1:kr.epost", text="x")))
    assert bot.db.get_parcel(1)["carrier"] == "kr.cjlogistics"


def test_track_command_with_carrier_and_duplicate(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = ev("INFORMATION_RECEIVED")
    run(bot.on_command("/track 601234567890 CJ 키보드"))
    assert "<b>키보드</b> · CJ대한통운" in last(tg)[1] and "접수" in last(tg)[1]
    run(bot.on_command("/track 6012-3456-7890"))
    assert "이미 추적 중" in last(tg)[1]
    run(bot.on_command("/track"))
    assert "송장번호를 같이" in last(tg)[1]


def test_hourly_alert_only_on_status_change_and_ends_on_delivery(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = ev("IN_TRANSIT", "A")
    run(bot.on_command("/track 601234567890 CJ 키보드"))
    n = len(tg.sent)
    run(bot.check_parcels())
    assert len(tr.calls) == 1  # not due yet
    clock.now += timedelta(hours=1)
    tr.events[CJ] = ev("IN_TRANSIT", "B")  # same status, new hub: quiet
    run(bot.check_parcels())
    assert len(tr.calls) == 2 and len(tg.sent) == n
    run(bot.check_parcels())
    assert len(tr.calls) == 2  # claimed for the next hour
    clock.now += timedelta(hours=1)
    tr.events[CJ] = ev("OUT_FOR_DELIVERY", "배송출발")
    run(bot.check_parcels())
    assert "🚚" in last(tg)[1] and "배송 출발" in last(tg)[1]
    clock.now += timedelta(hours=1)
    tr.events[CJ] = ev("DELIVERED", "배송완료")
    run(bot.check_parcels())
    assert "배송 완료" in last(tg)[1] and "추적을 끝냈어요" in last(tg)[1]
    assert bot.db.get_parcel(1)["status"] == "done"
    clock.now += timedelta(hours=1)
    run(bot.check_parcels())
    assert len(tr.calls) == 4


def test_two_instances_check_once(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = ev("IN_TRANSIT")
    run(bot.on_command("/track 601234567890 CJ"))
    other = InboxBot(bot.s, bot.db, tg, None, None, clock=clock, tracker=tr)
    clock.now += timedelta(hours=1)
    tr.events[CJ] = ev("OUT_FOR_DELIVERY")
    n = len(tg.sent)

    async def both():
        await asyncio.gather(bot.check_parcels(), other.check_parcels())
    run(both())
    assert len(tg.sent) == n + 1


def test_expires_after_14_days(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = ev("IN_TRANSIT", "A")
    run(bot.on_command("/track 601234567890 CJ 키보드"))
    clock.now += timedelta(days=14, minutes=1)
    run(bot.check_parcels())
    assert "14일이 지나" in last(tg)[1] and "이동 중" in last(tg)[1]
    assert bot.db.get_parcel(1)["status"] == "expired"


def test_not_found_then_found(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    run(bot.on_command("/track 601234567890 CJ"))
    assert "아직 조회되는 정보가 없어요" in last(tg)[1]
    clock.now += timedelta(hours=1)
    tr.events[CJ] = ev("AT_PICKUP")
    run(bot.check_parcels())
    assert "집화" in last(tg)[1]


def test_auth_error_alerts_once_a_day(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = ev("IN_TRANSIT")
    run(bot.on_command("/track 601234567890 CJ"))
    tr.events[CJ] = TrackerAuthError("UNAUTHENTICATED")
    for _ in range(3):
        clock.now += timedelta(hours=1)
        run(bot.check_parcels())
    assert sum("키가 맞지 않거나 만료" in t for _, t, _ in tg.sent) == 1


def test_parcels_list_and_cancel(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = ev("IN_TRANSIT", "A")
    run(bot.on_command("/track 601234567890 CJ 키보드"))
    run(bot.on_command("/track 998877665544"))
    run(bot.on_command("/parcels"))
    _, text, buttons = last(tg)
    assert "추적 중인 택배 2개" in text and "이동 중 · A" in text and "택배사를 아직 안 골랐어요" in text
    assert buttons[0][0][1] == "pcancel:1"
    run(bot.handle_update(callback("pcancel:1", text="x")))
    assert bot.db.get_parcel(1)["status"] == "cancelled"
    run(bot.on_command("/parcels"))
    assert "1개" in last(tg)[1]


def test_without_tracker(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    bot.tracker = None
    run(bot.handle_update(msg("택배 601234567890")))
    assert "설정되지 않았어요" in last(tg)[1]


def test_tracker_client_against_mock_transport():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        body = json.loads(request.content)
        if "carriers" in body["query"]:
            return httpx.Response(200, json={"data": {"carriers": {"edges": [{"node": {"id": "kr.epost", "name": "우체국택배"}}]}}})
        if body["variables"]["trackingNumber"] == "0":
            return httpx.Response(200, json={"errors": [{"message": "x", "extensions": {"code": "NOT_FOUND"}}], "data": {"track": None}})
        if body["variables"]["trackingNumber"] == "1":
            return httpx.Response(200, json={"errors": [{"message": "x", "extensions": {"code": "UNAUTHENTICATED"}}]})
        return httpx.Response(200, json={"data": {"track": {"lastEvent": {
            "time": "2026-12-10T08:00:00.000+09:00", "status": {"code": "DELIVERED", "name": "배달완료"}, "description": "문앞"}}}})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            t = Tracker("https://example.test/graphql", client, "id", "secret")
            e = await t.track("kr.epost", "123")
            assert e.code == "DELIVERED" and e.description == "문앞" and e.time.hour == 8
            assert await t.track("kr.epost", "0") is None
            try:
                await t.track("kr.epost", "1")
                assert False
            except TrackerAuthError:
                pass
            assert await t.guess_carriers("123") == [("kr.epost", "우체국택배")]
    asyncio.run(go())
    assert seen["auth"] == "TRACKQL-API-KEY id:secret"


# -------------------------------------------------------------------- ddays


def test_dday_parse():
    p = dday.parse("9/20 1주년", NOW)
    assert (p.title, p.month, p.day, p.year) == ("1주년", 9, 20, 2027)
    p = dday.parse("12/25 크리스마스 D-day", NOW)
    assert (p.title, p.year) == ("크리스마스", 2026)
    p = dday.parse("매년 3/14 엄마 생일", NOW)
    assert (p.title, p.year) == ("엄마 생일", None)
    assert dday.parse("내일 3시 생일파티", NOW) is None  # a reminder
    assert dday.parse("엄마 생일 선물", NOW) is None     # no date: a memo
    assert dday.next_occurrence(2, 29, None, date(2027, 1, 1)) == date(2027, 2, 28)
    assert dday.next_occurrence(1, 5, None, date(2026, 12, 10)) == date(2027, 1, 5)
    assert dday.next_occurrence(1, 5, 2026, date(2026, 12, 10)) is None


def test_dday_capture_toggle_and_list(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    run(bot.handle_update(msg("12/25 크리스마스 D-day")))
    _, text, buttons = last(tg)
    assert "크리스마스" in text and "12/25(금) D-15" in text and "한 번만" in text
    assert buttons[0][0] == ("매년 반복으로 바꾸기", "dyear:1")
    run(bot.handle_update(callback("dyear:1", text="x")))
    assert bot.db.get_dday(1)["year"] is None and "🔁 매년" in tg.edits[-1][1]
    run(bot.handle_update(msg("9/20 1주년")))
    run(bot.handle_update(msg("내일 3시 생일파티")))
    assert "⏰" in last(tg)[1]  # still a reminder
    run(bot.on_command("/dday"))
    _, text, buttons = last(tg)
    assert text.index("크리스마스") < text.index("1주년")
    assert "D-15" in text and "D-284" in text
    run(bot.handle_update(callback(buttons[1][0][1], text="x")))
    assert bot.db.get_dday(2)["status"] == "deleted"
    run(bot.on_command("/dday 3월 1일"))
    assert "D-" in last(tg)[1]
    run(bot.on_command("/dday 뭔가"))
    assert "날짜를 못" in last(tg)[1]


def test_dday_notices_7_1_0_once(tmp_path):
    bot, tg, clock, tr = setup(tmp_path, now=datetime(2026, 12, 1, 12, 0, tzinfo=KST))
    run(bot.handle_update(msg("12/25 크리스마스 D-day")))
    notices = lambda: [t for _, t, _ in tg.sent if "크리스마스" in t and ("남았어요" in t or "내일은" in t or "오늘은" in t)]
    for day, expect in [(18, 1), (24, 2), (25, 3)]:
        clock.now = datetime(2026, 12, day, 8, 59, tzinfo=KST)
        run(bot.check_ddays())
        assert len(notices()) == expect - 1  # not before 09:00
        clock.now = datetime(2026, 12, day, 9, 0, 5, tzinfo=KST)
        run(bot.check_ddays())
        run(bot.check_ddays())
        assert len(notices()) == expect
    assert "D-7" in notices()[0] and "D-1" in notices()[1] and "D-day" in notices()[2]
    clock.now = datetime(2026, 12, 26, 9, 0, tzinfo=KST)
    run(bot.check_ddays())
    assert bot.db.get_dday(1)["status"] == "done"


def test_dday_registered_late_does_not_fire_past_notice(tmp_path):
    bot, tg, clock, tr = setup(tmp_path, now=datetime(2026, 12, 18, 10, 0, tzinfo=KST))
    run(bot.handle_update(msg("12/25 크리스마스 D-day")))
    n = len(tg.sent)
    run(bot.check_ddays())
    assert len(tg.sent) == n  # today's D-7 time already passed
    clock.now = datetime(2026, 12, 24, 9, 0, tzinfo=KST)
    run(bot.check_ddays())
    assert len(tg.sent) == n + 1


def test_help_mentions_new_commands(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    run(bot.on_command("/help"))
    assert "/track" in last(tg)[1] and "/parcels" in last(tg)[1] and "/dday" in last(tg)[1]


def test_failure_streak_alerts_once_after_a_day_and_resets(tmp_path):
    bot, tg, clock, tr = setup(tmp_path)
    tr.events[CJ] = TrackerError("Internal error")  # self-hosted: not found and broken look alike
    run(bot.on_command("/track 601234567890 CJ"))
    assert "아직 조회되지 않아요" in last(tg)[1]
    for _ in range(30):
        clock.now += timedelta(hours=1)
        run(bot.check_parcels())
    assert sum("하루째 조회가 안 돼요" in t for _, t, _ in tg.sent) == 1
    tr.events[CJ] = ev("IN_TRANSIT")
    clock.now += timedelta(hours=1)
    run(bot.check_parcels())
    p = bot.db.get_parcel(1)
    assert p["fail_since"] is None and p["fail_alerted"] == 0 and "이동 중" in last(tg)[1]


def test_self_hosted_skips_carrier_search():
    async def go():
        def handler(request):
            raise AssertionError("no request expected")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert await Tracker("http://172.17.0.1:8179/", client).guess_carriers("123") == []
    asyncio.run(go())


def test_old_parcels_table_gets_new_columns(tmp_path):
    import sqlite3
    from inbox.db import DB
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE parcels (id INTEGER PRIMARY KEY AUTOINCREMENT, number TEXT NOT NULL, carrier TEXT, "
                "alias TEXT NOT NULL DEFAULT '', status TEXT NOT NULL DEFAULT 'pending', last_code TEXT, last_desc TEXT, "
                "last_time TEXT, next_check TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    con.commit(); con.close()
    db = DB(path)
    pid = db.add_parcel("601234567890", "", "kr.epost", None)
    assert db.get_parcel(pid)["fail_alerted"] == 0
