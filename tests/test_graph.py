"""/graph against F1's metrics.json (schema 1)."""
import asyncio
import copy
import json
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from inbox import graph

from test_bot import FakeTelegram, make_bot

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 12, 10, 9, 27, tzinfo=KST)  # = 00:27Z
END = 1796862300  # 2026-12-10T00:25:00Z
START = END - 124 * 300


def series(fn, start=START, end=END, skip=()):
    return [[t, fn(t)] for t in range(start, end + 1, 300) if t not in skip]


EXAMPLE = {
    "schema": 1,
    "generated_at": "2026-12-10T00:26:50Z",
    "range": {"start": "2026-12-09T00:25:00Z", "end": "2026-12-10T00:25:00Z", "step_s": 300},
    "host": {"cpus": 12, "mem_total_gb": 18.8},
    "latest": {"cpu_pct": 4.5, "mem_pct": 19.5,
               "site_response_s": {"hgu.app": 0.098, "inbox-bot": 0.082, "study": 0.194},
               "site_up": {"hgu.app": 1, "inbox-bot": 1, "study": 1}},
    "series": {
        "cpu_pct": series(lambda t: round(3 + (t % 7), 1)),
        "mem_pct": series(lambda t: 19.2),
        "site_response_s": {
            "hgu.app": series(lambda t: 0.1),
            "inbox-bot": series(lambda t: 0.08),
            "study": series(lambda t: 1.999 if t == START + 300 else 0.2),
        },
        "site_up": {
            "hgu.app": series(lambda t: 1),
            "inbox-bot": series(lambda t: 1),
            "study": series(lambda t: 0 if t == START + 300 else 1),
        },
    },
    "collect_ms": 11,
    "errors": [],
}


class PhotoTelegram(FakeTelegram):
    def __init__(self):
        super().__init__()
        self.photos = []

    async def send_photo(self, chat_id, png, caption=""):
        self.photos.append((png, caption))
        return {"message_id": 1}


def setup(tmp_path, data=None, raw=None):
    bot, _, _ = make_bot(tmp_path, now=NOW)
    bot.tg = tg = PhotoTelegram()
    if data is not None or raw is not None:
        with open(bot.s.metrics_path, "w", encoding="utf-8") as f:
            f.write(raw if raw is not None else json.dumps(data))
    return bot, tg


def graph_cmd(bot):
    asyncio.run(bot.on_command("/graph"))


def test_renders_example(tmp_path):
    bot, tg = setup(tmp_path, EXAMPLE)
    graph_cmd(bot)
    assert not tg.sent
    png, cap = tg.photos[0]
    assert png.startswith(b"\x89PNG")
    assert cap.startswith("📈 최근 24시간 (12/09 23:05 ~ 12/10 09:25 KST)")
    assert "CPU 4.5% · 메모리 19.5% (18.8GB 중)" in cap
    assert "응답: hgu.app 0.10s · inbox-bot 0.08s · study 0.19s" in cap
    assert "수집 멈춤" not in cap


def test_missing_file(tmp_path):
    bot, tg = setup(tmp_path)
    graph_cmd(bot)
    assert tg.sent[0][1] == graph.NO_FILE and not tg.photos


def test_bad_json_and_schema(tmp_path):
    bot, tg = setup(tmp_path, raw="{not json")
    graph_cmd(bot)
    assert "JSON 형식 오류" in tg.sent[-1][1]
    bad = dict(EXAMPLE, schema=2)
    bot, tg = setup(tmp_path, bad)
    graph_cmd(bot)
    assert "지원하지 않는" in tg.sent[-1][1] and not tg.photos


def test_too_large_file(tmp_path):
    bot, tg = setup(tmp_path, raw=" " * (graph.MAX_BYTES + 1))
    graph_cmd(bot)
    assert "너무 커요" in tg.sent[-1][1]


def test_stale_generated_at(tmp_path):
    data = dict(EXAMPLE, generated_at="2026-12-10T00:05:00Z")  # 22 minutes before NOW
    bot, tg = setup(tmp_path, data)
    graph_cmd(bot)
    assert "수집 멈춤" in tg.photos[0][1] and "22분 전" in tg.photos[0][1]


def test_empty_series_with_errors(tmp_path):
    data = dict(EXAMPLE, series={}, latest={}, errors=["prometheus: connection refused"])
    bot, tg = setup(tmp_path, data)
    graph_cmd(bot)
    assert not tg.photos
    assert "수집 실패" in tg.sent[-1][1] and "connection refused" in tg.sent[-1][1]


def test_errors_shown_in_caption(tmp_path):
    data = dict(EXAMPLE, errors=["blackbox: timeout"])
    bot, tg = setup(tmp_path, data)
    graph_cmd(bot)
    assert "수집 오류 1개: blackbox: timeout" in tg.photos[0][1]


def test_gaps_break_the_line(tmp_path):
    gap = set(range(START + 3000, START + 6000, 300))
    pts = graph.points(series(lambda t: 1.0, skip=gap))
    xs, ys = graph.broken(pts, 300, KST)
    assert sum(1 for y in ys if y != y) == 1  # one NaN, at the gap
    assert len(xs) == len(pts) + 1
    one_missing = graph.points(series(lambda t: 1.0, skip={START + 600}))
    assert all(y == y for y in graph.broken(one_missing, 300, KST)[1])  # 2 × step: still joined

    data = copy.deepcopy(EXAMPLE)
    data["series"]["cpu_pct"] = series(lambda t: 5.0, skip=gap)
    data["series"]["site_response_s"]["study"] = series(lambda t: 0.2, skip=gap)
    bot, tg = setup(tmp_path, data)
    graph_cmd(bot)
    assert tg.photos[0][0].startswith(b"\x89PNG")


def test_help_mentions_graph(tmp_path):
    bot, tg = setup(tmp_path)
    asyncio.run(bot.on_command("/help"))
    assert "/graph 최근 24시간 그래프" in tg.sent[-1][1]
