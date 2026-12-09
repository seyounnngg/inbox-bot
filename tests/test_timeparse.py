from datetime import datetime, time
from zoneinfo import ZoneInfo

import pytest

from inbox.timeparse import has_hint, next_occurrence, parse

KST = ZoneInfo("Asia/Seoul")
NOW = datetime(2026, 12, 9, 10, 0, tzinfo=KST)  # Wednesday


def at(y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=KST)


@pytest.mark.parametrize(
    "text, due, body",
    [
        ("내일 3시 치과", at(2026, 12, 10, 15), "치과"),
        ("내일 오전 10시 반 회의", at(2026, 12, 10, 10, 30), "회의"),
        ("3시에 치과", at(2026, 12, 9, 15), "치과"),
        ("9시 운동", at(2026, 12, 9, 21), "운동"),
        ("30분 뒤 빨래 꺼내기", at(2026, 12, 9, 10, 30), "빨래 꺼내기"),
        ("2시간 반 후에 회의", at(2026, 12, 9, 12, 30), "회의"),
        ("금요일 저녁 7시 약속", at(2026, 12, 11, 19), "약속"),
        ("다음주 월요일 미팅", at(2026, 12, 14, 9), "미팅"),
        ("12월 25일 크리스마스 선물", at(2026, 12, 25, 9), "크리스마스 선물"),
        ("1/3 이사", at(2027, 1, 3, 9), "이사"),
        ("모레 점심 약속", at(2026, 12, 11, 12), "약속"),
        ("밤 12시 자기", at(2026, 12, 10, 0), "자기"),
        ("3일 후 10시 택배", at(2026, 12, 12, 10), "택배"),
        ("치과 내일 3시에 알려줘", at(2026, 12, 10, 15), "치과"),
        ("오후 2:30 전화", at(2026, 12, 9, 14, 30), "전화"),
    ],
)
def test_one_off(text, due, body):
    p = parse(text, NOW)
    assert p is not None, text
    assert (p.due, p.recur, p.body) == (due, None, body)


@pytest.mark.parametrize(
    "text, due, recur, body",
    [
        ("매일 22:00 약 먹기", at(2026, 12, 9, 22), "daily", "약 먹기"),
        ("매일 아침 영양제", at(2026, 12, 10, 8), "daily", "영양제"),
        ("매주 월요일 9시 분리수거", at(2026, 12, 14, 9), "weekly:0", "분리수거"),
        ("수요일마다 2시 스터디", at(2026, 12, 9, 14), "weekly:2", "스터디"),
        ("매달 말일 카드값", at(2026, 12, 31, 9), "monthly:31", "카드값"),
        ("매월 25일 월세", at(2026, 12, 25, 9), "monthly:25", "월세"),
        ("평일마다 8시 반 출근 준비", at(2026, 12, 10, 8, 30), "weekdays", "출근 준비"),
    ],
)
def test_recurring(text, due, recur, body):
    p = parse(text, NOW)
    assert p is not None, text
    assert (p.due, p.recur, p.body) == (due, recur, body)


@pytest.mark.parametrize(
    "text",
    [
        "오늘 본 영화 재밌었다",
        "장보기 목록: 우유, 계란",
        "어제 3시에 회의 했음",
        "3시간 동안 공부함",
        "평일엔 너무 바쁘다",
        "이번주 월요일 회의",  # already past
    ],
)
def test_memo(text):
    assert parse(text, NOW) is None


def test_ambiguous_hour_picks_next_sensible_time():
    late = at(2026, 12, 9, 23)
    assert parse("7시 기상", late).due == at(2026, 12, 10, 7)
    assert parse("3시 치과", at(2026, 12, 9, 16)).due == at(2026, 12, 10, 15)


def test_today_in_the_past_is_not_a_reminder():
    assert parse("오늘 3시 치과", at(2026, 12, 9, 16)) is None
    assert parse("오늘 9시 운동", NOW).due == at(2026, 12, 9, 21)


def test_bare_weekday_rolls_to_next_week_when_passed():
    assert parse("수요일 3시 스터디", at(2026, 12, 9, 16)).due == at(2026, 12, 16, 15)


def test_hint():
    assert has_hint("다음달 초에 병원 예약")
    assert has_hint("주말에 대청소")
    assert not has_hint("우유 사기")
    assert not has_hint("어제 저녁 맛있었음")


def test_next_occurrence_clamps_month_end():
    after = at(2027, 2, 1, 0)
    assert next_occurrence("monthly:31", time(9), after) == at(2027, 2, 28, 9)
    assert next_occurrence("weekends", time(10), NOW) == at(2026, 12, 12, 10)
    assert next_occurrence("daily", time(10), NOW) == at(2026, 12, 10, 10)


@pytest.mark.parametrize(
    "text, due, body",
    [
        ("내일 오후 세 시에 치과", at(2026, 12, 10, 15), "치과"),  # Whisper writes numbers as words
        ("삼십 분 뒤에 빨래", at(2026, 12, 9, 10, 30), "빨래"),
        ("두 시간 반 후 회의", at(2026, 12, 9, 12, 30), "회의"),
        ("열두 시 점심 약속", at(2026, 12, 9, 12), "점심 약속"),
        ("십이월 이십오일 선물", at(2026, 12, 25, 9), "선물"),
        ("삼 일 뒤 택배", at(2026, 12, 12, 9), "택배"),
        ("모레 아침 일곱 시 반 기상", at(2026, 12, 11, 7, 30), "기상"),
    ],
)
def test_korean_number_words(text, due, body):
    p = parse(text, NOW)
    assert p is not None, text
    assert (p.due, p.recur, p.body) == (due, None, body)


@pytest.mark.parametrize("text", ["한시적으로 할인", "이분이 오면 연락", "세 시간 동안 공부함", "네 알겠습니다"])
def test_number_words_inside_normal_words_stay(text):
    assert parse(text, NOW) is None


@pytest.mark.parametrize(
    "text, due, body",
    [
        ("30초 뒤 라면 확인", datetime(2026, 12, 9, 10, 0, 30, tzinfo=KST), "라면 확인"),
        ("1분 30초 후에 불 끄기", datetime(2026, 12, 9, 10, 1, 30, tzinfo=KST), "불 끄기"),
        ("삼십 초 뒤 확인", datetime(2026, 12, 9, 10, 0, 30, tzinfo=KST), "확인"),
        ("90초 뒤 계란", datetime(2026, 12, 9, 10, 1, 30, tzinfo=KST), "계란"),
    ],
)
def test_seconds(text, due, body):
    assert has_hint(text)
    p = parse(text, NOW)
    assert p is not None, text
    assert (p.due, p.recur, p.body) == (due, None, body)


def test_zero_seconds_is_not_a_reminder():
    assert parse("0초 뒤 확인", NOW) is None


def test_date_table():
    from inbox.timeparse import date_table

    lines = date_table(NOW.date(), 60).splitlines()
    assert len(lines) == 60
    assert lines[0] == "2026-12-09 수 (오늘)"
    assert lines[1] == "2026-12-10 목 (내일)"
    assert lines[4] == "2026-12-13 일"
    assert lines[-1] == "2027-02-06 토"
