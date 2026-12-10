"""Rule-based parser for Korean reminder phrases ("내일 3시 치과", "매주 월요일 8시 분리수거").

Anything the rules cannot read falls back to the LLM (see bot.py) or becomes a memo.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import List, Optional, Tuple

WEEKDAYS = "월화수목금토일"

_PERIOD = r"(오전|오후|아침|점심|저녁|밤|새벽)"
_AM = {"오전", "아침", "새벽"}
_PM = {"오후", "저녁", "밤"}
_PERIOD_DEFAULT_HOUR = {"아침": 8, "점심": 12, "저녁": 19, "밤": 21}

RECUR_RE = re.compile(r"^(daily|weekdays|weekends|weekly:[0-6]|monthly:(?:[1-9]|[12]\d|3[01]))$")

_PAST_RE = re.compile(r"어제|그제|그저께|지난\s*주|지난\s*달|작년|아까")
_HINT_RE = re.compile(
    r"오늘|내일|모레|글피|요일|주말|다음\s*주|다음\s*달|이번\s*주|이번\s*달|월말|말일|연말|"
    r"매일|매주|매달|매월|마다|아침|점심|저녁|오전|오후|새벽|이따|"
    r"\d+\s*시(?!간)|\d{1,2}:\d{2}|\d+\s*(?:초|분|시간|일|주)\s*(?:뒤|후)|\d+\s*월\s*\d+\s*일"
)


# Korean number words, as speech-to-text writes them ("오후 세 시", "삼십 분 뒤").
# Only rewritten when a time unit follows, so ordinary words ("한시적", "이분이") stay.
_NATIVE = [("열\\s*두", 12), ("열\\s*한", 11), ("열", 10), ("아홉", 9), ("여덟", 8), ("일곱", 7),
           ("여섯", 6), ("다섯", 5), ("네", 4), ("세", 3), ("두", 2), ("한", 1)]
_NATIVE_RE = re.compile(
    r"(?<![가-힣])(" + "|".join(p for p, _ in _NATIVE) + r")\s*(?=시(?:간|에|반|까지|쯤|\s|$|[.,!?]|\d))"
)
_SINO_DIGIT = {"일": 1, "이": 2, "삼": 3, "사": 4, "오": 5, "육": 6, "칠": 7, "팔": 8, "구": 9}
_SINO = r"(?:[이삼사오육칠팔구]?십[일이삼사오육칠팔구]?|[일이삼사오육칠팔구])"
_SINO_MINUTE_RE = re.compile(rf"(?<![가-힣])({_SINO})\s*(?=(?:분|초)(?:\s*(?:뒤|후|에)|\s|$|\s*{_SINO}\s*초))")
_SINO_REL_RE = re.compile(rf"(?<![가-힣])({_SINO})\s*(?=(?:일|주)\s*(?:뒤|후))")
_SINO_DATE_RE = re.compile(rf"(?<![가-힣])({_SINO})\s*월\s*({_SINO})\s*일")


def _sino_value(word: str) -> int:
    if "십" not in word:
        return _SINO_DIGIT[word]
    tens, _, ones = word.partition("십")
    return (_SINO_DIGIT[tens] if tens else 1) * 10 + (_SINO_DIGIT[ones] if ones else 0)


def normalize_numbers(text: str) -> str:
    def native(m: "re.Match[str]") -> str:
        word = re.sub(r"\s", "", m.group(1))
        for pattern, value in _NATIVE:
            if re.fullmatch(pattern, word):
                return str(value)
        return m.group(1)

    text = _NATIVE_RE.sub(native, text)
    text = _SINO_DATE_RE.sub(lambda m: f"{_sino_value(m.group(1))}월 {_sino_value(m.group(2))}일", text)
    text = _SINO_MINUTE_RE.sub(lambda m: str(_sino_value(m.group(1))), text)
    text = _SINO_REL_RE.sub(lambda m: str(_sino_value(m.group(1))), text)
    return text


@dataclass
class Parsed:
    due: datetime  # timezone-aware, local time
    recur: Optional[str]
    body: str


class _Work:
    """Working copy of the message. Matched spans are blanked out so they are
    neither matched twice nor left in the reminder body."""

    def __init__(self, text: str) -> None:
        self.s = text

    def take(self, pattern: str) -> Optional["re.Match[str]"]:
        m = re.search(pattern, self.s)
        if m:
            self.s = self.s[: m.start()] + " " * (m.end() - m.start()) + self.s[m.end():]
        return m


def has_hint(text: str) -> bool:
    """True when the text looks like it mentions a time (used to decide on an LLM retry)."""
    return not _PAST_RE.search(text) and bool(_HINT_RE.search(normalize_numbers(text)))


def parse(text: str, now: datetime, default_time: time = time(9, 0)) -> Optional[Parsed]:
    """Return a reminder if the text names a future time, else None (→ memo)."""
    if _PAST_RE.search(text):
        return None
    text = normalize_numbers(text)
    w = _Work(text)

    recur = _take_recurrence(w)

    sec = None if recur else w.take(r"(?:(\d+)\s*분\s*)?(\d+)\s*초\s*(?:뒤|후)(?:에)?")
    if sec:
        delta = timedelta(minutes=int(sec.group(1) or 0), seconds=int(sec.group(2)))
        if delta <= timedelta(0):
            return None
        return Parsed(now + delta, None, _clean(w.s, text))

    rel = w.take(r"(\d+)\s*(분|시간|일|주)(\s*반)?\s*(?:뒤|후)(?:에)?")
    if rel and not recur and rel.group(2) in ("분", "시간"):
        n = int(rel.group(1))
        if rel.group(2) == "분":
            delta = timedelta(minutes=n)
        else:
            delta = timedelta(hours=n, minutes=30 if rel.group(3) else 0)
        if delta <= timedelta(0):
            return None
        return Parsed(now + delta, None, _clean(w.s, text))

    day: Optional[date] = None
    kind: Optional[str] = None  # "today" | "weekday" | "explicit"
    if rel:
        n = int(rel.group(1))
        day = now.date() + (timedelta(days=n) if rel.group(2) == "일" else timedelta(weeks=n))
        kind = "explicit"
    elif not recur:
        day, kind = _take_date(w, now)

    tm = _take_time(w)
    period_hour: Optional[int] = None
    if tm is None and (day is not None or recur):
        sp = w.take(r"(아침|점심|저녁|밤)(?=$|\s|에|쯤|까지)")
        if sp:
            period_hour = _PERIOD_DEFAULT_HOUR[sp.group(1)]

    body = _clean(w.s, text)

    if recur:
        if tm:
            hh, mm = _resolve_with_date(*tm)
        elif period_hour is not None:
            hh, mm = period_hour, 0
        else:
            hh, mm = default_time.hour, default_time.minute
        return Parsed(next_occurrence(recur, time(hh % 24, mm), now), recur, body)

    if day is not None:
        if kind == "today" and tm:
            due = _earliest_future(tm, now, days=(0,))
            return Parsed(due, None, body) if due else None
        if tm:
            hh, mm = _resolve_with_date(*tm)
        elif period_hour is not None:
            hh, mm = period_hour, 0
        else:
            hh, mm = default_time.hour, default_time.minute
        due = _at(day, hh, mm, now)
        if due <= now:
            if kind != "weekday":
                return None
            due += timedelta(days=7)
        return Parsed(due, None, body)

    if tm:
        due = _earliest_future(tm, now, days=(0, 1))
        return Parsed(due, None, body) if due else None
    return None


def take_date(text: str, now: datetime) -> Tuple[Optional[date], str]:
    """The first date in the text (same rules as reminders: 오늘/내일, 요일, 12월 25일, 12/25),
    always today or later, and the text with it removed."""
    w = _Work(normalize_numbers(text))
    d, _ = _take_date(w, now)
    return d, re.sub(r"\s+", " ", w.s).strip()


def has_clock_time(text: str) -> bool:
    """True when the text names a time of day ("3시", "15:00", "오후 3시 반")."""
    return _take_time(_Work(normalize_numbers(text))) is not None


def date_table(today: date, days: int = 60) -> str:
    """'2026-12-09 수 (오늘)' lines from today on, for the LLM: small models get weekdays wrong."""
    names = {0: " (오늘)", 1: " (내일)", 2: " (모레)"}
    return "\n".join(
        f"{d:%Y-%m-%d} {WEEKDAYS[d.weekday()]}{names.get(i, '')}"
        for i, d in ((i, today + timedelta(days=i)) for i in range(days))
    )


# ---------------------------------------------------------------- recurrence


def matches(recur: str, d: date) -> bool:
    if recur == "daily":
        return True
    if recur == "weekdays":
        return d.weekday() < 5
    if recur == "weekends":
        return d.weekday() >= 5
    kind, _, arg = recur.partition(":")
    if kind == "weekly":
        return d.weekday() == int(arg)
    if kind == "monthly":
        last = calendar.monthrange(d.year, d.month)[1]
        return d.day == min(int(arg), last)
    raise ValueError(f"unknown recurrence: {recur}")


def next_occurrence(recur: str, clock: time, after: datetime) -> datetime:
    """First datetime strictly after `after` that matches `recur` at `clock`."""
    start = after.date()
    for i in range(0, 400):
        d = start + timedelta(days=i)
        if matches(recur, d):
            dt = datetime.combine(d, clock, tzinfo=after.tzinfo)
            if dt > after:
                return dt
    raise ValueError(f"no occurrence for {recur}")


# ------------------------------------------------------------------- helpers


def _take_recurrence(w: _Work) -> Optional[str]:
    if w.take(r"매일(?:\s*마다)?"):
        return "daily"
    if w.take(r"매주\s*평일|평일\s*마다"):
        return "weekdays"
    if w.take(r"매주\s*주말|주말\s*마다"):
        return "weekends"
    m = w.take(r"매주\s*([월화수목금토일])요일(?:\s*마다)?|([월화수목금토일])요일\s*마다")
    if m:
        return f"weekly:{WEEKDAYS.index(m.group(1) or m.group(2))}"
    m = w.take(r"(?:매달|매월)\s*(?:(\d{1,2})\s*일|(말일))")
    if m:
        n = 31 if m.group(2) else int(m.group(1))
        if 1 <= n <= 31:
            return f"monthly:{n}"
    return None


def _take_date(w: _Work, now: datetime) -> Tuple[Optional[date], Optional[str]]:
    today = now.date()
    m = w.take(r"(오늘|내일|모레|글피)")
    if m:
        offset = {"오늘": 0, "내일": 1, "모레": 2, "글피": 3}[m.group(1)]
        return today + timedelta(days=offset), ("today" if offset == 0 else "explicit")

    m = w.take(r"(다다음\s*주|다음\s*주|담주|이번\s*주)?\s*([월화수목금토일])요일")
    if m:
        idx = WEEKDAYS.index(m.group(2))
        prefix = re.sub(r"\s", "", m.group(1) or "")
        if not prefix:
            return today + timedelta(days=(idx - today.weekday()) % 7), "weekday"
        weeks = 0 if prefix == "이번주" else 2 if prefix == "다다음주" else 1
        monday = today - timedelta(days=today.weekday())
        return monday + timedelta(weeks=weeks, days=idx), "explicit"

    m = w.take(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일") or w.take(r"(?<![\d/:.])(\d{1,2})/(\d{1,2})(?![\d/])")
    if m:
        mo, dd = int(m.group(1)), int(m.group(2))
        for year in (today.year, today.year + 1):
            try:
                d = date(year, mo, dd)
            except ValueError:
                continue
            if d >= today:
                return d, "explicit"
    return None, None


def _take_time(w: _Work) -> Optional[Tuple[int, int, Optional[str]]]:
    m = w.take(_PERIOD + r"?\s*(\d{1,2})\s*시(?!간)(?:\s*(\d{1,2})\s*분|\s*(반))?")
    if m:
        h = int(m.group(2))
        mi = int(m.group(3)) if m.group(3) else (30 if m.group(4) else 0)
    else:
        m = w.take(_PERIOD + r"?\s*(\d{1,2}):(\d{2})(?!\d)")
        if not m:
            return None
        h, mi = int(m.group(2)), int(m.group(3))
    if h > 24 or mi > 59:
        return None
    return h, mi, m.group(1)


def _apply_period(h: int, period: str) -> int:
    if period in _AM:
        return 0 if h == 12 else h
    if period in _PM:
        if h < 12:
            return h + 12
        return 24 if (h == 12 and period == "밤") else h
    if period == "점심":
        return h + 12 if h < 11 else h
    return h


def _resolve_with_date(h: int, mi: int, period: Optional[str]) -> Tuple[int, int]:
    """With a date given, a bare 1–6시 almost always means the afternoon."""
    if period:
        return _apply_period(h, period), mi
    if 1 <= h <= 6:
        return h + 12, mi
    return h, mi


def _hour_candidates(h: int, period: Optional[str]) -> List[int]:
    if period:
        return [_apply_period(h, period)]
    if h == 0 or h >= 12:
        return [h]
    if h <= 5:
        return [h + 12]
    return [h, h + 12]  # 6–11: whichever comes first


def _earliest_future(tm: Tuple[int, int, Optional[str]], now: datetime, days: Tuple[int, ...]) -> Optional[datetime]:
    h, mi, period = tm
    best: Optional[datetime] = None
    for off in days:
        for hh in _hour_candidates(h, period):
            dt = _at(now.date() + timedelta(days=off), hh, mi, now)
            if dt > now and (best is None or dt < best):
                best = dt
    return best


def _at(d: date, hh: int, mm: int, now: datetime) -> datetime:
    return datetime.combine(d, time(0), tzinfo=now.tzinfo) + timedelta(hours=hh, minutes=mm)


_PARTICLE = r"(?:에는|에|쯤|까지|부터)"


def _clean(work: str, original: str) -> str:
    s = re.sub(r"\s+", " ", work).strip()
    s = re.sub(r"\s*(?:알려\s*줘|알려\s*주세요|알림|리마인드)\s*$", "", s).strip()
    for _ in range(3):
        s = re.sub(rf"^{_PARTICLE}(?:\s+|$)", "", s)
        s = re.sub(rf"(?:^|\s+){_PARTICLE}$", "", s)
    return s.strip() or original.strip()
