"""Anniversaries and D-days: "9/20 1주년", "12/25 크리스마스 D-day", "매년 3/14 엄마 생일".

Dates use the reminder rules (timeparse.take_date). Every year when the text says 매년/해마다
or 생일; otherwise once (a button on the confirmation switches it).
Notices go out 7 days before, 1 day before and on the day, at NOTICE_TIME local time.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Optional

from . import timeparse

NOTICE_TIME = time(9, 0)
NOTICE_DAYS = (7, 1, 0)

KEYWORD_RE = re.compile(r"d\s*-\s*day|디데이|기념일|주년|생일|매년|해마다", re.I)
_YEARLY_RE = re.compile(r"매년|해마다|생일")
_EXPLICIT_RE = re.compile(r"d\s*-\s*day|디데이|매년|해마다", re.I)
_STRIP_RE = re.compile(r"d\s*-\s*day|디데이|매년|해마다|한\s*번\s*만", re.I)


@dataclass
class Parsed:
    title: str
    month: int
    day: int
    year: Optional[int]  # None = every year


def looks_like(text: str) -> bool:
    return bool(KEYWORD_RE.search(text))


def parse(text: str, now: datetime) -> Optional[Parsed]:
    """A D-day if the text has a date; None otherwise. "내일 3시 생일파티" (a time of day and no
    D-day/매년) stays a reminder."""
    if not _EXPLICIT_RE.search(text) and timeparse.has_clock_time(text):
        return None
    d, rest = timeparse.take_date(text, now)
    if d is None:
        return None
    yearly = bool(_YEARLY_RE.search(text))
    title = re.sub(r"\s+", " ", _STRIP_RE.sub(" ", rest)).strip(" ·,-")
    title = re.sub(r"^(?:에|은|는|이|가)\s+", "", title) or text.strip()
    return Parsed(title, d.month, d.day, None if yearly else d.year)


def _on(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)
    except ValueError:  # 2/29 in a common year
        return date(year, month, 28)


def next_occurrence(month: int, day: int, year: Optional[int], today: date) -> Optional[date]:
    """The date to count down to: today or later. None for a one-off that has passed."""
    if year is not None:
        d = _on(year, month, day)
        return d if d >= today else None
    d = _on(today.year, month, day)
    return d if d >= today else _on(today.year + 1, month, day)


def d_label(days: int) -> str:
    return "D-day" if days == 0 else f"D-{days}" if days > 0 else f"D+{-days}"
