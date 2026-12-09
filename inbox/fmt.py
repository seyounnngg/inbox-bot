from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from .timeparse import WEEKDAYS


def fmt_due(due: datetime, now: datetime) -> str:
    """'오늘 15:00', '내일 09:00', '12/12(토) 19:00' — both args in local time."""
    d, today = due.date(), now.date()
    hm = due.strftime("%H:%M")
    if due.second and timedelta(0) <= due - now < timedelta(minutes=10):
        hm = due.strftime("%H:%M:%S")  # "30초 뒤" reminders
    if d == today:
        return f"오늘 {hm}"
    if d == today + timedelta(days=1):
        return f"내일 {hm}"
    wd = WEEKDAYS[d.weekday()]
    if d.year != today.year:
        return f"{d.year}/{d.month}/{d.day}({wd}) {hm}"
    return f"{d.month}/{d.day}({wd}) {hm}"


def recur_label(recur: Optional[str]) -> str:
    if not recur:
        return ""
    fixed = {"daily": "매일", "weekdays": "평일마다", "weekends": "주말마다"}
    if recur in fixed:
        return fixed[recur]
    kind, _, arg = recur.partition(":")
    if kind == "weekly":
        return f"매주 {WEEKDAYS[int(arg)]}요일"
    if kind == "monthly":
        return "매달 말일" if arg == "31" else f"매달 {arg}일"
    return recur
