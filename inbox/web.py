from __future__ import annotations

from html import escape

from .bot import InboxBot
from .fmt import fmt_due, recur_label

_CSS = """
:root { color-scheme: light dark; --muted: #8a8a8a; --line: rgba(127,127,127,.25); }
body { font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Apple SD Gothic Neo", "Noto Sans KR", sans-serif;
       max-width: 720px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 20px; margin: 0 0 4px; }
h2 { font-size: 15px; margin: 32px 0 8px; color: var(--muted); font-weight: 600; }
ul { list-style: none; padding: 0; margin: 0; }
li { padding: 10px 0; border-bottom: 1px solid var(--line); }
.meta { color: var(--muted); font-size: 13px; }
.summary { white-space: pre-line; font-size: 14px; margin-top: 4px; }
a { color: inherit; }
"""


def render(bot: InboxBot) -> str:
    now = bot.now()
    db = bot.db

    reminders = []
    for r in db.upcoming_reminders(50):
        label = recur_label(r["recur"])
        meta = fmt_due(bot.local(r["due_at"]), now) + (f" · 🔁 {label}" if label else "")
        reminders.append(f"<li>{escape(r['body'])}<div class='meta'>{escape(meta)} · #{r['id']}</div></li>")

    links = []
    for r in db.recent("link", 50):
        url = escape(r["url"])
        summary = f"<div class='summary'>{escape(r['summary'])}</div>" if r["summary"] else ""
        note = f"<div class='meta'>📝 {escape(r['body'])}</div>" if r["body"] else ""
        links.append(
            f"<li><a href='{url}' target='_blank' rel='noopener noreferrer'>{escape(r['title'] or r['url'])}</a>"
            f"{note}{summary}<div class='meta'>#{r['id']}</div></li>"
        )

    memos = []
    for r in db.recent("memo", 50):
        d = bot.local(r["created_at"])
        memos.append(f"<li>{escape(r['body'])}<div class='meta'>{d.month}/{d.day} {d:%H:%M} · #{r['id']}</div></li>")

    def section(title: str, items: list) -> str:
        body = "".join(items) if items else "<li class='meta'>비어 있어요</li>"
        return f"<h2>{title}</h2><ul>{body}</ul>"

    return (
        "<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Inbox</title><style>{_CSS}</style></head><body>"
        f"<h1>📥 Inbox</h1><div class='meta'>{now:%Y-%m-%d %H:%M} 기준</div>"
        + section(f"⏰ 예정된 알림 {len(reminders)}", reminders)
        + section(f"🔗 안 읽은 링크 {len(links)}", links)
        + section(f"📝 최근 메모 {len(memos)}", memos)
        + "</body></html>"
    )
