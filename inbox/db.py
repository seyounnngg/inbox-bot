from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    kind           TEXT NOT NULL CHECK (kind IN ('reminder', 'memo', 'link')),
    body           TEXT NOT NULL DEFAULT '',
    raw            TEXT NOT NULL DEFAULT '',   -- message as typed
    url            TEXT,
    title          TEXT,
    summary        TEXT,
    summary_status TEXT,                       -- links: pending / done / skipped / failed
    due_at         TEXT,                       -- reminders: UTC ISO-8601
    recur          TEXT,
    tg_message_id  INTEGER,                    -- links: confirmation message to edit with the summary
    status         TEXT NOT NULL DEFAULT 'active',  -- active / sending (reminder claimed) / done / deleted
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_items_kind_status_due ON items (kind, status, due_at);
-- Parcels being tracked. status: pending (carrier not chosen) / active / done (delivered) /
-- expired (14 days) / cancelled. next_check is the claim slot: the hourly checker moves it
-- forward with a compare-and-set, so two instances never query (and alert) the same parcel twice.
CREATE TABLE IF NOT EXISTS parcels (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    number      TEXT NOT NULL,
    carrier     TEXT,
    alias       TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'pending',
    last_code   TEXT,
    last_desc   TEXT,
    last_time   TEXT,
    next_check  TEXT,
    fail_since  TEXT,                         -- first lookup failure of the current streak
    fail_alerted INTEGER NOT NULL DEFAULT 0,  -- the "a day of failures" message went out
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
-- Anniversaries / D-days. year NULL = every year. status: active / done (one-off, passed) / deleted.
CREATE TABLE IF NOT EXISTS ddays (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT NOT NULL,
    month       INTEGER NOT NULL,
    day         INTEGER NOT NULL,
    year        INTEGER,
    raw         TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'active',
    created_at  TEXT NOT NULL
);
-- One row per D-day notice sent (occurrence date, days before): the primary key makes each send once-only.
CREATE TABLE IF NOT EXISTS dday_sent (
    dday_id     INTEGER NOT NULL,
    occurrence  TEXT NOT NULL,
    days_before INTEGER NOT NULL,
    sent_at     TEXT NOT NULL,
    PRIMARY KEY (dday_id, occurrence, days_before)
);
-- Questions answered by /ask (or "? …"). Kept apart from items so memos/search are unaffected.
-- source: gemini / local. sources: JSON list of [title, uri].
CREATE TABLE IF NOT EXISTS qa (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id     INTEGER NOT NULL,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    source      TEXT NOT NULL,
    sources     TEXT NOT NULL DEFAULT '[]',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qa_chat_created ON qa (chat_id, created_at);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
-- Which running instance owns the bot (polling, reminders, link summaries).
-- During a Hub redeploy the old and new container share this DB for ~15 s.
CREATE TABLE IF NOT EXISTS lease (
    name       TEXT PRIMARY KEY,
    holder     TEXT NOT NULL,
    started_at TEXT NOT NULL,   -- holder's process start, UTC ISO with microseconds
    beat_at    TEXT NOT NULL    -- last heartbeat, same format
);
"""

Row = sqlite3.Row


def utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def from_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _like(q: str) -> str:
    return "%" + q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


class DB:
    def __init__(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.path = path
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            cols = {r["name"] for r in c.execute("PRAGMA table_info(parcels)")}
            for name, ddl in (("fail_since", "TEXT"), ("fail_alerted", "INTEGER NOT NULL DEFAULT 0")):
                if name not in cols:  # parcels table from before these columns
                    c.execute(f"ALTER TABLE parcels ADD COLUMN {name} {ddl}")

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------ writes

    def add_qa(self, chat_id: int, question: str, answer: str, source: str, sources: str, at: datetime) -> int:
        with self._conn() as c:
            return int(c.execute(
                "INSERT INTO qa (chat_id, question, answer, source, sources, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, question, answer, source, sources, utc_iso(at)),
            ).lastrowid)

    def recent_qa(self, chat_id: int, limit: int = 10) -> List[Row]:
        """Newest first."""
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM qa WHERE chat_id = ? ORDER BY created_at DESC, id DESC LIMIT ?", (chat_id, limit)
            ).fetchall()

    def _insert(self, **fields: Any) -> int:
        now = utc_iso(datetime.now(timezone.utc))
        fields.update(created_at=now, updated_at=now)
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        with self._conn() as c:
            return int(c.execute(f"INSERT INTO items ({cols}) VALUES ({marks})", tuple(fields.values())).lastrowid)

    def _update(self, item_id: int, **fields: Any) -> None:
        fields["updated_at"] = utc_iso(datetime.now(timezone.utc))
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE items SET {sets} WHERE id = ?", (*fields.values(), item_id))

    def add_reminder(self, body: str, due: datetime, recur: Optional[str], raw: str) -> int:
        return self._insert(kind="reminder", body=body, raw=raw, due_at=utc_iso(due), recur=recur)

    def add_memo(self, body: str) -> int:
        return self._insert(kind="memo", body=body, raw=body)

    def add_link(self, url: str, note: str, raw: str) -> int:
        return self._insert(kind="link", url=url, body=note, raw=raw, summary_status="pending")

    def set_status(self, item_id: int, status: str) -> None:
        self._update(item_id, status=status)

    def reschedule(self, item_id: int, due: datetime) -> None:
        self._update(item_id, due_at=utc_iso(due), status="active")

    def to_memo(self, item_id: int) -> None:
        row = self.get(item_id)
        if row is None:
            return
        self._update(item_id, kind="memo", body=row["raw"] or row["body"], due_at=None, recur=None, status="active")

    def update_link(self, item_id: int, title: Optional[str], summary: Optional[str], summary_status: str) -> None:
        self._update(item_id, title=title, summary=summary, summary_status=summary_status)

    def set_link_message(self, item_id: int, message_id: int) -> None:
        self._update(item_id, tg_message_id=message_id)

    def claim_reminder(self, item_id: int, now: datetime) -> bool:
        """Atomically take a due reminder for sending. Only one caller can win."""
        stamp = utc_iso(datetime.now(timezone.utc))
        with self._conn() as c:
            cur = c.execute(
                "UPDATE items SET status = 'sending', updated_at = ? "
                "WHERE id = ? AND kind = 'reminder' AND status = 'active' AND due_at <= ?",
                (stamp, item_id, utc_iso(now)),
            )
            return cur.rowcount == 1

    def release_reminder(self, item_id: int) -> None:
        with self._conn() as c:
            c.execute("UPDATE items SET status = 'active' WHERE id = ? AND status = 'sending'", (item_id,))

    def recover_stuck_reminders(self, older_than: datetime) -> int:
        """Put back reminders whose sender died between claim and finish."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE items SET status = 'active' WHERE kind = 'reminder' AND status = 'sending' AND updated_at < ?",
                (utc_iso(older_than),),
            )
            return cur.rowcount

    def try_lease(self, name: str, holder: str, started_at: str, now: datetime, stale_after: timedelta) -> bool:
        """Heartbeat or take the lease. Newest process wins; a stale holder is replaced.
        Returns True if `holder` owns the lease afterwards."""
        beat = now.astimezone(timezone.utc).isoformat(timespec="microseconds")
        cutoff = (now - stale_after).astimezone(timezone.utc).isoformat(timespec="microseconds")
        with self._conn() as c:
            c.execute(
                "INSERT INTO lease (name, holder, started_at, beat_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(name) DO UPDATE SET holder = excluded.holder, started_at = excluded.started_at, beat_at = excluded.beat_at "
                "WHERE lease.holder = excluded.holder OR lease.beat_at < ? OR lease.started_at < excluded.started_at "
                "OR (lease.started_at = excluded.started_at AND lease.holder < excluded.holder)",
                (name, holder, started_at, beat, cutoff),
            )
            row = c.execute("SELECT holder FROM lease WHERE name = ?", (name,)).fetchone()
        return row is not None and row["holder"] == holder

    def kv_set_max(self, key: str, value: int) -> None:
        """Store an integer that only ever grows (the Telegram update offset)."""
        with self._conn() as c:
            c.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value "
                "WHERE CAST(kv.value AS INTEGER) < CAST(excluded.value AS INTEGER)",
                (key, str(value)),
            )

    def kv_claim(self, key: str, value: str) -> Optional[str]:
        """Set key to value unless it already is. Returns the previous value ("" if none),
        or None when the key already held `value` (someone else claimed it)."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
            if row is not None and row["value"] == value:
                return None
            c.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            return row["value"] if row is not None else ""

    def kv_cas(self, key: str, expected: Optional[str], value: str) -> bool:
        """Set key to value only if it still holds `expected` (None = absent)."""
        with self._conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
            if (row["value"] if row else None) != expected:
                return False
            c.execute(
                "INSERT INTO kv (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            return True

    def kv_set(self, key: str, value: str) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO kv (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))

    # ----------------------------------------------------------- parcels

    def add_parcel(
        self, number: str, alias: str, carrier: Optional[str], next_check: Optional[datetime],
        created: Optional[datetime] = None,
    ) -> int:
        now = utc_iso(created or datetime.now(timezone.utc))
        with self._conn() as c:
            return int(c.execute(
                "INSERT INTO parcels (number, carrier, alias, status, next_check, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (number, carrier, alias, "active" if carrier else "pending",
                 utc_iso(next_check) if next_check else None, now, now),
            ).lastrowid)

    def get_parcel(self, parcel_id: int) -> Optional[Row]:
        with self._conn() as c:
            return c.execute("SELECT * FROM parcels WHERE id = ?", (parcel_id,)).fetchone()

    def tracked_parcels(self) -> List[Row]:
        """pending + active, oldest first."""
        with self._conn() as c:
            return c.execute("SELECT * FROM parcels WHERE status IN ('pending', 'active') ORDER BY id").fetchall()

    def find_tracked_parcel(self, number: str) -> Optional[Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM parcels WHERE number = ? AND status IN ('pending', 'active') ORDER BY id DESC", (number,)
            ).fetchone()

    def update_parcel(self, parcel_id: int, **fields: Any) -> None:
        fields["updated_at"] = utc_iso(datetime.now(timezone.utc))
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE parcels SET {sets} WHERE id = ?", (*fields.values(), parcel_id))

    def finish_parcel(self, parcel_id: int, status: str) -> bool:
        """pending/active → status, once. False if it was already finished (by the other instance or a tap)."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE parcels SET status = ?, updated_at = ? WHERE id = ? AND status IN ('pending', 'active')",
                (status, utc_iso(datetime.now(timezone.utc)), parcel_id),
            )
            return cur.rowcount == 1

    def claim_parcel_check(self, parcel_id: int, expected: Optional[str], next_check: datetime) -> bool:
        """Move next_check forward only if nobody else did since we read it."""
        with self._conn() as c:
            cur = c.execute(
                "UPDATE parcels SET next_check = ? WHERE id = ? AND status = 'active' AND next_check IS ?",
                (utc_iso(next_check), parcel_id, expected),
            )
            return cur.rowcount == 1

    # ------------------------------------------------------------ ddays

    def add_dday(self, title: str, month: int, day: int, year: Optional[int], raw: str) -> int:
        with self._conn() as c:
            return int(c.execute(
                "INSERT INTO ddays (title, month, day, year, raw, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (title, month, day, year, raw, utc_iso(datetime.now(timezone.utc))),
            ).lastrowid)

    def get_dday(self, dday_id: int) -> Optional[Row]:
        with self._conn() as c:
            return c.execute("SELECT * FROM ddays WHERE id = ?", (dday_id,)).fetchone()

    def active_ddays(self) -> List[Row]:
        with self._conn() as c:
            return c.execute("SELECT * FROM ddays WHERE status = 'active' ORDER BY id").fetchall()

    def update_dday(self, dday_id: int, **fields: Any) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self._conn() as c:
            c.execute(f"UPDATE ddays SET {sets} WHERE id = ?", (*fields.values(), dday_id))

    def claim_dday_notice(self, dday_id: int, occurrence: str, days_before: int) -> bool:
        with self._conn() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO dday_sent (dday_id, occurrence, days_before, sent_at) VALUES (?, ?, ?, ?)",
                (dday_id, occurrence, days_before, utc_iso(datetime.now(timezone.utc))),
            )
            return cur.rowcount == 1

    def release_dday_notice(self, dday_id: int, occurrence: str, days_before: int) -> None:
        with self._conn() as c:
            c.execute(
                "DELETE FROM dday_sent WHERE dday_id = ? AND occurrence = ? AND days_before = ?",
                (dday_id, occurrence, days_before),
            )

    # ------------------------------------------------------------- reads

    def get(self, item_id: int) -> Optional[Row]:
        with self._conn() as c:
            return c.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()

    def kv_get(self, key: str) -> Optional[str]:
        with self._conn() as c:
            row = c.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def due_reminders(self, now: datetime) -> List[Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM items WHERE kind = 'reminder' AND status = 'active' AND due_at <= ? ORDER BY due_at",
                (utc_iso(now),),
            ).fetchall()

    def next_due(self) -> Optional[datetime]:
        with self._conn() as c:
            row = c.execute(
                "SELECT MIN(due_at) AS due FROM items WHERE kind = 'reminder' AND status = 'active'"
            ).fetchone()
        return from_iso(row["due"]) if row and row["due"] else None

    def reminders_between(self, start: datetime, end: datetime) -> List[Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM items WHERE kind = 'reminder' AND status = 'active' AND due_at >= ? AND due_at < ? ORDER BY due_at",
                (utc_iso(start), utc_iso(end)),
            ).fetchall()

    def upcoming_reminders(self, limit: int = 30) -> List[Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM items WHERE kind = 'reminder' AND status = 'active' ORDER BY due_at LIMIT ?", (limit,)
            ).fetchall()

    def recent(self, kind: str, limit: int = 10, status: str = "active") -> List[Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM items WHERE kind = ? AND status = ? ORDER BY id DESC LIMIT ?", (kind, status, limit)
            ).fetchall()

    def count(self, kind: str, status: str = "active") -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM items WHERE kind = ? AND status = ?", (kind, status)).fetchone()[0])

    def pending_links(self) -> List[Row]:
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM items WHERE kind = 'link' AND summary_status = 'pending' AND status != 'deleted' ORDER BY id"
            ).fetchall()

    def search(self, q: str, limit: int = 10) -> List[Row]:
        p = _like(q)
        with self._conn() as c:
            return c.execute(
                "SELECT * FROM items WHERE status != 'deleted' AND ("
                " body LIKE ? ESCAPE '\\' OR title LIKE ? ESCAPE '\\' OR url LIKE ? ESCAPE '\\' OR summary LIKE ? ESCAPE '\\'"
                ") ORDER BY id DESC LIMIT ?",
                (p, p, p, p, limit),
            ).fetchall()
