"""Two containers sharing one DB during a Hub redeploy (~15 s overlap)."""
import asyncio
from datetime import datetime, timedelta, timezone

from inbox.bot import LEASE_STALE, InboxBot
from inbox.db import DB

from test_bot import KST, Clock, FakeTelegram, make_bot

T0 = datetime(2026, 12, 9, 1, 0, tzinfo=timezone.utc)


def twin(bot: InboxBot, started_later=True) -> InboxBot:
    """A second process on the same DB, as the Hub's new container would be."""
    other = InboxBot(bot.s, DB(bot.db.path), FakeTelegram(), None, None, clock=bot._clock)
    if started_later:
        other.started_at = (datetime.fromisoformat(bot.started_at) + timedelta(seconds=5)).isoformat(timespec="microseconds")
    return other


def test_newer_instance_takes_over_and_old_one_yields(tmp_path):
    old, _, _ = make_bot(tmp_path)
    assert old.refresh_lease(T0)
    new = twin(old)
    assert new.refresh_lease(T0 + timedelta(seconds=1))
    assert not old.refresh_lease(T0 + timedelta(seconds=2))  # fresh newer holder: old stands by
    assert new.refresh_lease(T0 + timedelta(seconds=12))  # heartbeat keeps it


def test_old_instance_reclaims_when_new_one_dies(tmp_path):
    old, _, _ = make_bot(tmp_path)
    old.refresh_lease(T0)
    new = twin(old)
    new.refresh_lease(T0 + timedelta(seconds=1))  # new container claimed, then failed its health check
    assert not old.refresh_lease(T0 + timedelta(seconds=30))
    assert old.refresh_lease(T0 + timedelta(seconds=1) + LEASE_STALE + timedelta(seconds=1))


def test_reminder_is_claimed_by_exactly_one_instance(tmp_path):
    a, tg_a, clock = make_bot(tmp_path)
    b = twin(a)
    tg_b = b.tg
    a.db.add_reminder("치과", clock.now - timedelta(seconds=1), None, raw="치과")
    (row,) = a.db.due_reminders(clock.now)

    assert a.db.claim_reminder(row["id"], clock.now)
    assert not b.db.claim_reminder(row["id"], clock.now)

    a.db.release_reminder(row["id"])  # as if A's send failed
    asyncio.run(b.fire_due())
    asyncio.run(a.fire_due())
    sent = [t for _, t, _ in tg_a.sent + tg_b.sent if t.startswith("⏰ 치과")]
    assert len(sent) == 1


def test_claim_does_not_fire_a_snoozed_reminder_early(tmp_path):
    bot, _, clock = make_bot(tmp_path)
    item = bot.db.add_reminder("빨래", clock.now - timedelta(seconds=1), None, raw="빨래")
    bot.db.reschedule(item, clock.now + timedelta(minutes=10))  # snoozed after the due query ran
    assert not bot.db.claim_reminder(item, clock.now)


def test_reminder_stuck_in_sending_is_recovered(tmp_path):
    bot, _, clock = make_bot(tmp_path)
    item = bot.db.add_reminder("약", clock.now - timedelta(minutes=1), None, raw="약")
    assert bot.db.claim_reminder(item, clock.now)  # sender then got SIGKILLed
    assert bot.db.recover_stuck_reminders(datetime.now(timezone.utc) - timedelta(minutes=2)) == 0  # too recent
    assert bot.db.recover_stuck_reminders(datetime.now(timezone.utc) + timedelta(seconds=1)) == 1
    assert bot.db.get(item)["status"] == "active"


def test_pending_links_are_resumed_after_restart(tmp_path):
    first, tg, _ = make_bot(tmp_path)
    asyncio.run(first.capture("https://example.com/a"))
    (row,) = first.db.pending_links()
    assert row["tg_message_id"] == 1  # the "요약 중…" message, stored so another process can edit it

    restarted = twin(first)
    restarted.tg = tg
    restarted.is_leader = True
    asyncio.run(restarted.process_pending_links())
    assert restarted.db.get(row["id"])["summary_status"] == "failed"  # no HTTP client in tests → fetch fails
    assert tg.edits and tg.edits[-1][0] == 1


def test_followers_do_not_process_links(tmp_path):
    bot, _, _ = make_bot(tmp_path)
    asyncio.run(bot.capture("https://example.com/b"))
    bot.is_leader = False
    asyncio.run(bot.process_pending_links())
    assert len(bot.db.pending_links()) == 1


def test_offset_never_goes_backwards(tmp_path):
    bot, _, _ = make_bot(tmp_path)
    bot.db.kv_set_max("tg_offset", 10)
    bot.db.kv_set_max("tg_offset", 7)  # a slower instance finishing an older batch
    assert bot.db.kv_get("tg_offset") == "10"


def test_briefing_sent_once_across_instances(tmp_path):
    a, tg_a, clock = make_bot(tmp_path, now=datetime(2026, 12, 9, 8, 0, 5, tzinfo=KST))
    b = twin(a)
    asyncio.run(a.maybe_briefing())
    asyncio.run(b.maybe_briefing())
    briefings = [t for _, t, _ in tg_a.sent + b.tg.sent if "브리핑" in t]
    assert len(briefings) == 1
