"""/server and state-change alerts against F1's status.json (schema 1)."""
import asyncio
import copy
import json
import os
from datetime import datetime, timedelta, timezone

from inbox.bot import InboxBot
from inbox.db import DB

from test_bot import KST, FakeTelegram, make_bot

NOW = datetime(2026, 12, 9, 18, 10, 30, tzinfo=KST)  # = 09:10:30Z

SPEC = {
    "schema": 1,
    "generated_at": "2026-12-09T09:10:00Z",
    "host": {"uptime_s": 8520, "load": [0.12, 0.30, 0.31], "cpus": 12,
             "mem": {"total_mb": 19270, "available_mb": 16400, "swap_used_mb": 0},
             "disk": {"/": {"used_pct": 9, "avail_gb": 408}},
             "reboot_required": False, "reboot_pkgs": []},
    "containers": [
        {"name": "ollama", "state": "running", "health": None, "restart_count": 0,
         "oom_killed": False, "started_at": "2026-12-09T08:35:30Z", "image": "sha256:1cabd20e…"},
        {"name": "web-1795602720796", "app": "study.hgu.app", "state": "running", "restart_count": 0},
    ],
    "backups": {"mysql": {"last_ok": "2026-12-08T18:30:02Z", "stale": False},
                "npm": {"last_ok": "2026-12-08T18:45:01Z", "stale": False},
                "study": {"last_ok": "2026-12-08T18:45:03Z", "stale": False}},
    "certs": [{"name": "npm-56", "domains": ["gotgot.hgu.app"], "not_after": "2027-03-08T00:00:00Z",
               "days_left": 89, "warn": False}],
    "unattended_upgrades": {"last_run": "2026-12-09T05:50:16Z", "result": "success"},
    "errors": [],
}


def status(clock_now, **changes):
    data = copy.deepcopy(SPEC)
    data["generated_at"] = (clock_now - timedelta(seconds=30)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for path, value in changes.items():  # "host.disk./.used_pct" style keys use "__" as separator
        keys = path.split("__")
        target = data
        for k in keys[:-1]:
            target = target[int(k)] if isinstance(target, list) else target[k]
        last = keys[-1]
        if isinstance(target, list):
            target[int(last)] = value
        else:
            target[last] = value
    return data


def write(bot, data, raw=None):
    path = bot.s.status_path
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(raw if raw is not None else json.dumps(data))
    os.replace(tmp, path)


def alerts(tg):
    return [t for _, t, _ in tg.sent if "서버 알림" in t]


def tick(bot):
    asyncio.run(bot.check_server())


def setup(tmp_path):
    bot, tg, clock = make_bot(tmp_path, now=NOW)
    return bot, tg, clock


# ---------------------------------------------------------------- /server


def test_summary_of_spec_example(tmp_path):
    bot, _, clock = setup(tmp_path)
    write(bot, SPEC)
    text = bot.server_summary()
    assert "12/09 18:10 수집 (30초 전)" in text  # UTC → Asia/Seoul
    assert "✅ 이상 없음" in text
    assert "study.hgu.app" in text and "web-1795602720796" not in text  # app name instead of container name
    assert "가동 2시간 22분 · 부하 0.12 / 0.30 / 0.31 (12코어)" in text
    assert "메모리 여유 16.0 / 18.8GB · 스왑 0MB" in text
    assert "디스크 / 9% 사용 · 여유 408GB" in text
    assert "재부팅 필요: 아니요" in text
    assert "컨테이너</b> 2/2 실행 중" in text
    assert "mysql 12/09 03:30" in text  # 18:30Z → 03:30 KST next day
    assert "gotgot.hgu.app 89일" in text
    assert "자동 업데이트</b> 12/09 14:50 · success" in text


def test_nulls_are_shown_as_unknown(tmp_path):
    bot, _, clock = setup(tmp_path)
    data = status(clock.now)
    data["host"]["mem"] = None
    data["host"]["disk"]["/"]["used_pct"] = None
    data["host"]["reboot_required"] = None
    data["containers"][0]["state"] = None
    data["backups"]["npm"]["last_ok"] = None
    data["errors"] = ["mem: permission denied"]
    write(bot, data)
    text = bot.server_summary()
    assert "메모리 여유 모름" in text
    assert "디스크 / 모름 사용" in text
    assert "재부팅 필요: 모름" in text
    assert "ollama (모름)" in text
    assert "npm 모름" in text
    assert "수집 오류 1개: mem: permission denied" in text
    assert "✅ 이상 없음" in text  # unknown is not a problem
    tick(bot)
    assert alerts(bot.tg) == []


def test_missing_file(tmp_path):
    bot, tg, _ = setup(tmp_path)
    assert "상태 수집이 아직 설정되지 않았어요" in bot.server_summary()
    tick(bot)
    assert alerts(tg) == []


def test_stale_file_is_flagged(tmp_path):
    bot, _, clock = setup(tmp_path)
    data = status(clock.now)
    data["generated_at"] = "2026-12-09T09:05:00Z"  # 5.5 min old
    write(bot, data)
    assert "상태 수집 멈춤" in bot.server_summary()


# ----------------------------------------------------------------- alerts


def collect(bot, clock, data=None, **changes):
    """One collection: a minute later, a new status.json (new generated_at), then one bot tick."""
    clock.now += timedelta(minutes=1)
    write(bot, data if data is not None else status(clock.now, **changes))
    tick(bot)


def test_alert_needs_two_collections_and_so_does_recovery(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)
    assert alerts(tg) == []

    collect(bot, clock, containers__1__state="exited")
    tick(bot)  # same file seen again: still one collection
    assert alerts(tg) == []
    collect(bot, clock, containers__1__state="exited")
    tick(bot)  # same problem again: no repeat
    (alert,) = alerts(tg)
    assert "이상</b>: study.hgu.app — exited 상태" in alert
    collect(bot, clock, containers__1__state="exited")
    assert len(alerts(tg)) == 1

    collect(bot, clock)
    tick(bot)
    assert len(alerts(tg)) == 1  # one healthy collection is not a recovery yet
    assert "🟢 study.hgu.app" in bot.server_summary()  # /server is not debounced
    collect(bot, clock)
    assert len(alerts(tg)) == 2 and "회복</b>: study.hgu.app" in alerts(tg)[-1]


def test_one_collection_blip_during_hub_build_is_not_alerted(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)
    collect(bot, clock, containers__1__state="exited")  # a build shows the container exited for a second
    assert "🔴 study.hgu.app (exited)" in bot.server_summary()  # shown right away on /server
    collect(bot, clock)
    collect(bot, clock, containers__1__state="exited")  # not consecutive with the first one
    collect(bot, clock)
    assert alerts(tg) == []


def test_recovery_blip_does_not_send_a_recovery(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock, containers__1__state="exited")
    collect(bot, clock, containers__1__state="exited")
    assert len(alerts(tg)) == 1
    collect(bot, clock)  # running for one collection only
    collect(bot, clock, containers__1__state="exited")
    collect(bot, clock, containers__1__state="exited")
    assert len(alerts(tg)) == 1  # neither a recovery nor a second "broken"


def test_restart_count_increase_is_a_problem_until_quiet(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)
    collect(bot, clock, containers__0__restart_count=2)
    collect(bot, clock, containers__0__restart_count=2)
    (alert,) = alerts(tg)
    assert "ollama — 재시작 횟수 증가 (2회)" in alert
    tick(bot)
    assert len(alerts(tg)) == 1

    clock.now += timedelta(minutes=10)
    collect(bot, clock, containers__0__restart_count=2)
    collect(bot, clock, containers__0__restart_count=2)
    assert "회복</b>: ollama" in alerts(tg)[-1]


def test_redeploy_resets_restart_count_without_alert(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock, containers__1__restart_count=3)
    collect(bot, clock, containers__1__name="web-1796900000000", containers__1__restart_count=0)
    collect(bot, clock, containers__1__name="web-1796900000000", containers__1__restart_count=0)
    assert alerts(tg) == []


def test_old_container_during_redeploy_overlap_is_ignored(tmp_path):
    bot, tg, clock = setup(tmp_path)
    for _ in range(2):
        clock.now += timedelta(minutes=1)
        data = status(clock.now)
        data["containers"][1].update(started_at="2026-12-08T00:00:00Z", state="exited")
        data["containers"].append({"name": "web-1796900000000", "app": "study.hgu.app", "state": "running",
                                   "restart_count": 0, "started_at": "2026-12-09T09:09:00Z"})
        collect(bot, clock, data)
    assert alerts(tg) == []
    assert "컨테이너</b> 2/2 실행 중" in bot.server_summary()


def test_each_rule_from_the_spec(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)

    def broken():
        data = status(clock.now + timedelta(minutes=1))
        data["host"]["disk"]["/"]["used_pct"] = 85
        data["host"]["reboot_required"] = True
        data["host"]["reboot_pkgs"] = ["linux-image-6.17"]
        data["backups"]["mysql"]["stale"] = True
        data["certs"][0].update(warn=True, days_left=12)
        data["containers"][0]["oom_killed"] = True
        return data

    collect(bot, clock, broken())
    collect(bot, clock, broken())
    (alert,) = alerts(tg)
    for expected in ("디스크 / — 85% 사용", "재부팅 필요 — linux-image-6.17", "백업 mysql — 마지막 성공",
                     "인증서 gotgot.hgu.app — 12일 남음", "ollama — 메모리 부족으로 종료됨(OOM)"):
        assert expected in alert, expected

    for _ in range(2):
        data = broken()
        data["host"]["disk"]["/"]["used_pct"] = 84
        collect(bot, clock, data)
    assert alerts(tg)[-1].count("회복") == 1 and "회복</b>: 디스크 /" in alerts(tg)[-1]


def test_collection_stopped_freezes_checks_and_alerts_once(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock, containers__1__state="exited")
    collect(bot, clock, containers__1__state="exited")
    assert len(alerts(tg)) == 1

    clock.now += timedelta(minutes=10)
    old = status(clock.now)  # says study recovered, but the data is old
    old["generated_at"] = "2026-12-09T09:05:00Z"
    write(bot, old)
    tick(bot)
    tick(bot)
    assert len(alerts(tg)) == 2  # the collector problem is not debounced: nothing new to wait for
    assert "상태 수집 — 멈춤 · 마지막 수집 17분 전" in alerts(tg)[-1]
    assert "회복" not in alerts(tg)[-1]

    collect(bot, clock)
    assert len(alerts(tg)) == 2
    collect(bot, clock)
    last = alerts(tg)[-1]
    assert "회복</b>: 상태 수집" in last and "회복</b>: study.hgu.app" in last


def test_half_confirmed_problem_survives_a_collection_stop(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)
    collect(bot, clock, containers__1__state="exited")  # seen once
    clock.now += timedelta(minutes=4)
    tick(bot)  # collection stopped
    assert "상태 수집" in alerts(tg)[-1]
    collect(bot, clock, containers__1__state="exited")  # the next collection agrees
    assert "이상</b>: study.hgu.app" in alerts(tg)[-1]


def test_file_disappearing_after_it_was_seen(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)
    os.remove(bot.s.status_path)
    tick(bot)
    assert "상태 파일이 사라졌어요" in alerts(tg)[-1]


def test_half_written_file_is_retried_not_alerted(tmp_path):
    bot, tg, clock = setup(tmp_path)
    write(bot, status(clock.now))
    tick(bot)
    write(bot, None, raw='{"schema": 1, "gener')
    tick(bot)
    assert alerts(tg) == []


def test_unknown_schema_is_a_collector_problem(tmp_path):
    bot, tg, clock = setup(tmp_path)
    write(bot, status(clock.now))
    tick(bot)
    write(bot, status(clock.now, schema=2))
    tick(bot)
    assert "지원하지 않는 schema: 2" in alerts(tg)[-1]


def test_two_instances_alert_once(tmp_path):
    a, tg_a, clock = setup(tmp_path)
    b = InboxBot(a.s, DB(a.db.path), FakeTelegram(), None, None, clock=clock)
    collect(a, clock)
    collect(a, clock, containers__1__state="exited")
    tick(b)
    collect(a, clock, containers__1__state="exited")
    tick(b)
    assert len(alerts(tg_a)) + len(alerts(b.tg)) == 1


def test_failed_send_is_retried(tmp_path):
    bot, tg, clock = setup(tmp_path)
    collect(bot, clock)
    collect(bot, clock, containers__1__state="exited")
    tg.fail_send = True
    collect(bot, clock, containers__1__state="exited")
    tg.fail_send = False
    tick(bot)
    assert len(alerts(tg)) == 1


def test_server_command(tmp_path):
    bot, tg, clock = setup(tmp_path)
    write(bot, status(clock.now))
    asyncio.run(bot.handle_update({"update_id": 1, "message": {"chat": {"id": 42}, "text": "/server"}}))
    assert "서버 상태" in tg.sent[-1][1]


def test_hub_containers_get_friendly_names(tmp_path):
    bot, _, clock = setup(tmp_path)
    data = status(clock.now)
    data["containers"] += [
        {"name": "hub-backend-app", "app": "api.hgu.app", "state": "running"},
        {"name": "hub-frontend-app", "app": "hgu.app, www.hgu.app", "state": "exited"},
    ]
    write(bot, data)
    text = bot.server_summary()
    assert "🟢 Hub 서버 (api.hgu.app)" in text
    assert "🔴 Hub 화면 (hgu.app, www.hgu.app) (exited)" in text
    assert "hub-backend-app" not in text and "hub-frontend-app" not in text
    assert "study.hgu.app" in text  # others unchanged
    tick(bot)
    clock.now += timedelta(minutes=1)
    data["generated_at"] = status(clock.now)["generated_at"]
    write(bot, data)
    tick(bot)
    assert "Hub 화면 (hgu.app, www.hgu.app) — exited 상태" in alerts(bot.tg)[-1]


def test_hub_container_without_app_has_no_brackets(tmp_path):
    bot, _, clock = setup(tmp_path)
    data = status(clock.now)
    data["containers"].append({"name": "hub-backend-app", "state": "running"})
    write(bot, data)
    assert "🟢 Hub 서버\n" in bot.server_summary()


# unattended_upgrades block from F1's real status.json (generated_at 2026-12-09T10:41:40Z)
REAL_UU = {
    "timer_last": "Wed 2026-12-09 06:32:33 UTC",
    "timer_next": "Wed 2026-12-09 20:10:12 UTC",
    "last_check": {"at": "2026-12-08T06:37:07Z", "result": "nothing_to_do", "packages": []},
    "last_installed": {
        "at": "2026-12-04T06:11:44Z",
        "result": "installed",
        "packages": [
            "bsdextrautils", "bsdutils", "eject", "fdisk", "libblkid1", "libfdisk1",
            "liblastlog2-2", "libmount1", "libperl5.40", "libsmartcols1", "libssl3t64",
            "libuuid1", "login", "mount", "openssl", "openssl-provider-legacy", "perl",
            "perl-base", "perl-modules-5.40", "rsyslog", "util-linux", "util-linux-extra",
            "uuid-runtime",
        ],
    },
    "last_run": "2026-12-08T06:37:07Z",
    "result": "설치할 것 없음",
}


def summary_with_uu(tmp_path, uu):
    bot, _, clock = setup(tmp_path)
    data = status(clock.now)
    data["unattended_upgrades"] = uu
    write(bot, data)
    return bot.server_summary()


def test_unattended_upgrades_real_block(tmp_path):
    text = summary_with_uu(tmp_path, copy.deepcopy(REAL_UU))
    assert "자동 업데이트</b> 확인 12/08 15:37 · 설치할 것 없음 · 마지막 설치 12/04 15:11 (23개)" in text
    assert "UTC" not in text  # timer_last / timer_next are not shown


def test_unattended_upgrades_result_codes_in_korean(tmp_path):
    uu = copy.deepcopy(REAL_UU)
    uu["last_check"].update(result="installed", packages=["openssl"])
    assert "확인 12/08 15:37 · 설치함 · 마지막 설치" in summary_with_uu(tmp_path, uu)


def test_unattended_upgrades_nulls(tmp_path):
    uu = copy.deepcopy(REAL_UU)
    uu["last_installed"] = None
    uu["last_check"]["result"] = "some_new_code"
    text = summary_with_uu(tmp_path, uu)
    assert "확인 12/08 15:37 · some_new_code · 마지막 설치 모름" in text
    assert "(0개)" not in text and "(23개)" not in text


def test_unattended_upgrades_old_format(tmp_path):
    text = summary_with_uu(tmp_path, {"last_run": "2026-12-08T06:37:07Z", "result": "nothing_to_do"})
    assert "자동 업데이트</b> 12/08 15:37 · 설치할 것 없음" in text


# ------------------------------------------------------------- monitoring group

MONITORING = ["grafana", "prometheus", "cadvisor", "node-exporter", "blackbox"]


def with_monitoring(clock_now, skip=(), **overrides):
    data = status(clock_now)
    for name in MONITORING:
        if name in skip:
            continue
        c = {"name": name, "app": None, "state": "running", "health": "healthy", "restart_count": 0,
             "started_at": "2026-12-09T08:00:00Z"}
        c.update(overrides.get(name, {}))
        data["containers"].append(c)
    return data


def container_section(text):
    return text.split("<b>컨테이너</b>")[1].split("\n\n")[0]


def test_monitoring_all_fine_is_one_line(tmp_path):
    bot, _, clock = setup(tmp_path)
    write(bot, with_monitoring(clock.now))
    sec = container_section(bot.server_summary())
    assert sec.startswith(" 7/7 실행 중")
    assert "🟢 모니터링 (5/5)" in sec
    assert not any(n in sec for n in MONITORING)
    assert sec.strip().splitlines()[-1] == "🟢 모니터링 (5/5)"  # after the others


def test_monitoring_one_exited(tmp_path):
    bot, _, clock = setup(tmp_path)
    write(bot, with_monitoring(clock.now, grafana={"state": "exited"}))
    sec = container_section(bot.server_summary())
    assert " 6/7 실행 중" in sec
    assert "🟡 모니터링 (4/5)" in sec and "🔴 grafana (exited)" in sec
    assert "prometheus" not in sec


def test_monitoring_one_unhealthy(tmp_path):
    bot, _, clock = setup(tmp_path)
    write(bot, with_monitoring(clock.now, cadvisor={"health": "unhealthy"}))
    text = bot.server_summary()
    sec = container_section(text)
    assert "🟡 모니터링 (4/5)" in sec and "🔴 cadvisor (unhealthy)" in sec
    assert " 7/7 실행 중" in sec


def test_monitoring_one_missing(tmp_path):
    bot, _, clock = setup(tmp_path)
    write(bot, with_monitoring(clock.now, skip=("cadvisor",)))
    sec = container_section(bot.server_summary())
    assert "🟡 모니터링 (4/5)" in sec and "⚪ cadvisor (없음)" in sec
    assert " 6/6 실행 중" in sec


def test_no_monitoring_containers_keeps_old_output(tmp_path):
    bot, _, clock = setup(tmp_path)
    write(bot, status(clock.now))
    sec = container_section(bot.server_summary())
    assert "모니터링" not in sec
    assert "🟢 ollama" in sec and "🟢 study.hgu.app" in sec


def test_monitoring_containers_still_alert_individually(tmp_path):
    bot, tg, clock = setup(tmp_path)
    write(bot, with_monitoring(clock.now))
    tick(bot)
    for _ in range(2):
        clock.now += timedelta(minutes=1)
        write(bot, with_monitoring(clock.now, grafana={"state": "exited"}))
        tick(bot)
    assert any("grafana — exited 상태" in t for t in alerts(tg))
