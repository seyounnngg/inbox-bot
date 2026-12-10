"""F1 status.json (schema 1) → /server summary and state-change alerts.

The file is rewritten atomically every minute by a root timer on F1; the bot only reads it.
All timestamps in it are UTC. Any value may be null when its collector failed (reason in
"errors"); null is shown as "모름" and never counts as a problem.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

SCHEMA = 1
STALE_AFTER = timedelta(minutes=3)       # generated_at older than this → collection stopped
DISK_ALERT_PCT = 85
RESTART_QUIET = timedelta(minutes=10)    # a restart_count increase stays a problem this long
COLLECTOR_KEY = "collector"
UNKNOWN = "모름"
# Friendly names for containers, by container name or app. The domain, when known, goes in brackets.
DISPLAY_NAMES = {"hub-backend-app": "Hub 서버", "hub-frontend-app": "Hub 화면"}
# F1's docker compose project "monitoring": shown in /server as one line when all are fine.
MONITORING = ("grafana", "prometheus", "cadvisor", "node-exporter", "blackbox")


def parse_utc(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def _num(x: Any) -> Optional[float]:
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def ago(delta: Optional[timedelta]) -> str:
    if delta is None:
        return UNKNOWN
    s = max(int(delta.total_seconds()), 0)
    if s < 60:
        return f"{s}초 전"
    if s < 3600:
        return f"{s // 60}분 전"
    if s < 86400:
        return f"{s // 3600}시간 {s % 3600 // 60}분 전"
    return f"{s // 86400}일 전"


def duration(seconds: float) -> str:
    s = int(seconds)
    if s < 3600:
        return f"{s // 60}분"
    if s < 86400:
        return f"{s // 3600}시간 {s % 3600 // 60}분"
    return f"{s // 86400}일 {s % 86400 // 3600}시간"


def local(dt: Optional[datetime], tz: ZoneInfo) -> str:
    return f"{dt.astimezone(tz):%m/%d %H:%M}" if dt else UNKNOWN


# --------------------------------------------------------------------- loading


@dataclass
class Status:
    exists: bool
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None             # file present but unusable
    generated_at: Optional[datetime] = None
    age: Optional[timedelta] = None         # now - generated_at (or file mtime when unreadable)
    transient: bool = False                 # unreadable JSON: may have been caught mid-write

    @property
    def stale(self) -> bool:
        return self.exists and (self.age is None or self.age > STALE_AFTER)


def load(path: str, now: datetime) -> Status:
    try:
        mtime = datetime.fromtimestamp(os.stat(path).st_mtime, tz=timezone.utc)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return Status(exists=False)
    except (OSError, ValueError) as e:
        try:
            age: Optional[timedelta] = now - datetime.fromtimestamp(os.stat(path).st_mtime, tz=timezone.utc)
        except OSError:
            age = None
        return Status(
            exists=True, error="JSON 형식 오류" if isinstance(e, ValueError) else type(e).__name__, age=age, transient=True
        )
    if not isinstance(data, dict):
        return Status(exists=True, error="JSON 형식 오류", age=now - mtime)
    if data.get("schema") != SCHEMA:
        return Status(exists=True, data=data, error=f"지원하지 않는 schema: {data.get('schema')!r}", age=now - mtime)
    gen = parse_utc(data.get("generated_at"))
    return Status(exists=True, data=data, generated_at=gen, age=(max(now - gen, timedelta(0)) if gen else None))


# ------------------------------------------------------------------ evaluation


@dataclass
class Problem:
    key: str
    label: str
    detail: str


def _pick_containers(raw: List[Any]) -> Dict[str, Dict[str, Any]]:
    """One entry per display key (app or name). During a Hub redeploy the old and
    new container share an app name for a moment; keep the newest (running wins ties)."""
    best: Dict[str, Dict[str, Any]] = {}
    for c in raw:
        if not isinstance(c, dict) or not c.get("name"):
            continue
        key = str(c.get("app") or c["name"])
        cur = best.get(key)
        rank = (parse_utc(c.get("started_at")) or datetime.min.replace(tzinfo=timezone.utc), c.get("state") == "running")
        if cur is None or rank > cur["_rank"]:
            best[key] = dict(c, _rank=rank)
    return best


def _domains(app: Any) -> Optional[str]:
    """The Hub "app" field holds the app's domain(s): "study.hgu.app" or "hgu.app, www.hgu.app"."""
    if not isinstance(app, str):
        return None
    parts = [p.strip() for p in app.split(",") if p.strip()]
    if not parts or not all("." in p and " " not in p for p in parts):
        return None
    return ", ".join(parts)


def display_name(key: str, c: Dict[str, Any]) -> str:
    """'Hub 화면 (hgu.app, www.hgu.app)' for known containers; otherwise the key (app or name) as before."""
    name = DISPLAY_NAMES.get(key) or DISPLAY_NAMES.get(str(c.get("name") or ""))
    if not name:
        return key
    domain = _domains(c.get("app"))
    return f"{name} ({domain})" if domain else name


def evaluate(status: Status, memory: Dict[str, Any], now: datetime) -> Tuple[Dict[str, Problem], Dict[str, Any]]:
    """Problems in a fresh, readable status, and the updated restart_count memory
    ({display key: {"name", "restart_count", "last_increase"}})."""
    data = status.data
    host = _dict(data.get("host"))
    problems: Dict[str, Problem] = {}
    new_memory: Dict[str, Any] = {}

    for key, c in _pick_containers(_list(data.get("containers"))).items():
        name = str(c["name"])
        prev = _dict(memory.get(key))
        rc = c.get("restart_count") if isinstance(c.get("restart_count"), int) else None
        same = prev.get("name") == name  # a new name means the container was recreated: rc restarts at 0
        last_increase = prev.get("last_increase") if same else None
        if same and rc is not None and isinstance(prev.get("restart_count"), int) and rc > prev["restart_count"]:
            last_increase = now.astimezone(timezone.utc).isoformat(timespec="seconds")
        new_memory[key] = {
            "name": name,
            "restart_count": rc if rc is not None else (prev.get("restart_count") if same else None),
            "last_increase": last_increase,
        }
        reasons = []
        state = c.get("state")
        if isinstance(state, str) and state != "running":
            reasons.append(f"{state} 상태")
        if c.get("oom_killed") is True:
            reasons.append("메모리 부족으로 종료됨(OOM)")
        inc = parse_utc(last_increase)
        if inc and now - inc < RESTART_QUIET:
            reasons.append(f"재시작 횟수 증가 ({rc}회)")
        if reasons:
            problems[f"container:{key}"] = Problem(f"container:{key}", display_name(key, c), ", ".join(reasons))

    for mount, d in _dict(host.get("disk")).items():
        pct = _num(_dict(d).get("used_pct"))
        if pct is not None and pct >= DISK_ALERT_PCT:
            avail = _num(_dict(d).get("avail_gb"))
            extra = f" (여유 {avail:g}GB)" if avail is not None else ""
            problems[f"disk:{mount}"] = Problem(f"disk:{mount}", f"디스크 {mount}", f"{pct:g}% 사용{extra}")

    if host.get("reboot_required") is True:
        pkgs = [str(p) for p in _list(host.get("reboot_pkgs"))]
        detail = ", ".join(pkgs[:5]) + (" …" if len(pkgs) > 5 else "") if pkgs else "패키지 업데이트 후"
        problems["reboot"] = Problem("reboot", "재부팅 필요", detail)

    for name, b in _dict(data.get("backups")).items():
        if _dict(b).get("stale") is True:
            last = parse_utc(_dict(b).get("last_ok"))
            problems[f"backup:{name}"] = Problem(
                f"backup:{name}", f"백업 {name}", f"마지막 성공 {ago(now - last) if last else UNKNOWN}"
            )

    for cert in _list(data.get("certs")):
        cert = _dict(cert)
        if cert.get("warn") is True:
            domains = [str(x) for x in _list(cert.get("domains"))]
            label = f"인증서 {domains[0] if domains else cert.get('name', '?')}"
            days = _num(cert.get("days_left"))
            key = f"cert:{cert.get('name') or label}"
            problems[key] = Problem(key, label, f"{days:g}일 남음" if days is not None else f"만료 {UNKNOWN}")

    return problems, new_memory


def collector_problem(status: Status) -> Problem:
    if not status.exists:
        detail = "상태 파일이 사라졌어요"
    elif status.error and not status.stale:
        detail = status.error
    else:
        detail = f"멈춤 · 마지막 수집 {ago(status.age)}"
    return Problem(COLLECTOR_KEY, "상태 수집", detail)


# ----------------------------------------------------------------- formatting


def summary_text(status: Status, problems: Dict[str, Problem], now: datetime, tz: ZoneInfo) -> str:
    """HTML for /server."""
    if not status.exists:
        return "🖥 <b>서버 상태</b>\n상태 수집이 아직 설정되지 않았어요."
    head = "🖥 <b>서버 상태</b>"
    if status.generated_at:
        head += f" · {local(status.generated_at, tz)} 수집 ({ago(status.age)})"
    lines = [head]
    if status.error:
        lines.append(f"⚠️ 상태 파일을 읽지 못했어요 ({escape(status.error)})")
        return "\n".join(lines)
    if status.stale:
        lines.append(f"⚠️ <b>상태 수집 멈춤</b> — 마지막 수집 {ago(status.age)}. 아래는 그때 기준이에요.")

    found = [p for k, p in problems.items() if k != COLLECTOR_KEY]
    if found:
        lines.append(f"\n❗ <b>이상 {len(found)}개</b>")
        lines += [f"• {escape(p.label)} — {escape(p.detail)}" for p in found]
    else:
        lines.append("\n✅ 이상 없음")

    data = status.data
    host = _dict(data.get("host"))
    lines.append("\n<b>호스트</b>")
    up = _num(host.get("uptime_s"))
    load = [_num(x) for x in _list(host.get("load"))]
    cpus = _num(host.get("cpus"))
    load_txt = " / ".join(f"{x:.2f}" if x is not None else UNKNOWN for x in load) if load else UNKNOWN
    lines.append(
        f"가동 {duration(up) if up is not None else UNKNOWN} · 부하 {load_txt}"
        + (f" ({cpus:g}코어)" if cpus is not None else "")
    )
    mem = _dict(host.get("mem"))
    avail, total, swap = _num(mem.get("available_mb")), _num(mem.get("total_mb")), _num(mem.get("swap_used_mb"))
    mem_txt = f"{avail / 1024:.1f} / {total / 1024:.1f}GB" if avail is not None and total is not None else UNKNOWN
    lines.append(f"메모리 여유 {mem_txt} · 스왑 {f'{swap:g}MB' if swap is not None else UNKNOWN}")
    disks = _dict(host.get("disk"))
    if disks:
        for mount, d in disks.items():
            d = _dict(d)
            pct, av = _num(d.get("used_pct")), _num(d.get("avail_gb"))
            lines.append(
                f"디스크 {escape(str(mount))} {f'{pct:g}%' if pct is not None else UNKNOWN} 사용"
                + (f" · 여유 {av:g}GB" if av is not None else "")
            )
    else:
        lines.append(f"디스크 {UNKNOWN}")
    rr = host.get("reboot_required")
    lines.append("재부팅 필요: " + ("예" if rr is True else "아니요" if rr is False else UNKNOWN))

    containers = _pick_containers(_list(data.get("containers")))
    running = sum(1 for c in containers.values() if c.get("state") == "running")
    lines.append(f"\n<b>컨테이너</b> {running}/{len(containers)} 실행 중")
    for key, c in sorted(containers.items()):
        if key in MONITORING:
            continue
        state = c.get("state")
        icon = "🔴" if f"container:{key}" in problems else ("🟢" if state == "running" else "⚪")
        extra = "" if state == "running" else f" ({escape(str(state)) if state else UNKNOWN})"
        lines.append(f"{icon} {escape(display_name(key, c))}{extra}")
    lines += monitoring_lines(containers, problems)

    backups = _dict(data.get("backups"))
    if backups:
        parts = []
        for name, b in backups.items():
            b = _dict(b)
            mark = "⚠️" if b.get("stale") is True else ""
            parts.append(f"{escape(str(name))} {local(parse_utc(b.get('last_ok')), tz)}{mark}")
        lines.append("\n<b>백업</b> " + " · ".join(parts))

    certs = [_dict(c) for c in _list(data.get("certs"))]
    if certs:
        certs.sort(key=lambda c: _num(c.get("days_left")) if _num(c.get("days_left")) is not None else 1e9)
        parts = []
        for c in certs[:5]:
            domains = _list(c.get("domains"))
            days = _num(c.get("days_left"))
            parts.append(f"{escape(str(domains[0] if domains else c.get('name', '?')))} {f'{days:g}일' if days is not None else UNKNOWN}")
        lines.append("<b>인증서</b> " + " · ".join(parts) + (" …" if len(certs) > 5 else ""))

    uu = _dict(data.get("unattended_upgrades"))
    if uu:
        lines.append(f"<b>자동 업데이트</b> {upgrades_text(uu, tz)}")

    errors = _list(data.get("errors"))
    if errors:
        shown = "; ".join(escape(str(e))[:80] for e in errors[:3])
        lines.append(f"\n⚠️ 수집 오류 {len(errors)}개: {shown}" + (" …" if len(errors) > 3 else ""))
    return "\n".join(lines)


def monitoring_lines(containers: Dict[str, Dict[str, Any]], problems: Dict[str, Problem]) -> List[str]:
    """The monitoring stack as one line ('🟢 모니터링 (5/5)'), plus a line for each one that
    is not fine. Nothing when none of them is in the file (collectors from before the stack)."""
    if not any(name in containers for name in MONITORING):
        return []
    ok = 0
    bad: List[str] = []
    for name in MONITORING:
        c = containers.get(name)
        if c is None:
            bad.append(f"⚪ {escape(name)} (없음)")
            continue
        state = c.get("state")
        if state == "running" and f"container:{name}" not in problems and c.get("health") != "unhealthy":
            ok += 1
            continue
        if state != "running":
            extra = f" ({escape(str(state)) if state else UNKNOWN})"
        elif c.get("health") == "unhealthy":
            extra = " (unhealthy)"
        else:
            extra = ""
        bad.append(f"🔴 {escape(name)}{extra}")
    head = f"{'🟢' if ok == len(MONITORING) else '🟡'} 모니터링 ({ok}/{len(MONITORING)})"
    return [head] + bad


UPGRADE_RESULTS = {"nothing_to_do": "설치할 것 없음", "installed": "설치함", "error": "오류", "failed": "실패"}


def _upgrade_result(code: Any) -> Optional[str]:
    if not isinstance(code, str) or not code:
        return None
    return UPGRADE_RESULTS.get(code, code)  # unknown codes (and the legacy Korean "result") shown as is


def upgrades_text(uu: Dict[str, Any], tz: ZoneInfo) -> str:
    """'확인 12/08 15:37 · 설치할 것 없음 · 마지막 설치 12/04 15:11 (23개)'.

    last_check / last_installed are {"at", "result", "packages"}; the top-level
    last_run / result keys are only read for collectors from before that."""
    if "last_check" not in uu and "last_installed" not in uu:  # old collector: one run, one result
        text = local(parse_utc(uu.get("last_run")), tz)
        result = _upgrade_result(uu.get("result"))
        return text + (f" · {escape(result)}" if result else "")

    check = uu.get("last_check")
    if isinstance(check, dict):
        check_at, result = parse_utc(check.get("at")), _upgrade_result(check.get("result"))
    else:
        check_at, result = parse_utc(check), None
    check_at = check_at or parse_utc(uu.get("last_run"))
    result = result or _upgrade_result(uu.get("result"))

    inst = uu.get("last_installed")
    count: Optional[int] = None
    if isinstance(inst, dict):
        inst_at = parse_utc(inst.get("at"))
        if isinstance(inst.get("packages"), list):
            count = len(inst["packages"])
    else:
        inst_at = parse_utc(inst)

    parts = [f"확인 {local(check_at, tz)}"]
    if result:
        parts.append(escape(result))
    parts.append(f"마지막 설치 {local(inst_at, tz)}" + (f" ({count}개)" if count and inst_at else ""))
    return " · ".join(parts)


def alert_text(broken: List[Problem], recovered: List[str]) -> Optional[str]:
    if not broken and not recovered:
        return None
    lines = ["🖥 <b>서버 알림</b>"]
    lines += [f"🔴 <b>이상</b>: {escape(p.label)} — {escape(p.detail)}" for p in broken]
    lines += [f"✅ <b>회복</b>: {escape(label)}" for label in recovered]
    return "\n".join(lines) + "\n\n/server 로 전체 보기"
