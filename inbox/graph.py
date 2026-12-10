"""F1 metrics.json (schema 1) → /graph: one PNG (CPU, memory, site response times) and a caption.

F1's inbox-metrics.timer rewrites the file atomically every 5 minutes from Prometheus; the bot
only reads it. Timestamps are unix seconds (UTC); missing samples are simply absent, so lines
are broken wherever two points are more than 2 × step apart.
matplotlib is imported on first render (it is heavy), and rendering runs in a worker thread.
"""
from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from html import escape
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from .server_status import ago, parse_utc

SCHEMA = 1
MAX_BYTES = 1024 * 1024
STALE_AFTER = timedelta(minutes=15)
DEFAULT_STEP = 300
NO_FILE = "그래프 데이터가 아직 없어요 (서버의 inbox-metrics 타이머 확인)"

Points = List[Tuple[int, float]]


@dataclass
class Metrics:
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None             # message to send instead of a graph
    generated_at: Optional[datetime] = None
    age: Optional[timedelta] = None

    @property
    def stale(self) -> bool:
        return self.age is None or self.age > STALE_AFTER


def _dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _num(x: Any) -> Optional[float]:
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def points(raw: Any) -> Points:
    """[[ts, value], ...] → sorted (ts, value) pairs; malformed entries dropped."""
    out: Points = []
    for p in raw if isinstance(raw, list) else []:
        if isinstance(p, (list, tuple)) and len(p) == 2 and _num(p[0]) is not None and _num(p[1]) is not None:
            out.append((int(p[0]), float(p[1])))
    out.sort()
    return out


def load(path: str, now: datetime) -> Metrics:
    try:
        if os.stat(path).st_size > MAX_BYTES:
            return Metrics(error="⚠️ 그래프 데이터 파일이 너무 커요 (1MB 초과)")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return Metrics(error=NO_FILE)
    except ValueError:
        return Metrics(error="⚠️ 그래프 데이터를 읽지 못했어요 (JSON 형식 오류)")
    except OSError as e:
        return Metrics(error=f"⚠️ 그래프 데이터를 읽지 못했어요 ({type(e).__name__})")
    if not isinstance(data, dict):
        return Metrics(error="⚠️ 그래프 데이터를 읽지 못했어요 (JSON 형식 오류)")
    if data.get("schema") != SCHEMA:
        return Metrics(error=f"⚠️ 지원하지 않는 그래프 데이터 형식이에요 (schema {escape(repr(data.get('schema')))})")
    gen = parse_utc(data.get("generated_at"))
    m = Metrics(data=data, generated_at=gen, age=max(now - gen, timedelta(0)) if gen else None)
    if not has_points(data):
        errors = [str(e) for e in data.get("errors") or [] if e] if isinstance(data.get("errors"), list) else []
        if errors:
            m.error = "⚠️ 그래프 데이터 수집 실패: " + "; ".join(escape(e)[:120] for e in errors[:3])
        else:
            m.error = "그래프에 그릴 데이터가 아직 없어요."
    return m


def has_points(data: Dict[str, Any]) -> bool:
    series = _dict(data.get("series"))
    if points(series.get("cpu_pct")) or points(series.get("mem_pct")):
        return True
    return any(points(v) for v in _dict(series.get("site_response_s")).values())


def _all_ts(series: Dict[str, Any]) -> List[int]:
    ts = [t for t, _ in points(series.get("cpu_pct")) + points(series.get("mem_pct"))]
    for v in _dict(series.get("site_response_s")).values():
        ts += [t for t, _ in points(v)]
    return ts


def _kst(ts: float, tz: ZoneInfo) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(tz)


def caption(m: Metrics, tz: ZoneInfo) -> str:
    """HTML caption, e.g. '📈 최근 24시간 (12/09 23:25 ~ 12/10 09:25 KST)\\nCPU 4.5% · 메모리 19.5% (18.8GB 중)\\n응답: …'."""
    data = m.data
    series = _dict(data.get("series"))
    ts = _all_ts(series)
    if ts:
        start, end = _kst(min(ts), tz), _kst(max(ts), tz)
    else:
        rng = _dict(data.get("range"))
        s, e = parse_utc(rng.get("start")), parse_utc(rng.get("end"))
        start, end = (s.astimezone(tz) if s else None), (e.astimezone(tz) if e else None)
    span = f"{start:%m/%d %H:%M} ~ {end:%m/%d %H:%M} KST" if start and end else "기간 모름"
    lines = [f"📈 최근 24시간 ({span})"]

    latest = _dict(data.get("latest"))
    host = _dict(data.get("host"))
    cpu, mem, total = _num(latest.get("cpu_pct")), _num(latest.get("mem_pct")), _num(host.get("mem_total_gb"))
    lines.append(
        f"CPU {f'{cpu:g}%' if cpu is not None else '모름'} · 메모리 {f'{mem:g}%' if mem is not None else '모름'}"
        + (f" ({total:g}GB 중)" if total is not None else "")
    )
    resp, up = _dict(latest.get("site_response_s")), _dict(latest.get("site_up"))
    sites = sorted(set(resp) | set(_dict(series.get("site_response_s"))))
    if sites:
        parts = []
        for site in sites:
            v = _num(resp.get(site))
            mark = " ❌" if up.get(site) == 0 else ""
            parts.append(f"{escape(str(site))} {f'{v:.2f}s' if v is not None else '모름'}{mark}")
        lines.append("응답: " + " · ".join(parts))

    if m.stale:
        lines.append(f"⚠️ <b>수집 멈춤</b> — 마지막 수집 {ago(m.age)}")
    errors = data.get("errors")
    if isinstance(errors, list) and errors:
        shown = "; ".join(escape(str(e))[:80] for e in errors[:2])
        lines.append(f"⚠️ 수집 오류 {len(errors)}개: {shown}" + (" …" if len(errors) > 2 else ""))
    return "\n".join(lines)


def broken(pts: Points, step: int, tz: ZoneInfo) -> Tuple[List[datetime], List[float]]:
    """x/y lists with a NaN inserted wherever the gap exceeds 2 × step, so the line breaks there."""
    xs: List[datetime] = []
    ys: List[float] = []
    prev: Optional[int] = None
    for t, v in pts:
        if prev is not None and t - prev > 2 * step:
            xs.append(_kst((prev + t) / 2, tz))
            ys.append(float("nan"))
        xs.append(_kst(t, tz))
        ys.append(v)
        prev = t
    return xs, ys


def render_png(data: Dict[str, Any], tz: ZoneInfo) -> bytes:
    """Three stacked panels on one KST time axis. Labels are English (the default font has no Hangul)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.dates import DateFormatter
    from matplotlib.figure import Figure  # no pyplot: no global state, safe in a worker thread

    series = _dict(data.get("series"))
    step = int(_num(_dict(data.get("range")).get("step_s")) or DEFAULT_STEP)
    fig = Figure(figsize=(9, 8), dpi=100)
    ax_cpu, ax_mem, ax_resp = fig.subplots(3, 1, sharex=True)

    for ax, key, title, color in ((ax_cpu, "cpu_pct", "CPU %", "tab:blue"), (ax_mem, "mem_pct", "Memory %", "tab:green")):
        xs, ys = broken(points(series.get(key)), step, tz)
        if xs:
            ax.plot(xs, ys, color=color, linewidth=1.2)
        ax.set_ylabel(title)
        ax.set_ylim(bottom=0)
        ax.grid(True, alpha=0.3)

    resp = _dict(series.get("site_response_s"))
    up = _dict(series.get("site_up"))
    failed_label = False
    for site in sorted(resp):
        pts = points(resp[site])
        xs, ys = broken(pts, step, tz)
        if xs:
            ax_resp.plot(xs, ys, linewidth=1.2, label=str(site))
        values = dict(pts)
        down = [t for t, v in points(up.get(site)) if v == 0]
        if down:
            ax_resp.scatter(
                [_kst(t, tz) for t in down], [values.get(t, 0.0) for t in down],
                color="red", marker="x", s=30, zorder=3, label=None if failed_label else "down",
            )
            failed_label = True
    ax_resp.set_ylabel("Response (s)")
    ax_resp.set_ylim(bottom=0)
    ax_resp.grid(True, alpha=0.3)
    if resp:
        ax_resp.legend(loc="best", fontsize="small")
    ax_resp.xaxis.set_major_formatter(DateFormatter("%H:%M", tz=tz))
    ax_resp.set_xlabel("KST")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    return buf.getvalue()
