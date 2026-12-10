"""Parcel tracking through the Delivery Tracker GraphQL API (tracker.delivery, or a self-hosted
github.com/shlee322/delivery-tracker at TRACKER_URL).

Cloud auth: "Authorization: TRACKQL-API-KEY <client_id>:<client_secret>". Free credentials expire
every 21 days; an UNAUTHENTICATED error is reported to the user once a day.
Never log the Authorization header.

A self-hosted server reports every failure, NOT_FOUND included, as INTERNAL ("Internal error"),
so "no such parcel yet" and "the carrier scraper broke" look the same: track() raises TrackerError
for both, and the bot says so only after a day of nothing but failures.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx

TIMEOUT = 15.0

# Common Korean carriers: (id, name, words that pick it when written next to the number).
CARRIERS: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("kr.cjlogistics", "CJ대한통운", ("cj", "대한통운", "씨제이")),
    ("kr.epost", "우체국택배", ("우체국", "epost")),
    ("kr.hanjin", "한진택배", ("한진",)),
    ("kr.lotte", "롯데택배", ("롯데",)),
    ("kr.logen", "로젠택배", ("로젠",)),
    ("kr.coupangls", "쿠팡", ("쿠팡",)),
    ("kr.cupost", "CU 편의점택배", ("cu", "씨유")),
    ("kr.cvsnet", "GS Postbox", ("gs", "편의점")),
    ("kr.kdexp", "경동택배", ("경동",)),
    ("kr.daesin", "대신택배", ("대신",)),
    ("kr.ilyanglogis", "일양로지스", ("일양",)),
    ("kr.chunilps", "천일택배", ("천일",)),
]
CARRIER_NAMES = {cid: name for cid, name, _ in CARRIERS}
DEFAULT_CANDIDATES = [cid for cid, _, _ in CARRIERS[:6]]

STATUS_KO = {
    "UNKNOWN": "상태 모름",
    "INFORMATION_RECEIVED": "접수",
    "AT_PICKUP": "집화",
    "IN_TRANSIT": "이동 중",
    "OUT_FOR_DELIVERY": "배송 출발",
    "ATTEMPT_FAIL": "배송 실패",
    "DELIVERED": "배송 완료",
    "AVAILABLE_FOR_PICKUP": "수령 대기",
    "EXCEPTION": "문제 발생",
}
STATUS_ICON = {"OUT_FOR_DELIVERY": "🚚", "DELIVERED": "✅", "ATTEMPT_FAIL": "⚠️", "EXCEPTION": "⚠️"}
DELIVERED = "DELIVERED"

TRACK_QUERY = (
    "query Track($carrierId: ID!, $trackingNumber: String!) {"
    " track(carrierId: $carrierId, trackingNumber: $trackingNumber) {"
    " lastEvent { time status { code name } description } } }"
)
CARRIER_QUERY = "query Carriers($q: String) { carriers(first: 5, searchText: $q) { edges { node { id name } } } }"

# "택배 6012-3456-7890 키보드", "/track 601234567890 CJ"
COMMAND_RE = re.compile(r"^\s*택배\s+(\S+)\s*(.*)$", re.S)
NUMBER_RE = re.compile(r"^[A-Za-z0-9-]{8,30}$")


class TrackerError(Exception):
    pass


class TrackerAuthError(TrackerError):
    """Missing, wrong or expired credentials."""


@dataclass
class Event:
    code: str
    name: str          # carrier's own status name (may be empty)
    description: str
    time: Optional[datetime]


def normalize_number(raw: str) -> Optional[str]:
    """'6012-3456-7890' → '601234567890'. None unless it looks like a tracking number."""
    raw = raw.strip()
    if not NUMBER_RE.match(raw):
        return None
    number = raw.replace("-", "")
    return number if sum(ch.isdigit() for ch in number) >= 8 else None


def split_request(text: str) -> Optional[Tuple[str, str]]:
    """'택배 1234… 키보드' → ('1234…', '키보드'); None if the text is not a parcel request."""
    m = COMMAND_RE.match(text)
    if not m:
        return None
    number = normalize_number(m.group(1))
    return (number, m.group(2).strip()) if number else None


def carrier_in(alias: str) -> Tuple[Optional[str], str]:
    """A carrier named in the alias ('CJ 키보드' → kr.cjlogistics, '키보드')."""
    words = alias.split()
    for i, word in enumerate(words):
        low = word.lower().removesuffix("택배")
        for cid, _, keys in CARRIERS:
            if low in keys:
                return cid, " ".join(words[:i] + words[i + 1:])
    return None, alias


def carrier_name(cid: Optional[str]) -> str:
    return CARRIER_NAMES.get(cid or "", cid or "택배사 미정")


def status_text(code: Optional[str]) -> str:
    return STATUS_KO.get(code or "", code or "조회 전")


def parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


class Tracker:
    def __init__(self, url: str, client: httpx.AsyncClient, client_id: str = "", client_secret: str = "") -> None:
        self._url = url
        self._client = client
        self._headers = {"Content-Type": "application/json"}
        self.cloud = bool(client_id and client_secret)  # self-hosted has no carrier search
        if self.cloud:
            self._headers["Authorization"] = f"TRACKQL-API-KEY {client_id}:{client_secret}"

    async def _query(self, query: str, variables: Dict[str, Any]) -> Dict[str, Any]:
        try:
            resp = await self._client.post(
                self._url, json={"query": query, "variables": variables}, headers=self._headers, timeout=TIMEOUT
            )
        except httpx.HTTPError as e:
            raise TrackerError(f"request failed: {type(e).__name__}") from None
        if resp.status_code in (401, 403):
            raise TrackerAuthError(f"HTTP {resp.status_code}")
        try:
            body = resp.json()
        except ValueError:
            raise TrackerError(f"HTTP {resp.status_code}") from None
        if not isinstance(body, dict):
            raise TrackerError("bad response")
        errors = body.get("errors") or []
        codes = {str(((e or {}).get("extensions") or {}).get("code") or "") for e in errors if isinstance(e, dict)}
        if "UNAUTHENTICATED" in codes or "FORBIDDEN" in codes:
            raise TrackerAuthError(",".join(sorted(codes)))
        data = body.get("data") or {}
        if errors and not any(v is not None for v in data.values()):
            if codes & {"NOT_FOUND", "BAD_USER_INPUT"}:
                return {}
            first = errors[0].get("message") if isinstance(errors[0], dict) else errors[0]
            raise TrackerError(str(first)[:120])
        return data

    async def track(self, carrier: str, number: str) -> Optional[Event]:
        """The latest event, or None when the carrier has nothing for this number (yet)."""
        data = await self._query(TRACK_QUERY, {"carrierId": carrier, "trackingNumber": number})
        info = data.get("track")
        last = (info or {}).get("lastEvent") if isinstance(info, dict) else None
        if not isinstance(last, dict):
            return None
        status = last.get("status") or {}
        return Event(
            code=str(status.get("code") or "UNKNOWN"),
            name=str(status.get("name") or ""),
            description=str(last.get("description") or ""),
            time=parse_time(last.get("time")),
        )

    async def guess_carriers(self, number: str) -> List[Tuple[str, str]]:
        """Carriers the API thinks fit this number, best first ([] when it has no idea).
        Self-hosted servers have no carriers(searchText) / Carrier.name: skip the doomed request."""
        if not self.cloud:
            return []
        data = await self._query(CARRIER_QUERY, {"q": number})
        out: List[Tuple[str, str]] = []
        for edge in ((data.get("carriers") or {}).get("edges") or []):
            node = (edge or {}).get("node") or {}
            if node.get("id"):
                out.append((str(node["id"]), str(node.get("name") or node["id"])))
        return out
