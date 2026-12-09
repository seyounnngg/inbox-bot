from __future__ import annotations

import codecs
import re
import unicodedata
from html.parser import HTMLParser
from typing import List, Optional, Tuple

import httpx

URL_RE = re.compile(r"https?://[^\s<>\"'「」（）]+")
MAX_BYTES = 2_000_000
USER_AGENT = "Mozilla/5.0 (compatible; InboxBot/0.1)"

_SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form", "aside", "iframe", "template"}
_BLOCK = {"p", "div", "li", "br", "tr", "section", "article", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6"}


def find_urls(text: str) -> List[str]:
    return [u.rstrip(".,!?;:)") for u in URL_RE.findall(text)]


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.og_title = ""
        self.description = ""
        self.parts: List[str] = []
        self._in_title = False
        self._skip = 0

    def handle_starttag(self, tag, attrs):  # type: ignore[override]
        if tag in _SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "meta":
            a = {k: (v or "") for k, v in attrs}
            key = (a.get("property") or a.get("name") or "").lower()
            if key == "og:title":
                self.og_title = a.get("content", "")
            elif key in ("og:description", "description") and not self.description:
                self.description = a.get("content", "")
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):  # type: ignore[override]
        if tag in _SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        if tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):  # type: ignore[override]
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def extract(html: str) -> Tuple[str, str, str]:
    """Return (title, readable text, meta description) from an HTML page."""
    p = _Extractor()
    try:
        p.feed(html)
        p.close()
    except Exception:  # malformed HTML: keep whatever was parsed
        pass
    title = re.sub(r"\s+", " ", p.og_title or p.title).strip()
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(p.parts).split("\n"))
    text = "\n".join(line for line in lines if line)
    description = re.sub(r"\s+", " ", p.description).strip()
    if description and len(text) < 200:
        text = (description + "\n" + text).strip()
    return title[:300], text, description[:300]


def _sniff_charset(head: bytes) -> Optional[str]:
    m = re.search(rb"<meta[^>]+charset=[\"']?([\w-]+)", head[:4096], re.IGNORECASE)
    if not m:
        return None
    name = m.group(1).decode("ascii", "ignore")
    try:
        codecs.lookup(name)
    except LookupError:
        return None
    return name


async def fetch(url: str, client: httpx.AsyncClient) -> Tuple[str, str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "ko,ja;q=0.9,en;q=0.8"}
    async with client.stream("GET", url, headers=headers, follow_redirects=True, timeout=15) as resp:
        resp.raise_for_status()
        if "html" not in resp.headers.get("content-type", ""):
            return "", "", ""
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            buf.extend(chunk)
            if len(buf) >= MAX_BYTES:
                break
        encoding = resp.charset_encoding or _sniff_charset(bytes(buf)) or "utf-8"
    return extract(bytes(buf).decode(encoding, errors="replace"))


# ------------------------------------------------------------ number check

_NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set:
    """Numbers in text, full-width digits folded and thousands separators dropped ("１,２００" → "1200")."""
    return {n.replace(",", "") for n in _NUM_RE.findall(unicodedata.normalize("NFKC", text))}


def keep_sourced_numbers(summary: str, source: str) -> str:
    """Drop summary lines that carry a number the source does not: a small model
    converts, rounds or invents figures, and a wrong price or date is worse than none."""
    allowed = _numbers(source)
    kept = [line for line in summary.splitlines() if _numbers(line) <= allowed]
    return "\n".join(line for line in kept if line.strip())
