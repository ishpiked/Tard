"""Async SSRF-safe web crawler, structured extractor, and open fallback sources."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import math
import re
import socket
import time
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from urllib.parse import quote, urljoin, urlsplit

import httpx

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (compatible; TardBot/1.0; +https://core.telegram.org/bots)"
)
_ACCEPT_HEADER = (
    "text/html,application/xhtml+xml,application/xml;q=0.9,"
    "application/json;q=0.8,text/plain;q=0.7,*/*;q=0.1"
)
_MAX_PAGE_BYTES = 650_000
_MAX_REDIRECTS = 3
_MAX_CONCURRENT_CRAWLS = 5
_CACHE_MAX_ENTRIES = 128
_CACHE_TTL_SECONDS = 600.0
_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/markdown",
    "text/x-markdown",
    "text/rst",
    "text/csv",
    "text/plain",
    "application/json",
    "application/ld+json",
    "application/xml",
    "text/xml",
    "application/rss+xml",
    "application/atom+xml",
)
_LOGIN_REDIRECT_PATH = re.compile(
    r"/(?:login|signin|sign-in|log-in|auth|oauth|captcha|challenge|checkpoint)(?:/|$|\?)",
    re.IGNORECASE,
)
_SKIP_EXTENSIONS = (
    ".pdf", ".zip", ".gz", ".tar", ".rar", ".7z", ".exe", ".dmg", ".apk",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".mp3", ".mp4",
    ".wav", ".avi", ".mov", ".mkv", ".woff", ".woff2", ".ttf", ".css", ".js",
)
_BLOCK_PAGE_PATTERNS = re.compile(
    r"(?:just a moment\.\.\.|checking your browser before accessing|"
    r"cf-browser-verification|cf_chl_opt|attention required!\s*\|\s*cloudflare|"
    r"verify you are human|please enable javascript and cookies|"
    r"enable javascript to continue|pardon our interruption|"
    r"access to this page has been denied|bot detection)",
    re.IGNORECASE,
)
_BOILERPLATE_TAGS = frozenset({
    "script", "style", "noscript", "svg", "iframe", "canvas", "template",
    "form", "button", "select", "option", "textarea", "input", "nav",
    "dialog", "object", "embed", "applet", "map", "area",
})
_CHROME_TAGS = frozenset({"header", "footer", "aside"})
_BOILERPLATE_CLASS_ID = re.compile(
    r"\b(?:cookie|consent|gdpr|banner|popup|modal|newsletter|subscribe|"
    r"social[-_]?share|share[-_]?bar|breadcrumb|sidebar|widget|advert|"
    r"ad[-_]?slot|ad[-_]?container|promo[-_]?box|related[-_]?posts|"
    r"recommended|comment[-_]?list|comments[-_]?section|site[-_]?nav|"
    r"top[-_]?nav|nav[-_]?menu|footer[-_]?nav|skip[-_]?link|sr[-_]?only)\b",
    re.IGNORECASE,
)
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4}
_BLOCK_BREAK_TAGS = frozenset({
    "p", "div", "section", "article", "main", "blockquote", "pre",
    "ul", "ol", "li", "dl", "dt", "dd", "table", "tr", "br", "hr",
    "h1", "h2", "h3", "h4", "h5", "h6", "figcaption",
})
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})
_WORD_RE = re.compile(r"[^\W_]+(?:\.\d+)*")
_NUMBER_RE = re.compile(
    r"(?:[$€£₹¥]\s*\d[\d,.]*(?:\s*(?:k|m|b|million|billion|trillion))?"
    r"|\b\d[\d,.]*\s*(?:%|usd|eur|gbp|inr|c|f|km|mi|gb|tb|mb|ghz|mhz|ms|fps|watts?|w)\b"
    r"|\bv\d+\.\d+(?:\.\d+)?\b"
    r"|\b20\d{2}\b)",
    re.IGNORECASE,
)
_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "what", "when", "where", "which", "who", "why", "with",
    "do", "did", "does", "was", "were", "will", "would", "could", "can",
    "has", "have", "been", "its", "there", "about", "please", "tell",
    "me", "give", "show", "you", "any", "some", "get", "if", "more",
})
_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}
_BBC_FEEDS = {
    "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "news": "https://feeds.bbci.co.uk/news/rss.xml",
    "technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
}


@dataclass(frozen=True)
class PageSection:
    heading: str
    text: str
    is_table: bool = False
    is_faq: bool = False
    is_code: bool = False


@dataclass(frozen=True)
class CrawledPage:
    url: str
    title: str = ""
    description: str = ""
    published_at: datetime | None = None
    modified_at: datetime | None = None
    site_name: str = ""
    author: str = ""
    text: str = ""
    sections: tuple[PageSection, ...] = ()
    tables: tuple[str, ...] = ()
    faqs: tuple[tuple[str, str], ...] = ()
    facts: tuple[str, ...] = ()
    word_count: int = 0
    quality_score: float = 0.0
    blocked: bool = False


@dataclass(frozen=True)
class FallbackHit:
    title: str
    url: str
    content: str
    source: str
    published_at: datetime | None = None
    author: str = ""
    extra_facts: tuple[str, ...] = ()
    extra_tables: tuple[str, ...] = ()


class _TTLCache:
    """Bounded in-memory LRU cache with TTL expiry."""

    def __init__(self, max_entries=_CACHE_MAX_ENTRIES, ttl_seconds=_CACHE_TTL_SECONDS):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, object]] = OrderedDict()

    def get(self, key: str):
        entry = self._store.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() >= expires_at:
            self._store.pop(key, None)
            return None
        self._store.move_to_end(key)
        return value

    def set(self, key: str, value):
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = (time.monotonic() + self.ttl_seconds, value)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(text or "")).strip()


def _parse_date(value) -> datetime | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            seconds = float(value)
            if seconds > 1e12:
                seconds /= 1000.0
            return datetime.fromtimestamp(seconds, timezone.utc)
        except (ValueError, OverflowError, OSError):
            return None
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or len(raw) > 128:
        return None
    if re.fullmatch(r"\d{10}|\d{13}", raw):
        return _parse_date(float(raw))
    relative = re.fullmatch(
        r"(?:an?|\d{1,3})\s+(second|minute|hour|day|week|month|year)s?\s+ago",
        raw,
        re.IGNORECASE,
    )
    if relative:
        amount_text = re.match(r"(an?|\d+)", raw, re.I)[1].lower()
        amount = 1 if amount_text.startswith("a") else int(amount_text)
        unit = relative[1].lower()
        delta = {
            "second": timedelta(seconds=amount),
            "minute": timedelta(minutes=amount),
            "hour": timedelta(hours=amount),
            "day": timedelta(days=amount),
            "week": timedelta(weeks=amount),
            "month": timedelta(days=30 * amount),
            "year": timedelta(days=365 * amount),
        }[unit]
        return datetime.now(timezone.utc) - delta
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    for fmt in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def is_safe_public_url(url: str) -> bool:
    """Syntax and literal-IP guard against non-public targets."""
    if not isinstance(url, str) or not url.strip():
        return False
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or parsed.username is not None or parsed.password is not None:
        return False
    if parsed.port == 0 or re.search(r"[\s\\]", url):
        return False
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False
    path = parsed.path.lower()
    if path.endswith(_SKIP_EXTENSIONS):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "." in host
    return ip.is_global


async def _resolves_to_public_ip(url: str) -> bool:
    if not is_safe_public_url(url):
        return False
    parsed = urlsplit(url)
    host = parsed.hostname or ""
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global
    except ValueError:
        pass
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    loop = asyncio.get_running_loop()
    try:
        infos = await asyncio.wait_for(
            loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
            timeout=2.5,
        )
    except (OSError, asyncio.TimeoutError, UnicodeError):
        return False
    if not infos:
        return False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            return False
        try:
            address = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        if not address.is_global:
            return False
    return True


def _extract_json_ld(raw_blocks: list[str]) -> dict:
    info = {
        "title": "",
        "description": "",
        "published_at": None,
        "modified_at": None,
        "author": "",
        "site_name": "",
        "body": "",
        "faqs": [],
        "facts": [],
    }

    def visit(node):
        if isinstance(node, list):
            for item in node[:20]:
                visit(item)
            return
        if not isinstance(node, dict):
            return
        graph = node.get("@graph")
        if isinstance(graph, list):
            visit(graph)
        kind = node.get("@type")
        kinds = kind if isinstance(kind, list) else ([kind] if kind else [])
        kinds_lower = {str(k).lower() for k in kinds}

        if not info["title"] and isinstance(node.get("headline"), str):
            info["title"] = _clean_ws(node["headline"])[:240]
        if not info["description"] and isinstance(node.get("description"), str):
            info["description"] = _clean_ws(node["description"])[:600]
        if info["published_at"] is None and node.get("datePublished"):
            info["published_at"] = _parse_date(node.get("datePublished"))
        if info["modified_at"] is None and node.get("dateModified"):
            info["modified_at"] = _parse_date(node.get("dateModified"))
        if not info["body"] and isinstance(node.get("articleBody"), str):
            body = _clean_ws(node["articleBody"])
            if len(body) >= 80:
                info["body"] = body[:5000]
        if not info["author"]:
            author = node.get("author")
            if isinstance(author, dict) and isinstance(author.get("name"), str):
                info["author"] = _clean_ws(author["name"])[:120]
            elif isinstance(author, list) and author:
                names = [
                    _clean_ws(a["name"])[:80]
                    for a in author[:3]
                    if isinstance(a, dict) and isinstance(a.get("name"), str)
                ]
                if names:
                    info["author"] = ", ".join(names)
            elif isinstance(author, str):
                info["author"] = _clean_ws(author)[:120]
        if not info["site_name"]:
            pub = node.get("publisher")
            if isinstance(pub, dict) and isinstance(pub.get("name"), str):
                info["site_name"] = _clean_ws(pub["name"])[:100]

        if "question" in kinds_lower:
            q = _clean_ws(str(node.get("name") or ""))
            ans = node.get("acceptedAnswer")
            a = ""
            if isinstance(ans, dict):
                a = _clean_ws(str(ans.get("text") or ""))
            if q and a:
                info["faqs"].append((q[:200], a[:500]))

        if "product" in kinds_lower or "softwareapplication" in kinds_lower:
            name = _clean_ws(str(node.get("name") or ""))
            offers = node.get("offers")
            offer = offers[0] if isinstance(offers, list) and offers else offers
            if isinstance(offer, dict):
                price = offer.get("price")
                currency = offer.get("priceCurrency") or ""
                avail = str(offer.get("availability") or "").rsplit("/", 1)[-1]
                if price is not None:
                    fact = f"{name}: {price} {currency}".strip()
                    if avail:
                        fact += f" ({avail})"
                    info["facts"].append(fact[:160])
            rating = node.get("aggregateRating")
            if isinstance(rating, dict) and rating.get("ratingValue") is not None:
                val = rating.get("ratingValue")
                cnt = rating.get("reviewCount") or rating.get("ratingCount")
                fact = f"Rating: {val}/5"
                if cnt:
                    fact += f" ({cnt} reviews)"
                info["facts"].append(fact[:120])

        main_entity = node.get("mainEntity")
        if main_entity:
            visit(main_entity)

    for block in raw_blocks[:10]:
        cleaned = block.strip()
        if not cleaned or len(cleaned) > 120_000:
            continue
        try:
            parsed = json.loads(cleaned)
        except (ValueError, RecursionError):
            continue
        visit(parsed)
    return info


class _StructuredHTMLParser(HTMLParser):
    """Lightweight readability-inspired parser preserving headings, lists, tables, and code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.meta: dict[str, str] = {}
        self.json_ld: list[str] = []
        self.time_candidates: list[str] = []
        self.sections: list[PageSection] = []
        self.tables: list[str] = []
        self._in_title = False
        self._in_json_ld = False
        self._json_ld_buf: list[str] = []
        self._skip_depth = 0
        self._skip_stack: list[str] = []
        self._in_main_depth = 0
        self._seen_main = False
        self._heading_level = 0
        self._heading_buf: list[str] = []
        self._current_heading = ""
        self._text_buf: list[str] = []
        self._list_stack: list[dict] = []
        self._in_pre = False
        self._pre_buf: list[str] = []
        self._table_rows: list[list[str]] | None = None
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None
        self._in_blockquote = False
        self._all_sections: list[tuple[bool, PageSection]] = []

    def _is_boilerplate_attr(self, tag: str, attrs_dict: dict[str, str]) -> bool:
        if tag in _BOILERPLATE_TAGS:
            return True
        if attrs_dict.get("aria-hidden") == "true" or attrs_dict.get("hidden") is not None:
            return True
        role = (attrs_dict.get("role") or "").lower()
        if role in {"navigation", "banner", "contentinfo", "complementary", "dialog", "search"}:
            return True
        marker = f"{attrs_dict.get('class', '')} {attrs_dict.get('id', '')}"
        if tag in _CHROME_TAGS and self._in_main_depth == 0:
            return True
        if marker.strip() and tag not in {"article", "main", "body", "html"}:
            if _BOILERPLATE_CLASS_ID.search(marker):
                return True
        return False

    def _flush_text(self, *, is_code: bool = False):
        if is_code:
            raw = "".join(self._pre_buf).strip("\n")
            self._pre_buf.clear()
            if raw and len(raw) >= 12:
                self._all_sections.append((
                    self._in_main_depth > 0,
                    PageSection(self._current_heading, raw[:900], is_code=True),
                ))
            return
        text = re.sub(r"[ \t]+", " ", "".join(self._text_buf))
        text = re.sub(r"\n{2,}", "\n", text).strip()
        self._text_buf.clear()
        if len(text) < 20:
            return
        self._all_sections.append((
            self._in_main_depth > 0,
            PageSection(self._current_heading, text[:2400]),
        ))

    def _flush_table(self):
        rows = self._table_rows
        self._table_rows = None
        if not rows or len(rows) < 2:
            return
        max_cols = max(len(r) for r in rows)
        if not 2 <= max_cols <= 8:
            return
        normalized = []
        for row in rows[:16]:
            cells = [re.sub(r"[|\r\n]+", " ", c).strip()[:80] for c in row]
            if not any(cells):
                continue
            cells += [""] * (max_cols - len(cells))
            normalized.append(cells[:max_cols])
        if len(normalized) < 2:
            return
        header = "| " + " | ".join(normalized[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
        body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
        md = "\n".join([header, sep, *body])
        if len(md) <= 2200:
            self.tables.append(md)
            self._all_sections.append((
                self._in_main_depth > 0,
                PageSection(self._current_heading, md, is_table=True),
            ))

    def handle_starttag(self, tag: str, attrs):
        tag = tag.lower()
        attrs_dict = {k.lower(): (v if v is not None else "") for k, v in attrs}

        if tag == "meta":
            key = (attrs_dict.get("property") or attrs_dict.get("name") or "").lower()
            val = attrs_dict.get("content") or ""
            if key and val and key not in self.meta:
                self.meta[key] = _clean_ws(val)[:600]
            return

        if tag == "time" and attrs_dict.get("datetime"):
            self.time_candidates.append(attrs_dict["datetime"])

        if tag == "script":
            stype = (attrs_dict.get("type") or "").lower()
            if "ld+json" in stype:
                self._in_json_ld = True
                self._json_ld_buf.clear()
                return
            self._skip_depth += 1
            self._skip_stack.append(tag)
            return

        if tag == "title" and not self.title:
            self._in_title = True
            return

        if self._skip_depth > 0:
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
                self._skip_stack.append(tag)
            return

        if self._is_boilerplate_attr(tag, attrs_dict):
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
                self._skip_stack.append(tag)
            return

        if tag in {"article", "main"} or attrs_dict.get("role", "").lower() == "main":
            self._seen_main = True
            self._in_main_depth += 1

        if tag == "pre":
            self._flush_text()
            self._in_pre = True
            self._pre_buf.clear()
            return

        if tag == "table" and self._table_rows is None:
            self._flush_text()
            self._table_rows = []
            return
        if self._table_rows is not None:
            if tag == "tr":
                self._current_row = []
                return
            if tag in {"td", "th"} and self._current_row is not None:
                self._current_cell = []
                return

        if tag in _HEADING_TAGS:
            self._flush_text()
            self._heading_level = _HEADING_TAGS[tag]
            self._heading_buf.clear()
            return

        if tag in {"ul", "ol"}:
            self._list_stack.append({"ordered": tag == "ol", "count": 0})
            return
        if tag == "li":
            if self._text_buf and not self._text_buf[-1].endswith("\n"):
                self._text_buf.append("\n")
            if self._list_stack and self._list_stack[-1]["ordered"]:
                self._list_stack[-1]["count"] += 1
                self._text_buf.append(f"{self._list_stack[-1]['count']}. ")
            else:
                self._text_buf.append("- ")
            return

        if tag == "blockquote":
            self._in_blockquote = True
            if self._text_buf and not self._text_buf[-1].endswith("\n"):
                self._text_buf.append("\n")
            self._text_buf.append("> ")
            return

        if tag in _BLOCK_BREAK_TAGS and self._text_buf and not self._text_buf[-1].endswith("\n"):
            self._text_buf.append("\n")

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag == "script" and self._in_json_ld:
            self._in_json_ld = False
            self.json_ld.append("".join(self._json_ld_buf))
            self._json_ld_buf.clear()
            return
        if tag == "title" and self._in_title:
            self._in_title = False
            return
        if self._skip_depth > 0:
            if self._skip_stack:
                self._skip_stack.pop()
            self._skip_depth = max(0, self._skip_depth - 1)
            return

        if tag == "pre" and self._in_pre:
            self._in_pre = False
            self._flush_text(is_code=True)
            return

        if self._table_rows is not None:
            if tag in {"td", "th"} and self._current_cell is not None:
                if self._current_row is not None:
                    self._current_row.append(_clean_ws("".join(self._current_cell)))
                self._current_cell = None
                return
            if tag == "tr" and self._current_row is not None:
                if any(self._current_row):
                    self._table_rows.append(self._current_row)
                self._current_row = None
                return
            if tag == "table":
                self._flush_table()
                return

        if tag in _HEADING_TAGS and self._heading_level:
            heading = _clean_ws("".join(self._heading_buf))[:160]
            self._heading_buf.clear()
            self._heading_level = 0
            if heading:
                self._current_heading = heading
            return

        if tag in {"ul", "ol"} and self._list_stack:
            self._list_stack.pop()
            self._flush_text()
            return

        if tag == "blockquote":
            self._in_blockquote = False
            self._flush_text()
            return

        if tag in {"p", "section", "article", "main"}:
            self._flush_text()
        if tag in {"article", "main"} and self._in_main_depth > 0:
            self._in_main_depth -= 1

    def handle_data(self, data: str):
        if self._in_json_ld:
            self._json_ld_buf.append(data)
            return
        if self._in_title:
            self.title += data
            return
        if self._skip_depth > 0:
            return
        if self._in_pre:
            self._pre_buf.append(data)
            return
        if self._current_cell is not None:
            self._current_cell.append(data)
            return
        if self._heading_level:
            self._heading_buf.append(data)
            return
        cleaned = re.sub(r"\s+", " ", data)
        if cleaned.strip():
            self._text_buf.append(cleaned)

    def finish(self):
        if self._table_rows is not None:
            self._flush_table()
        if self._in_pre:
            self._flush_text(is_code=True)
        self._flush_text()
        all_sections = [s for _, s in self._all_sections]
        main_sections = [s for in_main, s in self._all_sections if in_main]
        # Prefer <main>/<article> sections only when they hold a real share of the page.
        main_words = sum(len(s.text.split()) for s in main_sections)
        total_words = sum(len(s.text.split()) for s in all_sections)
        if self._seen_main and main_words >= 60 and main_words >= total_words * 0.35:
            self.sections = tuple(main_sections)
        else:
            self.sections = tuple(all_sections)


def _extract_facts_from_text(text: str, limit: int = 8) -> tuple[str, ...]:
    facts = []
    seen = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = sentence.strip()
        if not 25 <= len(s) <= 220:
            continue
        if _NUMBER_RE.search(s):
            norm = s.lower()[:80]
            if norm not in seen:
                seen.add(norm)
                facts.append(s)
        if len(facts) >= limit:
            break
    return tuple(facts)


def extract_page_content(raw_text: str, url: str, content_type: str = "text/html") -> CrawledPage:
    """Convert raw HTML/JSON/text response into a structured CrawledPage."""
    ctype = (content_type or "").lower()
    if not raw_text or not raw_text.strip():
        return CrawledPage(url=url)

    sample = raw_text[:4000]
    if _BLOCK_PAGE_PATTERNS.search(sample) and len(raw_text) < 25_000:
        return CrawledPage(url=url, blocked=True)

    if "json" in ctype or raw_text.lstrip().startswith("{"):
        try:
            data = json.loads(raw_text)
        except (ValueError, RecursionError):
            data = None
        if isinstance(data, (dict, list)):
            if isinstance(data, dict):
                title = _clean_ws(str(data.get("title") or data.get("name") or ""))[:240]
                desc = _clean_ws(str(data.get("description") or data.get("summary") or ""))[:600]
                body = data.get("content") or data.get("body") or data.get("extract") or ""
                if isinstance(body, list):
                    body = "\n".join(_clean_ws(str(p)) for p in body[:40] if p)
                elif not isinstance(body, str) or not body.strip():
                    body = json.dumps(data, ensure_ascii=False, indent=2)[:4000]
                pub = _parse_date(
                    data.get("published_at") or data.get("datePublished") or data.get("date")
                )
            else:
                title, desc, pub = "", "", None
                body = json.dumps(data[:20], ensure_ascii=False, indent=2)[:4000]
            text = (f"{desc}\n{body}" if desc else str(body)).strip()[:8000]
            sections = (PageSection(title, text[:2400]),) if text else ()
            wc = len(re.findall(r"\S+", text))
            return CrawledPage(
                url=url,
                title=title,
                description=desc,
                published_at=pub,
                text=text,
                sections=sections,
                facts=_extract_facts_from_text(text),
                word_count=wc,
                quality_score=min(3.0, wc / 120.0),
            )

    if ("xml" in ctype or "rss" in ctype or "atom" in ctype
            or raw_text.lstrip().startswith(("<?xml", "<rss", "<feed"))):
        try:
            root = ET.fromstring(raw_text)
        except ET.ParseError:
            root = None
        if root is not None:
            items = root.findall(".//item")
            if not items:
                ns = {"atom": "http://www.w3.org/2005/Atom"}
                items = root.findall("atom:entry", ns)
                feed_title = _clean_ws(root.findtext("atom:title", "", ns))[:240]
                sections = []
                pub = None
                for entry in items[:15]:
                    t = _clean_ws(entry.findtext("atom:title", "", ns))
                    s = _clean_ws(entry.findtext("atom:summary", "", ns) or entry.findtext("atom:content", "", ns))
                    if pub is None:
                        pub = _parse_date(entry.findtext("atom:published", "", ns) or entry.findtext("atom:updated", "", ns))
                    if t or s:
                        sections.append(PageSection(t[:160], s[:1000] or t))
            else:
                feed_title = _clean_ws(root.findtext(".//channel/title", ""))[:240]
                sections = []
                pub = None
                for item in items[:15]:
                    t = _clean_ws(item.findtext("title", ""))
                    s = _clean_ws(item.findtext("description", ""))
                    if pub is None:
                        pub = _parse_date(item.findtext("pubDate", ""))
                    if t or s:
                        sections.append(PageSection(t[:160], s[:1000] or t))
            if sections:
                full_text = "\n\n".join(
                    f"## {s.heading}\n{s.text}" if s.heading else s.text
                    for s in sections
                )[:9000]
                wc = len(full_text.split())
                return CrawledPage(
                    url=url,
                    title=feed_title,
                    published_at=pub,
                    text=full_text,
                    sections=tuple(sections),
                    facts=_extract_facts_from_text(full_text),
                    word_count=wc,
                    quality_score=min(3.0, wc / 160.0),
                )

    if ("markdown" in ctype or url.lower().endswith((".md", ".rst"))) and not re.search(r"<\s*html\b", sample, re.I):
        text = re.sub(r"\n{3,}", "\n\n", raw_text.strip())[:9000]
        sections = []
        cur_heading = ""
        first_heading = ""
        buf = []
        for line in text.splitlines():
            h = re.match(r"^#{1,4}\s+(.+?)\s*$", line)
            if h:
                if buf:
                    body = "\n".join(buf).strip()
                    if body:
                        sections.append(PageSection(cur_heading, body[:2400]))
                    buf.clear()
                cur_heading = h.group(1)[:160]
                if not first_heading:
                    first_heading = cur_heading
            else:
                buf.append(line)
        if buf:
            body = "\n".join(buf).strip()
            if body:
                sections.append(PageSection(cur_heading, body[:2400]))
        wc = len(text.split())
        return CrawledPage(
            url=url,
            title=first_heading,
            text=text,
            sections=tuple(sections) or (PageSection("", text[:2400]),),
            facts=_extract_facts_from_text(text),
            word_count=wc,
            quality_score=min(3.0, wc / 150.0),
        )

    if "html" not in ctype and not re.search(r"<\s*(?:html|head|body|article|div|p)\b", sample, re.I):
        text = re.sub(r"\n{3,}", "\n\n", raw_text.strip())[:8000]
        wc = len(text.split())
        return CrawledPage(
            url=url,
            text=text,
            sections=(PageSection("", text[:2400]),) if text else (),
            facts=_extract_facts_from_text(text),
            word_count=wc,
            quality_score=min(2.5, wc / 180.0),
        )

    parser = _StructuredHTMLParser()
    try:
        parser.feed(raw_text)
        parser.close()
    except Exception:
        pass
    parser.finish()

    ld = _extract_json_ld(parser.json_ld)
    title = (
        ld["title"]
        or parser.meta.get("og:title")
        or parser.meta.get("twitter:title")
        or _clean_ws(parser.title)
    )[:240]
    description = (
        ld["description"]
        or parser.meta.get("og:description")
        or parser.meta.get("description")
        or parser.meta.get("twitter:description")
        or ""
    )[:600]
    published_at = (
        ld["published_at"]
        or _parse_date(parser.meta.get("article:published_time"))
        or _parse_date(parser.meta.get("publish-date"))
        or _parse_date(parser.meta.get("pubdate"))
        or _parse_date(parser.meta.get("date"))
        or _parse_date(parser.meta.get("dc.date.issued"))
    )
    if published_at is None:
        for candidate in parser.time_candidates[:4]:
            parsed = _parse_date(candidate)
            if parsed is not None:
                published_at = parsed
                break
    modified_at = (
        ld["modified_at"]
        or _parse_date(parser.meta.get("article:modified_time"))
        or _parse_date(parser.meta.get("last-modified"))
    )
    site_name = (ld["site_name"] or parser.meta.get("og:site_name") or "")[:100]
    author = (ld["author"] or parser.meta.get("author") or "")[:120]

    sections = list(parser.sections)
    if ld["faqs"]:
        for q, a in ld["faqs"][:5]:
            sections.append(PageSection(q, a, is_faq=True))

    if not sections and ld["body"]:
        sections.append(PageSection(title, ld["body"][:2400]))

    combined_parts = []
    if description:
        combined_parts.append(description)
    for sec in sections:
        if sec.heading and sec.heading not in combined_parts:
            combined_parts.append(f"## {sec.heading}")
        combined_parts.append(sec.text)
    if ld["body"] and sum(len(p) for p in combined_parts) < 400:
        combined_parts.append(ld["body"][:3500])

    full_text = "\n\n".join(combined_parts)[:9000]
    word_count = len(full_text.split())

    facts = list(ld["facts"][:6])
    facts.extend(_extract_facts_from_text(full_text, limit=max(0, 8 - len(facts))))

    quality = min(3.0, word_count / 200.0)
    if parser.tables:
        quality += 0.6
    if ld["faqs"]:
        quality += 0.4
    if published_at:
        quality += 0.3
    if word_count < 25 and not parser.tables and not ld["faqs"]:
        quality *= 0.3

    return CrawledPage(
        url=url,
        title=title,
        description=description,
        published_at=published_at,
        modified_at=modified_at,
        site_name=site_name,
        author=author,
        text=full_text,
        sections=tuple(sections),
        tables=tuple(parser.tables[:3]),
        faqs=tuple(ld["faqs"][:5]),
        facts=tuple(facts[:8]),
        word_count=word_count,
        quality_score=quality,
    )


def _tokenize(text: str) -> list[str]:
    return [
        t for t in _WORD_RE.findall((text or "").lower())
        if (len(t) > 1 or t.isdigit() or not t.isascii()) and t not in _STOP_WORDS
    ]


def bm25_select_sections(
    sections: tuple[PageSection, ...],
    query: str,
    entity: str = "",
    intent: str = "general",
    *,
    max_chunks: int = 3,
    max_chars_per_chunk: int = 1100,
) -> tuple[tuple[str, str, float], ...]:
    """Select highest-signal semantic sections using BM25 + structure boosts.

    Returns tuples of (heading, text, score).
    """
    if not sections:
        return ()
    query_tokens = _tokenize(query)
    entity_tokens = set(_tokenize(entity))
    query_phrase = re.sub(r"\s+", " ", (entity or query).lower()).strip()
    if not query_tokens:
        return tuple(
            (s.heading, s.text[:max_chars_per_chunk], 1.0)
            for s in sections[:max_chunks]
        )

    docs = []
    df = Counter()
    for sec in sections:
        toks = _tokenize(f"{sec.heading} {sec.text}")
        docs.append(toks)
        for unique_t in set(toks):
            df[unique_t] += 1

    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    k1 = 1.4
    b = 0.72

    scored = []
    for sec, toks in zip(sections, docs):
        tf = Counter(toks)
        dl = len(toks)
        score = 0.0
        for term in set(query_tokens):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * (freq * (k1 + 1.0)) / max(1e-6, denom)

        lowered = f"{sec.heading} {sec.text}".lower()
        if query_phrase and len(query_phrase) >= 4 and query_phrase in lowered:
            score += 2.0
        if entity_tokens:
            score += len(entity_tokens & set(tf)) * 0.85
        heading_tokens = set(_tokenize(sec.heading))
        if heading_tokens:
            score += len(heading_tokens & set(query_tokens)) * 0.9
        if sec.is_table and intent in {"comparison", "technical", "sports", "weather", "general"}:
            score += 1.2 if intent == "comparison" else 0.65
        if sec.is_faq:
            score += 0.9
        if sec.is_code and intent == "technical":
            score += 0.95
        if _NUMBER_RE.search(sec.text):
            score += 0.35

        scored.append((sec, score))

    scored.sort(key=lambda pair: (pair[1], len(pair[0].text)), reverse=True)
    selected = []
    seen_token_sets = []
    for sec, score in scored:
        text = sec.text.strip()
        if len(text) > max_chars_per_chunk:
            text = text[:max_chars_per_chunk].rsplit(" ", 1)[0].rstrip() + "..."
        tok_set = set(_tokenize(text))
        if tok_set and any(
            len(tok_set & prev) / max(1, len(tok_set | prev)) >= 0.78
            for prev in seen_token_sets
        ):
            continue
        seen_token_sets.append(tok_set)
        selected.append((sec.heading, text, score))
        if len(selected) >= max_chunks:
            break
    return tuple(selected)


def condense_search_query(query: str, entity: str = "") -> str:
    """Turn a verbose conversational question into a crisp search-engine query."""
    cleaned = re.sub(
        r"(?i)^(?:please\s+)?(?:can|could|would)\s+you\s+(?:tell\s+me|find|check|look\s+up|search(?:\s+for)?)\s+",
        "",
        (query or "").strip(),
    )
    cleaned = re.sub(
        r"(?i)^(?:what(?:'s|\s+is|\s+are)|who(?:'s|\s+is|\s+are)|when(?:'s|\s+is|\s+does)|"
        r"where(?:'s|\s+is|\s+are)|how\s+much\s+is|tell\s+me\s+(?:about|the)|give\s+me\s+(?:the)?)\s+",
        "",
        cleaned,
    )
    cleaned = re.sub(r"[?!.,;:]+$", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if entity and len(cleaned.split()) > 10:
        keep_words = [
            w for w in cleaned.split()
            if w.lower() not in _STOP_WORDS or w[:1].isupper()
        ]
        distilled = " ".join(keep_words[:8])
        return distilled or entity
    return cleaned or entity or (query or "").strip()


class WebCrawler:
    """Bounded async page fetcher with SSRF guards, caching, and structured extraction."""

    def __init__(
        self,
        http_client: httpx.AsyncClient | None = None,
        *,
        timeout_seconds: float = 8.0,
        max_bytes: int = _MAX_PAGE_BYTES,
        max_concurrent: int = _MAX_CONCURRENT_CRAWLS,
        verify_dns: bool = True,
    ):
        self.timeout_seconds = timeout_seconds
        self.max_bytes = max_bytes
        self.verify_dns = verify_dns
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._cache = _TTLCache()
        self._owns_client = http_client is None
        self.http_client = http_client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(timeout_seconds, connect=4.0),
            limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
            headers={"User-Agent": _USER_AGENT, "Accept": _ACCEPT_HEADER, "Accept-Language": "en-US,en;q=0.9"},
        )

    async def close(self):
        if self._owns_client:
            await self.http_client.aclose()

    async def _read_bounded(self, response: httpx.Response) -> str:
        chunks = []
        total = 0
        async for chunk in response.aiter_bytes(chunk_size=16384):
            total += len(chunk)
            if total > self.max_bytes:
                remaining = self.max_bytes - (total - len(chunk))
                if remaining > 0:
                    chunks.append(chunk[:remaining])
                break
            chunks.append(chunk)
        raw = b"".join(chunks)
        encoding = response.encoding or "utf-8"
        try:
            return raw.decode(encoding, errors="replace")
        except LookupError:
            return raw.decode("utf-8", errors="replace")

    async def fetch_page(self, url: str, deadline: float | None = None) -> CrawledPage | None:
        if not is_safe_public_url(url):
            return None
        cached = self._cache.get(url)
        if cached is not None:
            return cached

        async with self._semaphore:
            current_url = url
            for _ in range(_MAX_REDIRECTS + 1):
                if deadline is not None:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0.2:
                        return None
                    req_timeout = min(self.timeout_seconds, remaining)
                else:
                    req_timeout = self.timeout_seconds

                if self.verify_dns and not await _resolves_to_public_ip(current_url):
                    return None

                try:
                    async with asyncio.timeout(req_timeout) if hasattr(asyncio, "timeout") else _NullCtx():
                        async with self.http_client.stream(
                            "GET",
                            current_url,
                            timeout=req_timeout,
                        ) as response:
                            if 300 <= response.status_code < 400:
                                location = response.headers.get("location")
                                if not location:
                                    return None
                                next_url = urljoin(current_url, location)
                                if not is_safe_public_url(next_url):
                                    return None
                                if _LOGIN_REDIRECT_PATH.search(urlsplit(next_url).path):
                                    return None
                                current_url = next_url
                                continue
                            if response.status_code >= 400:
                                return None
                            ctype = (response.headers.get("content-type") or "").lower()
                            if ctype and not any(allowed in ctype for allowed in _ALLOWED_CONTENT_TYPES):
                                return None
                            body = await self._read_bounded(response)
                            page = extract_page_content(body, current_url, ctype)
                            if page.blocked:
                                return None
                            self._cache.set(url, page)
                            return page
                except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError):
                    return None
                except Exception as error:
                    logger.debug("Crawl skipped (%s).", type(error).__name__)
                    return None
            return None

    async def crawl_many(
        self,
        urls: list[str],
        *,
        deadline: float | None = None,
        max_pages: int = 5,
        min_ready: int = 3,
        straggler_grace_seconds: float = 0.9,
    ) -> dict[str, CrawledPage]:
        unique_urls = []
        seen = set()
        for url in urls:
            if url and url not in seen and is_safe_public_url(url):
                seen.add(url)
                unique_urls.append(url)
            if len(unique_urls) >= max_pages:
                break
        if not unique_urls:
            return {}
        target_ready = min(max(1, min_ready), len(unique_urls))
        task_to_url = {
            asyncio.create_task(self.fetch_page(u, deadline=deadline)): u
            for u in unique_urls
        }
        pending = set(task_to_url)
        pages: dict[str, CrawledPage] = {}
        grace_deadline = None
        loop = asyncio.get_running_loop()
        try:
            while pending:
                wait_timeout = None
                if grace_deadline is not None:
                    wait_timeout = max(0.0, grace_deadline - loop.time())
                    if wait_timeout <= 0.0:
                        break
                elif deadline is not None:
                    wait_timeout = max(0.0, deadline - loop.time())
                    if wait_timeout <= 0.0:
                        break
                done, pending = await asyncio.wait(
                    pending,
                    timeout=wait_timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not done:
                    break
                for task in done:
                    url = task_to_url[task]
                    try:
                        res = task.result()
                    except Exception:
                        continue
                    if isinstance(res, CrawledPage) and (res.word_count >= 20 or res.tables or res.faqs):
                        pages[url] = res
                if grace_deadline is None and len(pages) >= target_ready and pending:
                    grace_deadline = loop.time() + straggler_grace_seconds
        finally:
            for task in pending:
                if not task.done():
                    task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        return pages


class _NullCtx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


# ---------------------------------------------------------------------------
# Open, keyless, zero-CAPTCHA fallback providers (official APIs & RSS feeds)
# ---------------------------------------------------------------------------

async def _safe_get_json(client: httpx.AsyncClient, url: str, params: dict | None, timeout: float):
    try:
        resp = await asyncio.wait_for(
            client.get(url, params=params, timeout=timeout),
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        return resp.json()
    except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError, ValueError):
        return None


async def _safe_get_text(client: httpx.AsyncClient, url: str, params: dict | None, timeout: float):
    try:
        resp = await asyncio.wait_for(
            client.get(url, params=params, timeout=timeout),
            timeout=timeout,
        )
        if resp.status_code != 200:
            return None
        return resp.text
    except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError):
        return None


async def fetch_weather_fallback(
    client: httpx.AsyncClient,
    location: str,
    deadline: float,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not location:
        return []
    geo = await _safe_get_json(
        client,
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": location, "count": 1, "language": "en", "format": "json"},
        timeout=min(4.0, remaining * 0.5),
    )
    results = geo.get("results") if isinstance(geo, dict) else None
    if not isinstance(results, list) or not results:
        return []
    place = results[0]
    lat = place.get("latitude")
    lon = place.get("longitude")
    if lat is None or lon is None:
        return []

    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.3:
        return []
    forecast = await _safe_get_json(
        client,
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 5,
            "timezone": "auto",
        },
        timeout=min(4.5, remaining),
    )
    if not isinstance(forecast, dict) or not forecast.get("current"):
        return []

    cur = forecast["current"]
    name = ", ".join(
        str(p) for p in (place.get("name"), place.get("admin1"), place.get("country")) if p
    )
    cond = _WEATHER_CODES.get(cur.get("weather_code"), "Unknown")
    parts = [
        f"Location: {name}.",
        f"Current: {cur.get('temperature_2m')} C (feels like {cur.get('apparent_temperature')} C), "
        f"{cond}, humidity {cur.get('relative_humidity_2m')}%, "
        f"wind {cur.get('wind_speed_10m')} km/h, precipitation {cur.get('precipitation')} mm.",
    ]
    tables = []
    daily = forecast.get("daily")
    if isinstance(daily, dict) and isinstance(daily.get("time"), list):
        rows = ["| Date | Low | High | Rain % | Condition |", "| --- | --- | --- | --- | --- |"]
        times = daily["time"]
        mins = daily.get("temperature_2m_min") or []
        maxs = daily.get("temperature_2m_max") or []
        probs = daily.get("precipitation_probability_max") or []
        codes = daily.get("weather_code") or []
        for idx, day in enumerate(times[:5]):
            lo = f"{mins[idx]} C" if idx < len(mins) else "n/a"
            hi = f"{maxs[idx]} C" if idx < len(maxs) else "n/a"
            rain = f"{probs[idx]}%" if idx < len(probs) and probs[idx] is not None else "n/a"
            dc = _WEATHER_CODES.get(codes[idx], "n/a") if idx < len(codes) else "n/a"
            rows.append(f"| {day} | {lo} | {hi} | {rain} | {dc} |")
        table = "\n".join(rows)
        tables.append(table)
        parts.append(table)

    return [FallbackHit(
        title=f"Weather forecast for {name}",
        url="https://open-meteo.com/",
        content="\n".join(parts),
        source="open_meteo",
        published_at=_parse_date(cur.get("time")) or datetime.now(timezone.utc),
        extra_tables=tuple(tables),
    )]


async def fetch_arxiv_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 5,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    xml_text = await _safe_get_text(
        client,
        "https://export.arxiv.org/api/query",
        {
            "search_query": f"all:{query}",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": limit,
        },
        timeout=min(5.0, remaining),
    )
    if not xml_text:
        return []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for entry in root.findall("atom:entry", ns)[:limit]:
        title = _clean_ws(entry.findtext("atom:title", "", ns))
        summary = _clean_ws(entry.findtext("atom:summary", "", ns))
        link = _clean_ws(entry.findtext("atom:id", "", ns))
        pub = _parse_date(entry.findtext("atom:published", "", ns))
        authors = [
            _clean_ws(a.findtext("atom:name", "", ns))
            for a in entry.findall("atom:author", ns)[:4]
        ]
        if title and link and summary:
            hits.append(FallbackHit(
                title=title[:240],
                url=link,
                content=summary[:1800],
                source="arxiv_api",
                published_at=pub,
                author=", ".join(a for a in authors if a),
            ))
    return hits


async def fetch_wikipedia_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 3,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://en.wikipedia.org/w/api.php",
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": limit,
            "prop": "extracts|info",
            "exintro": "1",
            "explaintext": "1",
            "exchars": "1800",
            "inprop": "url",
            "format": "json",
            "utf8": "1",
        },
        timeout=min(4.5, remaining),
    )
    pages = (data or {}).get("query", {}).get("pages") if isinstance(data, dict) else None
    if not isinstance(pages, dict):
        return []
    hits = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 999)):
        title = _clean_ws(str(page.get("title") or ""))
        extract = _clean_ws(str(page.get("extract") or ""))
        url = str(page.get("fullurl") or "")
        if title and extract and url:
            hits.append(FallbackHit(
                title=title[:240],
                url=url,
                content=extract[:2000],
                source="wikipedia",
                published_at=_parse_date(page.get("touched")),
            ))
    return hits


async def fetch_bbc_rss_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    *,
    section: str = "world",
    limit: int = 8,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4:
        return []
    feed_url = _BBC_FEEDS.get(section, _BBC_FEEDS["world"])
    xml_text = await _safe_get_text(client, feed_url, None, timeout=min(4.5, remaining))
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    hits = []
    for item in root.findall(".//item")[:25]:
        title = _clean_ws(item.findtext("title", ""))
        link = _clean_ws(item.findtext("link", ""))
        desc = _clean_ws(item.findtext("description", ""))
        pub = _parse_date(item.findtext("pubDate", ""))
        if title and link:
            hits.append(FallbackHit(
                title=title[:240],
                url=link,
                content=desc[:1200] or title,
                source="bbc_rss",
                published_at=pub,
            ))
    if query and section == "news":
        q_terms = set(_tokenize(query))
        if q_terms:
            hits.sort(
                key=lambda h: len(q_terms & set(_tokenize(f"{h.title} {h.content}"))),
                reverse=True,
            )
    return hits[:limit]


async def fetch_hn_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    *,
    recent: bool = False,
    limit: int = 6,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    endpoint = (
        "https://hn.algolia.com/api/v1/search_by_date"
        if recent
        else "https://hn.algolia.com/api/v1/search"
    )
    data = await _safe_get_json(
        client,
        endpoint,
        {"query": query, "tags": "story", "hitsPerPage": limit},
        timeout=min(4.5, remaining),
    )
    raw_hits = data.get("hits") if isinstance(data, dict) else None
    if not isinstance(raw_hits, list):
        return []
    hits = []
    for item in raw_hits:
        if not isinstance(item, dict):
            continue
        title = _clean_ws(str(item.get("title") or ""))
        url = str(item.get("url") or "").strip()
        if not url and item.get("objectID"):
            url = f"https://news.ycombinator.com/item?id={item['objectID']}"
        story_text = _clean_ws(str(item.get("story_text") or ""))
        points = item.get("points")
        comments = item.get("num_comments")
        meta = []
        if points is not None:
            meta.append(f"{points} points")
        if comments is not None:
            meta.append(f"{comments} comments")
        content = story_text or title
        if meta:
            content = f"{content} ({', '.join(meta)})"
        if title and url and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=title[:240],
                url=url,
                content=content[:1200],
                source="hn_algolia",
                published_at=_parse_date(item.get("created_at")),
                author=_clean_ws(str(item.get("author") or ""))[:80],
            ))
    return hits


async def fetch_stackexchange_fallback(
    client: httpx.AsyncClient,
    query: str,
    deadline: float,
    limit: int = 4,
) -> list[FallbackHit]:
    remaining = deadline - asyncio.get_running_loop().time()
    if remaining <= 0.4 or not query:
        return []
    data = await _safe_get_json(
        client,
        "https://api.stackexchange.com/2.3/search/advanced",
        {
            "order": "desc",
            "sort": "relevance",
            "q": query,
            "site": "stackoverflow",
            "pagesize": limit,
            "filter": "default",
        },
        timeout=min(4.5, remaining),
    )
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    hits = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = _clean_ws(str(item.get("title") or ""))
        url = str(item.get("link") or "")
        tags = ", ".join(str(t) for t in (item.get("tags") or [])[:5])
        score = item.get("score", 0)
        answered = "answered" if item.get("is_answered") else "unanswered"
        content = f"{title}. Tags: {tags}. Score: {score} ({answered})."
        if title and url and is_safe_public_url(url):
            hits.append(FallbackHit(
                title=title[:240],
                url=url,
                content=content,
                source="stackexchange",
                published_at=_parse_date(item.get("last_activity_date")),
            ))
    return hits


async def run_fallback_providers(
    client: httpx.AsyncClient,
    query: str,
    entity: str,
    *,
    intent: str = "general",
    categories: str = "general",
    deadline: float,
) -> list[FallbackHit]:
    """Run intent-appropriate keyless public sources concurrently."""
    search_q = condense_search_query(query, entity)
    tasks = []
    if intent == "weather":
        tasks.append(fetch_weather_fallback(client, entity or search_q, deadline))
    elif re.search(r"\b(?:arxiv|preprints?|papers?)\b", query, re.I):
        tasks.append(fetch_arxiv_fallback(client, entity or search_q, deadline))
        tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=2))
    elif categories == "news":
        if not entity:
            section = "world" if re.search(r"\b(?:world|global|international)\b", query, re.I) else "news"
            tasks.append(fetch_bbc_rss_fallback(client, "", deadline, section=section))
            tasks.append(fetch_hn_fallback(client, "news", deadline, recent=True, limit=5))
        else:
            tasks.append(fetch_hn_fallback(client, entity or search_q, deadline, recent=True, limit=6))
            tasks.append(fetch_bbc_rss_fallback(client, entity or search_q, deadline, section="news", limit=6))
            tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=2))
    elif intent == "technical":
        tasks.append(fetch_stackexchange_fallback(client, search_q, deadline))
        tasks.append(fetch_hn_fallback(client, entity or search_q, deadline, limit=4))
        tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=2))
    else:
        tasks.append(fetch_wikipedia_fallback(client, entity or search_q, deadline, limit=3))
        tasks.append(fetch_hn_fallback(client, entity or search_q, deadline, limit=5))
        if intent == "comparison":
            tasks.append(fetch_wikipedia_fallback(client, search_q, deadline, limit=2))

    if not tasks:
        return []
    raw_results = await asyncio.gather(*tasks, return_exceptions=True)
    combined: list[FallbackHit] = []
    for batch in raw_results:
        if isinstance(batch, list):
            combined.extend(batch)
    return combined
