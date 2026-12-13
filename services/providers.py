"""Fixed API destinations only. URLs returned by search go through SafeFetcher."""
import asyncio
import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from services.fetch import FetchError, _normalize_url


class ProviderError(Exception):
    pass


class SearchProvider(Protocol):
    name: str

    async def search(self, topic: str) -> list[str]:
        """Return discovery URLs only. No snippet is evidence."""
        ...


async def api_json(client, method, url, **kwargs):
    async with client.stream(method, url, follow_redirects=False, **kwargs) as response:
        if response.status_code == 429:
            raise ProviderError("rate_limited")
        if response.status_code != 200 or response.headers.get("content-encoding", "identity") != "identity":
            raise ProviderError("unavailable")
        data = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=32768):
            if len(data) + len(chunk) > 1_500_000:
                raise ProviderError("too_large")
            data.extend(chunk)
    try:
        return json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise ProviderError("invalid_response") from exc


def _urls(payload, field):
    items = payload.get(field) if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise ProviderError("invalid_response")
    urls = []
    for item in items[:12]:
        if not isinstance(item, dict):
            continue
        try:
            url, _, _ = _normalize_url(item.get("url"))
        except FetchError:
            continue
        if url not in urls:
            urls.append(url)
    return urls


class Mwmbl:
    name = "mwmbl"

    def __init__(self, client):
        self.client = client
        self.next_call = 0.0
        self.lock = asyncio.Lock()

    async def search(self, topic):
        async with self.lock:
            await asyncio.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + 1.05
        data = await api_json(self.client, "GET", "https://api.mwmbl.org/api/v2/search/",
                              params={"q": topic})
        return _urls(data, "results")


class Jina:
    name = "jina"
    # Reserve the full request budget even on ambiguous failures.
    tokens = 10000

    def __init__(self, client, path, key, calls, budget):
        self.client = client
        self.path = path
        self.key = key
        self.calls = calls
        self.budget = budget

    def reserve(self):
        if not self.key or self.calls <= 0 or self.budget < self.tokens:
            raise ProviderError("unconfigured")
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        with sqlite3.connect(self.path, timeout=0.5) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS jina_usage (
                month TEXT PRIMARY KEY, calls INTEGER, tokens INTEGER)""")
            db.execute("INSERT OR IGNORE INTO jina_usage VALUES (?,0,0)", (month,))
            updated = db.execute("""
                UPDATE jina_usage SET calls=calls+1, tokens=tokens+?
                WHERE month=? AND calls<? AND tokens+?<=?
            """, (self.tokens, month, self.calls, self.tokens, self.budget))
            if not updated.rowcount:
                raise ProviderError("quota_exhausted")

    async def search(self, topic):
        await asyncio.to_thread(self.reserve)
        data = await api_json(
            self.client, "POST", "https://s.jina.ai/",
            headers={"Authorization": "Bearer " + self.key, "Accept": "application/json",
                     "X-Respond-With": "no-content", "X-Token-Budget": str(self.tokens)},
            json={"q": topic, "num": 5},
        )
        return _urls(data, "data")


class Reader:
    """Anonymous Reader for opt-in public provider hits only."""

    def __init__(self, client, hosts):
        self.client = client
        self.hosts = hosts

    async def read(self, url):
        parts = urlsplit(url)
        if (parts.scheme != "https" or parts.netloc not in self.hosts
                or parts.query or parts.fragment or parts.username or parts.password
                or not re.fullmatch(r"/[a-zA-Z0-9/_.-]{1,180}", parts.path)
                or re.search(r"(?i)login|private|sign[-_]?in|token|auth|reset|share|invite|account|[a-z0-9]{24}", parts.path)):
            return ""
        result = await api_json(
            self.client, "POST", "https://r.jina.ai/",
            headers={"Accept": "application/json", "X-Timeout": "2"},
            json={"url": url},
        )
        data = result.get("data") if isinstance(result, dict) else None
        if not isinstance(data, dict) or data.get("url") != url:
            return ""
        content = data.get("content")
        return content[:40000] if isinstance(content, str) else ""


@dataclass
class Usage:
    name: str = "disabled"
    status: str = "disabled"
    attempts: int = 0
    leads: int = 0
    pages: int = 0
    elapsed_ms: float = 0.0
    candidate_urls: set[str] = field(default_factory=set)
    read_urls: set[str] = field(default_factory=set)
    fetch_ms: float = 0.0
    extraction_ms: float = 0.0
    provider_stats: dict[str, dict] = field(default_factory=dict)
    rejected: list[dict] = field(default_factory=list)


def api_client():
    return httpx.AsyncClient(
        timeout=httpx.Timeout(3, connect=1.5), trust_env=False,
        headers={"Accept-Encoding": "identity"},
        limits=httpx.Limits(max_connections=8),
    )
