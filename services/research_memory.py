"""Bounded in-memory storage for recent research evidence tied to delivered bot messages.

Used to resolve conversational follow-ups (quote/reply) to the original sources
without exposing unrelated history. Guest mode does not use this store.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from services.crawler import Figure
from services.planner import canonicalize_url

_MAX_ENTRIES = 256
_MAX_ENTRIES_PER_SCOPE = 24
_TTL_SECONDS = 2 * 60 * 60
_MAX_CONTENT_CHARS = 700


def _now() -> float:
    return time.monotonic()


def _clean(text: str, limit: int = 280) -> str:
    return " ".join(str(text or "").split())[:limit]


def _scope_key(chat_id, thread_id) -> tuple:
    return (int(chat_id), int(thread_id or 0))


@dataclass(frozen=True)
class StoredSource:
    source_id: str
    url: str
    title: str
    content: str
    parent_url: str = ""
    topic: str = ""
    published_at: str = ""
    coverage: str = ""
    figures: tuple[Figure, ...] = ()
    can_refresh_photos: bool = False


@dataclass(frozen=True)
class StoredResearchContext:
    chat_id: int
    thread_id: int
    message_ids: tuple[int, ...]
    query: str
    subject: str
    sources: tuple[StoredSource, ...]
    created_at: float = field(default_factory=_now)

    def is_expired(self, now: float | None = None) -> bool:
        return ((now or _now()) - self.created_at) > _TTL_SECONDS


class ResearchMemoryStore:
    def __init__(self, *, max_entries: int = _MAX_ENTRIES, ttl_seconds: float = _TTL_SECONDS):
        self.max_entries = max(16, int(max_entries))
        self.ttl_seconds = max(60.0, float(ttl_seconds))
        self._entries: dict[tuple, StoredResearchContext] = {}

    def _prune(self, now: float | None = None) -> None:
        current = now or _now()
        expired = [key for key, value in self._entries.items() if (current - value.created_at) > self.ttl_seconds]
        for key in expired:
            self._entries.pop(key, None)
        if len(self._entries) <= self.max_entries:
            return
        # Drop oldest first.
        for key, _ in sorted(self._entries.items(), key=lambda item: item[1].created_at)[: len(self._entries) - self.max_entries]:
            self._entries.pop(key, None)

    def remember(self, *, chat_id, thread_id, message_ids, query: str, subject: str = "", results=(),
                 visible_sources=None) -> None:
        if not chat_id or not message_ids:
            return
        now = _now()
        self._prune(now)
        sources = []
        seen = set()
        for index, result in enumerate(results or (), 1):
            url = str(getattr(result, "url", "") or "").strip()
            canon = canonicalize_url(url) or url
            if not canon or canon in seen:
                continue
            seen.add(canon)
            content = _clean(getattr(result, "content", "") or "", _MAX_CONTENT_CHARS)
            title = _clean(getattr(result, "title", "") or "", 200)
            published = getattr(result, "published_at", None)
            published_at = ""
            if hasattr(published, "isoformat"):
                published_at = published.isoformat()
            elif published:
                published_at = _clean(str(published), 64)
            visible = visible_sources is None or str(getattr(result, "source_id", "") or index) in visible_sources
            readable = (getattr(result, "crawled", False)
                        and getattr(result, "coverage", "") not in {"preview", "snippet", "metadata_only"})
            sources.append(StoredSource(
                source_id=_clean(getattr(result, "source_id", "") or "", 16),
                url=url,
                title=title,
                content=content,
                parent_url=_clean(getattr(result, "parent_url", "") or "", 300),
                topic=_clean(getattr(result, "topic", "") or "", 80),
                published_at=published_at,
                coverage=_clean(getattr(result, "coverage", "") or "", 24),
                figures=tuple(getattr(result, "figures", ())[:4]) if visible and readable else (),
                can_refresh_photos=bool(visible and readable),
            ))
        ctx = StoredResearchContext(
            chat_id=int(chat_id),
            thread_id=int(thread_id or 0),
            message_ids=tuple(int(mid) for mid in message_ids if mid),
            query=_clean(query, 300),
            subject=_clean(subject, 300),
            sources=tuple(sources[:24]),
            created_at=now,
        )
        if not ctx.message_ids:
            return
        for mid in ctx.message_ids:
            self._entries[(ctx.chat_id, ctx.thread_id, int(mid))] = ctx
        # Per-scope cap.
        scope = _scope_key(chat_id, thread_id)
        scoped = [(key, value) for key, value in self._entries.items() if key[0] == scope[0] and key[1] == scope[1]]
        if len(scoped) > _MAX_ENTRIES_PER_SCOPE:
            for key, _ in sorted(scoped, key=lambda item: item[1].created_at)[: len(scoped) - _MAX_ENTRIES_PER_SCOPE]:
                self._entries.pop(key, None)

    def get(self, *, chat_id, thread_id, message_id) -> StoredResearchContext | None:
        if not chat_id or not message_id:
            return None
        self._prune()
        ctx = self._entries.get((int(chat_id), int(thread_id or 0), int(message_id)))
        if ctx is None or ctx.is_expired():
            return None
        return ctx

    def clear_scope(self, *, chat_id, thread_id) -> None:
        scope = _scope_key(chat_id, thread_id)
        for key in [k for k in self._entries if k[0] == scope[0] and k[1] == scope[1]]:
            self._entries.pop(key, None)


_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]{2,}")


def _tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _WORD_RE.finditer(text or "")}


def select_sources_for_quote(ctx: StoredResearchContext | None, quote: str, *, limit: int = 4) -> list[StoredSource]:
    """Pick stored sources most relevant to a selected quote."""
    if ctx is None or not ctx.sources:
        return []
    quote_tokens = _tokens(quote)
    if not quote_tokens:
        return list(ctx.sources[:limit])
    scored = []
    for source in ctx.sources:
        hay = " ".join([source.title, source.topic, source.content, source.url])
        hay_tokens = _tokens(hay)
        overlap = len(quote_tokens & hay_tokens)
        # Prefer actual article sources (with parent_url) over homepage records.
        bonus = 2 if source.parent_url else 0
        # Prefer sources whose content contains a distinctive phrase from quote.
        phrase_bonus = 0
        lower_hay = hay.lower()
        for chunk in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\- ]{12,}", quote or ""):
            chunk = " ".join(chunk.split()).lower()
            if len(chunk) >= 18 and chunk[:40] in lower_hay:
                phrase_bonus = 5
                break
        score = overlap + bonus + phrase_bonus
        scored.append((score, source))
    scored.sort(key=lambda item: item[0], reverse=True)
    picked = [source for score, source in scored if score > 0][:limit]
    if picked:
        return picked
    # Fallback: return article sources, not homepage.
    articles = [s for s in ctx.sources if s.parent_url]
    return (articles or list(ctx.sources))[:limit]


def split_followup_topics(text: str, *, max_topics: int = 3) -> list[str]:
    """Split a quote/follow-up subject into distinct topic clauses deterministically."""
    raw = " ".join((text or "").replace("\r", "\n").split())
    if not raw:
        return []
    # Split on strong separators first.
    parts = re.split(r"(?<=[.!?])\s+|\n+|\s+[;|]\s+|\s+Separately,?\s+|\s+Meanwhile,?\s+|\s+Also,?\s+", raw)
    cleaned = []
    for part in parts:
        part = part.strip(" -\t")
        if len(part) < 20:
            continue
        cleaned.append(part[:280])
    if not cleaned:
        cleaned = [raw[:280]]
    # Dedupe near-identical clauses.
    unique = []
    seen = set()
    for part in cleaned:
        key = " ".join(_tokens(part))
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(part)
    return unique[:max_topics]


def build_followup_queries(subject: str, *, max_queries: int = 6) -> list[str]:
    """Build neutral, targeted search queries from a follow-up subject."""
    topics = split_followup_topics(subject, max_topics=3)
    if not topics:
        topics = [" ".join((subject or "").split())[:200]] if subject else []
    queries: list[str] = []
    seen = set()

    def add(q: str):
        q = " ".join((q or "").split()).strip()
        if len(q) < 8:
            return
        key = q.lower()
        if key in seen:
            return
        seen.add(key)
        queries.append(q[:220])

    for topic in topics:
        # Keep the core topic as a query.
        add(topic)
        # A details/latest query.
        add(f"{topic} what happened details latest")
        # A verification/official query when it looks like a reported event.
        if re.search(r"\b(killed|attack|strike|protest|arrested|elected|fired|resigned|crash|died|injured|broke through|announced)\b", topic, re.I):
            add(f"{topic} official statement report")
    return queries[:max_queries]
