import asyncio
import html
import inspect
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

from config.settings import (
    NEWS_DEFAULT_TIMEZONE,
    NEWS_FEED_CACHE_SECONDS,
    NEWS_FEED_DEADLINE_SECONDS,
    NEWS_FEED_URLS,
)
from services.publishers import configured_publishers, publisher_name
from services.reader import (
    MAX_PAGE_BYTES,
    FetchFailure,
    validate_public_url,
)
from services.search import (
    SearchOutcome,
    SearchRequest,
    SearchResult,
    _canonical_url,
)

logger = logging.getLogger(__name__)

MAX_FEED_BYTES = MAX_PAGE_BYTES
MAX_FEED_ITEMS = 100
MAX_SUMMARY_CHARS = 1200
MAX_CONCURRENT_FEEDS = 3
MAX_FEED_BACKOFF_SECONDS = 3600
_TAG = re.compile(r"<[^>]*>")
_SPACE = re.compile(r"\s+")
_TRACKING_PARAMETER = re.compile(
    r"^(?:utm_.+|fbclid|gclid|mc_cid|mc_eid|ref_src)$",
    re.IGNORECASE,
)


@dataclass
class _FeedState:
    results: tuple = ()
    expires_at: float = 0.0
    retry_at: float = 0.0
    failures: int = 0


def _local_name(tag):
    return tag.rsplit("}", 1)[-1].casefold()


def _child_text(element, names):
    for child in element.iter():
        if _local_name(child.tag) not in names:
            continue
        if _local_name(child.tag) == "link":
            href = child.attrib.get("href")
            if href:
                return href.strip()
        if child.text and child.text.strip():
            return child.text.strip()
    return None


def _feed_link(element):
    for child in element:
        if _local_name(child.tag) != "link":
            continue
        href = child.attrib.get("href")
        relation = child.attrib.get("rel", "alternate").casefold()
        if href and relation in {"alternate", ""}:
            return href.strip()
        if child.text and child.text.strip():
            return child.text.strip()
    return None


def _publication_date(element):
    values = []
    for child in element:
        name = _local_name(child.tag)
        if name in {"published", "pubdate", "date", "issued"}:
            if child.text and child.text.strip():
                values.append(child.text.strip())
    for value in values:
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                return date.fromisoformat(value)
            normalized = (
                value[:-1] + "+00:00"
                if value.endswith("Z")
                else value
            )
            try:
                parsed = datetime.fromisoformat(normalized)
            except ValueError:
                parsed = parsedate_to_datetime(value)
            if parsed.utcoffset() is not None:
                return parsed.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
    return None


def _plain_text(value):
    if not isinstance(value, str):
        return ""
    return _SPACE.sub(" ", html.unescape(_TAG.sub(" ", value))).strip()


def _canonical_feed_url(feed_url, link):
    canonical = _canonical_url(urljoin(feed_url, link))
    if canonical is None:
        return None
    parsed = urlsplit(canonical)
    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(
                parsed.query,
                keep_blank_values=True,
            )
            if not _TRACKING_PARAMETER.fullmatch(key)
        ]
    )
    return urlunsplit((
        parsed.scheme,
        parsed.netloc,
        parsed.path,
        query,
        "",
    ))


def _feed_items(body, source, feed_url):
    if not body or len(body) > MAX_FEED_BYTES:
        raise ValueError("Feed body is empty or too large.")
    if re.search(rb"<!DOCTYPE|<!ENTITY", body, re.IGNORECASE):
        raise ValueError("Feed contains a prohibited XML declaration.")
    root = ET.fromstring(body)
    entries = [
        element for element in root.iter()
        if _local_name(element.tag) in {"item", "entry"}
    ][:MAX_FEED_ITEMS]
    normalized = []
    for entry in entries:
        title = _plain_text(_child_text(entry, {"title"}))
        link = _feed_link(entry)
        if not title or not link:
            continue
        canonical = _canonical_feed_url(feed_url, link)
        parsed_url = validate_public_url(canonical) if canonical else None
        hostname = (
            (parsed_url.hostname or "").lower()
            if parsed_url is not None
            else ""
        )
        if (
            parsed_url is None
            or parsed_url.scheme.lower() != "https"
            or not any(
                hostname == domain
                or hostname.endswith(f".{domain}")
                for domain in source.feed_hosts
            )
        ):
            continue
        summary = _plain_text(_child_text(
            entry,
            {"description", "summary", "encoded"},
        ))
        normalized.append(SearchResult(
            title=title[:500],
            url=canonical,
            content=summary[:MAX_SUMMARY_CHARS],
            score=1.0,
            published_at=_publication_date(entry),
            kind="structured",
            publisher=source.name,
        ))
    return tuple(normalized)


def _topic_for_query(query):
    normalized = query.casefold()
    if re.search(r"\b(?:anime|manga)\b", normalized):
        return "anime"
    if re.search(r"\b(?:gaming|video\s+games?)\b", normalized):
        return "gaming"
    if re.search(r"\b(?:music|recording\s+industry)\b", normalized):
        return "music"
    if re.search(
        r"\b(?:entertainment|hollywood|film|television|tv)\b",
        normalized,
    ):
        return "entertainment"
    if re.search(
        r"\b(?:sports?|football|soccer|basketball|cricket|tennis)\b",
        normalized,
    ):
        return "sports"
    return "general"


def _publication_timestamp(value, timezone_name):
    if isinstance(value, datetime):
        if value.utcoffset() is None:
            return 0.0
        return value.timestamp()
    if isinstance(value, date):
        local_midnight = datetime.combine(
            value,
            datetime.min.time(),
            tzinfo=ZoneInfo(timezone_name),
        )
        return local_midnight.timestamp()
    return 0.0


def _is_in_today(value, today, timezone_name):
    if isinstance(value, datetime):
        return (
            value.utcoffset() is not None
            and value.astimezone(ZoneInfo(timezone_name)).date() == today
        )
    return isinstance(value, date) and value == today


def _same_story(left, right):
    left_url = _canonical_url(left.url)
    right_url = _canonical_url(right.url)
    if left_url is not None and left_url == right_url:
        return True
    a = re.sub(r"\W+", " ", left.title.casefold()).strip()
    b = re.sub(r"\W+", " ", right.title.casefold()).strip()
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() >= 0.86


def merge_news_results(
    search_outcome,
    feed_results,
    request,
    timezone_name=NEWS_DEFAULT_TIMEZONE,
    now=None,
):
    zone = ZoneInfo(timezone_name)
    current = now or datetime.now(timezone.utc)
    if current.utcoffset() is None:
        raise ValueError("News filtering needs a timezone-aware clock.")
    today = current.astimezone(zone).date()
    candidates = list(feed_results)
    if search_outcome.status == "ok":
        candidates.extend(search_outcome.results)

    filtered = []
    for result in candidates:
        publication = result.published_at
        if publication is None or (
            isinstance(publication, datetime)
            and publication.utcoffset() is None
        ):
            continue
        if (
            request.time_range == "day"
            and not _is_in_today(publication, today, timezone_name)
        ):
            continue
        if not result.publisher:
            name = publisher_name(result.url)
            if name:
                result = SearchResult(
                    title=result.title,
                    url=result.url,
                    content=result.content,
                    source_id=result.source_id,
                    chunks=result.chunks,
                    score=result.score,
                    published_at=result.published_at,
                    kind=result.kind,
                    publisher=name,
                    retrieved_at=result.retrieved_at,
                    locator=result.locator,
                )
        duplicate_index = next(
            (
                index
                for index, existing in enumerate(filtered)
                if _same_story(existing, result)
            ),
            None,
        )
        if duplicate_index is None:
            filtered.append(result)
            continue
        existing = filtered[duplicate_index]
        existing_dated = existing.published_at is not None
        result_dated = result.published_at is not None
        if result_dated != existing_dated:
            prefer_result = result_dated
        else:
            prefer_result = (
                result.kind == "structured"
                and existing.kind != "structured"
            ) or (
                result.kind == existing.kind
                and (
                    result.score > existing.score
                    or (
                        result.score == existing.score
                        and _publication_timestamp(
                            result.published_at,
                            timezone_name,
                        )
                        > _publication_timestamp(
                            existing.published_at,
                            timezone_name,
                        )
                    )
                )
            )
        if prefer_result:
            filtered[duplicate_index] = result

    filtered.sort(
        key=lambda result: (
            -result.score,
            -_publication_timestamp(
                result.published_at,
                timezone_name,
            ),
        )
    )
    selected = tuple(
        SearchResult(
            title=result.title,
            url=result.url,
            content=result.content,
            source_id=str(index),
            chunks=result.chunks,
            score=result.score,
            published_at=result.published_at,
            kind=result.kind,
            publisher=result.publisher,
            retrieved_at=result.retrieved_at,
            locator=result.locator,
        )
        for index, result in enumerate(filtered[:3], 1)
    )
    if selected:
        return SearchOutcome(
            "ok",
            selected,
            search_outcome.query,
            fallback_used=search_outcome.fallback_used,
        )
    if search_outcome.status == "ok":
        return SearchOutcome("empty", (), search_outcome.query)
    return search_outcome


class NewsClient:
    def __init__(
        self,
        fetcher,
        feed_urls=NEWS_FEED_URLS,
        cache_seconds=NEWS_FEED_CACHE_SECONDS,
        deadline_seconds=NEWS_FEED_DEADLINE_SECONDS,
    ):
        if not 60 <= cache_seconds <= 86400:
            raise ValueError(
                "Feed cache duration must be between 60 and 86400 seconds."
            )
        if not 1 <= deadline_seconds <= 30:
            raise ValueError(
                "Feed deadline must be between 1 and 30 seconds."
            )
        self.fetcher = fetcher
        self.sources = configured_publishers(feed_urls)
        if fetcher is None and any(
            source.availability == "configured"
            and source.feed_url is not None
            for source in self.sources
        ):
            raise ValueError(
                "A reviewed fetcher is required for configured feeds."
            )
        self.cache_seconds = cache_seconds
        self.deadline_seconds = deadline_seconds
        self._states = {
            source.key: _FeedState()
            for source in self.sources
        }
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_FEEDS)

    async def close(self):
        close = getattr(self.fetcher, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result

    async def _fetch_source(self, source):
        feed_url = source.feed_url
        if feed_url is None or source.availability != "configured":
            return ()
        state = self._states[source.key]
        now = time.monotonic()
        if state.expires_at > now:
            return state.results
        if state.retry_at > now:
            return ()

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.deadline_seconds
        try:
            async with self._semaphore:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                page = await asyncio.wait_for(
                    self.fetcher(feed_url, deadline=deadline),
                    timeout=remaining,
                )
                if page.status_code != 200:
                    raise FetchFailure("http")
                final_url = validate_public_url(page.final_url)
                final_host = (
                    (final_url.hostname or "").lower()
                    if final_url is not None
                    else ""
                )
                if (
                    final_url is None
                    or final_url.scheme.lower() != "https"
                    or not any(
                        final_host == domain
                        or final_host.endswith(f".{domain}")
                        for domain in source.feed_hosts
                    )
                ):
                    raise FetchFailure("blocked")
                content_type = page.content_type.casefold().split(";", 1)[0]
                if content_type not in {
                    "application/atom+xml",
                    "application/rss+xml",
                    "application/xml",
                    "text/xml",
                }:
                    raise ValueError("Publisher endpoint did not return XML.")
                results = _feed_items(page.body, source, feed_url)
        except (
            FetchFailure,
            asyncio.TimeoutError,
            ET.ParseError,
            ValueError,
        ) as error:
            state.failures += 1
            delay = min(
                60 * (2 ** min(state.failures - 1, 6)),
                MAX_FEED_BACKOFF_SECONDS,
            )
            state.retry_at = time.monotonic() + delay
            logger.warning(
                "Publisher feed unavailable (publisher=%s, reason=%s).",
                source.key,
                type(error).__name__,
            )
            return ()
        state.results = results
        state.expires_at = time.monotonic() + self.cache_seconds
        state.retry_at = 0.0
        state.failures = 0
        return results

    async def headlines(self, request):
        topic = _topic_for_query(request.query)
        sources = tuple(
            source
            for source in self.sources
            if topic in source.topics
            or (topic == "general" and "world" in source.topics)
        )
        results = await asyncio.gather(*(
            self._fetch_source(source)
            for source in sources
        ))
        return tuple(item for group in results for item in group)


def create_news_client():
    from services.fetcher import FEED_ACCEPT, create_reviewed_fetcher

    sources = configured_publishers(NEWS_FEED_URLS)
    if not any(
        source.availability == "configured"
        and source.feed_url is not None
        for source in sources
    ):
        return NewsClient(None)
    return NewsClient(
        create_reviewed_fetcher(
            NEWS_FEED_DEADLINE_SECONDS,
            accept_header=FEED_ACCEPT,
        )
    )
