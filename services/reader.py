import asyncio
import ipaddress
import inspect
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Literal, Protocol
from urllib.parse import urlsplit

from config.settings import READER_DEADLINE_SECONDS, READER_ENABLED

logger = logging.getLogger(__name__)

MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_EXTRACTED_CHARS = 24000
_INTERSTITIAL_TEXT = re.compile(
    r"\b(?:access denied|captcha|cookie consent|enable javascript|"
    r"verify you are human|checking your browser)\b",
    re.IGNORECASE,
)
_THREAD_PATH = re.compile(r"/(?:thread|status|posts?)/", re.IGNORECASE)
_DOCS_PATH = re.compile(
    r"/(?:api|docs?|documentation|manual|reference|guide)(?:/|$)",
    re.IGNORECASE,
)
_DOCS_HOST = re.compile(r"^(?:docs?|developer|manual)\.", re.IGNORECASE)


class PageKind(str, Enum):
    ARTICLE = "article"
    DOCUMENTATION = "documentation"
    THREAD = "thread"
    HOMEPAGE = "homepage"
    INTERSTITIAL = "interstitial"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Page:
    final_url: str
    body: bytes
    status_code: int = 200
    content_type: str = "text/html"
    retrieved_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class ReviewedFetcher(Protocol):
    async def __call__(self, url: str, *, deadline: float) -> Page:
        """Fetch using enforced per-connection public egress and redirect checks."""
        ...


class FetchFailure(Exception):
    def __init__(self, status):
        if status not in {
            "blocked",
            "http",
            "timeout",
            "too_large",
            "unavailable",
        }:
            raise ValueError("Unsupported reviewed-fetcher failure status.")
        self.status = status
        super().__init__(status)


@dataclass(frozen=True)
class ReaderProgress:
    state: str
    hostname: str


@dataclass(frozen=True)
class ReaderResult:
    title: str
    url: str
    content: str
    publisher: str
    kind: PageKind
    retrieved_at: datetime
    published_at: date | datetime | None = None
    partial: bool = False

    @property
    def evidence_kind(self) -> Literal["page", "partial"]:
        if self.partial or self.kind in {
            PageKind.THREAD,
            PageKind.HOMEPAGE,
            PageKind.UNKNOWN,
        }:
            return "partial"
        return "page"


@dataclass(frozen=True)
class ReaderOutcome:
    status: str
    result: ReaderResult | None = None


def validate_public_url(url):
    """Validate URL syntax only; this does not authorize or resolve a fetch."""
    if not isinstance(url, str) or not url or len(url) > 2048:
        return None
    try:
        parsed = urlsplit(url.strip())
        hostname = parsed.hostname
        parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not parsed.netloc
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    hostname = hostname.rstrip(".").lower()
    if (
        not hostname
        or hostname == "localhost"
        or hostname.endswith((".localhost", ".local", ".internal"))
    ):
        return None
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        try:
            hostname.encode("idna")
        except UnicodeError:
            return None
    else:
        if not address.is_global:
            return None
    return parsed


def extract_body(page):
    if not isinstance(page, Page) or not page.body:
        return None
    from trafilatura import extract

    return extract(
        page.body,
        url=page.final_url,
        favor_precision=True,
        include_comments=False,
        include_tables=True,
        include_formatting=True,
        output_format="markdown",
    )


def _extract_metadata(page):
    from trafilatura.metadata import extract_metadata

    metadata = extract_metadata(
        page.body,
        default_url=page.final_url,
        extensive=False,
    )
    title = metadata.title.strip() if metadata.title else ""
    publisher = metadata.sitename.strip() if metadata.sitename else ""
    published_at = _parse_publication(metadata.date)
    return title, publisher, published_at


def _parse_publication(value):
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value)
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _classify_page(page, content, title, published_at):
    parsed = urlsplit(page.final_url)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or "/"
    if _INTERSTITIAL_TEXT.search(f"{title} {content[:4000]}"):
        return PageKind.INTERSTITIAL
    if _THREAD_PATH.search(path):
        return PageKind.THREAD
    if _DOCS_HOST.search(hostname) or _DOCS_PATH.search(path):
        return PageKind.DOCUMENTATION
    if path == "/" and published_at is None and len(content) < 4000:
        return PageKind.HOMEPAGE
    if published_at is not None or title:
        return PageKind.ARTICLE
    return PageKind.UNKNOWN


class ReaderClient:
    def __init__(
        self,
        fetcher: ReviewedFetcher,
        deadline_seconds=READER_DEADLINE_SECONDS,
        extractor=extract_body,
    ):
        if fetcher is None:
            raise ValueError("A reviewed fetcher is required.")
        self.fetcher = fetcher
        self.deadline_seconds = deadline_seconds
        self.extractor = extractor

    async def close(self):
        close = getattr(self.fetcher, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result

    async def _emit(self, on_event, event):
        if on_event is None:
            return
        try:
            await on_event(event)
        except Exception as error:
            logger.warning(
                "Reader progress callback failed (%s).",
                type(error).__name__,
            )

    async def read(self, url, on_event=None):
        parsed = validate_public_url(url)
        if parsed is None:
            return ReaderOutcome("invalid_url")
        hostname = parsed.hostname
        if hostname is None:
            return ReaderOutcome("invalid_url")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.deadline_seconds
        await self._emit(
            on_event,
            ReaderProgress("opening", hostname),
        )
        remaining = deadline - loop.time()
        if remaining <= 0:
            return await self._unavailable(
                on_event,
                hostname,
                "timeout",
            )
        try:
            page = await asyncio.wait_for(
                self.fetcher(url.strip(), deadline=deadline),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            return await self._unavailable(on_event, hostname, "timeout")
        except FetchFailure as error:
            return await self._unavailable(
                on_event,
                hostname,
                error.status,
            )

        page_result = self._validate_page(page)
        if isinstance(page_result, str):
            return await self._unavailable(
                on_event,
                hostname,
                page_result,
            )

        try:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return await self._unavailable(
                    on_event,
                    hostname,
                    "timeout",
                )
            content = await asyncio.wait_for(
                asyncio.to_thread(self.extractor, page),
                timeout=remaining,
            )
            if not isinstance(content, str) or not content.strip():
                return await self._unavailable(
                    on_event,
                    hostname,
                    "empty",
                )
            remaining = deadline - loop.time()
            if remaining <= 0:
                return await self._unavailable(
                    on_event,
                    hostname,
                    "timeout",
                )
            title, publisher, published_at = await asyncio.wait_for(
                asyncio.to_thread(_extract_metadata, page),
                timeout=remaining,
            )
        except asyncio.TimeoutError:
            return await self._unavailable(on_event, hostname, "timeout")
        except (LookupError, ValueError, UnicodeError):
            return await self._unavailable(
                on_event,
                hostname,
                "unreadable",
            )

        final_host = urlsplit(page.final_url).hostname or hostname
        title = title or final_host
        publisher = publisher or final_host
        kind = _classify_page(page, content, title, published_at)
        if kind is PageKind.INTERSTITIAL:
            return await self._unavailable(
                on_event,
                hostname,
                "unreadable",
            )
        content = content.strip()
        partial = len(content) > MAX_EXTRACTED_CHARS
        if partial:
            content = content[:MAX_EXTRACTED_CHARS]
            content = content.rsplit("\n", 1)[0].rstrip() or content
        result = ReaderResult(
            title=title,
            url=page.final_url,
            content=content,
            publisher=publisher,
            kind=kind,
            retrieved_at=page.retrieved_at,
            published_at=published_at,
            partial=partial,
        )
        await self._emit(
            on_event,
            ReaderProgress("read", final_host),
        )
        return ReaderOutcome("ok", result)

    def _validate_page(self, page):
        if not isinstance(page, Page):
            return "unreadable"
        if page.status_code != 200:
            return "http"
        if not isinstance(page.body, bytes):
            return "unreadable"
        if (
            not isinstance(page.retrieved_at, datetime)
            or page.retrieved_at.utcoffset() is None
        ):
            return "unreadable"
        if len(page.body) > MAX_PAGE_BYTES:
            return "too_large"
        if not page.body:
            return "empty"
        if not isinstance(page.content_type, str):
            return "unreadable"
        content_type = page.content_type.split(";", 1)[0].strip().lower()
        if content_type not in {"text/html", "application/xhtml+xml"}:
            return "unreadable"
        if validate_public_url(page.final_url) is None:
            return "blocked"
        return page

    async def _unavailable(self, on_event, hostname, status):
        await self._emit(
            on_event,
            ReaderProgress("unavailable", hostname),
        )
        return ReaderOutcome(status)


def create_reader_client(fetcher=None):
    if not READER_ENABLED:
        return None
    if fetcher is None:
        raise RuntimeError(
            "READER_ENABLED requires a configured reviewed fetcher."
        )
    return ReaderClient(fetcher)
