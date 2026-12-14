import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from config.settings import SEARCH_DEADLINE_SECONDS


_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_REDIRECTS = 5
_IGNORED_TAGS = {
    "aside",
    "footer",
    "form",
    "head",
    "header",
    "nav",
    "script",
    "style",
    "svg",
    "template",
}
_BLOCK_TAGS = {
    "blockquote",
    "br",
    "div",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "p",
    "pre",
    "section",
}


@dataclass(frozen=True)
class ReaderProgress:
    state: str
    hostname: str


@dataclass(frozen=True)
class ReaderResult:
    title: str
    url: str
    content: str


@dataclass(frozen=True)
class ReaderOutcome:
    status: str
    result: ReaderResult | None = None


class _BodyParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.body_parts = []
        self._ignored_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        del attrs
        if tag in _IGNORED_TAGS:
            self._ignored_depth += 1
        if tag == "title":
            self._in_title = True
        if not self._ignored_depth and tag in _BLOCK_TAGS:
            self.body_parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _IGNORED_TAGS and self._ignored_depth:
            self._ignored_depth -= 1
        if tag == "title":
            self._in_title = False
        if not self._ignored_depth and tag in _BLOCK_TAGS:
            self.body_parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
        if not self._ignored_depth:
            self.body_parts.append(data)


def extract_body(document):
    if not isinstance(document, str) or not document:
        return None
    parser = _BodyParser()
    parser.feed(document)
    text = " ".join("".join(parser.body_parts).split())
    return text or None


def _is_public_address(hostname):
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return True
    return address.is_global


def validate_public_url(url):
    if not isinstance(url, str) or not url or len(url) > 2048:
        return None
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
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
        or not _is_public_address(hostname)
    ):
        return None
    if port is not None and not 1 <= port <= 65535:
        return None
    try:
        hostname.encode("idna")
    except UnicodeError:
        return None
    return parsed


async def _resolve_public_host(hostname, port):
    try:
        addresses = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(
                hostname,
                port,
                type=socket.SOCK_STREAM,
            ),
            timeout=3,
        )
    except (asyncio.TimeoutError, OSError):
        return False
    resolved = {
        address[4][0]
        for address in addresses
        if address and len(address) > 4 and address[4]
    }
    return bool(resolved) and all(
        _is_public_address(address) for address in resolved
    )


class ReaderClient:
    def __init__(
        self,
        http_client=None,
        deadline_seconds=SEARCH_DEADLINE_SECONDS,
    ):
        self.deadline_seconds = deadline_seconds
        self.http_client = http_client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(deadline_seconds, connect=10),
        )

    async def close(self):
        await self.http_client.aclose()

    async def read(self, url, on_event=None):
        parsed = validate_public_url(url)
        if parsed is None:
            return ReaderOutcome("invalid_url")

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.deadline_seconds
        try:
            return await asyncio.wait_for(
                self._read(url.strip(), parsed, on_event, deadline),
                timeout=self.deadline_seconds,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException):
            return ReaderOutcome("timeout")
        except httpx.RequestError:
            return ReaderOutcome("http")

    async def _read(self, url, parsed, on_event, deadline):
        hostname = parsed.hostname
        if hostname is None:
            return ReaderOutcome("invalid_url")
        if on_event is not None:
            await on_event(ReaderProgress("opening", hostname))

        for redirect_count in range(_MAX_REDIRECTS + 1):
            current_url = urlsplit(url)
            port = current_url.port or (
                443 if current_url.scheme == "https" else 80
            )
            if not await _resolve_public_host(hostname, port):
                return ReaderOutcome("invalid_url")

            timeout = max(
                0.01,
                deadline - asyncio.get_running_loop().time(),
            )
            async with self.http_client.stream(
                "GET",
                url,
                headers={"User-Agent": "TardBot/1.0"},
                timeout=timeout,
            ) as response:
                if 300 <= response.status_code < 400:
                    location = response.headers.get("location")
                    if not location or redirect_count == _MAX_REDIRECTS:
                        return ReaderOutcome("redirect")
                    url = urljoin(url, location)
                    parsed = validate_public_url(url)
                    if parsed is None:
                        return ReaderOutcome("redirect")
                    hostname = parsed.hostname
                    if hostname is None:
                        return ReaderOutcome("redirect")
                    continue
                if response.status_code >= 400:
                    return ReaderOutcome("http")

                content_type = response.headers.get("content-type", "")
                if "text/html" not in content_type.lower():
                    return ReaderOutcome("unreadable")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > _MAX_RESPONSE_BYTES:
                        return ReaderOutcome("too_large")
                try:
                    document = bytes(body).decode(
                        response.encoding or "utf-8",
                        errors="replace",
                    )
                except LookupError:
                    document = bytes(body).decode(
                        "utf-8",
                        errors="replace",
                    )
                content = extract_body(document)
                if not content:
                    return ReaderOutcome("empty")
                parser = _BodyParser()
                parser.feed(document)
                title = " ".join("".join(parser.title_parts).split())
                if not title:
                    title = hostname
                if on_event is not None:
                    await on_event(ReaderProgress("read", hostname))
                return ReaderOutcome(
                    "ok",
                    ReaderResult(title, str(response.url), content),
                )

        return ReaderOutcome("redirect")


def create_reader_client():
    return ReaderClient()
