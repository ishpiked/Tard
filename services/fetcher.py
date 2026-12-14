import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import aiohttp
from aiohttp.abc import AbstractResolver
from aiohttp.resolver import DefaultResolver

from services.reader import (
    MAX_PAGE_BYTES,
    FetchFailure,
    Page,
    validate_public_url,
)

USER_AGENT = "TardResearchBot/1.0"
HTML_ACCEPT = "text/html,application/xhtml+xml"
FEED_ACCEPT = (
    "application/rss+xml,application/atom+xml,application/xml,text/xml"
)
MAX_ROBOTS_BYTES = 256 * 1024
MAX_REDIRECTS = 5
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_REDIRECT_FAILURE = {300, 304, 305, 306}


def _is_public_address(value):
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_global


class PublicResolver(AbstractResolver):
    def __init__(self, resolver=None):
        self._resolver = resolver or DefaultResolver()

    async def resolve(
        self,
        host,
        port=0,
        family=socket.AF_INET,
    ):
        try:
            results = await self._resolver.resolve(
                host,
                port,
                family=family,
            )
        except OSError as error:
            raise OSError("Public DNS resolution failed.") from error
        if not results or any(
            not _is_public_address(result.get("host", ""))
            for result in results
        ):
            raise OSError("DNS returned a non-public address.")
        return results

    async def close(self):
        await self._resolver.close()


class HTTPReviewedFetcher:
    def __init__(
        self,
        deadline_seconds,
        session=None,
        accept_header=HTML_ACCEPT,
    ):
        self.deadline_seconds = deadline_seconds
        self._resolver = None
        if session is None:
            self._resolver = PublicResolver()
            connector = aiohttp.TCPConnector(
                resolver=self._resolver,
                use_dns_cache=True,
                ttl_dns_cache=60,
                limit=8,
            )
            session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(
                    total=deadline_seconds,
                    connect=min(5.0, deadline_seconds),
                    sock_read=min(10.0, deadline_seconds),
                ),
                auto_decompress=True,
                cookie_jar=aiohttp.DummyCookieJar(),
                trust_env=False,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": accept_header,
                },
            )
        self._session = session

    async def close(self):
        await self._session.close()

    async def __call__(self, url, *, deadline):
        parsed = validate_public_url(url)
        if parsed is None:
            raise FetchFailure("blocked")

        checked_origins = {
            (parsed.scheme.lower(), parsed.netloc.lower()),
        }
        await self._check_robots(url, deadline)
        page = await self._request(
            url,
            deadline,
            MAX_PAGE_BYTES,
            checked_origins=checked_origins,
        )
        if page.status != 200:
            raise FetchFailure("http")
        return Page(
            final_url=page.final_url,
            body=page.body,
            status_code=page.status,
            content_type=page.content_type,
            retrieved_at=page.retrieved_at,
        )

    async def _check_robots(self, url, deadline):
        parsed = validate_public_url(url)
        if parsed is None:
            raise FetchFailure("blocked")
        robots_url = urlunsplit((
            parsed.scheme,
            parsed.netloc,
            "/robots.txt",
            "",
            "",
        ))
        robots = await self._request(
            robots_url,
            deadline,
            MAX_ROBOTS_BYTES,
        )
        if robots.status not in {200, 404, 410}:
            raise FetchFailure("blocked")
        if robots.status in {404, 410}:
            return

        parser = RobotFileParser(robots.final_url)
        parser.parse(robots.body.decode("utf-8", "replace").splitlines())
        if not parser.can_fetch(USER_AGENT, url):
            raise FetchFailure("blocked")
        delay = parser.crawl_delay(USER_AGENT) or 0
        if delay > 0:
            await self._sleep_until(deadline, delay)

    async def _sleep_until(self, deadline, delay):
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= delay:
            raise FetchFailure("timeout")
        await asyncio.sleep(delay)

    async def _request(
        self,
        url,
        deadline,
        byte_limit,
        checked_origins=None,
    ):
        current_url = url
        initial_scheme = urlsplit(url).scheme.lower()
        for redirect_count in range(MAX_REDIRECTS + 1):
            parsed = validate_public_url(current_url)
            if parsed is None:
                raise FetchFailure("blocked")
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise FetchFailure("timeout")
            timeout = aiohttp.ClientTimeout(
                total=remaining,
                connect=min(5.0, remaining),
                sock_read=min(10.0, remaining),
            )
            try:
                async with self._session.get(
                    current_url,
                    allow_redirects=False,
                    timeout=timeout,
                ) as response:
                    if response.status in _REDIRECT_STATUSES:
                        location = response.headers.get("Location")
                        if not location or redirect_count == MAX_REDIRECTS:
                            raise FetchFailure("blocked")
                        target = urljoin(current_url, location)
                        target_parts = validate_public_url(target)
                        if target_parts is None:
                            raise FetchFailure("blocked")
                        if (
                            initial_scheme == "https"
                            and target_parts.scheme.lower() != "https"
                        ):
                            raise FetchFailure("blocked")
                        target_origin = (
                            target_parts.scheme.lower(),
                            target_parts.netloc.lower(),
                        )
                        if (
                            checked_origins is not None
                            and target_origin not in checked_origins
                        ):
                            await self._check_robots(target, deadline)
                            checked_origins.add(target_origin)
                        current_url = target
                        continue
                    if response.status in _REDIRECT_FAILURE:
                        raise FetchFailure("blocked")
                    if response.status in {404, 410}:
                        return _FetchedResponse(
                            status=response.status,
                            final_url=str(response.url),
                            content_type=response.headers.get(
                                "Content-Type",
                                "",
                            ),
                            body=b"",
                            retrieved_at=datetime.now(timezone.utc),
                        )
                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        try:
                            if int(content_length) > byte_limit:
                                raise FetchFailure("too_large")
                        except ValueError:
                            pass
                    body = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        if len(body) + len(chunk) > byte_limit:
                            raise FetchFailure("too_large")
                        body.extend(chunk)
                    return _FetchedResponse(
                        status=response.status,
                        final_url=str(response.url),
                        content_type=response.headers.get(
                            "Content-Type",
                            "",
                        ),
                        body=bytes(body),
                        retrieved_at=datetime.now(timezone.utc),
                    )
            except asyncio.TimeoutError as error:
                raise FetchFailure("timeout") from error
            except aiohttp.ClientError as error:
                raise FetchFailure("unavailable") from error
        raise FetchFailure("blocked")


@dataclass(frozen=True)
class _FetchedResponse:
    status: int
    final_url: str
    content_type: str
    body: bytes
    retrieved_at: datetime


def create_reviewed_fetcher(deadline_seconds, accept_header=HTML_ACCEPT):
    return HTTPReviewedFetcher(
        deadline_seconds,
        accept_header=accept_header,
    )
