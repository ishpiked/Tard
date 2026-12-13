import asyncio
import ipaddress
import logging
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx


MAX_REDIRECTS = 5
MAX_URL_LENGTH = 2048
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_ROBOTS_BYTES = 64 * 1024
MAX_CACHED_HOSTS = 128
HOST_SEMAPHORE_BUCKETS = 64
MAX_ROBOTS_CACHE_ENTRIES = 256
REQUEST_DEADLINE_SECONDS = 8.0
FETCH_DEADLINE_SECONDS = 15.0
_USER_AGENT = "TardPublicReader/1.0"
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
logger = logging.getLogger(__name__)


class FetchError(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class FetchResponse:
    url: str
    status_code: int
    headers: dict
    body: bytes


def _normalize_url(value):
    if not isinstance(value, str) or len(value) > MAX_URL_LENGTH:
        raise FetchError("invalid_url")
    if any(ord(char) < 32 for char in value):
        raise FetchError("invalid_url")

    try:
        parsed = urlsplit(value.strip())
        port = parsed.port
    except ValueError as error:
        raise FetchError("invalid_url") from error

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise FetchError("unsupported_scheme")
    if parsed.username is not None or parsed.password is not None:
        raise FetchError("credentials_not_allowed")

    default_port = 80 if scheme == "http" else 443
    if port is None:
        port = default_port
    if port != default_port:
        raise FetchError("nonstandard_port")

    raw_host = parsed.hostname.rstrip(".")
    if not raw_host or "%" in raw_host:
        raise FetchError("invalid_host")
    try:
        address = ipaddress.ip_address(raw_host)
    except ValueError:
        try:
            host = raw_host.encode("idna").decode("ascii").lower()
        except UnicodeError as error:
            raise FetchError("invalid_host") from error
        if not host or len(host) > 253:
            raise FetchError("invalid_host")
    else:
        host = address.compressed

    authority_host = f"[{host}]" if ":" in host else host
    authority = (
        authority_host
        if port == default_port
        else f"{authority_host}:{port}"
    )
    path = parsed.path or "/"
    return urlunsplit((scheme, authority, path, parsed.query, "")), host, port


def _public_address(value):
    address = ipaddress.ip_address(value)
    return (
        address.is_global
        and not address.is_private
        and not address.is_loopback
        and not address.is_link_local
        and not address.is_multicast
        and not address.is_reserved
        and not address.is_unspecified
    )


class SafeFetcher:
    def __init__(self):
        self._clients = OrderedDict()
        self._client_lock = asyncio.Lock()
        self._global_limit = asyncio.Semaphore(8)
        self._host_limits = tuple(
            asyncio.Semaphore(1)
            for _ in range(HOST_SEMAPHORE_BUCKETS)
        )
        self._robots_cache = {}
        self._robots_inflight = {}
        self._robots_lock = asyncio.Lock()

    async def close(self):
        robots_tasks = list(self._robots_inflight.values())
        for task in robots_tasks:
            if not task.done():
                task.cancel()
        if robots_tasks:
            await asyncio.gather(*robots_tasks, return_exceptions=True)
        clients = list(self._clients.values())
        self._clients.clear()
        if clients:
            results = await asyncio.gather(
                *(client.aclose() for client in clients),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, Exception):
                    logger.warning(
                        "Web fetch client shutdown failed (reason=%s).",
                        type(result).__name__,
                    )

    async def _client_for(self, host):
        async with self._client_lock:
            client = self._clients.get(host)
            if client is None:
                if len(self._clients) >= MAX_CACHED_HOSTS:
                    idle_host = next(
                        (
                            cached_host
                            for cached_host in self._clients
                            if not self._host_semaphore(cached_host).locked()
                        ),
                        None,
                    )
                    if idle_host is None:
                        raise FetchError("host_limit")
                    await self._clients.pop(idle_host).aclose()
                client = httpx.AsyncClient(
                    timeout=httpx.Timeout(
                        connect=2.0,
                        read=4.0,
                        write=2.0,
                        pool=1.0,
                    ),
                    limits=httpx.Limits(
                        max_connections=4,
                        max_keepalive_connections=2,
                        keepalive_expiry=20,
                    ),
                    follow_redirects=False,
                    trust_env=False,
                )
                self._clients[host] = client
            else:
                self._clients.move_to_end(host)
            return client

    def _host_semaphore(self, host):
        return self._host_limits[hash(host) % len(self._host_limits)]

    async def _resolve_public(self, host, port):
        try:
            literal = ipaddress.ip_address(host)
        except ValueError:
            try:
                records = await asyncio.wait_for(
                    asyncio.get_running_loop().getaddrinfo(
                        host,
                        port,
                        type=socket.SOCK_STREAM,
                    ),
                    timeout=2.0,
                )
            except (OSError, asyncio.TimeoutError) as error:
                raise FetchError("dns_failure") from error
            addresses = list(dict.fromkeys(
                record[4][0] for record in records
            ))
        else:
            addresses = [literal.compressed]

        try:
            is_public = addresses and all(
                _public_address(address) for address in addresses
            )
        except ValueError as error:
            raise FetchError("invalid_dns_address") from error
        if not is_public:
            raise FetchError("non_public_destination")
        return addresses

    async def _request_once(self, url, max_bytes, timings=None):
        normalized, host, port = _normalize_url(url)
        parsed = urlsplit(normalized)
        if timings is not None:
            timings["stage"] = "dns"
        dns_started = time.perf_counter()
        try:
            addresses = await self._resolve_public(host, port)
        finally:
            if timings is not None:
                timings["dns_ms"] = timings.get("dns_ms", 0.0) + (
                    time.perf_counter() - dns_started
                ) * 1000
        if timings is not None:
            timings["stage"] = "fetch"
        host_limit = self._host_semaphore(host)
        host_header = f"[{host}]" if ":" in host else host
        default_port = 80 if parsed.scheme == "http" else 443
        if port != default_port:
            host_header = f"{host_header}:{port}"

        failures = []
        async with self._global_limit:
            async with host_limit:
                client = await self._client_for(host)
                for address in addresses:
                    pinned_host = (
                        f"[{address}]" if ":" in address else address
                    )
                    pinned_authority = (
                        pinned_host
                        if port == default_port
                        else f"{pinned_host}:{port}"
                    )
                    pinned_url = urlunsplit((
                        parsed.scheme,
                        pinned_authority,
                        parsed.path,
                        parsed.query,
                        "",
                    ))
                    request = client.build_request(
                        "GET",
                        pinned_url,
                        headers={
                            "Host": host_header,
                            "Accept": (
                                "text/html,application/xhtml+xml,text/plain,"
                                "application/rss+xml,application/atom+xml,"
                                "application/xml,text/xml;q=0.9,*/*;q=0.1"
                            ),
                            "Accept-Encoding": "identity",
                            "User-Agent": _USER_AGENT,
                        },
                    )
                    # Pinned IP clients must never replay another request's cookies.
                    request.headers.pop("cookie", None)
                    request.extensions["sni_hostname"] = host

                    async def send_and_read():
                        request_started = time.perf_counter()
                        response = None
                        try:
                            response = await client.send(request, stream=True)
                            content_encoding = response.headers.get(
                                "content-encoding",
                                "identity",
                            ).lower()
                            if content_encoding not in {"", "identity"}:
                                raise FetchError("compressed_response")
                            content_length = response.headers.get(
                                "content-length"
                            )
                            if content_length:
                                try:
                                    too_large = int(content_length) > max_bytes
                                except ValueError as error:
                                    raise FetchError(
                                        "invalid_content_length"
                                    ) from error
                                if too_large:
                                    raise FetchError("response_too_large")

                            body = bytearray()
                            async for chunk in response.aiter_raw():
                                if len(body) + len(chunk) > max_bytes:
                                    raise FetchError("response_too_large")
                                body.extend(chunk)
                            return FetchResponse(
                                url=normalized,
                                status_code=response.status_code,
                                headers=dict(response.headers),
                                body=bytes(body),
                            )
                        finally:
                            if response is not None:
                                await response.aclose()
                            if timings is not None:
                                timings["network_ms"] = timings.get(
                                    "network_ms", 0.0
                                ) + (time.perf_counter() - request_started) * 1000

                    try:
                        return await asyncio.wait_for(
                            send_and_read(),
                            timeout=REQUEST_DEADLINE_SECONDS,
                        )
                    except FetchError:
                        raise
                    except asyncio.TimeoutError as error:
                        failures.append("request_timeout")
                        if address == addresses[-1]:
                            raise FetchError("request_timeout") from error
                    except (httpx.HTTPError, OSError) as error:
                        failures.append(type(error).__name__)

        reason = failures[-1] if failures else "connection_failure"
        raise FetchError(reason)

    async def _robots_policy(self, url):
        normalized, host, port = _normalize_url(url)
        parsed = urlsplit(normalized)
        default_port = 80 if parsed.scheme == "http" else 443
        authority_host = f"[{host}]" if ":" in host else host
        authority = (
            authority_host
            if port == default_port
            else f"{authority_host}:{port}"
        )
        origin = f"{parsed.scheme}://{authority}"

        async with self._robots_lock:
            cached = self._robots_cache.get(origin)
            if cached is not None and cached[0] > asyncio.get_running_loop().time():
                return cached[1]
            task = self._robots_inflight.get(origin)
            if task is None:
                task = asyncio.create_task(self._load_robots_task(origin))
                task.add_done_callback(self._observe_robots_task)
                self._robots_inflight[origin] = task

        return await asyncio.shield(task)

    @staticmethod
    def _observe_robots_task(task):
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.info(
                "Robots policy load failed (reason=%s).",
                getattr(error, "reason", type(error).__name__),
            )

    async def _load_robots_task(self, origin):
        try:
            return await self._load_robots(origin)
        finally:
            async with self._robots_lock:
                if self._robots_inflight.get(origin) is asyncio.current_task():
                    self._robots_inflight.pop(origin, None)

    async def _load_robots(self, origin):
        try:
            response = await asyncio.wait_for(
                self._fetch_redirects(
                    f"{origin}/robots.txt",
                    max_bytes=MAX_ROBOTS_BYTES,
                    check_robots=False,
                ),
                timeout=FETCH_DEADLINE_SECONDS,
            )
        except asyncio.TimeoutError as error:
            raise FetchError("robots_timeout") from error
        if response.status_code in {404, 410}:
            lines = []
        elif response.status_code == 200:
            lines = response.body.decode("utf-8", "replace").splitlines()
        else:
            raise FetchError("robots_unavailable")
        parser = RobotFileParser()
        parser.set_url(f"{origin}/robots.txt")
        parser.parse(lines)
        policy = (parser, tuple(
            line.split(":", 1)[1].strip()
            for line in lines
            if line.lower().startswith("sitemap:")
        ))

        async with self._robots_lock:
            if len(self._robots_cache) >= MAX_ROBOTS_CACHE_ENTRIES:
                expired = [
                    key
                    for key, (expires_at, _) in self._robots_cache.items()
                    if expires_at <= asyncio.get_running_loop().time()
                ]
                for key in expired:
                    self._robots_cache.pop(key, None)
                if len(self._robots_cache) >= MAX_ROBOTS_CACHE_ENTRIES:
                    oldest = min(
                        self._robots_cache,
                        key=lambda key: self._robots_cache[key][0],
                    )
                    self._robots_cache.pop(oldest, None)
            self._robots_cache[origin] = (
                asyncio.get_running_loop().time() + 6 * 60 * 60,
                policy,
            )
        return policy

    async def robots_sitemaps(self, url):
        parser, sitemaps = await self._robots_policy(url)
        return parser, sitemaps

    async def _fetch_redirects(self, url, max_bytes, check_robots, timings=None):
        current, _, _ = _normalize_url(url)
        visited = set()
        for _ in range(MAX_REDIRECTS + 1):
            if current in visited:
                raise FetchError("redirect_loop")
            visited.add(current)
            if check_robots:
                if timings is not None:
                    timings["stage"] = "robots"
                robots_started = time.perf_counter()
                try:
                    parser, _ = await self._robots_policy(current)
                finally:
                    if timings is not None:
                        timings["robots_ms"] = timings.get(
                            "robots_ms", 0.0
                        ) + (time.perf_counter() - robots_started) * 1000
                if not parser.can_fetch(_USER_AGENT, current):
                    raise FetchError("robots_denied")

            if timings is None:
                response = await self._request_once(current, max_bytes)
            else:
                response = await self._request_once(
                    current, max_bytes, timings
                )
            if response.status_code not in _REDIRECT_STATUSES:
                return response
            location = response.headers.get("location")
            if not location:
                raise FetchError("redirect_without_location")
            current, _, _ = _normalize_url(urljoin(current, location))
        raise FetchError("too_many_redirects")

    async def fetch(self, url, max_bytes=MAX_RESPONSE_BYTES, timings=None):
        try:
            return await asyncio.wait_for(
                self._fetch_redirects(
                    url,
                    max_bytes=max_bytes,
                    check_robots=True,
                    timings=timings,
                ),
                timeout=FETCH_DEADLINE_SECONDS,
            )
        except asyncio.TimeoutError as error:
            raise FetchError("fetch_deadline") from error
