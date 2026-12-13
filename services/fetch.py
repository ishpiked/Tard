import asyncio
import ipaddress
import logging
import re
import socket
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx


MAX_REDIRECTS = 5
MAX_URL_LENGTH = 2048
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_ROBOTS_BYTES = 64 * 1024
MAX_CACHED_HOSTS = 128
HOST_SEMAPHORE_BUCKETS = 64
MAX_ROBOTS_CACHE_ENTRIES = 256
ROBOTS_FAILURE_COOLDOWN_SECONDS = 30.0
REQUEST_DEADLINE_SECONDS = 8.0
FETCH_DEADLINE_SECONDS = 15.0
_USER_AGENT = "TardPublicReader/1.0"
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
logger = logging.getLogger(__name__)


class FetchError(Exception):
    def __init__(self, reason, status_code=None, retry_after=None):
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass(frozen=True)
class FetchResponse:
    url: str
    status_code: int
    headers: dict
    body: bytes


@dataclass(frozen=True)
class _RobotsRule:
    allow: bool
    specificity: int
    pattern: str


@dataclass(frozen=True)
class _RobotsPolicy:
    rules: tuple[tuple[str, tuple[_RobotsRule, ...]], ...]
    sitemaps: tuple[str, ...]
    state: str
    status_code: int

    def can_fetch(self, user_agent, url):
        parsed = urlsplit(url)
        path = _normalize_robots_path(parsed.path or "/")
        if parsed.query:
            path += "?" + _normalize_robots_path(parsed.query)
        product = user_agent.split("/", 1)[0].casefold()
        matching = [
            (len(token), group_rules)
            for token, group_rules in self.rules
            if token != "*" and token in product
        ]
        if matching:
            longest_agent = max(length for length, _ in matching)
            rules = [
                rule
                for length, group_rules in matching
                if length == longest_agent
                for rule in group_rules
            ]
        else:
            rules = [
                rule
                for token, group_rules in self.rules
                if token == "*"
                for rule in group_rules
            ]
        matched = [
            rule for rule in rules
            if _robots_path_matches(rule.pattern, path)
        ]
        if not matched:
            return True
        specificity = max(rule.specificity for rule in matched)
        return any(
            rule.allow
            for rule in matched
            if rule.specificity == specificity
        )


def _normalize_robots_path(value):
    normalized = []
    index = 0
    while index < len(value):
        if (
            value[index] == "%"
            and index + 2 < len(value)
            and re.fullmatch(r"[0-9a-fA-F]{2}", value[index + 1:index + 3])
        ):
            octet = int(value[index + 1:index + 3], 16)
            character = chr(octet)
            if character.isascii() and (
                character.isalnum() or character in "-._~"
            ):
                normalized.append(character)
            else:
                normalized.append(f"%{octet:02X}")
            index += 3
            continue
        character = value[index]
        if character.isascii():
            normalized.append(character)
        else:
            normalized.extend(
                f"%{octet:02X}"
                for octet in character.encode("utf-8")
            )
        index += 1
    return "".join(normalized)


def _robots_rule(allow, value):
    pattern = _normalize_robots_path(value)
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    specificity = 0
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "*":
            index += 1
            continue
        if (
            character == "%"
            and index + 2 < len(pattern)
            and re.fullmatch(r"[0-9A-F]{2}", pattern[index + 1:index + 3])
        ):
            specificity += 1
            index += 3
            continue
        specificity += 1
        index += 1
    return _RobotsRule(
        allow,
        specificity,
        pattern + ("$" if anchored else ""),
    )


def _robots_path_matches(pattern, path):
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    segments = pattern.split("*")
    first = segments[0]
    if first and not path.startswith(first):
        return False
    cursor = len(first)
    if len(segments) == 1:
        return not anchored or cursor == len(path)
    for segment in segments[1:-1]:
        if not segment:
            continue
        match_at = path.find(segment, cursor)
        if match_at < 0:
            return False
        cursor = match_at + len(segment)
    last = segments[-1]
    if not last:
        return True
    if anchored:
        return path.endswith(last) and len(path) - len(last) >= cursor
    return path.find(last, cursor) >= 0


def _parse_robots(body):
    groups = []
    sitemaps = []
    current = None
    for raw_line in body.decode("utf-8", "replace").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        name, value = line.split(":", 1)
        name = name.strip().casefold()
        value = value.strip()
        if name == "sitemap":
            if value:
                sitemaps.append(value)
            continue
        if name == "user-agent":
            if not value:
                continue
            if current is None or current["rules"]:
                current = {"agents": [], "rules": []}
                groups.append(current)
            current["agents"].append(value.casefold())
        elif name in {"allow", "disallow"} and current is not None:
            if value.startswith("/"):
                current["rules"].append(
                    _robots_rule(name == "allow", value)
                )
    return tuple(
        (agent, tuple(group["rules"]))
        for group in groups
        for agent in group["agents"]
    ), tuple(sitemaps)


def retry_after_seconds(value, now=None):
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    return max(0.0, (retry_at - now).total_seconds())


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

    async def _cache_robots(self, origin, ttl, value):
        async with self._robots_lock:
            now = asyncio.get_running_loop().time()
            if len(self._robots_cache) >= MAX_ROBOTS_CACHE_ENTRIES:
                expired = [
                    key
                    for key, (expires_at, _) in self._robots_cache.items()
                    if expires_at <= now
                ]
                for key in expired:
                    self._robots_cache.pop(key, None)
                if (
                    len(self._robots_cache) >= MAX_ROBOTS_CACHE_ENTRIES
                    and origin not in self._robots_cache
                ):
                    oldest = min(
                        self._robots_cache,
                        key=lambda key: self._robots_cache[key][0],
                    )
                    self._robots_cache.pop(oldest, None)
            self._robots_cache[origin] = (now + ttl, value)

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

    async def _robots_policy(self, url, request_id=None):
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
                if isinstance(cached[1], FetchError):
                    error = cached[1]
                    raise FetchError(
                        error.reason,
                        status_code=error.status_code,
                        retry_after=error.retry_after,
                    )
                return cached[1]
            task = self._robots_inflight.get(origin)
            if task is None:
                task = asyncio.create_task(
                    self._load_robots_task(origin, request_id)
                )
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

    async def _load_robots_task(self, origin, request_id):
        try:
            return await self._load_robots(origin, request_id)
        except FetchError as error:
            cooldown = (
                min(max(error.retry_after, 1.0), 3600.0)
                if error.retry_after is not None
                else ROBOTS_FAILURE_COOLDOWN_SECONDS
            )
            await self._cache_robots(
                origin,
                cooldown,
                error,
            )
            raise
        finally:
            async with self._robots_lock:
                if self._robots_inflight.get(origin) is asyncio.current_task():
                    self._robots_inflight.pop(origin, None)

    async def _load_robots(self, origin, request_id=None):
        try:
            response = await asyncio.wait_for(
                self._fetch_redirects(
                    f"{origin}/robots.txt",
                    max_bytes=MAX_ROBOTS_BYTES,
                    check_robots=False,
                    request_id=request_id,
                ),
                timeout=FETCH_DEADLINE_SECONDS,
            )
        except asyncio.TimeoutError as error:
            raise FetchError("robots_timeout") from error
        if response.status_code in {404, 410}:
            body = b""
            state = "missing"
        elif response.status_code == 200:
            body = response.body
            state = "available"
        else:
            reason = (
                "robots_rate_limited"
                if response.status_code == 429
                else "robots_unavailable"
            )
            raise FetchError(
                reason,
                status_code=response.status_code,
                retry_after=retry_after_seconds(
                    response.headers.get("retry-after")
                ),
            )
        groups, sitemaps = _parse_robots(body)
        policy = _RobotsPolicy(
            rules=groups,
            sitemaps=sitemaps,
            state=state,
            status_code=response.status_code,
        )

        await self._cache_robots(origin, 6 * 60 * 60, policy)
        return policy

    async def robots_sitemaps(self, url):
        parser, sitemaps = await self._robots_policy(url)
        return parser, sitemaps

    async def _fetch_redirects(
        self,
        url,
        max_bytes,
        check_robots,
        timings=None,
        request_id=None,
    ):
        current, original_host, _ = _normalize_url(url)
        visited = set()
        for hop in range(MAX_REDIRECTS + 1):
            if current in visited:
                raise FetchError("redirect_loop")
            visited.add(current)
            if check_robots:
                if timings is not None:
                    timings["stage"] = "robots"
                robots_started = time.perf_counter()
                try:
                    policy = await self._robots_policy(current, request_id)
                except FetchError as error:
                    _, current_host, _ = _normalize_url(current)
                    logger.warning(
                        "Safe fetch failed (request_id=%s original_host=%s "
                        "host=%s hop=%d stage=robots status=%s reason=%s).",
                        request_id or "none",
                        original_host,
                        current_host,
                        hop,
                        error.status_code or "unavailable",
                        error.reason,
                    )
                    raise
                finally:
                    if timings is not None:
                        timings["robots_ms"] = timings.get(
                            "robots_ms", 0.0
                        ) + (time.perf_counter() - robots_started) * 1000
                if not policy.can_fetch(_USER_AGENT, current):
                    _, denied_host, _ = _normalize_url(current)
                    logger.warning(
                        "Safe fetch denied (request_id=%s original_host=%s "
                        "host=%s hop=%d stage=robots status=%d reason=robots_denied).",
                        request_id or "none",
                        original_host,
                        denied_host,
                        hop,
                        policy.status_code,
                    )
                    raise FetchError(
                        "robots_denied",
                        status_code=policy.status_code,
                    )

            _, current_host, _ = _normalize_url(current)
            try:
                if timings is None:
                    response = await self._request_once(current, max_bytes)
                else:
                    response = await self._request_once(
                        current, max_bytes, timings
                    )
            except FetchError as error:
                logger.warning(
                    "Safe fetch failed (request_id=%s original_host=%s "
                    "host=%s hop=%d stage=fetch status=%s reason=%s).",
                    request_id or "none",
                    original_host,
                    current_host,
                    hop,
                    error.status_code or "unavailable",
                    error.reason,
                )
                raise
            if response.status_code >= 400:
                logger.info(
                    "Safe fetch response (request_id=%s original_host=%s "
                    "host=%s hop=%d stage=fetch status=%d).",
                    request_id or "none",
                    original_host,
                    current_host,
                    hop,
                    response.status_code,
                )
            if response.status_code not in _REDIRECT_STATUSES:
                return response
            location = response.headers.get("location")
            if not location:
                raise FetchError("redirect_without_location")
            current, _, _ = _normalize_url(urljoin(current, location))
        raise FetchError("too_many_redirects")

    async def fetch(
        self,
        url,
        max_bytes=MAX_RESPONSE_BYTES,
        timings=None,
        request_id=None,
    ):
        try:
            return await asyncio.wait_for(
                self._fetch_redirects(
                    url,
                    max_bytes=max_bytes,
                    check_robots=True,
                    timings=timings,
                    request_id=request_id,
                ),
                timeout=FETCH_DEADLINE_SECONDS,
            )
        except asyncio.TimeoutError as error:
            raise FetchError("fetch_deadline") from error
