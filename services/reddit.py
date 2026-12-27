"""Optional Reddit Data API client for pre-existing / enterprise OAuth credentials.

Reddit ended self-service OAuth app creation (Nov 2025), blocked unauthenticated
.json endpoints (May 2026), and closed new public Data API access (Oct 2026).
This module stays dormant unless existing REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET
credentials are supplied. Never scrapes HTML or bypasses login walls or bot checks.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urlsplit

import httpx

from config.settings import REDDIT_MAX_POST_CHARS
from services.crawler import DocumentResult, FallbackHit, PageSection, is_safe_public_url

logger = logging.getLogger(__name__)

_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_OAUTH_BASE = "https://oauth.reddit.com"
_DEFAULT_USER_AGENT = "TardBot/1.0 (official-oauth-research; +https://github.com/ishpiked/Tard)"
_REDDIT_POST_PATH = re.compile(
    r"^(/r/[A-Za-z0-9_]+/comments/([A-Za-z0-9]+)(?:/[^/?#]*)?(?:/[A-Za-z0-9]+)?)/?$",
    re.IGNORECASE,
)
_REDDIT_SHORT_COMMENTS_PATH = re.compile(r"^/comments/([A-Za-z0-9]+)(?:/[^/?#]*)?/?$", re.IGNORECASE)
_REDDIT_SHARE_PATH = re.compile(r"^/r/[A-Za-z0-9_]+/s/[A-Za-z0-9]+/?$", re.IGNORECASE)
_REDDIT_HOST = re.compile(r"(?:^|\.)(?:reddit\.com|redd\.it)$", re.IGNORECASE)
_SHORT_ID_RE = re.compile(r"^/([A-Za-z0-9]+)/?$")


def is_reddit_url(url: str) -> bool:
    try:
        host = (urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return False
    return bool(host and _REDDIT_HOST.search(host))


def parse_reddit_target(url: str) -> tuple[str | None, str | None, str]:
    """Return (post_id, api_permalink, kind) for supported Reddit post/short/comment/share links."""
    if not is_reddit_url(url):
        return None, None, "invalid"
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""

    if host == "redd.it" or host.endswith(".redd.it"):
        m = _SHORT_ID_RE.match(path)
        if m:
            pid = m.group(1)
            return pid, f"/comments/{pid}", "short"
        return None, None, "invalid"

    m = _REDDIT_POST_PATH.match(path)
    if m:
        raw_perm = m.group(1)
        pid = m.group(2)
        parts = raw_perm.strip("/").split("/")
        # Strip optional trailing comment ID so OAuth endpoint still loads the post.
        if len(parts) >= 6:
            api_perm = "/" + "/".join(parts[:5])
            return pid, api_perm, "comment"
        return pid, raw_perm, "post"

    m = _REDDIT_SHORT_COMMENTS_PATH.match(path)
    if m:
        pid = m.group(1)
        return pid, f"/comments/{pid}", "short_comments"

    if _REDDIT_SHARE_PATH.match(path):
        return None, path, "share"

    return None, None, "invalid"


def _utc_from_epoch(value) -> datetime | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return datetime.fromtimestamp(float(value), timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None


def _clean_text(text: str, limit: int) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rsplit(" ", 1)[0].rstrip() + "..."


def _preserve_paragraphs(text: str, limit: int) -> tuple[str, bool]:
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return "", False
    # Normalize horizontal whitespace per paragraph while preserving paragraph breaks.
    paragraphs = []
    for block in re.split(r"\n{2,}", raw):
        lines = [" ".join(line.split()) for line in block.splitlines()]
        joined = "\n".join(line for line in lines if line).strip()
        if joined:
            paragraphs.append(joined)
    normalized = "\n\n".join(paragraphs)
    if len(normalized) <= limit:
        return normalized, False
    truncated = normalized[:limit].rsplit("\n\n", 1)[0].strip()
    if len(truncated) < limit // 2:
        truncated = normalized[:limit].rsplit(" ", 1)[0].rstrip()
    return truncated, True


def _split_sections(title: str, body: str) -> tuple[PageSection, ...]:
    if not body:
        return ()
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", body) if p.strip()]
    sections: list[PageSection] = []
    cur: list[str] = []
    cur_len = 0
    part = 1
    for p in paragraphs:
        if cur and cur_len + len(p) + 2 > 1800:
            heading = title if part == 1 else f"Part {part}"
            sections.append(PageSection(heading[:160], "\n\n".join(cur)))
            cur = [p]
            cur_len = len(p)
            part += 1
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        heading = title if part == 1 else f"Part {part}"
        sections.append(PageSection(heading[:160], "\n\n".join(cur)))
    return tuple(sections)


def _retry_after_seconds(headers) -> float | None:
    if not headers:
        return None
    val = headers.get("retry-after")
    if val is None:
        return None
    try:
        return max(0.0, float(val))
    except ValueError:
        return None


class RedditClient:
    """Bounded async client for Reddit's official read-only OAuth API."""

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        *,
        user_agent: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        max_post_chars: int = REDDIT_MAX_POST_CHARS,
    ):
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()
        self.user_agent = (user_agent or _DEFAULT_USER_AGENT).strip()
        self.max_post_chars = max(2000, int(max_post_chars))
        self._owns_client = http_client is None
        self.http_client = http_client or httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(6.0, connect=3.0),
            limits=httpx.Limits(max_connections=6, max_keepalive_connections=3),
        )
        self._token: str | None = None
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.client_id and self.client_secret)

    async def close(self):
        if self._owns_client:
            await self.http_client.aclose()

    def _invalidate_token(self, token: str | None = None):
        if token is None or self._token == token:
            self._token = None
            self._token_expires_at = 0.0

    async def _access_token(self, timeout: float, *, force_refresh: bool = False) -> tuple[str | None, str]:
        if not self.enabled:
            return None, "unconfigured"
        now = time.monotonic()
        if not force_refresh and self._token and now < self._token_expires_at:
            return self._token, ""
        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._token and now < self._token_expires_at:
                return self._token, ""
            try:
                resp = await asyncio.wait_for(
                    self.http_client.post(
                        _TOKEN_URL,
                        data={"grant_type": "client_credentials"},
                        auth=(self.client_id, self.client_secret),
                        headers={"User-Agent": self.user_agent},
                        timeout=timeout,
                    ),
                    timeout=timeout,
                )
            except (asyncio.TimeoutError, httpx.TimeoutException):
                logger.warning("Reddit OAuth token request timed out.")
                return None, "timeout"
            except httpx.RequestError as error:
                logger.warning("Reddit OAuth token request failed (%s).", type(error).__name__)
                return None, "transient_error"
            if resp.status_code == 429:
                logger.warning("Reddit OAuth token rate limited (status=429).")
                return None, "rate_limited"
            if resp.status_code in {401, 403}:
                logger.warning("Reddit OAuth token rejected (status=%s).", resp.status_code)
                return None, "auth_error"
            if resp.status_code != 200:
                logger.warning("Reddit OAuth token rejected (status=%s).", resp.status_code)
                return None, "transient_error"
            try:
                payload = resp.json()
            except ValueError:
                return None, "transient_error"
            token = payload.get("access_token") if isinstance(payload, dict) else None
            if not isinstance(token, str) or not token:
                return None, "auth_error"
            expires_in = payload.get("expires_in", 3600)
            try:
                ttl = max(60.0, float(expires_in) - 60.0)
            except (TypeError, ValueError):
                ttl = 3000.0
            self._token = token
            self._token_expires_at = time.monotonic() + ttl
            return token, ""

    async def _resolve_share_link(self, url: str, deadline: float) -> tuple[str | None, str]:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.4 or not is_safe_public_url(url):
            return None, "timeout"
        current = url
        for _ in range(3):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.3:
                return None, "timeout"
            try:
                resp = await asyncio.wait_for(
                    self.http_client.get(
                        current,
                        headers={"User-Agent": self.user_agent},
                        timeout=min(3.5, remaining),
                    ),
                    timeout=min(3.5, remaining),
                )
            except (asyncio.TimeoutError, httpx.TimeoutException):
                return None, "timeout"
            except httpx.RequestError:
                return None, "transient_error"
            if 300 <= resp.status_code < 400:
                loc = resp.headers.get("location")
                if not loc:
                    return None, "inaccessible"
                if not is_safe_public_url(loc) or not is_reddit_url(loc):
                    return None, "inaccessible"
                pid, _, kind = parse_reddit_target(loc)
                if pid:
                    return loc, ""
                if kind == "share":
                    current = loc
                    continue
                return None, "inaccessible"
            break
        return None, "inaccessible"

    async def _fetch_top_comments(
        self,
        permalink: str,
        token: str,
        timeout: float,
        *,
        limit: int = 3,
    ) -> list[str]:
        if not permalink or not permalink.startswith("/r/"):
            return []
        try:
            resp = await asyncio.wait_for(
                self.http_client.get(
                    f"{_OAUTH_BASE}{permalink.rstrip('/')}",
                    params={"limit": 8, "depth": 1, "sort": "top", "raw_json": 1},
                    headers={
                        "Authorization": f"bearer {token}",
                        "User-Agent": self.user_agent,
                    },
                    timeout=timeout,
                ),
                timeout=timeout,
            )
            if resp.status_code != 200:
                return []
            data = resp.json()
        except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError, ValueError):
            return []
        if not isinstance(data, list) or len(data) < 2:
            return []
        children = data[1].get("data", {}).get("children") if isinstance(data[1], dict) else None
        if not isinstance(children, list):
            return []
        comments = []
        for child in children:
            if not isinstance(child, dict) or child.get("kind") != "t1":
                continue
            body_data = child.get("data") or {}
            author = str(body_data.get("author") or "")
            body = str(body_data.get("body") or "")
            if author in {"AutoModerator", "[deleted]"} or body in {"[deleted]", "[removed]"}:
                continue
            cleaned = _clean_text(body, 320)
            if len(cleaned) < 25:
                continue
            score = body_data.get("score", 0)
            comments.append(f"Comment ({score} pts): {cleaned}")
            if len(comments) >= limit:
                break
        return comments

    async def search(
        self,
        query: str,
        deadline: float,
        *,
        limit: int = 4,
        sort: str = "relevance",
        time_filter: str = "year",
        fetch_comments: bool = True,
        max_comment_threads: int = 2,
    ) -> list[FallbackHit]:
        if not self.enabled or not (query or "").strip():
            return []
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.6:
            return []
        token, _ = await self._access_token(timeout=min(3.5, remaining * 0.45))
        if not token:
            return []

        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.4:
            return []
        try:
            resp = await asyncio.wait_for(
                self.http_client.get(
                    f"{_OAUTH_BASE}/search",
                    params={
                        "q": query.strip()[:250],
                        "sort": sort if sort in {"relevance", "hot", "top", "new"} else "relevance",
                        "t": time_filter if time_filter in {"hour", "day", "week", "month", "year", "all"} else "year",
                        "limit": max(1, min(10, limit)),
                        "raw_json": 1,
                    },
                    headers={
                        "Authorization": f"bearer {token}",
                        "User-Agent": self.user_agent,
                    },
                    timeout=min(4.5, remaining),
                ),
                timeout=min(4.5, remaining),
            )
            if resp.status_code == 401:
                self._invalidate_token(token)
                return []
            if resp.status_code != 200:
                logger.warning("Reddit search failed (status=%s).", resp.status_code)
                return []
            payload = resp.json()
        except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError, ValueError) as error:
            logger.warning("Reddit search error (%s).", type(error).__name__)
            return []

        children = (payload.get("data") or {}).get("children") if isinstance(payload, dict) else None
        if not isinstance(children, list):
            return []

        posts = []
        for child in children[:limit]:
            if not isinstance(child, dict) or child.get("kind") != "t3":
                continue
            post = child.get("data") or {}
            if post.get("over_18"):
                continue
            title = _clean_text(str(post.get("title") or ""), 240)
            permalink = str(post.get("permalink") or "")
            if not title or not permalink:
                continue
            subreddit = str(post.get("subreddit_name_prefixed") or "")
            selftext = _clean_text(str(post.get("selftext") or ""), 700)
            score = post.get("score", 0)
            num_comments = post.get("num_comments", 0)
            created = _utc_from_epoch(post.get("created_utc"))
            url = f"https://www.reddit.com{permalink}"
            posts.append({
                "title": f"[{subreddit}] {title}" if subreddit else title,
                "url": url,
                "permalink": permalink,
                "selftext": selftext,
                "score": score,
                "num_comments": num_comments,
                "created": created,
                "author": str(post.get("author") or "")[:80],
            })

        if not posts:
            return []

        comments_map: dict[str, list[str]] = {}
        remaining = deadline - asyncio.get_running_loop().time()
        if fetch_comments and remaining > 0.8:
            targets = [p for p in posts if p["num_comments"] > 0][:max_comment_threads]
            comment_timeout = min(3.0, remaining)
            tasks = [
                asyncio.create_task(self._fetch_top_comments(p["permalink"], token, comment_timeout))
                for p in targets
            ]
            try:
                results = await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                for t in tasks:
                    if not t.done():
                        t.cancel()
            for p, res in zip(targets, results):
                if isinstance(res, list) and res:
                    comments_map[p["permalink"]] = res

        hits = []
        for p in posts:
            parts = [f"Reddit post ({p['score']} pts, {p['num_comments']} comments)."]
            if p["selftext"]:
                parts.append(p["selftext"])
            if p["permalink"] in comments_map:
                parts.extend(comments_map[p["permalink"]])
            hits.append(FallbackHit(
                title=p["title"][:240],
                url=p["url"],
                content="\n".join(parts)[:1800],
                source="reddit_oauth",
                published_at=p["created"],
                author=p["author"],
            ))
        return hits

    async def fetch_document(
        self,
        url: str,
        deadline: float,
        *,
        include_comments: bool = False,
        comment_limit: int = 5,
    ) -> DocumentResult:
        """Fetch a Reddit post via official OAuth as a typed DocumentResult."""
        if not self.enabled:
            return DocumentResult(
                requested_url=url,
                final_url=url,
                reader="reddit_oauth",
                status="unconfigured",
                failure_reason="reddit_oauth_unconfigured",
            )
        expected_id, api_permalink, kind = parse_reddit_target(url)
        if kind == "share":
            resolved, err = await self._resolve_share_link(url, deadline)
            if not resolved:
                return DocumentResult(
                    requested_url=url, final_url=url, reader="reddit_oauth",
                    status=err or "inaccessible", failure_reason="share_unresolved",
                )
            expected_id, api_permalink, kind = parse_reddit_target(resolved)
        if not api_permalink or not expected_id:
            return DocumentResult(
                requested_url=url,
                final_url=url,
                reader="reddit_oauth",
                status="unsupported",
                failure_reason="invalid_reddit_url",
            )

        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.5:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="timeout", failure_reason="deadline_exhausted",
            )
        token, token_err = await self._access_token(timeout=min(3.5, remaining * 0.45))
        if not token:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status=token_err or "auth_error", failure_reason=f"oauth_token_{token_err or 'failed'}",
            )

        params = {
            "limit": max(4, comment_limit + 3) if include_comments else 0,
            "depth": 1,
            "sort": "top",
            "raw_json": 1,
        }
        resp = None
        for attempt in range(2):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.35:
                return DocumentResult(
                    requested_url=url, final_url=url, reader="reddit_oauth",
                    status="timeout", failure_reason="deadline_exhausted",
                )
            try:
                resp = await asyncio.wait_for(
                    self.http_client.get(
                        f"{_OAUTH_BASE}{api_permalink}",
                        params=params,
                        headers={
                            "Authorization": f"bearer {token}",
                            "User-Agent": self.user_agent,
                        },
                        timeout=min(5.5, remaining),
                    ),
                    timeout=min(5.5, remaining),
                )
            except (asyncio.TimeoutError, httpx.TimeoutException):
                return DocumentResult(
                    requested_url=url, final_url=url, reader="reddit_oauth",
                    status="timeout", failure_reason="request_timeout",
                )
            except httpx.RequestError as error:
                return DocumentResult(
                    requested_url=url, final_url=url, reader="reddit_oauth",
                    status="transient_error", failure_reason=type(error).__name__,
                )

            if resp.status_code == 401 and attempt == 0:
                self._invalidate_token(token)
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0.5:
                    return DocumentResult(
                        requested_url=url, final_url=url, reader="reddit_oauth",
                        status="auth_error", failure_reason="token_expired",
                    )
                token, token_err = await self._access_token(timeout=min(3.0, rem * 0.5), force_refresh=True)
                if not token:
                    return DocumentResult(
                        requested_url=url, final_url=url, reader="reddit_oauth",
                        status=token_err or "auth_error", failure_reason="token_refresh_failed",
                    )
                continue
            if resp.status_code == 429:
                retry_after = _retry_after_seconds(resp.headers)
                rem = deadline - asyncio.get_running_loop().time()
                if attempt == 0 and retry_after is not None and 0 < retry_after <= min(2.0, rem - 0.6):
                    await asyncio.sleep(retry_after)
                    continue
                return DocumentResult(
                    requested_url=url, final_url=url, reader="reddit_oauth",
                    status="rate_limited", failure_reason="http_429",
                )
            break

        if resp is None:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="transient_error", failure_reason="no_response",
            )
        if resp.status_code == 401:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="auth_error", failure_reason="http_401",
            )
        if resp.status_code == 403:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="restricted", failure_reason="http_403",
            )
        if resp.status_code == 404:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="not_found", failure_reason="http_404",
            )
        if resp.status_code != 200:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="transient_error", failure_reason=f"http_{resp.status_code}",
            )

        try:
            data = resp.json()
        except ValueError:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="transient_error", failure_reason="invalid_json",
            )
        if not isinstance(data, list) or not data:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="not_found", failure_reason="empty_listing",
            )
        post_children = (data[0].get("data") or {}).get("children") if isinstance(data[0], dict) else None
        if not isinstance(post_children, list) or not post_children:
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="not_found", failure_reason="missing_post",
            )
        post = (post_children[0].get("data") or {}) if isinstance(post_children[0], dict) else {}
        returned_id = str(post.get("id") or "").strip()
        if returned_id and returned_id.lower() != expected_id.lower():
            logger.warning("Reddit post ID mismatch (expected=%s, got=%s).", expected_id, returned_id)
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="inaccessible", failure_reason="id_mismatch",
            )
        if post.get("over_18") or post.get("quarantine"):
            return DocumentResult(
                requested_url=url, final_url=url, reader="reddit_oauth",
                status="restricted", failure_reason="restricted_content",
            )

        title = _clean_text(str(post.get("title") or ""), 240)
        subreddit = str(post.get("subreddit_name_prefixed") or "")
        author = str(post.get("author") or "")[:80]
        raw_selftext = str(post.get("selftext") or "")
        canonical_perm = str(post.get("permalink") or api_permalink)
        final_url = f"https://www.reddit.com{canonical_perm}" if canonical_perm.startswith("/") else url
        full_title = (f"[{subreddit}] {title}" if subreddit and title else title)[:240]
        published = _utc_from_epoch(post.get("created_utc"))

        if post.get("removed_by_category") or raw_selftext.strip() == "[removed]":
            return DocumentResult(
                requested_url=url, final_url=final_url, canonical_url=final_url,
                reader="reddit_oauth", status="removed", title=full_title, author=author,
                published_at=published, failure_reason="post_removed",
            )
        if raw_selftext.strip() == "[deleted]" or (author == "[deleted]" and not raw_selftext.strip()):
            return DocumentResult(
                requested_url=url, final_url=final_url, canonical_url=final_url,
                reader="reddit_oauth", status="deleted", title=full_title, author=author,
                published_at=published, failure_reason="post_deleted",
            )

        body, truncated = _preserve_paragraphs(raw_selftext, self.max_post_chars)
        comments: list[str] = []
        if include_comments and len(data) >= 2 and isinstance(data[1], dict):
            comment_children = (data[1].get("data") or {}).get("children") or []
            for child in comment_children:
                if not isinstance(child, dict) or child.get("kind") != "t1":
                    continue
                body_data = child.get("data") or {}
                c_author = str(body_data.get("author") or "")
                c_body = str(body_data.get("body") or "")
                if c_author in {"AutoModerator", "[deleted]"} or c_body in {"[deleted]", "[removed]"}:
                    continue
                cleaned = _clean_text(c_body, 360)
                if len(cleaned) < 20:
                    continue
                comments.append(f"Comment ({body_data.get('score', 0)} pts): {cleaned}")
                if len(comments) >= comment_limit:
                    break

        if not title and not body:
            return DocumentResult(
                requested_url=url, final_url=final_url, canonical_url=final_url,
                reader="reddit_oauth", status="inaccessible", failure_reason="empty_post",
            )

        if not body:
            ext_url = str(post.get("url") or "")
            meta_note = f"Title: {title}"
            if ext_url and ext_url != final_url and not is_reddit_url(ext_url):
                meta_note += f"\nLinked URL: {ext_url}"
            return DocumentResult(
                requested_url=url,
                final_url=final_url,
                canonical_url=final_url,
                reader="reddit_oauth",
                status="metadata_only",
                coverage="metadata_only",
                title=full_title,
                author=author,
                published_at=published,
                body=meta_note,
                comments=tuple(comments),
                site_name="Reddit",
                facts=(f"Reddit post ({post.get('score', 0)} pts, {post.get('num_comments', 0)} comments).",),
            )

        return DocumentResult(
            requested_url=url,
            final_url=final_url,
            canonical_url=final_url,
            reader="reddit_oauth",
            status="partial" if truncated else "full",
            coverage="partial" if truncated else "full",
            truncated=truncated,
            title=full_title,
            author=author,
            published_at=published,
            body=body,
            sections=_split_sections(title or full_title, body),
            comments=tuple(comments),
            site_name="Reddit",
            facts=(f"Reddit post ({post.get('score', 0)} pts, {post.get('num_comments', 0)} comments).",),
        )

    async def fetch_post_by_url(
        self,
        url: str,
        deadline: float,
        *,
        comment_limit: int = 5,
        include_comments: bool = True,
    ) -> FallbackHit | None:
        """Backward-compatible wrapper returning a FallbackHit for a readable post."""
        doc = await self.fetch_document(
            url,
            deadline,
            include_comments=include_comments,
            comment_limit=comment_limit,
        )
        if doc.status not in {"full", "partial", "metadata_only"} or not doc.title:
            return None
        parts = []
        if doc.facts:
            parts.extend(doc.facts)
        if doc.body:
            parts.append(doc.body)
        if doc.comments:
            parts.extend(doc.comments)
        return FallbackHit(
            title=doc.title[:240],
            url=doc.final_url or url,
            content="\n\n".join(parts)[:self.max_post_chars + 2000],
            source="reddit_oauth",
            published_at=doc.published_at,
            author=doc.author,
        )


def create_reddit_client() -> RedditClient | None:
    """Create a RedditClient only when official OAuth credentials are present."""
    client_id = (os.environ.get("REDDIT_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("REDDIT_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        logger.info("Reddit OAuth client not configured (REDDIT_CLIENT_ID/SECRET unset).")
        return None
    user_agent = (os.environ.get("REDDIT_USER_AGENT") or "").strip() or None
    logger.info("Reddit OAuth client configured.")
    return RedditClient(client_id, client_secret, user_agent=user_agent)
