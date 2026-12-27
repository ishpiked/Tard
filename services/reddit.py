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

from services.crawler import FallbackHit

logger = logging.getLogger(__name__)

_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_OAUTH_BASE = "https://oauth.reddit.com"
_DEFAULT_USER_AGENT = "TardBot/1.0 (official-oauth-research)"
_REDDIT_POST_PATH = re.compile(r"^(/r/[A-Za-z0-9_]+/comments/[A-Za-z0-9]+(?:/[^/?#]*)?)/?$")
_REDDIT_HOST = re.compile(r"(?:^|\.)(?:reddit\.com|redd\.it)$", re.IGNORECASE)


def is_reddit_url(url: str) -> bool:
    try:
        host = (urlsplit(url or "").hostname or "").lower()
    except ValueError:
        return False
    return bool(host and _REDDIT_HOST.search(host))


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


class RedditClient:
    """Bounded async client for Reddit's official read-only OAuth API."""

    def __init__(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
        *,
        user_agent: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ):
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()
        self.user_agent = (user_agent or _DEFAULT_USER_AGENT).strip()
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

    async def _access_token(self, timeout: float) -> str | None:
        if not self.enabled:
            return None
        now = time.monotonic()
        if self._token and now < self._token_expires_at:
            return self._token
        async with self._token_lock:
            now = time.monotonic()
            if self._token and now < self._token_expires_at:
                return self._token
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
            except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError) as error:
                logger.warning("Reddit OAuth token request failed (%s).", type(error).__name__)
                return None
            if resp.status_code != 200:
                logger.warning("Reddit OAuth token rejected (status=%s).", resp.status_code)
                return None
            try:
                payload = resp.json()
            except ValueError:
                return None
            token = payload.get("access_token") if isinstance(payload, dict) else None
            if not isinstance(token, str) or not token:
                return None
            expires_in = payload.get("expires_in", 3600)
            try:
                ttl = max(60.0, float(expires_in) - 60.0)
            except (TypeError, ValueError):
                ttl = 3000.0
            self._token = token
            self._token_expires_at = time.monotonic() + ttl
            return token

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
        token = await self._access_token(timeout=min(3.5, remaining * 0.45))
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
                self._token = None
                self._token_expires_at = 0.0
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

    async def fetch_post_by_url(
        self,
        url: str,
        deadline: float,
        *,
        comment_limit: int = 5,
    ) -> FallbackHit | None:
        """Fetch a single Reddit post and its top comments via official OAuth."""
        if not self.enabled or not is_reddit_url(url):
            return None
        parsed = urlsplit(url)
        match = _REDDIT_POST_PATH.match(parsed.path or "")
        if not match:
            return None
        permalink = match.group(1)
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.6:
            return None
        token = await self._access_token(timeout=min(3.5, remaining * 0.45))
        if not token:
            return None
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.4:
            return None
        try:
            resp = await asyncio.wait_for(
                self.http_client.get(
                    f"{_OAUTH_BASE}{permalink}",
                    params={"limit": max(4, comment_limit + 3), "depth": 1, "sort": "top", "raw_json": 1},
                    headers={
                        "Authorization": f"bearer {token}",
                        "User-Agent": self.user_agent,
                    },
                    timeout=min(4.5, remaining),
                ),
                timeout=min(4.5, remaining),
            )
            if resp.status_code == 401:
                self._token = None
                self._token_expires_at = 0.0
                return None
            if resp.status_code != 200:
                return None
            data = resp.json()
        except (asyncio.TimeoutError, httpx.TimeoutException, httpx.RequestError, ValueError):
            return None
        if not isinstance(data, list) or not data:
            return None
        post_children = (data[0].get("data") or {}).get("children") if isinstance(data[0], dict) else None
        if not isinstance(post_children, list) or not post_children:
            return None
        post = (post_children[0].get("data") or {}) if isinstance(post_children[0], dict) else {}
        if post.get("over_18"):
            return None
        title = _clean_text(str(post.get("title") or ""), 240)
        if not title:
            return None
        subreddit = str(post.get("subreddit_name_prefixed") or "")
        selftext = _clean_text(str(post.get("selftext") or ""), 1500)
        score = post.get("score", 0)
        num_comments = post.get("num_comments", 0)
        parts = [f"Reddit post ({score} pts, {num_comments} comments)."]
        if selftext:
            parts.append(selftext)
        if len(data) >= 2 and isinstance(data[1], dict):
            comment_children = (data[1].get("data") or {}).get("children") or []
            added = 0
            for child in comment_children:
                if not isinstance(child, dict) or child.get("kind") != "t1":
                    continue
                body_data = child.get("data") or {}
                author = str(body_data.get("author") or "")
                body = str(body_data.get("body") or "")
                if author in {"AutoModerator", "[deleted]"} or body in {"[deleted]", "[removed]"}:
                    continue
                cleaned = _clean_text(body, 360)
                if len(cleaned) < 20:
                    continue
                parts.append(f"Comment ({body_data.get('score', 0)} pts): {cleaned}")
                added += 1
                if added >= comment_limit:
                    break
        return FallbackHit(
            title=(f"[{subreddit}] {title}" if subreddit else title)[:240],
            url=f"https://www.reddit.com{permalink}",
            content="\n".join(parts)[:3200],
            source="reddit_oauth",
            published_at=_utc_from_epoch(post.get("created_utc")),
            author=str(post.get("author") or "")[:80],
        )


def create_reddit_client() -> RedditClient | None:
    """Create a RedditClient only when official OAuth credentials are present."""
    client_id = (os.environ.get("REDDIT_CLIENT_ID") or "").strip()
    client_secret = (os.environ.get("REDDIT_CLIENT_SECRET") or "").strip()
    if not client_id or not client_secret:
        return None
    user_agent = (os.environ.get("REDDIT_USER_AGENT") or "").strip() or None
    return RedditClient(client_id, client_secret, user_agent=user_agent)
