"""Request-only Reddit reads, with a fixed OAuth API origin."""
import asyncio
import json
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

from services.fetch import FetchError, _normalize_url
from services.providers import ProviderError, api_json

_HOSTS = {"reddit.com", "www.reddit.com", "old.reddit.com", "new.reddit.com",
          "np.reddit.com", "m.reddit.com", "redd.it"}
_POST = re.compile(
    r"^/(?:r/[a-z0-9_]+/)?comments/([a-z0-9]+)(?:/[^/]+(?:/([a-z0-9]+))?)?/?$", re.I,
)


def ids(url):
    url, host, _ = _normalize_url(url)
    if host not in _HOSTS:
        raise FetchError("invalid_reddit_link")
    path = urlsplit(url).path.removesuffix(".json")
    if host == "redd.it" and re.fullmatch("/[a-z0-9]+/?", path, re.I):
        return path.strip("/"), None
    match = _POST.fullmatch(path)
    if not match:
        raise FetchError("invalid_reddit_link")
    return match.groups()


def permalink(value, post_id, comment=None):
    if not isinstance(value, str) or not value:
        return ""
    if value.startswith("/") and not value.startswith("//"):
        value = "https://www.reddit.com" + value
    try:
        if ids(value) != (post_id, comment):
            return ""
    except FetchError:
        return ""
    return urlsplit(value)._replace(query="", fragment="").geturl()


def clean(value):
    return value.strip() if isinstance(value, str) else ""


def removed(text):
    return text.casefold() in {"[deleted]", "[removed]", "[removed by reddit]"}


class PublicThread(HTMLParser):
    """Only explicit Reddit post and comment body slots, never the page chrome."""

    def __init__(self):
        super().__init__()
        self.post = {}
        self.comments = []
        self.stack = []
        self.body = None
        self.depth = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "shreddit-post" and not self.post:
            self.post = {"title": a.get("post-title"), "author": a.get("author"),
                         "permalink": a.get("permalink"), "parts": []}
            self.stack.append((tag, self.post))
        elif tag == "shreddit-comment" and len(self.comments) < 40:
            item = {"author": a.get("author"), "permalink": a.get("permalink"),
                    "id": clean(a.get("thingid")).removeprefix("t1_"), "parts": []}
            self.comments.append(item)
            self.stack.append((tag, item))
        elif self.stack and a.get("slot") in {"text-body", "comment"}:
            self.body = self.stack[-1][1]
            self.depth = 1
        elif self.body is not None and tag not in {"br", "img", "hr", "input", "source", "wbr"}:
            self.depth += 1

    def handle_endtag(self, tag):
        if self.stack and tag == self.stack[-1][0]:
            self.stack.pop()
            self.body = None
        elif self.body is not None:
            self.depth -= 1
            if self.depth <= 0:
                self.body = None

    def handle_data(self, data):
        if self.body is not None:
            self.body["parts"].append(data)

    def listings(self):
        if not self.post:
            raise FetchError("reddit_no_body")
        self.post["selftext"] = " ".join(self.post.pop("parts"))
        children = []
        for comment in self.comments:
            comment["body"] = " ".join(comment.pop("parts"))
            children.append({"kind": "t1", "data": comment})
        return [{"data": {"children": [{"data": self.post}]}},
                {"data": {"children": children}}]


def decode(body):
    if isinstance(body, list):
        return body
    if body.lstrip().startswith(b"<"):
        parser = PublicThread()
        parser.feed(body.decode("utf-8", "replace"))
        parser.close()
        return parser.listings()
    try:
        return json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise FetchError("reddit_no_body") from exc


class DataAPI:
    def __init__(self, client, token, agent):
        self.client = client
        self.headers = {"Authorization": "Bearer " + token, "User-Agent": agent}
        self.lock = asyncio.Lock()
        self.next_call = 0.0

    async def load(self, post_id, comment, discussion):
        params = {"raw_json": 1, "limit": 20 if discussion or comment else 0, "depth": 3}
        if comment:
            params["comment"] = comment
        async with self.lock:
            now = asyncio.get_running_loop().time()
            if now < self.next_call:
                raise FetchError("reddit_rate_limit")
            self.next_call = now + 0.65
        try:
            return await api_json(
                self.client, "GET", "https://oauth.reddit.com/comments/" + post_id,
                headers=self.headers, params=params,
            )
        except httpx.TimeoutException as exc:
            raise FetchError("reddit_timeout") from exc
        except ProviderError as exc:
            if str(exc) == "rate_limited":
                raise FetchError("reddit_rate_limit") from exc
            raise FetchError("reddit_blocked") from exc
        except httpx.HTTPError as exc:
            raise FetchError("reddit_blocked") from exc


async def load(fetcher, url, api, discussion):
    try:
        post_id, comment = ids(url)
    except FetchError:
        # Shared Reddit links must resolve through the same guarded redirect path.
        if not re.fullmatch(r"/r/[\w]+/s/[\w-]+/?", urlsplit(url).path):
            raise
        post_id = None
    if api and post_id:
        return await api.load(post_id, comment, discussion), url
    response = await fetcher.fetch(url)
    if response.status_code in (401, 403, 451):
        raise FetchError("reddit_blocked")
    if response.status_code == 429:
        raise FetchError("reddit_rate_limit")
    if response.status_code != 200:
        raise FetchError("reddit_no_body")
    target = response.url
    if post_id and ids(target) != (post_id, comment):
        raise FetchError("reddit_blocked")
    ids(target)
    return response.body, target


def children(item):
    if not isinstance(item, dict) or not isinstance(item.get("data"), dict):
        return []
    values = item["data"].get("children")
    return values[:40] if isinstance(values, list) else []


def comments(listing, depth=0):
    for child in children(listing):
        if not isinstance(child, dict) or child.get("kind") != "t1":
            continue
        data = child.get("data")
        if not isinstance(data, dict):
            continue
        text = clean(data.get("body"))
        if text and not removed(text):
            yield data, text[:1400], depth
        if depth < 3:
            yield from comments(data.get("replies"), depth + 1)
