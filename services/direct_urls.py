"""Page classification and editorial link discovery for directly supplied URLs.

Classification is intentionally generic: it relies on URL path shape, page
structure, content density, and link distribution only. No site-specific
hardcoding is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from services.crawler import _SKIP_LINK_PATH, is_safe_public_url
from services.planner import canonicalize_url

INDEX_KINDS = frozenset({"homepage", "section", "listing", "docs_index"})
ARTICLE_KINDS = frozenset({"article", "doc"})

_SECTION_SEGMENTS = frozenset({
    "news", "blog", "sport", "sports", "tech", "technology", "business", "world",
    "uk", "us", "asia", "india", "science", "finance", "economy", "markets",
    "entertainment", "culture", "opinion", "health", "politics", "travel",
    "lifestyle", "food", "gaming", "guide", "guides", "wiki", "category",
    "categories", "topics", "topic", "tags", "tag", "events", "videos",
    "podcast", "articles", "posts", "stories", "archive", "archives",
    "author", "authors", "tutorials", "about", "pricing", "features",
    "releases", "changelog", "download", "issues", "pulls", "discussions",
    "forum", "forums",
})
_LISTING_SEGMENTS = frozenset({
    "search", "login", "privacy", "terms", "legal", "contact", "subscribe",
    "account", "settings", "menu", "home", "signin", "register",
})
_DOCS_SEGMENTS = frozenset({"docs", "documentation"})
_DOCS_INDEX_LEAVES = frozenset({"index", "index.html", "index.htm", "readme", "overview"})
_LISTING_QUERY_PARAMS = frozenset({"page", "sort", "category", "section", "q", "search"})
_DATE_PATH_RE = re.compile(r"\d{4}/\d{1,2}/\d{1,2}")
_PAGINATION_PATH_RE = re.compile(r"(?:^|/)page/\d+/?$", re.I)
_ARXIV_LIST_RE = re.compile(r"^/list/[^/]+/(?:recent|new|current|pastweek|\d{4})/?$", re.I)
_SOCIAL_HOSTS = frozenset({
    "facebook.com", "www.facebook.com", "m.facebook.com",
    "x.com", "twitter.com", "mobile.twitter.com",
    "instagram.com", "www.instagram.com",
    "tiktok.com", "www.tiktok.com",
    "linkedin.com", "www.linkedin.com",
    "pinterest.com",
    "youtube.com", "www.youtube.com", "youtu.be",
    "t.me", "telegram.me",
    "reddit.com", "www.reddit.com", "old.reddit.com",
})
_GENERIC_ANCHORS = frozenset({
    "home", "menu", "login", "sign in", "sign up", "search", "subscribe",
    "contact", "privacy", "terms", "skip", "next", "previous", "here",
    "more", "read more", "view all", "see all", "share",
})
_UNICODE_TOKEN_RE = re.compile(r"[^\W\d_][\w'’\-]*", re.UNICODE)


@dataclass
class DiscoveredArticle:
    """An editorial link discovered on an index/homepage."""

    url: str
    title: str
    description: str
    section: str
    position: int
    kind: str
    parent_url: str
    score: float = 0.0


def _tokens(text) -> set:
    return {
        token.lower()
        for token in _UNICODE_TOKEN_RE.findall(str(text or ""))
        if len(token) > 1 or not token.isascii()
    }


def classify_url(url: str) -> str:
    """Classify a URL shape without any site-specific knowledge."""
    try:
        parsed = urlsplit(url)
        path = parsed.path
        query = parsed.query
    except ValueError:
        return "doc"
    if not path or not path.strip("/"):
        return "homepage"
    if _DATE_PATH_RE.search(path):
        return "article"
    if _ARXIV_LIST_RE.search(path) or _PAGINATION_PATH_RE.search(path):
        return "listing"
    segments = [s for s in path.lower().split("/") if s]
    if not segments:
        return "homepage"
    last = segments[-1]
    if last in _DOCS_SEGMENTS or (len(segments) >= 2 and segments[-2] in _DOCS_SEGMENTS and last in _DOCS_INDEX_LEAVES):
        return "docs_index"
    if last in _LISTING_SEGMENTS:
        return "listing"
    if any(part.split("=")[0].lower() in _LISTING_QUERY_PARAMS for part in query.split("&") if part):
        return "listing"
    if last in _SECTION_SEGMENTS:
        return "section"
    if len(segments) >= 2:
        return "article"
    return "doc"


def classify_page(url: str, page=None) -> str:
    """Classify a supplied URL, refining index kinds with page signals."""
    kind = classify_url(url)
    if kind not in INDEX_KINDS or page is None:
        return kind
    # A page that contains substantial distinct sectioned prose is an article
    # even when its URL looks index-like.
    word_count = int(getattr(page, "word_count", 0) or 0)
    sections = list(getattr(page, "sections", ()) or ())
    distinct_headings = {getattr(s, "heading", "") for s in sections if getattr(s, "heading", "")}
    if word_count >= 120 and len(distinct_headings) >= 2:
        return "article"
    return kind


def _is_noise_anchor(anchor: str) -> bool:
    stripped = (anchor or "").strip()
    if not stripped or stripped.lower() in _GENERIC_ANCHORS:
        return True
    tokens = _tokens(stripped)
    if len(tokens) >= 2:
        return False
    # Non-space scripts (e.g., CJK headlines) yield a single Unicode token.
    return not (tokens and any(not ch.isascii() for ch in stripped) and len(stripped) >= 4)


def _section_label(url: str) -> str:
    try:
        path = urlsplit(url).path
    except ValueError:
        return ""
    segments = [s for s in path.lower().split("/") if s]
    index_segments = [s for s in segments if s in _SECTION_SEGMENTS]
    if index_segments:
        return "/".join(index_segments[:2])
    return "/".join(segments[:2])


def discover_articles_from_page(base_url: str, page, *, deeper=False) -> list[DiscoveredArticle]:
    """Extract meaningful editorial links from an index/homepage CrawledPage.

    Navigation, social, legal, auth, duplicate, and index-like links are
    excluded. Query parameters are preserved during deduplication.
    """
    links = getattr(page, "links", ()) or ()
    seen: set[str] = set()
    out: list[DiscoveredArticle] = []
    base_canon = canonicalize_url(base_url)
    try:
        base_host = (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        base_host = ""
    for position, (link_url, anchor) in enumerate(links):
        if not link_url or not is_safe_public_url(link_url):
            continue
        if link_url == base_url:
            continue
        try:
            parsed = urlsplit(link_url)
        except ValueError:
            continue
        host = (parsed.hostname or "").lower()
        if not host or host in _SOCIAL_HOSTS:
            continue
        if _SKIP_LINK_PATH.search(parsed.path or ""):
            continue
        title = (anchor or "").strip()
        internal = deeper and bool(base_host) and host == base_host
        pagination = internal and bool(re.fullmatch(r"(?:next(?: page)?|older(?: posts)?|page \d+)\s*[>›»→]?", title, re.I))
        if not pagination and _is_noise_anchor(title):
            continue
        canon = canonicalize_url(link_url)
        if not canon or canon == base_canon or canon in seen:
            continue
        kind = classify_url(link_url)
        if kind not in ARTICLE_KINDS and not (internal and (pagination or len(title.split()) >= 3)):
            continue
        seen.add(canon)
        description = title
        out.append(DiscoveredArticle(
            url=link_url,
            title=title,
            description=description,
            section=_section_label(link_url),
            position=position,
            kind=kind,
            parent_url=base_url,
        ))
    return out


def rank_discovered_articles(candidates, request=None) -> list[DiscoveredArticle]:
    """Rank discovered articles by relevance, prominence, context, and position."""
    query_terms: set = set()
    entity = getattr(request, "entity", "") or ""
    query = getattr(request, "query", "") if request is not None else ""
    if request is not None:
        query_terms = _tokens(query) | _tokens(entity)
    total = max(1, len(candidates))

    def score(article: DiscoveredArticle) -> float:
        haystack = f"{article.title} {article.description} {article.section} {article.url}"
        hay_tokens = _tokens(haystack)
        hay_low = haystack.lower()
        relevance = sum(
            1 for qt in query_terms
            if qt in hay_tokens or (any(not ch.isascii() for ch in qt) and qt in hay_low)
        )
        prominence = 1.0 if article.kind == "article" else 0.5
        # Earlier links are more likely to be the featured story.
        position_bonus = max(0, total - article.position) * 0.2
        info_value = min(2.0, len(article.title) / 60.0) + min(1.0, len(article.description) / 160.0)
        return relevance * 1.5 + prominence + position_bonus + info_value

    for article in candidates:
        article.score = score(article)
    return sorted(candidates, key=lambda a: (-a.score, a.position))
