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
    "news", "blog", "sport", "tech", "business", "world", "uk", "us", "asia",
    "india", "science", "finance", "guide", "guides", "wiki", "category",
    "topics", "events", "videos", "podcast", "about", "pricing", "features",
    "releases", "changelog", "download",
})
_LISTING_SEGMENTS = frozenset({
    "search", "login", "privacy", "terms", "legal", "contact", "subscribe",
    "account", "settings", "menu", "home", "signin", "register",
})
_LISTING_QUERY_PARAMS = frozenset({"page", "sort", "category", "section", "q", "search"})
_DATE_PATH_RE = re.compile(r"\d{4}/\d{1,2}/\d{1,2}")
_GENERIC_ANCHORS = frozenset({
    "home", "menu", "login", "sign in", "sign up", "search", "subscribe",
    "contact", "privacy", "terms", "skip", "next", "previous", "here",
    "more", "read more", "view all", "see all", "share",
})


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
        for token in re.findall(r"[A-Za-z][A-Za-z0-9'’\-]*", str(text or ""))
        if len(token) > 1
    }


def classify_url(url: str) -> str:
    """Classify a URL shape without any site-specific knowledge."""
    try:
        path = urlsplit(url).path
    except ValueError:
        return "doc"
    if not path or not path.strip("/"):
        return "homepage"
    if _DATE_PATH_RE.search(path):
        return "article"
    segments = [s for s in path.lower().split("/") if s]
    if not segments:
        return "homepage"
    if any(seg in {"docs", "documentation"} for seg in segments[:-1]) or segments[-1] in {"docs", "documentation"}:
        return "docs_index"
    last = segments[-1]
    if last in _SECTION_SEGMENTS:
        return "section"
    if last in _LISTING_SEGMENTS:
        return "listing"
    try:
        query = urlsplit(url).query
    except ValueError:
        query = ""
    if any(part.split("=")[0] in _LISTING_QUERY_PARAMS for part in query.split("&") if part):
        return "listing"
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
    return (not anchor or anchor.strip().lower() in _GENERIC_ANCHORS
            or len(_tokens(anchor)) < 2)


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
        if not host or host in {
            "facebook.com", "www.facebook.com", "x.com", "twitter.com",
            "instagram.com", "tiktok.com", "linkedin.com", "youtube.com",
            "youtu.be", "t.me", "telegram.me", "reddit.com", "www.reddit.com",
        }:
            continue
        if _SKIP_LINK_PATH.search(parsed.path or ""):
            continue
        title = anchor.strip()
        internal = deeper and host == urlsplit(base_url).hostname
        pagination = internal and bool(re.fullmatch(r"next(?: page)?\s*[>›»]?|page \d+", title, re.I))
        if not pagination and _is_noise_anchor(title):
            continue
        canon = canonicalize_url(link_url)
        if not canon or canon in seen:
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
        relevance = len(_tokens(haystack) & query_terms)
        prominence = 1.0 if article.kind == "article" else 0.5
        # Earlier links are more likely to be the featured story.
        position_bonus = max(0, total - article.position) * 0.2
        info_value = min(2.0, len(article.title) / 60.0) + min(1.0, len(article.description) / 160.0)
        return relevance * 1.5 + prominence + position_bonus + info_value

    for article in candidates:
        article.score = score(article)
    return sorted(candidates, key=lambda a: (-a.score, a.position))
