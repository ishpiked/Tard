"""Multi-angle swarm research orchestrator built over Rasp, official APIs, and WebCrawler.

Fans out bounded parallel search angles tailored to the user's question (facts, specs,
comparisons, recent news, technical docs, and community discussions), detects coverage
gaps for one optional follow-up wave, crawls top unique-domain pages with an early-completion
quorum, and reports structured coverage metadata so the model never guesses or trips.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlsplit
from services.understanding import publisher

from services.crawler import (
    FallbackHit,
    condense_search_query,
    detect_market_overview_query,
    detect_market_query,
    detect_news_section,
    detect_sports_league,
    detect_sports_team,
    fetch_arxiv_fallback,
    fetch_bbc_rss_fallback,
    fetch_bing_news_rss_fallback,
    fetch_crypto_market_fallback,
    fetch_devto_fallback,
    fetch_duckduckgo_instant_fallback,
    fetch_github_fallback,
    fetch_google_news_rss_fallback,
    fetch_hn_fallback,
    fetch_market_overview_fallback,
    fetch_mdn_fallback,
    fetch_mwmbl_fallback,
    fetch_openalex_fallback,
    fetch_package_fallback,
    fetch_publisher_rss_fallback,
    fetch_sports_scoreboard_fallback,
    fetch_sports_standings_fallback,
    fetch_sports_team_fallback,
    fetch_club_records,
    record_teams,
    fetch_stackexchange_fallback,
    fetch_tech_rss_fallback,
    fetch_wikidata_fallback,
    fetch_wikipedia_fallback,
    fetch_yahoo_news_rss_fallback,
    is_safe_public_url,
    wants_fixture,
)
from services.planner import canonicalize_url

logger = logging.getLogger(__name__)

_DEEP_RESEARCH_PATTERN = re.compile(
    r"\b(?:research|deep\s+dive|investigate|fact[ -]?check|verify|comprehensive|"
    r"thorough|detailed\s+(?:analysis|comparison|report|review)|pros\s+and\s+cons|"
    r"trade[ -]?offs?|compare|comparison|versus|vs\.?|better\s+than|difference\s+between|"
    r"worth\s+it|reviews?|opinions?|people\s+saying|reddit|community|consensus|"
    r"controversy|disputed|alternatives?\s+to|best\s+\w+\s+for)\b",
    re.IGNORECASE,
)
_VS_SPLIT = re.compile(
    r"\b(?:compare|comparison\s+of|difference\s+between)?\s*(.+?)\s+(?:vs\.?|versus|and|or)\s+(.+)",
    re.IGNORECASE,
)
_COMMUNITY_INTENT = re.compile(
    r"\b(?:reddit|reviews?|opinions?|experiences?|worth\s+it|pros\s+and\s+cons|"
    r"trade[ -]?offs?|people\s+saying|community|feedback|issues?|complaints?|real[ -]?world)\b",
    re.IGNORECASE,
)


_LINK_NOISE_WORDS = frozenset({
    "about", "after", "again", "against", "also", "always", "another", "article",
    "articles", "available", "because", "before", "being", "below", "between",
    "both", "button", "category", "click", "comment", "comments", "company",
    "contact", "content", "continue", "cookie", "cookies", "copyright", "could",
    "create", "daily", "details", "discussion", "edition", "email", "english",
    "every", "example", "featured", "feedback", "first", "follow", "footer",
    "found", "general", "getting", "global", "google", "great", "guide", "here",
    "home", "hours", "however", "image", "including", "index", "information",
    "latest", "learn", "legal", "license", "links", "loading", "login", "making",
    "media", "menu", "minutes", "month", "months", "newsletter", "next", "notes",
    "notice", "number", "official", "online", "other", "overview", "page", "pages",
    "people", "photo", "platform", "please", "policy", "popular", "post", "posts",
    "power", "powered", "press", "previous", "privacy", "profile", "public", "quick",
    "read", "reading", "recent", "reddit", "register", "related", "report", "rights",
    "search", "section", "security", "select", "series", "service", "services",
    "settings", "share", "should", "shown", "since", "sitemap", "skip", "social",
    "source", "sources", "start", "started", "state", "still", "story", "stories",
    "subscribe", "support", "system", "table", "terms", "thank", "their", "there",
    "these", "thing", "things", "think", "those", "three", "through", "today",
    "topic", "topics", "total", "twitter", "under", "update", "updated", "updates",
    "using", "version", "video", "videos", "views", "website", "weeks", "welcome",
    "where", "which", "while", "wikipedia", "within", "without", "world", "would",
    "years", "youtube", "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "https", "http", "www",
    "com", "org", "net", "html", "php", "points", "reactions", "votes", "answer",
    "answered", "question", "tags", "score", "stars", "language", "github", "pypi",
    "npm", "arxiv", "stack", "overflow", "hacker", "news",
})
_LINK_STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "into", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "what", "when", "where", "which", "who", "why", "will", "with",
})
_WEB_TECH_HINT = re.compile(
    r"\b(?:js|javascript|ts|typescript|css|html|dom|http|fetch|web|browser|cors|svg|webgl|canvas|pwa|websocket|css)\b",
    re.IGNORECASE,
)
_SOCIAL_SKIP_HOSTS = frozenset({
    "facebook.com", "www.facebook.com", "x.com", "twitter.com", "instagram.com",
    "tiktok.com", "linkedin.com", "www.linkedin.com", "pinterest.com", "youtube.com",
    "www.youtube.com", "youtu.be", "t.me", "telegram.me",
    "reddit.com", "www.reddit.com", "old.reddit.com", "redd.it",
})
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9.+#/-]{1,28}")
_LINK_TOKEN_RE = re.compile(r"[^\W_][\w.+#/-]{0,28}", re.UNICODE)
_PROPER_PHRASE_RE = re.compile(r"\b([A-Z][A-Za-z0-9+#.-]+(?:\s+[A-Z0-9][A-Za-z0-9+#.-]+){0,2})\b")
_VERSION_TOKEN_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_-]*\s+\d+(?:\.\d+){1,2}|\bv?\d+\.\d+(?:\.\d+)?)\b")
_AUTHORITATIVE_LINK_HOSTS = (
    ".gov", ".edu", ".int", ".ac.uk", ".gov.uk", ".gov.in", ".ac.in", ".nic.in",
    ".gouv.fr", ".gob.es", ".gov.au", ".edu.au", ".govt.nz",
    "docs.python.org", "developer.mozilla.org", "arxiv.org", "github.com",
    "wikipedia.org", "pubmed.ncbi.nlm.nih.gov", "who.int", "cdc.gov", "nih.gov",
    "pypi.org", "npmjs.com", "crates.io", "pkg.go.dev",
    "nature.com", "science.org", "ieee.org", "acm.org",
)
_HIGH_SIGNAL_LINK_SEGS = (
    "/docs/", "/documentation/", "/release", "/spec", "/wiki/", "/abs/", "/pdf/",
    "/blog/", "/article/", "/news/", "/benchmark", "/guide", "/paper", "/reference",
    "/manual", "/entry", "/post/", "/report", "/study", "/statute", "/recipe",
    "/tutorial", "/issues/", "/discussions/", "/forum", "/thread",
)


@dataclass(frozen=True)
class ResearchAngle:
    name: str
    query: str
    kind: str  # "rasp" | "wiki" | "hn" | "arxiv" | "openalex" | "bbc" | "gnews" | "tech_rss" | "stackexchange" | "github" | "package" | "mdn" | "devto" | "wikidata" | "reddit" | "standings"
    recent: bool = False
    section: str = "world"


@dataclass(frozen=True)
class ResearchSummary:
    angles_run: int
    angles_succeeded: int
    distinct_domains: int
    crawled_pages: int
    has_community: bool
    wave2_used: bool
    covered_angles: tuple[str, ...] = ()
    gaps: tuple[str, ...] = ()
    duration_ms: float = 0.0
    queries_run: int = 0
    linked_queries: tuple[str, ...] = ()
    linked_pages_crawled: int = 0
    related_topics: tuple[str, ...] = ()


def should_swarm_research(request) -> bool:
    """Start simple current facts with a focused lookup; swarm for deeper/ambiguous/multi-source requests."""
    if request is None:
        return False
    intent = getattr(request, "intent", "") or ""
    if intent in {"weather", "url", "market"}:
        return False
    if getattr(request, "urls", ()):
        return False
    if getattr(request, "requires_multiple", False):
        return True
    if getattr(getattr(request, "understanding", None), "domain", "") in {"academic", "product"}:
        return True
    if intent in {"comparison", "news", "technical"}:
        return True
    if intent == "sports" and (detect_sports_league(request.query) or wants_fixture(request.query)):
        return True
    query = getattr(request, "query", "") or ""
    if _DEEP_RESEARCH_PATTERN.search(query):
        return True
    return False


def _comparison_subjects(query: str) -> tuple[str, str] | None:
    cleaned = condense_search_query(query or "")
    cleaned = re.sub(r"[?!.,;:]+$", "", cleaned.strip())
    match = _VS_SPLIT.match(cleaned)
    if not match:
        return None
    left = re.sub(r"(?i)^(?:compare|difference between|comparison of|which is better:?)\s+", "", match.group(1)).strip()
    right = re.sub(
        r"(?i)\s+(?:comparison|specs|review|reviews|pricing|benchmark|for\s+.+|"
        r"and\s+(?:tell|show|explain|pick|choose|give|summarize).*|which\s+(?:one|is).*)$",
        "",
        match.group(2),
    ).strip()
    left = " ".join(left.split()[:4])
    right = " ".join(right.split()[:4])
    if left and right and left.lower() != right.lower():
        return left, right
    return None


def plan_related_queries(request) -> tuple[str, ...]:
    """Generate distinct, complementary sub-queries for broader multi-aspect coverage."""
    query = (getattr(request, "query", "") or "").strip()
    entity = (getattr(request, "entity", "") or "").strip()
    intent = getattr(request, "intent", "general") or "general"
    categories = getattr(request, "categories", "general") or "general"
    core = condense_search_query(query, entity, intent=intent, categories=categories)
    topic = entity or core
    if not topic:
        return ()

    candidates: list[str] = []
    if categories == "news" and not entity:
        section = detect_news_section(query)
        label = "" if section in {"world", "news"} else section
        candidates.extend([
            f"breaking {label} headlines today".replace("  ", " ").strip(),
            f"major {label} news analysis today".replace("  ", " ").strip(),
        ])
    elif intent == "comparison":
        pair = _comparison_subjects(query)
        if pair:
            left, right = pair
            candidates.extend([
                f"{left} vs {right} benchmarks performance",
                f"{left} vs {right} pros cons tradeoffs",
            ])
        else:
            candidates.append(f"{core} comparison alternatives tradeoffs")
    elif intent == "technical":
        candidates.extend([
            f"{core} documentation guide",
            f"{core} best practices pitfalls",
        ])
    elif categories == "news" or intent == "news":
        candidates.extend([
            f"{topic} latest developments",
            f"{topic} analysis context",
        ])
    elif re.search(r"\b(?:price|cost|pricing|worth\s+it|buy)\b", query, re.I):
        candidates.extend([
            f"{core} specs",
            f"{topic} reviews pros cons",
        ])
    elif re.search(r"\b(?:arxiv|preprints?|papers?|studies)\b", query, re.I):
        candidates.extend([
            f"{core} survey benchmark",
            f"{core} recent findings",
        ])
    elif re.search(r"\b(?:symptoms?|treatments?|medications?|vaccines?|dosage|side effects?|disease)\b", query, re.I):
        candidates.extend([
            f"{core} clinical guidelines evidence",
            f"{core} risks benefits research",
        ])
    elif re.search(r"\b(?:lawsuit|court ruling|regulation|gdpr|statute|bill|act|legislation)\b", query, re.I):
        candidates.extend([
            f"{core} official text summary",
            f"{core} impact compliance analysis",
        ])
    elif re.search(r"\b(?:earnings|ipo|inflation|gdp|interest rate|fed|rbi|ecb|acquisition|merger|layoffs)\b", query, re.I):
        candidates.extend([
            f"{core} financial results figures",
            f"{core} market reaction outlook",
        ])
    elif re.search(r"\b(?:movie|film|series|season|episode|box office|anime|manga|game|ps5|xbox|nintendo|steam|album)\b", query, re.I):
        candidates.extend([
            f"{core} release date reviews",
            f"{core} critical reception details",
        ])
    elif re.search(r"\b(?:recipes?|baking|sourdough|ingredients?|cooking)\b", query, re.I):
        candidates.extend([
            f"{core} ingredients steps temperature",
            f"{core} tips substitutions",
        ])
    elif re.search(r"\b(?:diy|how to fix|repair|woodworking|soldering|plumbing|wiring|troubleshoot)\b", query, re.I):
        candidates.extend([
            f"{core} step by step tools",
            f"{core} common mistakes safety",
        ])
    elif re.search(r"\b(?:travel|itinerary|tourism|flights?|hotels?|visa|opening hours|attractions?)\b", query, re.I):
        candidates.extend([
            f"{core} opening hours tickets tips",
            f"{core} best time transport",
        ])
    elif re.search(r"\b(?:history|historical|biography|timeline|dynasty|empire|ancient)\b", query, re.I):
        candidates.extend([
            f"{core} timeline key events",
            f"{core} significance context",
        ])
    else:
        candidates.extend([
            f"{core} key facts overview",
            f"{core} analysis details",
        ])

    out: list[str] = []
    seen = {core.lower(), query.lower()}
    for cand in candidates:
        norm = " ".join(cand.split()).strip()
        if norm and norm.lower() not in seen and len(norm) <= 220:
            seen.add(norm.lower())
            out.append(norm)
    return tuple(out)


def plan_research_angles(
    request,
    *,
    max_angles: int = 14,
    include_rasp: bool = True,
    include_reddit: bool = False,
) -> tuple[ResearchAngle, ...]:
    """Generate focused, non-overlapping search angles deterministically (0 ms overhead)."""
    query = (getattr(request, "query", "") or "").strip()
    entity = (getattr(request, "entity", "") or "").strip()
    intent = getattr(request, "intent", "general") or "general"
    categories = getattr(request, "categories", "general") or "general"
    requires_multiple = bool(getattr(request, "requires_multiple", False))
    core = condense_search_query(query, entity, intent=intent, categories=categories)
    topic = entity or core
    wants_community = bool(_COMMUNITY_INTENT.search(query))
    from datetime import datetime, timezone
    current_year = str(datetime.now(timezone.utc).year)
    wants_recent = categories == "news" or intent == "news" or bool(
        re.search(rf"\b(?:latest|recent|today|current|{current_year}|new|update|updates|news)\b", query, re.I)
    )
    related_queries = plan_related_queries(request)

    angles: list[ResearchAngle] = []
    seen_keys: set[tuple[str, str]] = set()

    def add(name: str, q: str, kind: str, *, recent: bool = False, section: str = "world"):
        q = " ".join((q or "").split()).strip()
        if (not q and kind not in {"bbc", "gnews", "tech_rss", "publisher_rss"}) or len(q) > 260:
            return
        key = (kind, q.lower())
        if key in seen_keys:
            return
        seen_keys.add(key)
        angles.append(ResearchAngle(name=name, query=q, kind=kind, recent=recent, section=section))

    market = detect_market_query(query)
    market_overview = detect_market_overview_query(query)
    team = detect_sports_team(query)
    league = detect_sports_league(query)
    section = detect_news_section(query)
    wants_standings = bool(re.search(
        r"\b(?:standings?|table|points?|rank(?:ing|ings)?|top\s+of|stats?|scorers?|leaders?)\b",
        query, re.I,
    ))
    wants_fixtures_or_scores = bool(re.search(
        r"\b(?:next|upcoming|fixture|fixtures|schedule|schedules|match|matches|game|games|"
        r"score|scores|live|result|results|playing|winning|tonight|today|kick\s*off|race|races|grand\s+prix)\b",
        query, re.I,
    ))

    info = getattr(request, "understanding", None)
    max_angles = max(2, min(24, int(max_angles)))
    if info and info.plan:
        # Keep the requested fact intact even when a provider normally reduces
        # questions to an entity name. Try the alternate on an independent index.
        core = topic = query
        add("public_question", query, "rasp" if include_rasp else "mwmbl")
        add("public_alternate", info.variants[0], "mwmbl")
        if info.plan.properties:
            for idx, variant in enumerate(info.variants[2:]):
                add(f"property_{idx}", variant, "rasp" if include_rasp else "mwmbl")
    if info and info.domain == "academic" and info.questions:
        for idx, variant in enumerate(info.variants):
            add(f"paper_{idx}", variant, "openalex")
            add(f"study_{idx}", variant, "rasp" if include_rasp else "mwmbl")
        for idx, variant in enumerate(info.variants[:3]):
            add(f"preprint_{idx}", variant, "arxiv")
        add("study_reporting", entity, "bing_news")
        return tuple(angles[:max_angles])
    if info and info.relation:
        if info.relation == "obituaries":
            # Date terms already select the requested month, including archive searches.
            add("monthly_index", info.variants[0], "rasp" if include_rasp else "mwmbl")
            add("monthly_reports", info.variants[0], "bing_news")
            add("monthly_obituaries", info.variants[1], "bing_news")
            add("monthly_coverage", info.variants[1], "yahoo_news")
            for idx, variant in enumerate(info.variants[1:]):
                add(f"monthly_pages_{idx}", variant, "mwmbl")
            return tuple(angles[:max_angles])
        for idx, variant in enumerate(info.variants):
            add(f"pages_{idx}", variant, "rasp" if include_rasp else "mwmbl")
            add(f"reports_{idx}", variant, "bing_news", recent=True)
        add("coverage", info.variants[0], "yahoo_news", recent=True)
        return tuple(angles[:max_angles])
    if info and info.metric:
        for idx, variant in enumerate(info.variants):
            add(f"statistics_{idx}", variant, "rasp" if include_rasp else "mwmbl")
        add("statistics_news", info.variants[0], "bing_news", recent=True)
        return tuple(angles[:max_angles])
    if info and info.task != "comparison" and info.domain not in {"general", "news", "sports", "market", "weather"}:
        if info.domain == "academic":
            add("original_papers", entity, "openalex")
        for idx, variant in enumerate(info.variants):
            add(f"source_{idx}", variant, "rasp" if include_rasp else "mwmbl")
    # Intent-specific specialist angles with multi-query & multi-domain expansion.
    if intent == "market" or (intent not in {"product", "comparison"} and (market is not None or market_overview is not None)):
        if market is not None:
            market_label = market.get("label") or topic
            market_sym = market.get("symbol") or ""
            clean_label = re.sub(r"[()]", "", market_label).strip()
            news_q = f"{clean_label} price" if clean_label else f"{topic} price"
            if market["kind"] == "crypto" and market_sym and market_sym.lower() not in news_q.lower():
                news_q = f"{clean_label} {market_sym} price"
            mkt_section = "crypto" if market["kind"] in {"crypto", "crypto_or_stock"} else "business"
            add("market_live", query, "market", recent=True)
            add("bing_market", news_q, "bing_news", recent=True)
            add("gnews_market", news_q, "gnews", recent=True, section=mkt_section)
            add("publisher_market", market_sym or topic, "publisher_rss", recent=True, section=mkt_section)
            if include_rasp:
                add("web_core", f"{news_q} today", "rasp")
            add("yahoo_market", news_q, "yahoo_news", recent=True)
            add("ddg_market", clean_label, "ddg")
        else:
            mkt_section = "crypto" if market_overview == "crypto" else "business"
            news_q = core or "global financial markets today"
            add("market_overview", query, "market_overview", recent=True)
            add("bing_market", news_q, "bing_news", recent=True)
            add("gnews_market", news_q, "gnews", recent=True, section=mkt_section)
            add("publisher_market", "" if market_overview else topic, "publisher_rss", recent=True, section=mkt_section)
            if include_rasp:
                add("web_core", news_q, "rasp")
            add("yahoo_market", news_q, "yahoo_news", recent=True)
    elif intent == "comparison":
        pair = info.entities if info and len(info.entities) == 2 else _comparison_subjects(query)
        if pair:
            left, right = pair
            if info and info.current:
                for idx, variant in enumerate(info.variants[:2]):
                    add(f"latest_{idx}", variant, "bing_news" if idx == 0 else "yahoo_news", recent=True)
                add("latest_comparison", query, "rasp" if include_rasp else "mwmbl", recent=True)
            if include_rasp:
                add("compare_direct", f"{left} vs {right}", "rasp")
            add("side_a", left, "wiki")
            add("side_b", right, "wiki")
            add("community_compare", f"{left} {right}", "hn", recent=wants_recent)
            if include_reddit:
                add("reddit_compare", f"{left} vs {right}", "reddit")
            # Search both sides separately even if direct comparisons are scarce.
            for idx, side in enumerate(pair):
                add(f"indexed_side_{idx}", side, "mwmbl")
            if info and info.domain == "technical":
                add("compare_qa", f"{left} {right}", "stackexchange")
                add("compare_gh", f"{left} {right}", "github")
                add("compare_pkg_a", left, "package")
                add("compare_pkg_b", right, "package")
            add("bing_compare", f"{left} vs {right}", "bing_news")
            if info:
                for idx, variant in enumerate(info.variants):
                    add(f"source_{idx}", variant, "rasp" if include_rasp else "mwmbl")
            add("ddg_compare", f"{left} vs {right}", "ddg")
            if include_rasp and related_queries:
                add("compare_depth", related_queries[0], "rasp")
            if len(related_queries) >= 2:
                add("compare_news_depth", related_queries[1], "yahoo_news", recent=wants_recent)
            add("compare_gnews", f"{left} vs {right}", "gnews", recent=wants_recent, section=section)
        else:
            if include_rasp:
                add("web_core", core, "rasp")
            add("background", topic, "wiki")
            add("bing_compare", core, "bing_news")
            add("community_views", core, "hn", recent=wants_recent)
            if include_reddit:
                add("reddit_views", core, "reddit")
            if include_rasp and related_queries:
                add("compare_depth", related_queries[0], "rasp")
    elif re.search(r"\b(?:arxiv|preprints?|papers?|studies)\b", query, re.I):
        if include_rasp:
            add("web_core", core, "rasp")
            if requires_multiple and related_queries:
                add("research_depth", related_queries[0], "rasp")
        add("papers", core, "arxiv")
        add("scholarly", core, "openalex")
        add("background", topic, "wiki")
        add("discussion", core, "hn")
        add("bing_research", core, "bing_news")
        if include_reddit:
            add("reddit_discussion", core, "reddit")
    elif record_teams(query):
        pair = " vs ".join(record_teams(query))
        add("club_history", query, "club_history")
        if include_rasp:
            add("biggest_win", pair + " biggest win", "rasp")
            add("head_to_head", pair + " largest victory head to head", "rasp")
        add("rivalry", pair + " rivalry", "wiki")
        add("records", pair + " biggest win", "mwmbl")
    elif team is not None and (intent == "sports" or categories == "news" or wants_fixtures_or_scores or wants_standings):
        team_name = team[0]
        fixtures = wants_fixture(query)
        team_q = (getattr(request, "fallback_query", "") or f"{team_name} fixtures") if fixtures else core
        add("team_live", query, "sports_team", recent=True)
        if league is not None and wants_standings:
            add("standings_live", league[0], "standings", recent=True)
        elif league is not None and wants_fixtures_or_scores:
            add("scoreboard_live", query, "scoreboard", recent=True)
        if include_rasp:
            add("web_core", core or team_q, "rasp")
            if fixtures:
                add("web_schedule", team_q, "rasp")
        add("bing_team", team_q, "bing_news", recent=True)
        add("gnews_team", team_q, "gnews", recent=True, section="football")
        add("publisher_team", team_name, "publisher_rss", recent=True, section="football")
        add("yahoo_team", f"{team_name} football", "yahoo_news", recent=True)
        add("background", team_name, "wiki")
    elif intent == "sports" or (league is not None and (wants_standings or wants_fixtures_or_scores)):
        sports_sec = "football" if section == "football" else "sport"
        league_label = league[0] if league is not None else ""
        if league is not None and wants_standings:
            add("standings_live", league_label, "standings", recent=True)
        if wants_fixtures_or_scores or league is None:
            add("scoreboard_live", query, "scoreboard", recent=True)
        news_q = (
            f"{league_label} standings table"
            if (league is not None and wants_standings and not wants_fixtures_or_scores)
            else (core or league_label or "live sports scores")
        )
        add("bing_sports", news_q, "bing_news", recent=True)
        add("sports_news", league_label if (league is not None and wants_standings and not wants_fixtures_or_scores) else news_q, "gnews", recent=True, section=sports_sec)
        add("publisher_sports", league_label or topic, "publisher_rss", recent=True, section=sports_sec)
        if include_rasp:
            add("web_core", news_q, "rasp")
        add("yahoo_sports", news_q, "yahoo_news", recent=True)
        if league_label:
            add("background", league_label, "wiki")
    elif categories == "news" or intent == "news":
        # Preserve actual topic query words when present; keep empty only for generic roundups.
        feed_q = entity or ""
        search_q = entity or core
        add("news_feed", feed_q, "bbc", recent=True, section=section)
        add("publisher_feed", feed_q, "publisher_rss", recent=True, section=section)
        if include_rasp:
            add("web_core", core, "rasp")
        add("gnews_feed", feed_q, "gnews", recent=True, section=section)
        if info and info.domain in {"health", "academic"}:
            add("news_scholarly", search_q, "openalex")
        add("bing_feed", search_q, "bing_news", recent=True)
        add("yahoo_feed", search_q, "yahoo_news", recent=True)
        if include_rasp and requires_multiple and related_queries:
            add("news_context", related_queries[0], "rasp")
        if section == "technology":
            add("tech_rss", entity or "", "tech_rss", recent=True, section=section)
            add("live_discussion", entity if entity else "technology", "hn", recent=False)
        elif entity:
            add("entity_context", entity, "wiki")
        add("news_ddg", search_q, "ddg")
        add("news_mwmbl", search_q, "mwmbl")
        if section in {"business", "science", "technology"}:
            add("news_hn", search_q, "hn", recent=True)
        if include_reddit and entity:
            add("reddit_news", entity, "reddit")
    elif intent == "technical":
        tech_q = core or topic
        if include_rasp:
            add("web_core", tech_q, "rasp")
        add("qa_solutions", tech_q, "stackexchange")
        if re.search(r"\b(?:physics|quantum|math|theorem|astronomy|cosmology|neuroscience|robotics|machine learning|llm|transformer)\b", query, re.I):
            add("tech_preprint", tech_q, "arxiv")
            add("tech_scholarly", tech_q, "openalex")
        if _WEB_TECH_HINT.search(query):
            add("mdn_docs", tech_q, "mdn")
        add("github_repos", tech_q, "github")
        add("pkg_meta", entity or tech_q, "package")
        add("dev_articles", tech_q, "devto")
        add("engineering_notes", tech_q, "hn", recent=wants_recent)
        add("bing_tech", tech_q, "bing_news")
        add("yahoo_tech", tech_q, "yahoo_news", recent=wants_recent)
        add("ddg_tech", tech_q, "ddg")
        add("tech_index", tech_q, "mwmbl")
        add("reference", entity or tech_q, "wiki")
        if include_reddit:
            add("reddit_tech", tech_q, "reddit")
        if include_rasp and requires_multiple and related_queries:
            add("tech_depth", related_queries[0], "rasp")
    else:
        domain = getattr(info, "domain", "") if info else ""
        if include_rasp:
            add("web_core", core, "rasp")
        add("background", topic, "wiki")
        if re.search(r"\b(?:physics|quantum|math|theorem|astronomy|cosmology|neuroscience|robotics|machine learning|llm|transformer)\b", query, re.I):
            add("preprint_check", core, "arxiv")
            add("scholarly_check", core, "openalex")
        elif domain in {"health", "academic"} or re.search(r"\b(?:economics|psychology|nutrition|climate|environment|disease|medicine|biology|chemistry)\b", query, re.I):
            add("scholarly_health", core, "openalex")
        if domain in {"business", "legal", "government", "entertainment"}:
            pub_sec = "business" if domain == "business" else section
            add("publisher_domain", topic, "publisher_rss", recent=wants_recent, section=pub_sec)
        if wants_recent or requires_multiple or domain in {"health", "legal", "business", "entertainment", "product", "community"}:
            add("recent_coverage", topic, "gnews", recent=True, section=section)
        add("expert_qa", core, "stackexchange")
        add("community_discussion", core, "hn", recent=wants_recent)
        if include_reddit:
            add("reddit_discussion", topic, "reddit")
        add("bing_web", core, "bing_news", recent=wants_recent)
        add("web_index", core, "mwmbl")
        add("ddg_instant", core, "ddg")
        add("yahoo_web", core, "yahoo_news", recent=wants_recent)
        add("entity_facts", topic, "wikidata")
        if related_queries:
            add("related_bing", related_queries[0], "bing_news", recent=wants_recent)
        if (wants_community or domain == "product") and include_rasp:
            add("reviews_tradeoffs", f"{topic} reviews pros cons", "rasp")
        elif include_rasp and requires_multiple and related_queries:
            add("web_depth", related_queries[0], "rasp")

    # Cross-check a screened alternate on a different index for deeper research.
    if info and info.variants and (requires_multiple or info.plan) and entity:
        add("alternate_index", info.variants[0], "mwmbl")
    cap = max_angles
    if include_reddit and wants_community:
        reddit_angles = [a for a in angles if a.kind == "reddit"]
        other_angles = [a for a in angles if a.kind != "reddit"]
        ordered = other_angles[:max(1, cap - len(reddit_angles))] + reddit_angles
        return tuple(ordered[:cap])
    return tuple(angles[:cap])


def extract_related_terms(
    existing_hits: list[FallbackHit],
    crawled_pages=(),
    *,
    query: str = "",
    entity: str = "",
    limit: int = 6,
) -> tuple[str, ...]:
    """Mine high-salience linked entities, subtopics, and concepts from Wave 1 evidence."""
    base_tokens = {
        t.lower()
        for t in _TOKEN_RE.findall(f"{query} {entity}")
        if t.lower() not in _LINK_STOP_WORDS
    }
    doc_freq: Counter[str] = Counter()
    boost_score: Counter[str] = Counter()
    display_form: dict[str, str] = {}

    def consider(raw: str, weight: float, doc_seen: set[str]):
        cleaned = " ".join((raw or "").split()).strip(" -_:;,./()[]{}\"'")
        if not 3 <= len(cleaned) <= 40:
            return
        words = [w for w in cleaned.split() if w]
        if not 1 <= len(words) <= 3:
            return
        low_words = [w.lower().strip(".,:;!?") for w in words]
        if all(w in _LINK_STOP_WORDS or w in _LINK_NOISE_WORDS or len(w) < 2 for w in low_words):
            return
        if all(w in base_tokens or w in _LINK_STOP_WORDS for w in low_words):
            return
        if any(w in _LINK_NOISE_WORDS for w in low_words):
            return
        if re.fullmatch(r"\d+(?:[.,/-]\d+)*", cleaned):
            return
        key = " ".join(low_words)
        if key in base_tokens or len(key) < 3:
            return
        # Skip candidates that are purely a substring of the core entity/query.
        if key in (entity or "").lower() or key in (query or "").lower():
            return
        if key not in display_form or (raw[:1].isupper() and not display_form[key][:1].isupper()):
            display_form[key] = cleaned
        boost_score[key] += weight
        if key not in doc_seen:
            doc_seen.add(key)
            doc_freq[key] += 1

    for hit in existing_hits[:18]:
        doc_seen: set[str] = set()
        text = f"{hit.title} . {hit.content[:700]}"
        for phrase in _PROPER_PHRASE_RE.findall(hit.title or ""):
            consider(phrase, 2.2, doc_seen)
        for phrase in _PROPER_PHRASE_RE.findall(text):
            consider(phrase, 1.0, doc_seen)
        for ver in _VERSION_TOKEN_RE.findall(text):
            if any(ch.isalpha() for ch in ver):
                consider(ver, 1.8, doc_seen)

    for page in list(crawled_pages or ())[:8]:
        doc_seen: set[str] = set()
        for sec in getattr(page, "sections", ())[:10]:
            if sec.heading:
                consider(sec.heading, 2.0, doc_seen)
        for _, anchor in getattr(page, "links", ())[:20]:
            if 1 <= len(anchor.split()) <= 3:
                consider(anchor, 1.5, doc_seen)
        for faq_q, _ in getattr(page, "faqs", ())[:4]:
            for phrase in _PROPER_PHRASE_RE.findall(faq_q):
                consider(phrase, 1.3, doc_seen)

    ranked = []
    for key, df in doc_freq.items():
        # Prefer terms corroborated by multiple independent sources or strongly weighted headings.
        score = boost_score[key] + (df - 1) * 2.5
        if df >= 2 or boost_score[key] >= 2.2:
            ranked.append((score, display_form[key]))
    ranked.sort(key=lambda item: item[0], reverse=True)

    selected: list[str] = []
    seen_lower: set[str] = set()
    for _, term in ranked:
        low = term.lower()
        if any(low in prev or prev in low for prev in seen_lower):
            continue
        seen_lower.add(low)
        selected.append(term)
        if len(selected) >= limit:
            break
    return tuple(selected)


def plan_gap_angles(
    request,
    existing_hits: list[FallbackHit],
    *,
    include_reddit: bool = False,
) -> tuple[ResearchAngle, ...]:
    """Identify one targeted follow-up wave if Wave 1 left obvious gaps."""
    query = getattr(request, "query", "") or ""
    entity = getattr(request, "entity", "") or ""
    intent = getattr(request, "intent", "general") or "general"
    core = condense_search_query(query, entity)
    combined_titles = " ".join(h.title.lower() for h in existing_hits)
    sources = {h.source for h in existing_hits}
    followups: list[ResearchAngle] = []

    if intent == "comparison":
        pair = _comparison_subjects(query)
        if pair:
            left, right = pair
            if left.lower().split()[0] not in combined_titles:
                followups.append(ResearchAngle("gap_side_a", left, "hn"))
            if right.lower().split()[0] not in combined_titles:
                followups.append(ResearchAngle("gap_side_b", right, "hn"))

    if len(existing_hits) < 3:
        if "wikipedia" not in sources:
            followups.append(ResearchAngle("gap_wiki", entity or core, "wiki"))
        if "hn_algolia" not in sources:
            followups.append(ResearchAngle("gap_hn", entity or core, "hn"))
        if include_reddit and "reddit_oauth" not in sources:
            followups.append(ResearchAngle("gap_reddit", entity or core, "reddit"))

    return tuple(followups[:2])


def plan_linked_angles(
    request,
    existing_hits: list[FallbackHit],
    *,
    crawled_pages=(),
    seen_angles: set[tuple[str, str]] | None = None,
    include_rasp: bool = True,
    include_reddit: bool = False,
    max_angles: int = 4,
) -> tuple[tuple[ResearchAngle, ...], tuple[str, ...]]:
    """Build Wave 2 combining coverage gaps and linked follow-up queries discovered from Wave 1.

    Returns (angles, related_topics).
    """
    query = (getattr(request, "query", "") or "").strip()
    entity = (getattr(request, "entity", "") or "").strip()
    intent = getattr(request, "intent", "general") or "general"
    categories = getattr(request, "categories", "general") or "general"
    core = condense_search_query(query, entity)
    topic = entity or core
    seen = set(seen_angles or ())

    angles: list[ResearchAngle] = []

    def add(angle: ResearchAngle):
        q = " ".join((angle.query or "").split()).strip()
        if not q or len(q) > 260:
            return
        key = (angle.kind, q.lower())
        if key in seen:
            return
        seen.add(key)
        angles.append(ResearchAngle(angle.name, q, angle.kind, recent=angle.recent, section=angle.section))

    info = getattr(request, "understanding", None)
    if info and info.plan:
        if info.plan.properties:
            for idx, variant in enumerate(info.variants[2:]):
                add(ResearchAngle(f"linked_property_{idx}", variant, "mwmbl"))
                if info.current:
                    add(ResearchAngle(f"linked_reporting_{idx}", variant, "bing_news", recent=True))
        for idx, variant in enumerate(info.variants):
            providers = ["rasp", "mwmbl"] if include_rasp else ["mwmbl"]
            if info.domain == "technical":
                providers.append("stackexchange")
            if info.domain == "academic":
                providers.append("openalex")
            providers.extend(("bing_news", "ddg") if info.current else ("ddg", "bing_news"))
            for provider in providers:
                add(ResearchAngle(f"linked_{provider}_{idx}", variant, provider, recent=info.current))
        return tuple(angles[:max_angles]), ()

    if intent == "sports" and wants_fixture(query):
        # News about a team often mentions unrelated players or past games.
        # Keep the second pass focused on the actual schedule.
        if not any(hit.source == "espn_schedule" for hit in existing_hits):
            schedule = getattr(request, "fallback_query", "") or core
            if include_rasp:
                add(ResearchAngle("linked_schedule", f"{schedule} official calendar", "rasp"))
            add(ResearchAngle("linked_fixtures", f"{schedule} next opponent", "bing_news", recent=True))
        return tuple(angles[:max_angles]), ()

    info = getattr(request, "understanding", None)
    if info and info.relation:
        for idx, variant in enumerate(info.variants):
            monthly = info.relation == "obituaries"
            kind = "bing_news" if monthly and idx % 2 else "yahoo_news"
            add(ResearchAngle(f"linked_coverage_{idx}", variant, kind, recent=not monthly))
        return tuple(angles[:max_angles]), ()

    if info and info.questions:
        for idx, variant in enumerate(info.variants):
            for kind in ("mwmbl", "openalex", "arxiv"):
                add(ResearchAngle(f"linked_{kind}_{idx}", variant, kind))
        return tuple(angles[:max_angles]), ()

    if len(existing_hits) < 2 and entity and intent in {"general", "technical", "news", "product"}:
        # Recover from irrelevant results with the screened subject and a
        # different source type, including when no paid search service is set.
        variants = getattr(info, "variants", ()) or plan_related_queries(request)
        add(ResearchAngle("linked_subject", entity, "mwmbl"))
        if variants:
            add(ResearchAngle("linked_source", variants[0], "rasp" if include_rasp else "mwmbl"))
        if intent != "technical":
            add(ResearchAngle("linked_reporting", entity, "bing_news", recent=True))
        for idx, variant in enumerate(variants[:3]):
            add(ResearchAngle(f"linked_index_{idx}", variant, "mwmbl"))

    for gap in plan_gap_angles(request, existing_hits, include_reddit=include_reddit):
        add(gap)

    info = getattr(request, "understanding", None)
    if info and len(info.entities) == 2:
        # Only probe registries when the comparison or its sources point to software.
        context = " ".join(h.title for h in existing_hits[:20])
        ecosystem = re.search(r"\b(python|pypi|npm|javascript|typescript|node)\b", query + " " + context, re.I)
        if ecosystem:
            for index, side in enumerate(info.entities):
                if re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]{1,39}", side):
                    add(ResearchAngle(f"registry_{index}", f"{side} {ecosystem[0]}", "package"))
        for index, side in enumerate(info.entities):
            if not any(side.lower() in h.title.lower() for h in existing_hits):
                add(ResearchAngle(f"missing_{index}", side, "mwmbl"))
        angles.sort(key=lambda a: not a.name.startswith(("registry_", "missing_")))

    related = extract_related_terms(
        existing_hits,
        crawled_pages,
        query=query,
        entity=entity,
        limit=6,
    )

    if related and topic:
        # 1. Linked query on Rasp (only when Rasp was healthy in Wave 1!), or direct-URL Bing/Yahoo News.
        for idx, term in enumerate(related[:2], 1):
            linked_q = term if topic.lower() in term.lower() else f"{topic} {term}"
            if include_rasp:
                add(ResearchAngle(f"linked_web_{idx}", linked_q, "rasp"))
            elif categories == "news" or intent in {"news", "sports", "market"}:
                add(ResearchAngle(f"linked_news_{idx}", linked_q, "bing_news" if idx == 1 else "yahoo_news", recent=True, section=detect_news_section(query)))
            elif intent == "technical":
                add(ResearchAngle(f"linked_qa_{idx}", linked_q, "stackexchange" if idx == 1 else "hn"))
            else:
                add(ResearchAngle(f"linked_bing_{idx}", linked_q, "bing_news" if idx == 1 else "wiki"))
        # 2. Cross-source linked verification on a complementary open API.
        if len(related) >= 1 and include_rasp:
            first_linked = related[0] if topic.lower() in related[0].lower() else f"{topic} {related[0]}"
            if intent == "technical":
                add(ResearchAngle("linked_qa", first_linked, "stackexchange"))
            elif categories == "news" or intent == "news":
                add(ResearchAngle("linked_news", first_linked, "gnews", recent=True, section=detect_news_section(query)))
            elif re.search(r"\b(?:arxiv|preprints?|papers?|studies)\b", query, re.I):
                add(ResearchAngle("linked_papers", first_linked, "openalex"))
            else:
                add(ResearchAngle("linked_background", related[0], "wiki"))

    return tuple(angles[:max(1, max_angles)]), related


def recovery_angles(request, seen, *, searxng=False):
    """Try different provider and query pairs, using only screened public terms."""
    info = request.understanding
    subject = request.entity.strip()
    if (not subject and not request.urls and request.intent == "news"
            and request.categories == "news" and request.time_range == "day"):
        # Generic briefings have no entity. Keep retries in the same section
        # and use fixed public terms, never text mined from a failed page.
        section = detect_news_section(request.query)
        query = f"breaking {section} news today"
        pairs = [("publisher_rss", ""), ("bbc", ""), ("bing_news", query), ("yahoo_news", query)]
        if searxng:
            pairs.insert(2, ("searxng", query))
        return tuple(
            ResearchAngle(f"recovery_{i}", q, kind, recent=True, section=section)
            for i, (kind, q) in enumerate(pairs) if (kind, q.lower()) not in seen
        )[:4]
    if (request.urls or not subject or request.intent in {"market", "weather", "url", "research_followup"}
            or re.search(r"@|https?://|www\.|[\r\n]", subject, re.I)):
        return ()
    queries = list(info.variants) if info else []
    if info and info.relation == "valuation":
        surname = info.player.split()[-1]
        queries = [f"{surname} market value", f"{surname} valor mercado millones", *queries]
    if not queries:
        suffix = "documentation" if (info and info.domain == "technical") else "details"
        queries.append(f"{subject} {suffix}")
    pairs = []
    if searxng:
        pairs.append(("searxng", queries[0]))
    if info and info.domain in {"academic", "health"}:
        pairs.extend(("openalex", query) for query in queries[:2])
    if request.intent == "comparison" and info and len(info.entities) == 2:
        for side in info.entities:
            if side.casefold() in subject.casefold() and re.fullmatch(r"[\w .'+-]{2,100}", side):
                pairs.append(("mwmbl", side))
    if (info and info.current) or not (info and info.plan):
        pairs.append(("bing_news", queries[0]))
    if info and info.plan:
        # Longer searches sometimes return no pages. A compact lead still
        # has to pass the original subject and property checks after reading.
        if info.domain == "technical":
            pairs.append(("stackexchange", queries[0]))
        pairs.append(("ddg", queries[0]))
        pairs.extend(("mwmbl", query) for query in queries)
        if info.plan.aspect:
            pairs.append(("mwmbl", f"{subject} {info.plan.aspect}"))
        pairs.append(("wiki", subject))
        pairs.append(("bing_news", queries[0]))
        if searxng:
            pairs.append(("searxng", request.query))
    elif info and info.relation == "obituaries":
        pairs.extend(("yahoo_news", query) for query in queries[1:])
        pairs.extend(("mwmbl", query) for query in queries)
        pairs.append(("wiki", queries[-1]))
    else:
        pairs.append(("mwmbl", subject))
        pairs.append(("ddg", subject))
        pairs.append(("stackexchange", subject))
        pairs.append(("wiki", subject))
        if not info or info.current:
            pairs.append(("yahoo_news", queries[0]))
        pairs.extend(("bing_news", query) for query in queries[1:2])
        pairs.extend(("mwmbl", query) for query in queries[:2])
    used = set(seen)
    angles = []
    for kind, query in pairs:
        key = kind, query.lower()
        if key not in used and len(query) <= 230:
            angles.append(ResearchAngle(f"recovery_{len(angles)}", query, kind))
            used.add(key)
    return tuple(angles[:6])


def _is_authoritative_host(host: str) -> bool:
    return any(
        host.endswith(entry) if entry.startswith(".") else (host == entry or host.endswith("." + entry))
        for entry in _AUTHORITATIVE_LINK_HOSTS
    )


def select_linked_pages(
    crawled_pages: dict,
    existing_urls: set[str],
    query: str,
    entity: str = "",
    related_terms: tuple[str, ...] = (),
    *,
    limit: int = 3,
    aspect: str = "",
) -> list[str]:
    """Select highest-signal hop-2 linked URLs extracted from Wave 1 crawled pages."""
    if not crawled_pages or limit <= 0:
        return []
    def link_tokens(text: str) -> set[str]:
        return {
            t.lower()
            for t in _LINK_TOKEN_RE.findall(text)
            if t.lower() not in _LINK_STOP_WORDS and (len(t) >= 2 or not t.isascii())
        }

    q_terms = link_tokens(f"{query} {entity}")
    rel_terms = {t for term in related_terms for t in link_tokens(term)}
    existing_canon = {canonicalize_url(u) for u in existing_urls}
    property_terms = link_tokens(aspect.lower())
    q_terms.update(property_terms)

    candidates: list[tuple[float, str, str]] = []
    seen_canon = set(existing_canon)
    for source_url, page in crawled_pages.items():
        try:
            source_host = (urlsplit(source_url).hostname or "").lower()
        except ValueError:
            source_host = ""
        for link_url, anchor in getattr(page, "links", ())[:80]:
            if not is_safe_public_url(link_url, allow_pdf=True):
                continue
            try:
                parsed = urlsplit(link_url)
            except ValueError:
                continue
            host = (parsed.hostname or "").lower()
            if not host or host in _SOCIAL_SKIP_HOSTS:
                continue
            path = parsed.path or ""
            if path in {"", "/"}:
                continue
            canon = canonicalize_url(link_url)
            if not canon or canon in seen_canon:
                continue

            hay = f"{anchor} {re.sub('[-_/]+', ' ', path)}".lower()
            hay_tokens = link_tokens(hay)
            q_overlap = len(q_terms & hay_tokens)
            rel_overlap = len(rel_terms & hay_tokens)
            if q_overlap == 0 and rel_overlap == 0:
                continue
            score = q_overlap * 2.2 + rel_overlap * 1.4
            if property_terms:
                if not property_terms.intersection(hay_tokens):
                    continue
                score += 3 * len(property_terms & hay_tokens)
            if host != source_host:
                score += 1.2  # Prefer independent cross-domain citations/primary sources.
            path_low = path.lower()
            if any(seg in path_low for seg in _HIGH_SIGNAL_LINK_SEGS):
                score += 0.9
            if _is_authoritative_host(host):
                score += 0.8
            if score >= 1.8:
                seen_canon.add(canon)
                candidates.append((score, link_url, host))

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected: list[str] = []
    chosen_hosts: set[str] = set()
    # First pass: distinct hosts.
    for _, url, host in candidates:
        if host in chosen_hosts:
            continue
        selected.append(url)
        chosen_hosts.add(host)
        if len(selected) >= limit:
            return selected
    # Second pass: fill remaining slots if high-value subpages exist on same host.
    for _, url, _ in candidates:
        if url not in selected:
            selected.append(url)
        if len(selected) >= limit:
            break
    return selected


def fuse_ranked_results(
    hits_by_angle: dict[str, list[FallbackHit]],
    *,
    k: int = 60,
) -> dict[str, tuple[float, int, tuple[str, ...]]]:
    """Reciprocal Rank Fusion (RRF) across all executed queries and angles.

    Maps canonical URL -> (rrf_score, distinct_angle_count, angle_names).
    """
    scores: dict[str, float] = {}
    angles_map: dict[str, list[str]] = {}
    for angle_name, hits in (hits_by_angle or {}).items():
        seen_in_angle: set[str] = set()
        for rank, hit in enumerate(hits, 1):
            url = getattr(hit, "url", "") or ""
            canon = canonicalize_url(url)
            if not canon:
                continue
            if canon in seen_in_angle:
                continue
            seen_in_angle.add(canon)
            scores[canon] = scores.get(canon, 0.0) + 1.0 / (k + rank)
            angles_map.setdefault(canon, []).append(angle_name)
    return {
        canon: (score, len(names), tuple(names))
        for canon, score in scores.items()
        for names in (angles_map[canon],)
    }


async def run_swarm_wave_detailed(
    angles: tuple[ResearchAngle, ...],
    *,
    http_client,
    rasp_runner,
    reddit_client,
    deadline: float,
    searxng_runner=None,
    stop_on_schedule=False,
    standings_ready=None,
    headlines_ready=None,
    on_progress=None,
    coverage_ready=None,
    max_concurrent: int = 8,
) -> tuple[dict[str, list[FallbackHit]], list[str], int]:
    """Run all angles concurrently and return hits keyed by angle name for RRF fusion."""
    if not angles:
        return {}, [], 0
    sem = asyncio.Semaphore(max(1, max_concurrent))
    started = 0

    async def run_one(angle: ResearchAngle) -> tuple[str, list[FallbackHit]]:
        nonlocal started
        async with sem:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.4:
                return None
            started += 1
            try:
                if angle.kind == "rasp":
                    hits = await rasp_runner(angle.query, deadline) if rasp_runner else []
                elif angle.kind == "searxng":
                    hits = await searxng_runner(angle.query, deadline) if searxng_runner else []
                elif angle.kind == "mwmbl":
                    hits = await fetch_mwmbl_fallback(http_client, angle.query, deadline)
                elif angle.kind == "wiki":
                    hits = await fetch_wikipedia_fallback(http_client, angle.query, deadline, limit=3)
                elif angle.kind == "wikidata":
                    hits = await fetch_wikidata_fallback(http_client, angle.query, deadline, limit=3)
                elif angle.kind == "hn":
                    hits = await fetch_hn_fallback(http_client, angle.query, deadline, recent=angle.recent, limit=5)
                elif angle.kind == "arxiv":
                    hits = await fetch_arxiv_fallback(http_client, angle.query, deadline, limit=4)
                elif angle.kind == "openalex":
                    hits = await fetch_openalex_fallback(http_client, angle.query, deadline, limit=4)
                elif angle.kind == "bbc":
                    hits = await fetch_bbc_rss_fallback(
                        http_client, angle.query, deadline, section=angle.section, limit=7,
                    )
                elif angle.kind == "gnews":
                    hits = await fetch_google_news_rss_fallback(
                        http_client, angle.query, deadline, section=angle.section, limit=7,
                    )
                elif angle.kind == "tech_rss":
                    hits = await fetch_tech_rss_fallback(
                        http_client, angle.query, deadline, limit=6,
                    )
                elif angle.kind == "standings":
                    hits = await fetch_sports_standings_fallback(
                        http_client, angle.query, deadline,
                    )
                elif angle.kind == "scoreboard":
                    hits = await fetch_sports_scoreboard_fallback(
                        http_client, angle.query, deadline,
                    )
                elif angle.kind == "club_history":
                    hits = await fetch_club_records(http_client, angle.query, deadline)
                elif angle.kind == "sports_team":
                    hits = await fetch_sports_team_fallback(
                        http_client, angle.query, deadline,
                    )
                elif angle.kind == "market":
                    hits = await fetch_crypto_market_fallback(
                        http_client, angle.query, deadline,
                    )
                elif angle.kind == "market_overview":
                    hits = await fetch_market_overview_fallback(
                        http_client, angle.query, deadline,
                    )
                elif angle.kind == "bing_news":
                    hits = await fetch_bing_news_rss_fallback(
                        http_client, angle.query, deadline, limit=8,
                    )
                elif angle.kind == "yahoo_news":
                    hits = await fetch_yahoo_news_rss_fallback(
                        http_client, angle.query, deadline, limit=8,
                    )
                elif angle.kind == "publisher_rss":
                    hits = await fetch_publisher_rss_fallback(
                        http_client, angle.query, deadline, section=angle.section, limit=8,
                    )
                elif angle.kind == "ddg":
                    hits = await fetch_duckduckgo_instant_fallback(
                        http_client, angle.query, deadline, limit=4,
                    )
                elif angle.kind == "github":
                    hits = await fetch_github_fallback(
                        http_client, angle.query, deadline, limit=4,
                    )
                elif angle.kind == "package":
                    hits = await fetch_package_fallback(
                        http_client, angle.query, deadline,
                    )
                elif angle.kind == "mdn":
                    hits = await fetch_mdn_fallback(
                        http_client, angle.query, deadline, limit=3,
                    )
                elif angle.kind == "devto":
                    hits = await fetch_devto_fallback(
                        http_client, angle.query, deadline, limit=4,
                    )
                elif angle.kind == "stackexchange":
                    hits = await fetch_stackexchange_fallback(http_client, angle.query, deadline, limit=4)
                elif angle.kind == "reddit":
                    hits = (
                        await reddit_client.search(
                            angle.query,
                            deadline,
                            limit=4,
                            sort="new" if angle.recent else "relevance",
                            fetch_comments=True,
                        )
                        if reddit_client and reddit_client.enabled
                        else []
                    )
                else:
                    hits = []
                return angle.name, list(hits or [])
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning("Research angle %s skipped (%s).", angle.name, type(error).__name__)
                return angle.name, []

    tasks = [asyncio.create_task(run_one(a)) for a in angles]
    try:
        loop = asyncio.get_running_loop()
        kinds = {task: angle.kind for task, angle in zip(tasks, angles)}
        pending = set(tasks)
        hits, completed = [], 0
        while pending and loop.time() < deadline:
            done, pending = await asyncio.wait(
                pending, timeout=max(0, deadline - loop.time()), return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                break
            finished_kinds = []
            for task in done:
                if task.cancelled() or task.result() is None:
                    continue
                completed += 1
                finished_kinds.append(kinds[task])
                batch = task.result()[1]
                hits.extend(batch)
                if kinds[task] == "standings" and standings_ready and standings_ready(batch):
                    deadline = loop.time()
                if stop_on_schedule and kinds[task] == "sports_team" and any(
                        h.source == "espn_schedule" for h in batch):
                    deadline = min(deadline, loop.time() + 1.0)
            if on_progress and completed:
                if getattr(on_progress, "_accepts_kinds", False):
                    await on_progress(completed, len(angles), hits, finished_kinds)
                else:
                    await on_progress(completed, len(angles), hits)
            if pending and headlines_ready and headlines_ready(hits):
                deadline = min(deadline, loop.time() + 0.15)
            elif pending and coverage_ready and completed >= len(angles) * 0.6 and coverage_ready(hits):
                deadline = min(deadline, loop.time() + 0.5)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)

    by_angle: dict[str, list[FallbackHit]] = {}
    succeeded: list[str] = []
    for res in results:
        if isinstance(res, tuple):
            name, hits = res
            if hits:
                succeeded.append(name)
                by_angle[name] = hits
    return by_angle, succeeded, started


async def run_swarm_wave(
    angles: tuple[ResearchAngle, ...],
    *,
    http_client,
    rasp_runner,
    reddit_client,
    deadline: float,
    max_concurrent: int = 6,
) -> tuple[list[FallbackHit], list[str], int]:
    """Run all angles concurrently under a strict semaphore and deadline.

    Each worker is isolated: a single failing or blocked source never trips the swarm.
    Returns (hits, succeeded_angle_names, angles_attempted).
    """
    by_angle, succeeded, count = await run_swarm_wave_detailed(
        angles,
        http_client=http_client,
        rasp_runner=rasp_runner,
        reddit_client=reddit_client,
        deadline=deadline,
        max_concurrent=max_concurrent,
    )
    all_hits = [hit for hits in by_angle.values() for hit in hits]
    return all_hits, succeeded, count


def summarize_research(
    *,
    angles_run: int,
    succeeded_angles: list[str],
    results,
    wave2_used: bool,
    started_at: float,
    reddit_configured: bool,
    query: str,
    queries_run: int = 0,
    linked_queries: tuple[str, ...] = (),
    linked_pages_crawled: int = 0,
    related_topics: tuple[str, ...] = (),
) -> ResearchSummary:
    domains = {publisher(r.url) for r in results if getattr(r, "url", "")}
    domains.discard(None)
    crawled = sum(1 for r in results if getattr(r, "crawled", False))
    has_community = any(
        getattr(r, "source", "") in {"hn_algolia", "reddit_oauth", "stackexchange", "devto_api"}
        for r in results
    )
    gaps = []
    if _COMMUNITY_INTENT.search(query or "") and not any(
        getattr(r, "source", "") == "reddit_oauth" or "reddit.com" in (getattr(r, "url", "") or "")
        for r in results
    ) and not reddit_configured:
        gaps.append("Reddit public API is closed to new apps; community context used non-Reddit sources")
    if not any(getattr(r, "published_at", None) for r in results):
        gaps.append("No verified publication dates found")
    if len(domains) < 2 and results:
        gaps.append("Limited independent domain diversity")

    return ResearchSummary(
        angles_run=angles_run,
        angles_succeeded=len(succeeded_angles),
        distinct_domains=len(domains),
        crawled_pages=crawled,
        has_community=has_community,
        wave2_used=wave2_used,
        covered_angles=tuple(dict.fromkeys(succeeded_angles)),
        gaps=tuple(gaps),
        duration_ms=(time.perf_counter() - started_at) * 1000,
        queries_run=queries_run or angles_run,
        linked_queries=tuple(linked_queries),
        linked_pages_crawled=linked_pages_crawled,
        related_topics=tuple(related_topics),
    )
