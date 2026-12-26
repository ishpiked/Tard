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
from dataclasses import dataclass

from services.crawler import (
    FallbackHit,
    condense_search_query,
    fetch_arxiv_fallback,
    fetch_bbc_rss_fallback,
    fetch_hn_fallback,
    fetch_stackexchange_fallback,
    fetch_wikipedia_fallback,
)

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


@dataclass(frozen=True)
class ResearchAngle:
    name: str
    query: str
    kind: str  # "rasp" | "wiki" | "hn" | "arxiv" | "bbc" | "stackexchange" | "reddit"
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


def should_swarm_research(request) -> bool:
    """Route multi-aspect, comparison, controversy, and community questions to the swarm."""
    if request is None:
        return False
    if getattr(request, "intent", "") == "weather":
        return False
    if getattr(request, "requires_multiple", False):
        return True
    if getattr(request, "intent", "") == "comparison":
        return True
    query = getattr(request, "query", "") or ""
    return bool(_DEEP_RESEARCH_PATTERN.search(query))


def _comparison_subjects(query: str) -> tuple[str, str] | None:
    cleaned = re.sub(r"[?!.,;:]+$", "", (query or "").strip())
    match = _VS_SPLIT.match(cleaned)
    if not match:
        return None
    left = re.sub(r"(?i)^(?:compare|difference between|comparison of|which is better:?)\s+", "", match.group(1)).strip()
    right = re.sub(r"(?i)\s+(?:comparison|specs|review|reviews|pricing|benchmark|for\s+.+)$", "", match.group(2)).strip()
    left = " ".join(left.split()[:4])
    right = " ".join(right.split()[:4])
    if left and right and left.lower() != right.lower():
        return left, right
    return None


def plan_research_angles(
    request,
    *,
    max_angles: int = 4,
    include_rasp: bool = True,
    include_reddit: bool = False,
) -> tuple[ResearchAngle, ...]:
    """Generate focused, non-overlapping search angles deterministically (0 ms overhead)."""
    query = (getattr(request, "query", "") or "").strip()
    entity = (getattr(request, "entity", "") or "").strip()
    intent = getattr(request, "intent", "general") or "general"
    categories = getattr(request, "categories", "general") or "general"
    core = condense_search_query(query, entity)
    topic = entity or core
    wants_community = bool(_COMMUNITY_INTENT.search(query))
    wants_recent = categories == "news" or intent == "news" or bool(
        re.search(r"\b(?:latest|recent|today|current|2026|new|update|updates|news)\b", query, re.I)
    )

    angles: list[ResearchAngle] = []
    seen_keys: set[tuple[str, str]] = set()

    def add(name: str, q: str, kind: str, *, recent: bool = False, section: str = "world"):
        q = " ".join((q or "").split()).strip()
        if (not q and kind != "bbc") or len(q) > 260:
            return
        key = (kind, q.lower())
        if key in seen_keys:
            return
        seen_keys.add(key)
        angles.append(ResearchAngle(name=name, query=q, kind=kind, recent=recent, section=section))

    # Intent-specific specialist angles.
    if intent == "comparison":
        pair = _comparison_subjects(query)
        if pair:
            left, right = pair
            if include_rasp:
                add("compare_direct", f"{left} vs {right}", "rasp")
            add("side_a", left, "wiki")
            add("side_b", right, "wiki")
            add("community_compare", f"{left} {right}", "hn", recent=wants_recent)
            if include_reddit:
                add("reddit_compare", f"{left} vs {right}", "reddit")
        else:
            if include_rasp:
                add("web_core", core, "rasp")
            add("background", topic, "wiki")
            add("community_views", topic, "hn", recent=wants_recent)
            if include_reddit:
                add("reddit_views", topic, "reddit")
    elif re.search(r"\b(?:arxiv|preprints?|papers?|studies)\b", query, re.I):
        if include_rasp:
            add("web_core", core, "rasp")
        add("papers", topic, "arxiv")
        add("background", topic, "wiki")
        add("discussion", topic, "hn")
        if include_reddit:
            add("reddit_discussion", topic, "reddit")
    elif categories == "news" or intent == "news":
        if include_rasp:
            add("web_core", core, "rasp")
        section = "world" if re.search(r"\b(?:world|global|international)\b", query, re.I) else "news"
        add("news_feed", "" if not entity else topic, "bbc", recent=True, section=section)
        add("live_discussion", topic if entity else "news", "hn", recent=True)
        if entity:
            add("context", entity, "wiki")
        if include_reddit and entity:
            add("reddit_news", entity, "reddit")
    elif intent == "technical":
        if include_rasp:
            add("web_core", core, "rasp")
        add("qa_solutions", core, "stackexchange")
        add("engineering_notes", topic, "hn", recent=wants_recent)
        add("reference", topic, "wiki")
        if include_reddit:
            add("reddit_tech", core, "reddit")
    else:
        if include_rasp:
            add("web_core", core, "rasp")
        add("background", topic, "wiki")
        add("community_discussion", topic, "hn", recent=wants_recent)
        if include_reddit:
            add("reddit_discussion", topic, "reddit")
        if wants_community and include_rasp:
            add("reviews_tradeoffs", f"{topic} reviews pros cons", "rasp")

    # Keep total bounded while prioritizing Reddit when explicitly requested.
    cap = max(2, min(7, int(max_angles)))
    if include_reddit and wants_community:
        reddit_angles = [a for a in angles if a.kind == "reddit"]
        other_angles = [a for a in angles if a.kind != "reddit"]
        ordered = other_angles[:max(1, cap - len(reddit_angles))] + reddit_angles
        return tuple(ordered[:cap])
    return tuple(angles[:cap])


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


async def run_swarm_wave(
    angles: tuple[ResearchAngle, ...],
    *,
    http_client,
    rasp_runner,
    reddit_client,
    deadline: float,
    max_concurrent: int = 5,
) -> tuple[list[FallbackHit], list[str], int]:
    """Run all angles concurrently under a strict semaphore and deadline.

    Each worker is isolated: a single failing or blocked source never trips the swarm.
    Returns (hits, succeeded_angle_names, angles_attempted).
    """
    if not angles:
        return [], [], 0
    sem = asyncio.Semaphore(max(1, max_concurrent))

    async def run_one(angle: ResearchAngle) -> tuple[str, list[FallbackHit]]:
        async with sem:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.4:
                return angle.name, []
            try:
                if angle.kind == "rasp":
                    hits = await rasp_runner(angle.query, deadline) if rasp_runner else []
                elif angle.kind == "wiki":
                    hits = await fetch_wikipedia_fallback(http_client, angle.query, deadline, limit=3)
                elif angle.kind == "hn":
                    hits = await fetch_hn_fallback(http_client, angle.query, deadline, recent=angle.recent, limit=5)
                elif angle.kind == "arxiv":
                    hits = await fetch_arxiv_fallback(http_client, angle.query, deadline, limit=4)
                elif angle.kind == "bbc":
                    hits = await fetch_bbc_rss_fallback(
                        http_client, angle.query, deadline, section=angle.section, limit=6,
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
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()

    all_hits: list[FallbackHit] = []
    succeeded: list[str] = []
    for res in results:
        if isinstance(res, tuple):
            name, hits = res
            if hits:
                succeeded.append(name)
                all_hits.extend(hits)
    return all_hits, succeeded, len(angles)


def summarize_research(
    *,
    angles_run: int,
    succeeded_angles: list[str],
    results,
    wave2_used: bool,
    started_at: float,
    reddit_configured: bool,
    query: str,
) -> ResearchSummary:
    from urllib.parse import urlsplit

    domains = {urlsplit(r.url).hostname for r in results if getattr(r, "url", "")}
    domains.discard(None)
    crawled = sum(1 for r in results if getattr(r, "crawled", False))
    has_community = any(
        getattr(r, "source", "") in {"hn_algolia", "reddit_oauth", "stackexchange"}
        for r in results
    )
    gaps = []
    if _COMMUNITY_INTENT.search(query or "") and not any(
        getattr(r, "source", "") == "reddit_oauth" for r in results
    ) and not reddit_configured:
        gaps.append("Reddit OAuth not configured; community context used non-Reddit sources")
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
    )
