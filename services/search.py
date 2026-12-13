import asyncio
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from services.fetch import FetchError, _normalize_url, _public_address
from services.providers import ProviderError, SearchProvider, Usage
from services.routing import safe_link_domain

logger = logging.getLogger(__name__)


EXPLICIT = re.compile(
    r"\b(?:search|google|browse|look up|find (?:sources|information|news)|"
    r"research|investigate|buscar|busca|pesquise|recherche)\b", re.I,
)
_PRIVATE = re.compile(
    r"[@/\\?&=]|(?:\w+\.)+[a-z]{2,}\b|\b(?:api[ _-]?key|bearer|password|"
    r"secret|authorization|cookie|token|credentials?|otp|passcode|session|"
    r"private|signature)\b|\d{7,}|[\w-]{32,}|[\r\n]", re.I,
)
_LABEL_PREFIX = re.compile(r"^\s*(?:qa|question|query|test)\s+\d{1,3}\s*:\s*", re.I)
_FILLER = re.compile(
    r"\b(?:please|search|google|browse|look up|find|information|sources|"
    r"research|investigate|about|the|web|internet|online|what|how|who|where|"
    r"when|which|for|are|does|can|you|give me|tell me|show me|is|did|on)\b", re.I,
)
_FRESH_QUERY = re.compile(
    r"\b(?:latest|current|recent|today|tonight|this week|upcoming|now|"
    r"yesterday|scorecard|standings|live|result|results|prices?|forecast|"
    r"weather|newest|trending|últim[oa]s?|actualidad|hoy|esta semana|"
    r"récent(?:e|es)?|aujourd'hui|cette semaine|aktuell|heute|diese woche|"
    r"recentes|hoje)\b",
    re.I,
)
_SAME_DAY_QUERY = re.compile(r"\b(?:today|tonight|live|score|scorecard|result|results)\b", re.I)


def topic(text):
    """Only the standalone, current question can leave the bot."""
    text = text.strip().rstrip("?!").replace("\u2019", "\x27")
    text = _LABEL_PREFIX.sub("", text)
    text = re.sub(r"^((?:please )?(?:search|google|look up)(?: the web)?)\s*:\s*", "", text, flags=re.I)
    if _PRIVATE.search(text):
        return ""
    text = re.split(r"[,;]|\b(?:and (?:summari[sz]e|cite|give|include)|with citations)\b", text, 1, re.I)[0]
    words = re.findall(r"[\w+#-]+", _FILLER.sub(" ", text.replace("'s ", " ")))
    return " ".join(words[:12])[:140].strip()


def terms(query):
    return {w for w in re.findall(r"\w+", query.casefold()) if len(w) >= 2} - {
        "latest", "recent", "news", "today", "current", "now", "official",
        "yesterday", "this", "week", "last", "tonight", "in", "of", "by",
        "and", "from", "to", "with", "do", "was", "has", "it", "up", "an",
    }


def is_fresh_query(query):
    return bool(_FRESH_QUERY.search(query))


def fresh_enough(query, doc, now=None):
    return fresh_published_at(query, getattr(doc, "published_at", ""), now)


def fresh_published_at(query, value, now=None):
    if not is_fresh_query(query):
        return True
    if not value:
        return False
    try:
        published = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return False
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    now = now or datetime.now(timezone.utc)
    age = now - published.astimezone(timezone.utc)
    limit = timedelta(days=1 if _SAME_DAY_QUERY.search(query) else 7)
    return timedelta(minutes=-10) <= age <= limit


def score_text(query, title, body):
    needed = terms(query)
    if not needed:
        return 0.0
    title_words = set(re.findall(r"\w+", title.casefold()))
    body_words = set(re.findall(r"\w+", body.casefold()))
    hits = needed & (title_words | body_words)
    threshold = min(4, (len(needed) * 2 + 2) // 3)
    if len(hits) < threshold:
        return 0.0
    title_coverage = len(needed & title_words) / len(needed)
    body_coverage = len(needed & body_words) / len(needed)
    phrase = " ".join(re.findall(r"[\w+#-]+", query.casefold()))
    combined = (title + " " + body).casefold()
    phrase_bonus = 0.12 if len(phrase.split()) > 1 and phrase in combined else 0.0
    return 0.62 * body_coverage + 0.28 * title_coverage + phrase_bonus


def relevant(query, doc):
    if not doc.body.strip() or doc.read_status not in {"full_text", "partial_text"}:
        return False
    return score_text(query, doc.title, doc.body) > 0


def rank_documents(query, documents):
    def key(item):
        index, doc = item
        try:
            published = datetime.fromisoformat(
                doc.published_at.replace("Z", "+00:00")
            )
            if published.tzinfo is None:
                published = published.replace(tzinfo=timezone.utc)
            published_rank = published.timestamp()
        except (AttributeError, TypeError, ValueError):
            published_rank = 0.0
        score = score_text(query, doc.title, doc.body)
        quality = float(getattr(doc, "source_quality", 0.0) or 0.0)
        return (-score, -quality, -published_rank, index)

    return [doc for _, doc in sorted(enumerate(documents), key=key)]


def select_urls(urls, seen, limit, query, seen_domains=None, usage=None):
    # Preserve provider ranking within each tier. Only one result per publisher.
    ranked = []
    seen_domains = seen_domains if seen_domains is not None else set()
    for raw in urls[:12]:
        try:
            url, host, _ = _normalize_url(raw)
            if url.endswith(");"):
                url = url[:-2]
            if not _public_address(host):
                logger.info(
                    "Search candidate rejected (host=%s, stage=url_validation, reason=non_public_destination).",
                    safe_link_domain(url),
                )
                if usage is not None:
                    usage.rejected.append({"host": safe_link_domain(url), "stage": "url_validation", "reason": "non_public_destination"})
                continue
        except FetchError as error:
            host = safe_link_domain(raw)
            logger.info(
                "Search candidate rejected (host=%s, stage=url_validation, reason=%s).",
                host,
                error.reason,
            )
            if usage is not None:
                usage.rejected.append({"host": host, "stage": "url_validation", "reason": error.reason})
            continue
        except ValueError:
            pass  # Hostname. SafeFetcher resolves and pins it on every hop.
        if url in seen:
            continue
        if re.search(r"(?i)[?&](?:token|signature|key|auth|password|x-amz-\w+)=", url):
            logger.info(
                "Search candidate rejected (host=%s, stage=url_validation, reason=sensitive_url).",
                safe_link_domain(url),
            )
            if usage is not None:
                usage.rejected.append({"host": safe_link_domain(url), "stage": "url_validation", "reason": "sensitive_url"})
            continue
        domain = safe_link_domain(url)
        if domain in {"localhost", "local"} or "." not in domain:
            logger.info(
                "Search candidate rejected (host=%s, stage=url_validation, reason=invalid_domain).",
                domain,
            )
            if usage is not None:
                usage.rejected.append({"host": domain, "stage": "url_validation", "reason": "invalid_domain"})
            continue
        primary = domain.endswith((".gov", ".edu", ".int", ".gov.uk")) or domain.startswith("docs.")
        original = any(part in terms(query) for part in domain.split(".")[:-1])
        ranked.append(((not (original or primary), not original), domain, url))
    domains = set()
    selected = []
    for _, domain, url in sorted(ranked, key=lambda item: item[0]):
        if domain not in domains and domain not in seen_domains:
            domains.add(domain)
            seen_domains.add(domain)
            seen.add(url)
            selected.append(url)
            if len(selected) == limit:
                break
    return selected


async def discover(
    provider: SearchProvider | list[SearchProvider] | tuple[SearchProvider, ...],
    query,
    variants,
    read,
    usage: Usage,
    guest=False,
    deep_research=False,
    fresh_query=None,
    fallback_provider=None,
):
    """Search at most two providers, then retry once if their evidence is weak."""
    deadline = time.monotonic() + (2.2 if guest else 5.8)
    providers = tuple(
        item for item in (provider if isinstance(provider, (list, tuple)) else (provider,))
        if item is not None
    )[:2]
    if not providers:
        usage.status = "disabled"
        return []
    usage.name = "+".join(item.name for item in providers)
    usage.status = "no_match"
    refined = next(
        (v for v in variants if v.casefold() != query.casefold()),
        query + (" today" if is_fresh_query(fresh_query or query) else " official"),
    )
    budget = 8 if deep_research and not guest else 4
    provider_stats = {
        item.name: {
            "status": "pending",
            "attempts": 0,
            "elapsed_ms": 0.0,
            "candidates": 0,
            "pages_read": 0,
            "relevant_pages": 0,
            "stale_pages": 0,
        }
        for item in providers
    }
    usage.provider_stats = provider_stats
    seen_urls = set()
    seen_domains = set()
    lead_provider = {}
    lead_query = {}
    leads = []
    docs = []
    errors = []
    read_attempts = 0
    async def find(search_provider, candidate):
        started = time.monotonic()
        stat = provider_stats[search_provider.name]
        stat["attempts"] += 1
        usage.attempts += 1
        try:
            timeout = min(2.5, max(0.1, deadline - time.monotonic()))
            result = await asyncio.wait_for(
                search_provider.search(candidate),
                timeout,
            )
            stat["status"] = "leads" if result else "no_match"
            return search_provider, candidate, result
        except (ProviderError, asyncio.TimeoutError) as error:
            errors.append(error)
            stat["status"] = (
                "timeout" if isinstance(error, asyncio.TimeoutError)
                else str(error)
            )
            if isinstance(error, ProviderError) and str(error) in {
                "quota_exhausted", "unconfigured",
            }:
                usage.attempts -= 1
                stat["attempts"] -= 1
            return search_provider, candidate, error
        except Exception:
            error = ProviderError("unavailable")
            errors.append(error)
            stat["status"] = str(error)
            return search_provider, candidate, error
        finally:
            elapsed = (time.monotonic() - started) * 1000
            usage.elapsed_ms += elapsed
            stat["elapsed_ms"] += elapsed

    async def search_pass(candidate, page_limit):
        nonlocal read_attempts
        remaining = deadline - time.monotonic()
        if remaining <= 0 or read_attempts >= budget:
            return
        results = await asyncio.gather(
            *(find(search_provider, candidate) for search_provider in providers)
        )
        new_leads = []
        per_provider = max(
            1,
            (page_limit + len(providers) - 1) // len(providers),
        )
        for search_provider, _, result in results:
            if isinstance(result, BaseException):
                continue
            selected = select_urls(
                result,
                seen_urls,
                per_provider,
                query,
                seen_domains,
                usage,
            )
            for url in selected:
                leads.append(url)
                new_leads.append(url)
                lead_provider[url] = search_provider.name
                lead_query[url] = candidate
                provider_stats[search_provider.name]["candidates"] += 1
        usage.candidate_urls.update(leads)
        usage.leads = len(usage.candidate_urls)

        remaining = deadline - time.monotonic()
        if remaining <= 0 or not new_leads:
            return
        batch = new_leads[:min(page_limit, budget - read_attempts)]
        read_attempts += len(batch)
        pages = await asyncio.gather(
            *(asyncio.wait_for(read(url), remaining) for url in batch),
            return_exceptions=True,
        )
        for url, page in zip(batch, pages):
            host = safe_link_domain(url)
            if page is None or isinstance(page, BaseException):
                if isinstance(page, asyncio.TimeoutError):
                    reason, stage = "timeout", "fetch"
                elif isinstance(page, FetchError):
                    reason = page.reason
                    stage = "extraction" if reason in {
                        "no_body", "no_text", "no_readable_text", "pdf_no_text",
                        "unsupported_content_type",
                    } else "fetch"
                elif isinstance(page, Exception):
                    reason, stage = type(page).__name__, "fetch"
                else:
                    reason, stage = "empty_result", "fetch"
                logger.info(
                    "Search candidate failed (host=%s, stage=%s, reason=%s).",
                    host,
                    stage,
                    reason,
                )
                usage.rejected.append({"host": host, "stage": stage, "reason": reason})
                continue
            usage.pages += 1
            usage.read_urls.add(page.url)
            usage.fetch_ms += page.fetch_ms
            usage.extraction_ms += page.extraction_ms
            stat = provider_stats[lead_provider[url]]
            stat["pages_read"] += 1
            if not (relevant(query, page) or relevant(lead_query[url], page)):
                logger.info(
                    "Search candidate rejected (host=%s, stage=relevance, reason=not_relevant).",
                    safe_link_domain(page.url),
                )
                usage.rejected.append({"host": safe_link_domain(page.url), "stage": "relevance", "reason": "not_relevant"})
                continue
            if not fresh_enough(fresh_query or query, page):
                stat["stale_pages"] += 1
                logger.info(
                    "Search candidate rejected (host=%s, stage=relevance, reason=stale).",
                    safe_link_domain(page.url),
                )
                usage.rejected.append({"host": safe_link_domain(page.url), "stage": "relevance", "reason": "stale"})
                continue
            if not any(
                    safe_link_domain(doc.url) == safe_link_domain(page.url)
                    for doc in docs
            ):
                docs.append(page)
                stat["relevant_pages"] += 1
            else:
                logger.info(
                    "Search candidate rejected (host=%s, stage=relevance, reason=duplicate_domain).",
                    safe_link_domain(page.url),
                )
                usage.rejected.append({"host": safe_link_domain(page.url), "stage": "relevance", "reason": "duplicate_domain"})

    await search_pass(query, max(1, budget // 2))
    wanted = min(4 if deep_research and not guest else 2, budget)
    if (
        not guest
        and len(docs) < wanted
        and read_attempts < budget
        and refined.casefold() != query.casefold()
        and time.monotonic() < deadline
    ):
        await search_pass(refined, budget - read_attempts)

    if docs:
        usage.status = "ok"
    elif any(stats["stale_pages"] for stats in provider_stats.values()):
        usage.status = "stale"
    elif errors:
        usage.status = (
            "timeout" if any(isinstance(error, asyncio.TimeoutError) for error in errors)
            else str(errors[0])
        )
    for stats in provider_stats.values():
        if stats["relevant_pages"]:
            stats["status"] = "ok"
        elif stats["stale_pages"]:
            stats["status"] = "stale"
        elif stats["pages_read"]:
            stats["status"] = "irrelevant"
        elif stats["status"] in {"pending", "leads"}:
            stats["status"] = "no_match"
    if (
        not docs
        and fallback_provider is not None
        and all(item.name != fallback_provider.name for item in providers)
        and time.monotonic() < deadline
    ):
        fallback_providers = (fallback_provider,)
        usage.name = "+".join([usage.name] + [fallback_provider.name])
        provider_stats[fallback_provider.name] = {
            "status": "pending",
            "attempts": 0,
            "elapsed_ms": 0.0,
            "candidates": 0,
            "pages_read": 0,
            "relevant_pages": 0,
            "stale_pages": 0,
        }
        usage.provider_stats = provider_stats
        # Run one fallback pass within the same deadline.
        providers_backup = providers
        providers = fallback_providers
        await search_pass(query, max(1, budget - read_attempts))
        if not docs and refined.casefold() != query.casefold() and time.monotonic() < deadline:
            await search_pass(refined, max(1, budget - read_attempts))
        providers = providers_backup
        for stats in provider_stats.values():
            if stats["status"] != "pending":
                continue
            if stats["relevant_pages"]:
                stats["status"] = "ok"
            elif stats["stale_pages"]:
                stats["status"] = "stale"
            elif stats["pages_read"]:
                stats["status"] = "irrelevant"
            else:
                stats["status"] = "no_match"
        if docs:
            usage.status = "ok"

    docs = rank_documents(query, docs)
    return docs
