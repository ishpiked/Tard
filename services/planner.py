"""Shared request planner and URL extractor for chat and Guest Mode."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from config.settings import SEARCH_MAX_DIRECT_URLS
from services.conversation import latest_request_text, rich_message, selected_quote
from services.intent import local_task, lookup_declined, lookup_start, mask_quotes, request_body, vocabulary_request


_URL_CANDIDATE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_YOUTUBE_HOST = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be|youtube-nocookie\.com)$", re.I)
_TELEGRAM_HOST = re.compile(r"(?:^|\.)(?:t\.me|telegram\.me|telegram\.dog)$", re.I)
_TRACKING_PARAM_PREFIXES = ("utm_", "mtm_", "pk_", "ga_")
_TRACKING_PARAMS = frozenset({
    "fbclid", "gclid", "gclsrc", "dclid", "yclid", "msclkid", "twclid",
    "mc_cid", "mc_eid", "igshid", "igsh", "si", "ref", "ref_src", "ref_url",
    "spm", "feature", "mkt_tok", "vero_id", "oly_anon_id", "oly_enc_id",
})
_SKIP_EXTENSIONS = (
    ".zip", ".gz", ".tar", ".rar", ".7z", ".exe", ".dmg", ".apk",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".ico", ".mp3", ".mp4",
    ".wav", ".avi", ".mov", ".mkv", ".woff", ".woff2", ".ttf", ".css", ".js",
)
_OFFLINE_DIRECT_REQUEST = re.compile(
    r"\b(?:stay\s+offline|offline\s+only|code[ -]?only|example[ -]?only|"
    r"just\s+(?:the\s+)?(?:code|example)|"
    r"(?:do\s+not|don['’]?t|dont|never|without|skip|no)\s+"
    r"(?:open(?:ing)?|fetch(?:ing)?|read(?:ing)?|visit(?:ing)?|access(?:ing)?|crawl(?:ing)?|load(?:ing)?)"
    r"(?:\s+(?:this|that|the|it|any))?(?:\s+(?:link|url|page|article|post|site|web))?)\b",
    re.IGNORECASE,
)
_LINK_REFERENCE_CUE = re.compile(
    r"\b(?:summari[sz]\w*|summary|recap|overview|tl;?dr|explain|read|open|check|"
    r"verify|fact[ -]?check|compare|what(?:'s| is| does)\s+(?:this|that|it)|key\s+points?|main\s+points?|"
    r"break\s+(?:this|it)\s+down|about\s+(?:this|that|it)|according\s+to|"
    r"this\s+(?:link|url|post|article|story|page|pdf|thread|paper)|"
    r"that\s+(?:link|url|post|article|story|page|pdf|thread|paper)|"
    r"the\s+(?:link|url|post|article|story|page|pdf|thread|paper))\b",
    re.IGNORECASE,
)
_COMPARE_CUE = re.compile(r"\b(?:compare|comparison|versus|vs\.?|difference(?:s)?\s+between)\b", re.I)
_VERIFY_CUE = re.compile(r"\b(?:fact[ -]?check|verify|is\s+(?:this|that|it)\s+true|check\s+if\s+(?:this|that|it)(?:'s| is)\s+true|true\s+or\s+false)\b", re.I)
_RESEARCH_CUE = re.compile(r"\b(?:research|deep\s+dive|investigate|sources?|citations?|comprehensive)\b", re.I)
_SUMMARY_CUE = re.compile(r"\b(?:summari[sz]\w*|summary|recap|overview|tl;?dr|key\s+points?|main\s+points?|break\s+(?:this|it)\s+down)\b", re.I)
_PROTECTED_URL_CHARS = ".,;:!?"


@dataclass(frozen=True)
class RequestPlan:
    operation: str  # "conversation" | "read_urls" | "answer_document" | "compare_links" | "verify_claim" | "research" | "search"
    question: str
    urls: tuple[str, ...] = ()
    skipped_urls: tuple[tuple[str, str], ...] = ()
    subject: str = ""
    time_range: str | None = None
    offline: bool = False
    is_reply_target: bool = False
    has_media: bool = False
    include_comments: bool = False
    search_request: object = None


def _trim_surrounding_url_punctuation(raw: str) -> str:
    url = (raw or "").strip()
    while url and url[0] in "<([{\"'":
        url = url[1:]
    while url:
        ch = url[-1]
        if ch in _PROTECTED_URL_CHARS + ">\"'":
            url = url[:-1]
            continue
        if ch == ")" and url.count(")") > url.count("("):
            url = url[:-1]
            continue
        if ch == "]" and url.count("]") > url.count("["):
            url = url[:-1]
            continue
        if ch == "}" and url.count("}") > url.count("{"):
            url = url[:-1]
            continue
        break
    return url


def _is_safe_http_url(url: str) -> tuple[bool, str]:
    if not isinstance(url, str) or not url.strip():
        return False, "invalid"
    try:
        parsed = urlsplit(url.strip())
        port = parsed.port
    except ValueError:
        return False, "invalid"
    if parsed.scheme not in {"http", "https"}:
        return False, "unsupported_scheme"
    host = (parsed.hostname or "").strip().lower()
    if not host or parsed.username is not None or parsed.password is not None:
        return False, "unsafe"
    if port == 0 or re.search(r"[\s\\]", url):
        return False, "invalid"
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False, "private_host"
    if parsed.path.lower().endswith(_SKIP_EXTENSIONS):
        return False, "unsupported_type"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            return False, "invalid_host"
        return True, ""
    if not ip.is_global:
        return False, "private_ip"
    return True, ""


def _filtered_query_items(query: str) -> list[tuple[str, str]]:
    if not query:
        return []
    kept = []
    for key, val in parse_qsl(query, keep_blank_values=True):
        low = key.lower()
        if low in _TRACKING_PARAMS or any(low.startswith(p) for p in _TRACKING_PARAM_PREFIXES):
            continue
        kept.append((key, val))
    return kept


def normalize_navigation_url(url: str) -> str:
    """Preserve balanced parentheses, encoded paths, significant query params, and anchors."""
    cleaned = _trim_surrounding_url_punctuation(url)
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return cleaned
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return cleaned
    kept = _filtered_query_items(parsed.query)
    new_query = urlencode(kept, doseq=True) if kept else ""
    return urlunsplit((
        parsed.scheme.lower(),
        parsed.netloc,
        parsed.path,
        new_query,
        parsed.fragment,
    ))


def canonicalize_url(url: str) -> str | None:
    """Consistent canonical identity preserving significant query parameters (e.g. HN item IDs)."""
    cleaned = _trim_surrounding_url_punctuation(url)
    try:
        parsed = urlsplit(cleaned)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or re.search(r"[\s\\]", cleaned) or parsed.port == 0):
            return None
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or ""
    kept = sorted(_filtered_query_items(parsed.query))
    query = urlencode(kept, doseq=True) if kept else ""
    return urlunsplit((scheme, netloc, path, query, ""))


def _utf16_slice(text: str, offset: int, length: int) -> str:
    encoded = text.encode("utf-16-le")
    start = max(0, int(offset) * 2)
    end = max(start, start + int(length) * 2)
    return encoded[start:end].decode("utf-16-le", errors="ignore")


def _extract_entity_urls(message) -> list[str]:
    if message is None:
        return []
    found: list[str] = []
    for text_attr, entities_attr in (("text", "entities"), ("caption", "caption_entities")):
        body = getattr(message, text_attr, None) or ""
        entities = getattr(message, entities_attr, None) or ()
        for entity in entities:
            kind = entity.get("type") if isinstance(entity, dict) else getattr(entity, "type", None)
            if kind == "text_link":
                url = entity.get("url") if isinstance(entity, dict) else getattr(entity, "url", None)
                if isinstance(url, str) and url.strip():
                    found.append(url.strip())
            elif kind == "url" and body:
                offset = entity.get("offset") if isinstance(entity, dict) else getattr(entity, "offset", 0)
                length = entity.get("length") if isinstance(entity, dict) else getattr(entity, "length", 0)
                sliced = _utf16_slice(body, offset, length).strip()
                if sliced:
                    if not sliced.lower().startswith(("http://", "https://")):
                        sliced = "https://" + sliced
                    found.append(sliced)
    return found


def _filter_public_urls(candidates: list[str], *, max_urls: int) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    from services.youtube import parse_youtube_video_id

    urls: list[str] = []
    skipped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw in candidates:
        nav = normalize_navigation_url(raw)
        ok, reason = _is_safe_http_url(nav)
        if not ok:
            skipped.append((nav[:180], reason))
            continue
        host = (urlsplit(nav).hostname or "").lower()
        if _YOUTUBE_HOST.search(host) and parse_youtube_video_id(nav):
            continue
        if _TELEGRAM_HOST.search(host):
            continue
        canon = canonicalize_url(nav)
        if not canon or canon in seen:
            continue
        if len(urls) >= max_urls:
            skipped.append((nav[:180], "over_limit"))
            continue
        seen.add(canon)
        urls.append(nav)
    return tuple(urls), tuple(skipped)


def extract_public_urls(text: str, *, max_urls: int = SEARCH_MAX_DIRECT_URLS) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    raw = [match.group(0) for match in _URL_CANDIDATE.finditer(text or "")]
    return _filter_public_urls(raw, max_urls=max_urls)


def extract_message_links(message, text: str = "", *, max_urls: int = SEARCH_MAX_DIRECT_URLS) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    from services.youtube import _rich_links

    candidates: list[str] = []
    if message is not None:
        candidates.extend(_extract_entity_urls(message))
        candidates.extend(_rich_links(rich_message(message)))
        api_kwargs = getattr(message, "api_kwargs", None) or {}
        candidates.extend(_rich_links(getattr(message, "rich_texts", None) or api_kwargs.get("rich_texts")))
        for attr in ("text", "caption"):
            body = getattr(message, attr, None) or ""
            candidates.extend(m.group(0) for m in _URL_CANDIDATE.finditer(body))
    if text:
        candidates.extend(m.group(0) for m in _URL_CANDIDATE.finditer(text))
    return _filter_public_urls(candidates, max_urls=max_urls)


def is_offline_request(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    body = request_body(text)
    if lookup_declined(body):
        return True
    if _OFFLINE_DIRECT_REQUEST.search(body):
        return True
    return False


def _wants_comments(text: str) -> bool:
    return bool(re.search(
        r"\b(?:comments?|discussion|replies|thread|what\s+(?:are|do)\s+people\s+(?:say|saying|think)|reactions?|community)\b",
        text or "",
        re.IGNORECASE,
    ))


def _url_operation(urls: tuple[str, ...], question: str) -> str:
    stripped = _URL_CANDIDATE.sub("", question or "").strip(" \t\r\n.,!?;:")
    if len(urls) >= 2 and (_COMPARE_CUE.search(stripped) or not stripped):
        return "compare_links"
    if _VERIFY_CUE.search(stripped):
        return "verify_claim"
    if _SUMMARY_CUE.search(stripped):
        return "read_urls"
    if not stripped:
        return "read_urls"
    return "answer_document"


_FOLLOWUP_DETAIL_CUE = re.compile(
    r"\b(?:more\s+details?|elaborate|dig\s+deeper|what\s+actually\s+happened|"
    r"who\s+was\s+involved|why\s+did\s+this\s+happen|what\s+happened\s+after(?:wards)?|"
    r"any\s+updates?|explain\s+(?:the\s+second\s+one|the\s+first\s+one|the\s+second|the\s+first)|"
    r"verify\s+(?:this|that|it)|fact\s*check\s+(?:this|that|it)|other\s+sources?|"
    r"tell\s+me\s+(?:more|everything)\s+about|gimme\s+more|give\s+me\s+more|"
    r"what\s+about\s+this|go\s+deeper|full\s+story|more\s+info|more\s+context|"
    r"latest\s+on\s+this|what'?s\s+the\s+latest|source\s+for\s+this|sources\s+for\s+this|"
    r"aur\s+bata|iske\s+baare\s+mein|is\s+par\s+aur|is\s+pe\s+aur)\b",
    re.IGNORECASE,
)

_LOCAL_EDIT_CUE = re.compile(
    r"\b(?:shorter|summari[sz]e|rewrite|rephrase|translate|table|bullet|list|format|"
    r"explain\s+(?:the\s+)?whole\s+message|what\s+does\s+this\s+mean|meaning|grammar|"
    r"fix\s+this|make\s+it)\b",
    re.IGNORECASE,
)


def _looks_like_followup_detail(question: str) -> bool:
    text = (question or "").strip()
    if not text:
        return False
    # A named subject is a new query even if the user replied to a briefing.
    if re.search(r"\b(?:updates? (?:on|about)|latest on|tell me (?:more|everything) about|"
                 r"more details? (?:on|about))\s+(?!(?:it|this|that|them|the (?:first|second|third))\b)\w", text, re.I):
        return False
    if _LOCAL_EDIT_CUE.search(text) and not re.search(r"\b(?:more\s+details?|latest|updates?|verify|sources?|who\s+was|what\s+actually\s+happened|what\s+happened\s+after|full\s+story|dig\s+deeper|aur\s+bata)\b", text, re.I):
        return False
    if _FOLLOWUP_DETAIL_CUE.search(text):
        return True
    return False


def _research_subject(context):
    from services.search import _PRIVATE

    subject = getattr(context, "subject", "") or ""
    if _PRIVATE.search(subject) or re.search(r"[:/\n]", subject):
        return ""
    return subject


def _build_followup_plan(
    message,
    question: str,
    *,
    research_context=None,
    has_media: bool = False,
):
    from services.research_memory import build_followup_queries, select_sources_for_quote, split_followup_topics
    from services.search import SearchRequest, _PRIVATE

    quote = " ".join(selected_quote(message).split())[:800]

    parent = getattr(message, "reply_to_message", None) or getattr(message, "external_reply", None)
    has_parent = parent is not None
    followup = _looks_like_followup_detail(question)
    if (not followup or has_media or getattr(parent, "has_protected_content", False)
            or _PRIVATE.search(question) or _PRIVATE.search(quote)):
        return None
    # A reply alone is not evidence of a previous public search.
    if not quote and research_context is None:
        return None

    public_subject = _research_subject(research_context)
    subject = quote or public_subject or question
    subject = " ".join((subject or "").split())[:500]
    if not subject:
        return None

    selected_sources = select_sources_for_quote(research_context, quote or subject, limit=4)
    known_urls = tuple(dict.fromkeys(s.url for s in selected_sources if s.url))
    # If the question names an ordinal, prefer that article when the quote did not already narrow it.
    lowered_q = (question or "").lower()
    ordinal_map = {"first": 0, "second": 1, "third": 2, "1st": 0, "2nd": 1, "3rd": 2}
    if quote == "" or len(selected_sources) > 1:
        for word, idx in ordinal_map.items():
            if word in lowered_q and research_context is not None:
                article_sources = [s for s in getattr(research_context, "sources", ()) if s.parent_url]
                if idx < len(article_sources):
                    picked = article_sources[idx]
                    selected_sources = [picked]
                    known_urls = (picked.url,)
                    subject = picked.title or picked.content[:200] or subject
                break

    topics = split_followup_topics(subject, max_topics=3)
    queries = build_followup_queries(subject, max_queries=6)
    # Also add the user's own request when it contains concrete detail.
    cleaned_question = " ".join((question or "").split()).strip()
    if cleaned_question and len(cleaned_question) > 18 and not _FOLLOWUP_DETAIL_CUE.fullmatch(cleaned_question.lower()):
        detail = f"{subject} {cleaned_question}" if not quote and subject != cleaned_question else cleaned_question
        queries = [detail[:220], *queries]
        # dedupe while preserving order
        seen_q = set()
        deduped = []
        for q in queries:
            k = q.lower()
            if k in seen_q:
                continue
            seen_q.add(k)
            deduped.append(q)
        queries = deduped[:6]

    req = SearchRequest(
        query=(cleaned_question or subject)[:500],
        categories="news" if re.search(r"\b(news|killed|attack|strike|protest|election|war|government|court|police)\b", subject, re.I) else "general",
        intent="research_followup",
        entity=topics[0][:120] if topics else subject[:120],
        # Only a previously screened topic may go to an additional public index.
        fallback_query=(public_subject if public_subject == subject and not quote
                        and subject.casefold() in (getattr(research_context, "query", "") or "").casefold()
                        else None),
        optional=False,
        urls=known_urls,
        requires_multiple=len(topics) > 1 or len(known_urls) > 1,
        followup_subject=subject,
        followup_queries=tuple(queries[:6]),
        known_source_urls=known_urls,
        selected_quote=quote,
    )
    return RequestPlan(
        operation="research",
        question=question,
        urls=known_urls,
        subject=subject[:200],
        has_media=has_media,
        is_reply_target=bool(has_parent),
        search_request=req,
    )


def plan_request(
    message,
    request_text: str,
    *,
    bot_username: str | None = None,
    prior_messages=None,
    allow_optional: bool = False,
    has_media: bool = False,
    max_urls: int = SEARCH_MAX_DIRECT_URLS,
    research_context=None,
    decision=None,
) -> RequestPlan:
    """Single shared planner for chat and Guest Mode before any network activity."""
    from services.crawler import wants_fixture
    from services.search import SearchRequest, build_search_request, semantic_request, specific_lookup

    raw = request_text or ""
    # Keep the original message for Telegram's UTF-16 link offsets.
    cleaned = latest_request_text(raw, bot_username)
    question = "" if cleaned == "(The latest message only mentions the bot.)" else cleaned
    # Addressing has already been checked. Keep a leading salutation out of public
    # factual queries without treating it as another group trigger.
    question = re.sub(
        r"^@[a-zA-Z0-9_]{3,32}[,:\s]+(?=(?:what|when|who|where|which|how)\b)",
        "", question, flags=re.I,
    )

    purpose = getattr(decision, "intent", "")
    # Check explicit offline / do-not-open / code-only BEFORE URL extraction or routing.
    if purpose == "offline" or is_offline_request(question):
        # A clear reversal can authorize a new, self-contained lookup. Do not
        # reuse URLs, reply metadata or history from the declined part.
        start = lookup_start(mask_quotes(question))
        if (start and purpose not in {"recall", "offline"} and lookup_declined(question[:start])
                and not is_offline_request(question[start:]) and not _OFFLINE_DIRECT_REQUEST.search(question)
                and not local_task(question) and not has_media and not getattr(message, "has_protected_content", False)):
            request = build_search_request(question[start:])
            if request and not request.urls:
                return RequestPlan(operation="search", question=question, subject=request.subject,
                                   search_request=request, has_media=has_media)
        return RequestPlan(
            operation="conversation",
            question=question,
            offline=True,
            has_media=has_media,
        )

    if (purpose == "recall" or local_task(question) or getattr(message, "has_protected_content", False)
            or re.search(r"(?m)^[ \t]*>|~~~|\x60", question)):
        return RequestPlan(operation="conversation", question=question, has_media=has_media)
    if has_media and purpose in {"lookup", "research"} and getattr(decision, "web", None):
        # Only the typed caption can ground this branch. No parent, prior topic,
        # attachment text or model-supplied link can supply a missing subject.
        req = semantic_request(question, None, decision)
        if not req:
            return RequestPlan(operation="conversation", question=question, has_media=True)
        return RequestPlan(operation="research" if req.requires_multiple else "search", question=question,
                           subject=req.subject, time_range=req.time_range, has_media=True, search_request=req)
    urls, skipped = extract_message_links(message, raw, max_urls=max_urls)
    if not urls and purpose == "illustrate":
        return RequestPlan(operation="conversation", question=question, has_media=has_media)
    if not urls and vocabulary_request(question):
        return RequestPlan(operation="conversation", question=question, has_media=has_media)
    is_reply_target = False
    subject = _research_subject(research_context)
    local = purpose in {"chat", "analyze", "read", "extract", "dialogue", "song"}
    if (question and not urls and not has_media and not getattr(message, "quote", None)
            and purpose not in {"analyze", "read", "extract", "dialogue", "song"}):
        request = specific_lookup(question, prior_messages, subject)
        if request is None:
            request = semantic_request(question, prior_messages, decision)
        if request:
            return RequestPlan(operation="research" if request.requires_multiple else "search",
                               question=question, subject=request.subject, time_range=request.time_range,
                               is_reply_target=bool(subject or purpose == "followup"), search_request=request)
    can_resolve = not (local or urls or has_media or getattr(message, "quote", None))
    if question and can_resolve:
        from services.understanding import contextual_query, football_stat
        from services.search import _latest_prior_request

        anchor = subject or _latest_prior_request(prior_messages)
        if purpose in {"headlines", "retry", "followup"} and not _looks_like_followup_detail(question):
            scoped = prior_messages
            if subject and not scoped:
                scoped = [{"role": "user", "content": subject}]
            request = build_search_request(question, scoped, decision=decision)
            if request:
                return RequestPlan(
                    operation="research" if request.requires_multiple else "search",
                    question=question,
                    subject=request.subject,
                    time_range=request.time_range,
                    is_reply_target=bool(subject or purpose == "followup"),
                    search_request=request,
                )
        resolved = contextual_query(question, anchor)
        if resolved != question or football_stat(question):
            request = build_search_request(resolved)
            if request and not request.urls:
                return RequestPlan(operation="search", question=question, subject=request.subject,
                                   is_reply_target=bool(subject), search_request=request)
    if (question and can_resolve
            and not _looks_like_followup_detail(question)
            and not re.search(r"\b(?:this|that|it|they|their|them|these|those|link|article|sources?)\b", question, re.I)):
        # A native reply often starts a new subject. Don't open citations or
        # reuse a prior entity when the latest request stands on its own.
        standalone = build_search_request(question, prior_messages, decision=decision)
        if standalone and standalone.entity and not standalone.optional:
            return RequestPlan(operation="search", question=question, subject=standalone.entity,
                               search_request=standalone)
    if can_resolve and subject:
        # Use only the stored topic of this exact delivered reply. Its citations
        # aren't user-supplied links to open instead of searching a new question.
        prior_messages = prior_messages or [{"role": "user", "content": subject}]
        if wants_fixture(question):
            req = build_search_request(question, prior_messages)
            if req and req.intent == "sports":
                return RequestPlan(operation="search", question=question, subject=req.entity,
                                   is_reply_target=True, search_request=req)

    if not urls and message is not None and not has_media:
        parent = getattr(message, "reply_to_message", None) or getattr(message, "external_reply", None)
        quote = getattr(message, "quote", None)
        # A selection narrows the target. Never fall through to an unrelated
        # parent link, or treat a previous answer's citations as the request.
        cited_answer = research_context is not None or getattr(getattr(parent, "from_user", None), "is_bot", False)
        explicit_link = re.search(r"\b(?:links?|urls?|articles?|pages?|sites?|posts?|papers?)\b", question, re.I)
        if (not getattr(parent, "has_protected_content", False)
                and (not question or _LINK_REFERENCE_CUE.search(question))
                and (quote or not cited_answer or explicit_link)):
            target = quote or parent
            if target is not None:
                urls, skipped = extract_message_links(target, max_urls=max_urls)
                is_reply_target = bool(urls)

    if urls:
        op = _url_operation(urls, question)
        query_text = question.strip() or f"Summarize {urls[0]}"
        req = SearchRequest(
            query=query_text[:500],
            categories="general",
            intent="url",
            entity="",
            optional=False,
            urls=urls,
            requires_multiple=len(urls) > 1 or op in {"compare_links", "verify_claim"},
        )
        return RequestPlan(
            operation=op,
            question=question,
            urls=urls,
            skipped_urls=skipped,
            subject=urls[0],
            is_reply_target=is_reply_target,
            has_media=has_media,
            include_comments=_wants_comments(question),
            search_request=req,
        )

    if local:
        return RequestPlan(operation="conversation", question=question, has_media=has_media)
    followup_plan = _build_followup_plan(
        message,
        question,
        research_context=research_context,
        has_media=has_media,
    )
    if followup_plan is not None:
        return followup_plan

    # Suppress automatic web search on media-only turns unless user explicitly requests a lookup.
    if has_media and not re.search(
        r"\b(?:search|look\s+up|browse|google|check\s+online|find\s+sources?|research|fact[ -]?check)\b",
        question,
        re.I,
    ):
        return RequestPlan(
            operation="conversation",
            question=question,
            skipped_urls=skipped,
            has_media=True,
        )

    search_req = build_search_request(
        question,
        prior_messages,
        allow_optional=allow_optional and not has_media,
        decision=decision,
    )
    if search_req is None:
        return RequestPlan(
            operation="conversation",
            question=question,
            skipped_urls=skipped,
            has_media=has_media,
        )

    if _VERIFY_CUE.search(question):
        op = "verify_claim"
    elif _COMPARE_CUE.search(question):
        op = "compare_links"
    elif _RESEARCH_CUE.search(question) or getattr(search_req, "requires_multiple", False):
        op = "research"
    else:
        op = "search"

    return RequestPlan(
        operation=op,
        question=question,
        skipped_urls=skipped,
        subject=search_req.entity or search_req.query,
        time_range=search_req.time_range,
        has_media=has_media,
        search_request=search_req,
    )
