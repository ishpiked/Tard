import logging
import re
from dataclasses import dataclass
from enum import Enum
from datetime import timezone, tzinfo
from urllib.parse import urlsplit

from services.conversation import latest_request_text, reply_context
from services.language import is_english_prose

logger = logging.getLogger(__name__)


class RouteKind(str, Enum):
    CHAT = "CHAT"
    READ_URL = "READ_URL"
    HEADLINES = "HEADLINES"
    SEARCH = "SEARCH"
    RESEARCH = "RESEARCH"
    IMAGE = "IMAGE"


@dataclass(frozen=True)
class Route:
    kind: RouteKind
    query: str = ""
    url: str | None = None
    request_id: str | None = None
    zone: tzinfo = timezone.utc
    local_only: bool = False


_URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_REWRITE_PATTERN = re.compile(
    r"\b(?:rewrite|rephrase|translate|proofread|"
    r"fix (?:the )?grammar|correct (?:the )?spelling|polish)\b",
    re.IGNORECASE,
)
_READ_PATTERN = re.compile(
    r"\b(?:summari[sz]e|read|open|fetch|explain|check|verify|"
    r"what (?:does|is) this (?:link|page|article|paper)|"
    r"what does this say|"
    r"what is this about)\b",
    re.IGNORECASE,
)
_RESEARCH_PATTERN = re.compile(
    r"\b(?:research|investigate|comprehensive|in depth|"
    r"compare (?:the )?evidence|multiple independent sources)\b",
    re.IGNORECASE,
)
_SEARCH_PATTERN = re.compile(
    r"\b(?:search|google (?!(?:is|was|maps|drive|chrome)\b)\w+|browse (?:the )?(?:internet|web)|look up|find (?:information|sources|news|out)|"
    r"fact.?check|verify|check whether|can you confirm|"
    r"is (?:this|that|it) (?:actually )?(?:true|correct|accurate)|"
    r"latest|current|recent|today|tonight|right now|yesterday|last night|"
    r"scorecard|standings|who won|next match|next launch|live updates?|"
    r"newest|most recent|as of now|release date|trending|breaking news|"
    r"news (?:on|about|from|in)|(?:tech|sports|world|local) news|"
    r"who is (?:the )?(?:president|prime minister|ceo|mayor)|"
    r"this week|upcoming|price|prices|schedule|weather|exchange rate|"
    r"opening hours|business hours|cost|costs|stock|score|status|forecast|"
    r"noticias?|actualidad|buscar|busca(?:r)? información|"
    r"últim[oa]s?|precios?|horarios?|hoy|"
    r"nouvelles|actualités|recherche|récent(?:e|es)?|aujourd'hui|"
    r"nachrichten|aktuell|heute|"
    r"notícias|pesquise|preços?|horários?|hoje)\b",
    re.IGNORECASE,
)
_IMAGE_PATTERN = re.compile(
    r"\b(?:find|search for|show me|get me)\b[\s\S]{0,40}"
    r"\b(?:images?|pictures?|photos?)\b"
    r"|\b(?:images?|pictures?|photos?)\b[\s\S]{0,40}"
    r"\b(?:find|search|show)\b",
    re.IGNORECASE,
)
_REFERENCE_PATTERN = re.compile(r"\b(?:this|that|it|they|them)\b", re.I)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_SECRET_PATTERN = re.compile(
    r"\b(?:api[_ -]?key|access[_ -]?token|password|secret|authorization)"
    r"\b\s*[:=]\s*[^\s&]+",
    re.IGNORECASE,
)
_LONG_TOKEN_PATTERN = re.compile(r"\b[A-Za-z0-9_-]{32,}\b")


def _extract_urls(text):
    urls = []
    for match in _URL_PATTERN.finditer(text or ""):
        url = match.group(0).rstrip(".,;:!?)]}")
        if url and url not in urls:
            urls.append(url)
    return urls


_DISCUSSION = re.compile(
    r"\b(?:comments?|commenters?|discussion|replies|thread|what (?:do|did) people say)\b",
    re.I,
)


def wants_discussion(text):
    return bool(_DISCUSSION.search(_URL_PATTERN.sub("", text)))


def route_message(update, text, bot_username=None, request_id=None, previous_thread=None):
    message = update.effective_message or update.guest_message
    active_text = latest_request_text(text, bot_username)
    reply_text = reply_context(message)

    if active_text == "(The latest message only mentions the bot.)":
        route = Route(RouteKind.CHAT, active_text, request_id=request_id)
        _log_route(route)
        return route
    if _URL_PATTERN.fullmatch(active_text):
        route = Route(RouteKind.READ_URL, active_text, _extract_urls(active_text)[0], request_id)
        _log_route(route)
        return route
    if _REWRITE_PATTERN.search(_URL_PATTERN.sub("", active_text)):
        route = Route(RouteKind.CHAT, active_text, request_id=request_id)
        _log_route(route)
        return route
    if _IMAGE_PATTERN.search(active_text):
        route = Route(RouteKind.IMAGE, active_text, request_id=request_id)
        _log_route(route)
        return route

    current_urls = _extract_urls(text)
    reply_urls = _extract_urls(reply_text)
    references_reply = (
        _READ_PATTERN.search(active_text) or wants_discussion(active_text)
        or _REFERENCE_PATTERN.search(active_text)
    )
    url = (current_urls or (reply_urls if references_reply else []) or [None])[0]

    if not url and previous_thread and wants_discussion(active_text):
        url = previous_thread
    if url and (_READ_PATTERN.search(active_text) or wants_discussion(active_text)
                or re.search(r"(?:reddit\.com|redd\.it)/", url, re.I)):
        route = Route(RouteKind.READ_URL, active_text, url, request_id)
        _log_route(route)
        return route
    if _RESEARCH_PATTERN.search(active_text):
        route = Route(RouteKind.RESEARCH, active_text, url, request_id)
        _log_route(route)
        return route
    if re.fullmatch(
        r"(?:(?:what(?:['\u2019]s| is| are)|give me|show me|tell me|any|the|top|"
        r"latest|breaking|world|today(?:['\u2019]s)?)\s+)*(?:news|headlines)"
        r"(?:\s+(?:today|right now|please))?[?!.]*", active_text, re.I,
    ):
        route = Route(RouteKind.HEADLINES, active_text, request_id=request_id)
        _log_route(route)
        return route
    if re.fullmatch(
        r"(?:hi|hey|hello|how are you|what['\u2019]s up|how['\u2019]s it going|good (?:morning|evening))"
        r"(?: today| tonight)?[!?. ]*", active_text, re.I,
    ):
        route = Route(RouteKind.CHAT, active_text, request_id=request_id)
        _log_route(route)
        return route
    if _SEARCH_PATTERN.search(active_text):
        query = active_text
        if (
            reply_text
            and _REFERENCE_PATTERN.search(active_text)
            and not current_urls
        ):
            query = f"{active_text}\n{reply_text[:500]}"
        route = Route(RouteKind.SEARCH, query, url, request_id, local_only=query != active_text)
        _log_route(route)
        return route
    route = Route(RouteKind.CHAT, active_text, request_id=request_id)
    _log_route(route)
    return route


def _log_route(route):
    logger.info(
        "Request route selected (request_id=%s, route=%s, "
        "has_url=%s).",
        route.request_id or "untracked",
        route.kind.value,
        bool(route.url),
    )


def safe_research_label(text, bot_username=None):
    label = latest_request_text(text, bot_username)
    if label == "(The latest message only mentions the bot.)":
        return "public sources"
    label = _URL_PATTERN.sub(" ", label)
    label = _SECRET_PATTERN.sub("", label)
    label = _EMAIL_PATTERN.sub("", label)
    label = re.sub(r"(?<!\w)@\w+", "", label)
    label = _LONG_TOKEN_PATTERN.sub("", label)
    label = re.sub(r"[\r\n\t<>]+", " ", label)
    label = re.sub(r"\s+", " ", label).strip(" .,:;")
    if not label:
        return "public sources"
    if not is_english_prose(label):
        return "Finding relevant sources"
    if len(label) > 64:
        label = label[:64].rsplit(" ", 1)[0].rstrip(" .,:;")
    return label or "public sources"


def safe_link_domain(url):
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return "link"
    host = host.strip(".").lower()
    if host.startswith("www."):
        host = host[4:]
    return host[:64] or "link"
