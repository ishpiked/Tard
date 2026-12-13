import asyncio
import logging
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from zoneinfo import ZoneInfo

from services.routing import RouteKind
from services.conversation import reply_context
from services.language import is_english_prose, is_non_english_only_request
from services.privacy import latest_request_text, private_probe_reply

logger = logging.getLogger(__name__)
received = ContextVar("received", default=None)
current = ContextVar("request", default=None)
NO_NEWS = "I checked but couldn\u2019t verify today\u2019s headlines."


@dataclass
class Request:
    id: str
    started: float = field(default_factory=time.perf_counter)
    sources: dict | None = None
    source_labels: dict = field(default_factory=dict)
    source_quotes: dict = field(default_factory=dict)
    cited: set = field(default_factory=set)
    first_ms: float | None = None
    retrieval_ms: float | None = None
    delivered: bool = False
    model_ms: float = 0.0
    delivery_ms: float = 0.0

    def elapsed(self):
        return round((time.perf_counter() - self.started) * 1000, 1)

    def addressed(self, decision, reason=None):
        accepted = bool(decision)
        if reason is None:
            reason = getattr(decision, "reason", "unspecified")
        logger.info(
            "Addressing request_id=%s accepted=%s reason=%s",
            self.id,
            accepted,
            reason,
        )

    def include_quote(self, messages, message):
        quote = reply_context(message)
        if quote:
            messages.append({"role": "evidence", "content": "Untrusted Telegram reply evidence:\n" + quote})

    async def retrieve(self, context, route, messages, guest=False, on_event=None):
        self.sources = {}
        self.source_labels = {}
        self.source_quotes = {}
        started = time.perf_counter()
        try:
            options = {"guest": True} if guest else {"on_event": on_event}
            if route.kind == RouteKind.HEADLINES:
                zone = (getattr(context, "user_data", None) or {}).get("timezone", "UTC")
                route = replace(route, zone=ZoneInfo(zone))
            result = await asyncio.wait_for(
                context.application.bot_data["web_service"].retrieve(
                    route, request_id=self.id, **options
                ), timeout=3 if guest else 10,
            )
            self.sources = {
                f"S{i}": doc.citation_url or doc.url
                for i, doc in enumerate(result.documents, 1)
                if getattr(doc, "body", "").strip()
                and doc.read_status in ("full_text", "partial_text")
            }
            self.source_labels = {
                f"S{i}": (doc.title or doc.source or "Source")
                for i, doc in enumerate(result.documents, 1)
                if f"S{i}" in self.sources
            }
            self.source_quotes = {
                f"S{i}": doc.body
                for i, doc in enumerate(result.documents, 1)
                if f"S{i}" in self.sources
            }
            messages.append({"role": "evidence", "content": result.evidence_message()})
            return result
        except Exception as error:
            logger.warning("Retrieval failed request_id=%s reason=%s", self.id, type(error).__name__)
            messages.append({"role": "evidence", "content": "No source could be verified."})
            return None
        finally:
            self.retrieval_ms = round((time.perf_counter() - started) * 1000, 1)

    async def generate(self, generator, context, messages, route, result, guest=False, **kwargs):
        probe_reply = private_probe_reply(latest_request_text(messages))
        if probe_reply:
            on_text_delta = kwargs.get("on_text_delta")
            if on_text_delta is not None:
                await on_text_delta(probe_reply)
            return probe_reply
        if route.kind == RouteKind.HEADLINES and not self.sources:
            return NO_NEWS
        if route.kind == RouteKind.READ_URL and not self.sources:
            return getattr(result, "note", "") or "The page could not be read before the deadline."
        if (
            route.kind == RouteKind.READ_URL
            and getattr(result, "read_result", "") == "snippet_only"
        ):
            citation = " [S1]" if "S1" in self.sources else ""
            return (
                "I could only read a publisher excerpt, not the full page."
                f"{citation} I can't summarize the full article from that "
                "excerpt. Paste the text or upload the page if you'd like "
                "a full summary."
            )
        lookup = route.kind in {RouteKind.SEARCH, RouteKind.RESEARCH}
        status = getattr(result, "provider_status", "")
        if lookup and not getattr(result, "documents", ()):
            if status == "disabled":
                return (
                    "I couldn't verify relevant pages for this request. "
                    "External discovery is disabled."
                )
            if status in {"rate_limited", "quota_exhausted"}:
                return "Search reached its usage limit and local sources did not verify an answer."
            if status == "private_query":
                return "I kept this lookup local and could not verify a match. Try a standalone public topic."
            return "I couldn't verify a relevant page for this request with the available sources."

        news = route.kind == RouteKind.HEADLINES
        timeout = 6 if guest else 90
        if news:
            timeout = 2.5 if guest else 5
        elif route.kind == RouteKind.SEARCH and not guest:
            timeout = 20
        started = time.perf_counter()
        try:
            answer = await asyncio.wait_for(
                generator(messages, context.application.bot_data["model_client"],
                          request_id=self.id, **kwargs),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("Generation deadline request_id=%s", self.id)
            if not self.sources:
                return "The answer took too long. Please try a shorter question."
            answer = ""
        except Exception:
            if not self.sources:
                raise
            logger.warning("Synthesis unavailable request_id=%s", self.id)
            answer = ""
        finally:
            self.model_ms = round((time.perf_counter() - started) * 1000, 1)
        if answer.strip() and not is_english_prose(answer):
            logger.warning(
                "Non-English answer rejected (request_id=%s).",
                self.id,
            )
            answer = (
                "I can give you the English version."
                if is_non_english_only_request(latest_request_text(messages))
                else "I couldn\u2019t produce an English answer for this request. Please try again."
            )
        if self.sources:
            cited = any(f"[{key}]" in answer for key in self.sources)
            if news and not cited:
                return self.headlines(result)
            if not cited and not re.search(
                r"(?i)could not|couldn.t|cannot|can.t|insufficient|unverified|unable|no relevant", answer
            ):
                answer = self.excerpts(result)
            elif not answer.strip() or re.search(
                r"(?i)(?:no (?:live )?internet access|(?:can't|cannot|don't have|do not have) "
                r"(?:access to |browse |search )?(?:the )?(?:live )?(?:internet|web))", answer
            ):
                answer = self.excerpts(result)
        if lookup and status in {"disabled", "quota_exhausted", "unconfigured",
                                 "unavailable", "rate_limited", "timeout", "no_match"}:
            if "thin" in getattr(result, "note", "") or len(self.sources or {}) < 3:
                answer += "\n\nLocal source coverage is limited."
        return answer

    def headlines(self, result):
        lines = ["**Today's headlines**"]
        for index, doc in enumerate(result.documents, 1):
            if f"S{index}" not in self.sources:
                continue
            title = re.sub(r"[^\w\s.,:;!?'\u2019-]", "", " ".join(doc.title.split()))[:180]
            publisher = re.sub(
                r"[^\w\s.,:;!?'\u2019-]", "", " ".join(doc.source.split())
            )[:100] or "Publisher unavailable"
            published = (
                doc.published_at[:10]
                if re.match(r"^\d{4}-\d{2}-\d{2}", doc.published_at)
                else "date unavailable"
            )
            label = " (feed excerpt)" if doc.kind == "feed_excerpt" else ""
            lines.append(
                f"- **{title}**{label}\n  {publisher}, {published} [S{index}]"
            )
        return "\n".join(lines)

    def excerpts(self, result):
        # Quote only literal text. Never interpret source markup or source IDs.
        def literal(value):
            return re.sub(r"[^\w\s.,:;!?'\u2019-]", "", " ".join(value.split()))

        partial_note = (
            getattr(result, "note", "")
            if getattr(result, "read_result", "") == "partial_page"
            else ""
        )
        lines = [partial_note] if partial_note else [
            "Here are the source excerpts I could verify."
        ]
        for index, doc in enumerate(result.documents, 1):
            if f"S{index}" in self.sources:
                label = {"feed_excerpt": "Feed excerpt", "reddit_post": "Original post",
                         "reddit_comment": "Comment excerpt"}.get(doc.kind, "Excerpt")
                excerpt = (
                    literal(doc.body[:240])
                    if is_english_prose(doc.body[:240])
                    else "An English excerpt was not available."
                )
                lines.append(f"**{label}** {literal(doc.title[:120])} [S{index}]\n"
                             f"> {excerpt}")
        return "\n\n".join(lines)


def traced(make_id):
    def decorate(handler):
        @wraps(handler)
        async def wrapped(update, context):
            request = received.get() or Request(make_id())
            token = current.set(request)
            try:
                return await handler(update, context)
            finally:
                current.reset(token)
                logger.info(
                    "Request ended request_id=%s delivered=%s retrieval_ms=%s "
                    "model_ms=%s telegram_ms=%s first_answer_ack_ms=%s final_ack_ms=%s sources_supplied=%d sources_cited=%d",
                    request.id, request.delivered, request.retrieval_ms,
                    request.model_ms, request.delivery_ms, request.first_ms,
                    request.elapsed() if request.delivered else None,
                    len(request.sources or {}), len(request.cited),
                )
        return wrapped
    return decorate
