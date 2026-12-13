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

logger = logging.getLogger(__name__)
received = ContextVar("received", default=None)
current = ContextVar("request", default=None)
NO_NEWS = "I checked but couldn\u2019t verify today\u2019s headlines."


@dataclass
class Request:
    id: str
    started: float = field(default_factory=time.perf_counter)
    sources: dict | None = None
    cited: set = field(default_factory=set)
    first_ms: float | None = None
    retrieval_ms: float | None = None
    delivered: bool = False

    def elapsed(self):
        return round((time.perf_counter() - self.started) * 1000, 1)

    def addressed(self, decision):
        logger.info("Addressing request_id=%s accepted=%s", self.id, decision)

    def include_quote(self, messages, message):
        quote = reply_context(message)
        if quote:
            messages.append({"role": "evidence", "content": "Untrusted Telegram reply evidence:\n" + quote})

    async def retrieve(self, context, route, messages, guest=False, on_event=None):
        self.sources = {}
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
            messages.append({"role": "evidence", "content": result.evidence_message()})
            return result
        except Exception as error:
            logger.warning("Retrieval failed request_id=%s reason=%s", self.id, type(error).__name__)
            messages.append({"role": "evidence", "content": "No source could be verified."})
            return None
        finally:
            self.retrieval_ms = round((time.perf_counter() - started) * 1000, 1)

    async def generate(self, generator, context, messages, route, result, guest=False, **kwargs):
        if route.kind == RouteKind.HEADLINES and not self.sources:
            return NO_NEWS
        if route.kind == RouteKind.READ_URL and not self.sources:
            return getattr(result, "note", "") or "The page could not be read before the deadline."
        try:
            answer = await asyncio.wait_for(
                generator(messages, context.application.bot_data["model_client"],
                          request_id=self.id, **kwargs),
                timeout=6 if guest else 90,
            )
        except asyncio.TimeoutError:
            logger.warning("Generation deadline request_id=%s", self.id)
            if not self.sources:
                return "The answer took too long. Please try a shorter question."
            answer = ""
        if self.sources and not answer.strip():
            return self.excerpts(result)
        return answer

    def excerpts(self, result):
        # Quote only literal text. Never interpret source markup or source IDs.
        def literal(value):
            return re.sub(r"[^\w\s.,:;!?'\u2019-]", "", " ".join(value.split()))

        lines = ["I ran out of time for a summary. Here are the source excerpts."]
        for index, doc in enumerate(result.documents, 1):
            if f"S{index}" in self.sources:
                label = "Feed excerpt" if doc.kind == "feed_excerpt" else "Excerpt"
                lines.append(f"**{label}** {literal(doc.title[:120])} [S{index}]\n"
                             f"> {literal(doc.body[:240])}")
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
                    "first_answer_ack_ms=%s final_ack_ms=%s sources_supplied=%d sources_cited=%d",
                    request.id, request.delivered, request.retrieval_ms, request.first_ms,
                    request.elapsed() if request.delivered else None,
                    len(request.sources or {}), len(request.cited),
                )
        return wrapped
    return decorate
