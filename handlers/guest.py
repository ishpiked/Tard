import logging
import re
import time
import asyncio

from telegram import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from config.settings import (
    GUEST_STREAM_EDIT_ENABLED,
    SYSTEM_PROMPT,
)
from services.conversation import (
    latest_request_text,
    message_text,
    reply_context,
)
from services.messaging import (
    MAX_RICH_MESSAGE_LENGTH,
    is_valid_rich_html,
    plain_text,
    recover_rich_blocks,
    format_search_progress,
)
from services.formatting import clean_user_text
from services.formatting import format_answer
from services.model import generate_answer, log_generation_error
from services.profile import execute_profile_photo_tool
from services.search import (
    SearchOutcome,
    SearchResult,
    SearchChunk,
    ResearchKind,
    build_research_plan,
    format_search_evidence,
    resolve_search_citations,
    search_failure_message,
)
from services.user import user_message

logger = logging.getLogger(__name__)


def _prepare_guest_answer(text):
    text = format_answer(text)
    safe_html = True
    if len(text) > MAX_RICH_MESSAGE_LENGTH:
        text = plain_text(text)[:4000]
        safe_html = False
    elif not is_valid_rich_html(text):
        text = recover_rich_blocks(text)
        safe_html = is_valid_rich_html(text)
        if not safe_html:
            text = plain_text(text)
    plain_fallback = plain_text(text)[:4000]
    if not plain_fallback:
        plain_fallback = "I could not format a readable response. Please try again."
    return text, plain_fallback, safe_html


def guest_request_text(message, bot_username=None):
    text = (
        getattr(message, "text", None)
        or getattr(message, "caption", None)
        or ""
    )
    if latest_request_text(text, bot_username) != (
        "(The latest message only mentions the bot.)"
    ):
        return text

    quote = getattr(message, "quote", None)
    quote_text = (
        getattr(quote, "text", None)
        or getattr(quote, "rich_texts", None)
    )
    if isinstance(quote_text, (list, tuple)):
        quote_text = "\n".join(
            item if isinstance(item, str) else ""
            for item in quote_text
        )
    if isinstance(quote_text, str) and quote_text:
        return quote_text

    replied = (
        getattr(message, "reply_to_message", None)
        or getattr(message, "external_reply", None)
    )
    if replied is not None:
        return message_text(replied)
    return reply_context(message)


async def answer_guest_query(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text,
    plain=False,
):
    guest_message = update.guest_message
    guest_query_id = (
        guest_message.guest_query_id
        if guest_message is not None
        else None
    )
    if not guest_query_id:
        logger.warning("Guest message did not include a guest query identifier.")
        return

    if plain:
        text = clean_user_text(text)[:4000] or "Thinking…"
        safe_html = False
        plain_fallback = text
    else:
        text, plain_fallback, safe_html = _prepare_guest_answer(text)
    result = InlineQueryResultArticle(
        id=str(update.update_id),
        title="Reply",
        input_message_content=InputTextMessageContent(
            message_text=plain_fallback,
        ),
    )
    delivery_started = time.perf_counter()
    delivery_succeeded = False
    try:
        if safe_html:
            rich_result = result.to_dict()
            rich_result["input_message_content"] = {
                "rich_message": {"html": text},
            }
            sent = await context.bot.answer_guest_query(
                guest_query_id,
                result,
                api_kwargs={"result": rich_result},
            )
        else:
            sent = await context.bot.answer_guest_query(
                guest_query_id,
                result,
            )
        delivery_succeeded = True
    except BadRequest as error:
        if not safe_html:
            logger.error(
                "Guest answer delivery failed "
                "(stage=plain_answer, reason=%s).",
                type(error).__name__,
            )
            raise
        logger.warning(
            "Guest rich fallback "
            "(stage=rich_answer, reason=telegram_rejected)."
        )
        result = InlineQueryResultArticle(
            id=str(update.update_id),
            title="Reply",
            input_message_content=InputTextMessageContent(
                message_text=plain_fallback,
            ),
        )
        try:
            sent = await context.bot.answer_guest_query(
                guest_query_id,
                result,
            )
        except TelegramError as error:
            logger.error(
                "Guest answer delivery failed "
                "(stage=plain_fallback, reason=%s).",
                type(error).__name__,
            )
            raise
        delivery_succeeded = True
    finally:
        logger.info(
            "Telegram guest delivery (duration_ms=%.1f, success=%s).",
            (time.perf_counter() - delivery_started) * 1000,
            delivery_succeeded,
        )
    return sent


class GuestEditStream:
    UPDATE_INTERVAL_SECONDS = 0.35

    def __init__(self, bot, inline_message_id):
        self.bot = bot
        self.inline_message_id = inline_message_id
        self._text = ""
        self._status = ""
        self._changed = asyncio.Event()
        self._finished = False
        self._final_answer = ""
        self._disabled = False
        self._preview_failed = False

    async def set_status(self, status):
        status = status.strip()
        if status and status != self._status:
            self._status = status
            self._changed.set()

    async def add_text(self, text):
        if text:
            self._text += text
            self._status = ""
            self._changed.set()

    async def reset(self):
        self._text = ""
        self._status = ""
        self._changed.set()

    async def finish(self, answer):
        self._final_answer = answer
        self._finished = True
        self._changed.set()

    async def run(self):
        while not self._disabled:
            await self._changed.wait()
            self._changed.clear()
            await asyncio.sleep(self.UPDATE_INTERVAL_SECONDS)
            if self._finished:
                await self._edit_final()
                return
            if self._preview_failed:
                continue
            if self._text:
                await self._edit_plain(self._text)
            elif self._status:
                await self._edit_plain(self._status)

    async def _edit_plain(self, text):
        try:
            await self.bot.edit_message_text(
                text=clean_user_text(text).strip(),
                inline_message_id=self.inline_message_id,
            )
        except TelegramError as error:
            logger.warning(
                "Guest inline edit stopped (reason=%s).",
                type(error).__name__,
            )
            self._preview_failed = True

    async def _edit_final(self):
        html, plain, safe_html = _prepare_guest_answer(
            self._final_answer
        )
        try:
            if safe_html:
                await self.bot.edit_message_text(
                    text=plain,
                    inline_message_id=self.inline_message_id,
                    api_kwargs={"rich_message": {"html": html}},
                )
            else:
                await self.bot.edit_message_text(
                    text=plain,
                    inline_message_id=self.inline_message_id,
                )
        except BadRequest:
            try:
                await self.bot.edit_message_text(
                    text=plain,
                    inline_message_id=self.inline_message_id,
                )
            except TelegramError as error:
                logger.warning(
                    "Guest inline plain final edit failed "
                    "(reason=%s).",
                    type(error).__name__,
                )
        except TelegramError as error:
            logger.warning(
                "Guest inline final edit failed (reason=%s).",
                type(error).__name__,
            )


async def guest_chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    guest_message = update.guest_message
    if guest_message is None or not guest_message.guest_query_id:
        logger.warning("Received guest update without a guest query identifier.")
        return

    logger.info("Guest query received (stage=handler).")

    if (
        guest_message.text
        and re.match(
            r"^/start(?:@[A-Za-z0-9_]+)?(?:\s|$)",
            guest_message.text,
        )
    ):
        request_text = (
            "Write only a brief, casual greeting. Do not mention commands, "
            "handlers, features, or how the bot works."
        )
    else:
        request_text = guest_request_text(
            guest_message,
            getattr(context.bot, "username", None),
        )

    if not request_text.strip() and not reply_context(guest_message):
        logger.warning("Guest update did not contain usable text.")
        await answer_guest_query(
            update,
            context,
            "I could not read a text message to answer.",
        )
        return

    search_client = context.application.bot_data.get("search_client")
    reader_client = context.application.bot_data.get("reader_client")
    research_plan = build_research_plan(request_text)
    search_request = research_plan.search_request
    search_outcome = None
    edit_stream = None
    edit_task = None
    sent_guest = None
    guest_edit_attempted = GUEST_STREAM_EDIT_ENABLED

    if research_plan.kind is ResearchKind.CLARIFY:
        search_outcome = SearchOutcome(
            "clarify",
            (),
            research_plan.clarification or "",
        )

    if (
        research_plan.kind is ResearchKind.READ_URL
        and reader_client is None
    ):
        search_outcome = SearchOutcome(
            "reader_disabled",
            (),
            research_plan.url or "",
        )

    if GUEST_STREAM_EDIT_ENABLED:
        try:
            sent_guest = await answer_guest_query(
                update,
                context,
                "Thinking…",
                plain=True,
            )
        except Exception as error:
            logger.warning(
                "Guest thinking reply failed (reason=%s).",
                type(error).__name__,
            )
        inline_message_id = getattr(
            sent_guest,
            "inline_message_id",
            None,
        )
        if inline_message_id:
            edit_stream = GuestEditStream(
                context.bot,
                inline_message_id,
            )
            edit_task = asyncio.create_task(edit_stream.run())

    if (
        reader_client is not None
        and research_plan.kind is ResearchKind.READ_URL
    ):
        try:
            reader_outcome = await reader_client.read(
                research_plan.url
            )
            if (
                reader_outcome.status == "ok"
                and reader_outcome.result is not None
            ):
                result = reader_outcome.result
                search_outcome = SearchOutcome(
                    "ok",
                    (
                        SearchResult(
                            title=result.title,
                            url=result.url,
                            content=result.content,
                            chunks=(SearchChunk(result.content),),
                            kind=result.evidence_kind,
                            publisher=result.publisher,
                            retrieved_at=result.retrieved_at,
                            published_at=result.published_at,
                        ),
                    ),
                    result.url,
                )
            else:
                search_outcome = SearchOutcome(
                    reader_outcome.status,
                    (),
                    research_plan.url or "",
                )
        except Exception as error:
            logger.warning(
                "Guest reader request failed (%s).",
                type(error).__name__,
            )
            search_outcome = SearchOutcome(
                "unavailable",
                (),
                research_plan.url or "",
            )
    elif search_client is not None and search_request is not None:
        try:
            async def on_search_event(event):
                if edit_stream is not None:
                    await edit_stream.set_status(
                        format_search_progress(event)
                    )

            search_outcome = await search_client.search(
                search_request,
                on_event=on_search_event,
            )
        except Exception as error:
            logger.warning(
                "Guest search request failed (%s).",
                type(error).__name__,
            )
            search_outcome = SearchOutcome(
                "http",
                (),
                search_request.query,
            )

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            await user_message(update, context, request_text),
        ]
        if search_outcome is not None:
            if search_outcome.status == "ok":
                messages.append({
                    "role": "user",
                    "content": format_search_evidence(search_outcome),
                })
            else:
                answer = search_failure_message(search_outcome)

        if search_outcome is None or search_outcome.status == "ok":
            if edit_stream is not None:
                await edit_stream.set_status("Writing the answer")

            async def on_text_delta(text):
                if edit_stream is not None:
                    await edit_stream.add_text(text)

            async def on_text_reset():
                if edit_stream is not None:
                    await edit_stream.reset()

            answer = await generate_answer(
                messages,
                context.application.bot_data["model_client"],
                tool_handler=lambda call: execute_profile_photo_tool(
                    call,
                    update,
                    context,
                ),
                on_text_delta=on_text_delta,
                on_text_reset=on_text_reset,
            )
        if search_outcome is not None and search_outcome.status == "ok":
            answer = resolve_search_citations(answer, search_outcome)
    except Exception as error:
        log_generation_error(error)
        answer = "I could not generate a response. Please try again."

    if not answer.strip():
        answer = "I could not generate a response. Please try again."

    try:
        if edit_stream is not None:
            await edit_stream.finish(answer)
            await edit_task
        elif not guest_edit_attempted:
            await answer_guest_query(update, context, answer)
    except Exception as error:
        logger.error(
            "Telegram guest answer delivery failed "
            "(stage=answer_guest_query, reason=%s).",
            type(error).__name__,
        )
