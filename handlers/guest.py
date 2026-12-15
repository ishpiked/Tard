import logging
import re
import time
import asyncio
from html import escape

from telegram import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.error import (
    BadRequest,
    NetworkError,
    RetryAfter,
    TelegramError,
    TimedOut,
)
from telegram.ext import ContextTypes

from config.settings import (
    GUEST_STREAM_EDIT_ENABLED,
    SYSTEM_PROMPT,
    YOUTUBE_SUMMARIES_ENABLED,
)
from services.conversation import (
    latest_request_text,
    message_text,
    reply_context,
    reply_context_hint,
)
from services.messaging import (
    MAX_RICH_BLOCKS,
    MAX_RICH_MESSAGE_LENGTH,
    is_valid_rich_html,
    rich_block_count,
)
from services.formatting import (
    choose_format,
    clean_user_text,
    render_answer,
    resolve_revision_target,
)
from services.model import generate_answer, log_generation_error
from services.profile import execute_profile_photo_tool
from services.search import (
    SearchOutcome,
    build_search_request,
    format_search_evidence,
    search_sources,
    search_failure_message,
)
from services.user import user_message
from services.youtube import (
    build_video_prompt,
    fetch_transcript,
    find_video_request,
    finalize_video_answer,
    video_failure_message,
)

logger = logging.getLogger(__name__)

GUEST_STREAM_REQUEST_TIMEOUT_SECONDS = 5.0
GUEST_STREAM_EDIT_TIMEOUTS = {
    "read_timeout": 5.0,
    "write_timeout": 5.0,
    "connect_timeout": 3.0,
    "pool_timeout": 3.0,
}


def _prepare_guest_answer(
    text,
    sources=None,
    intent=None,
    request=None,
    previous_answer=None,
    plan=None,
):
    text = clean_user_text(text)
    rendered = render_answer(
        text,
        sources=sources,
        intent=intent,
        request=request,
        previous_answer=previous_answer,
        plan=plan,
    )
    rich_blocks = []
    for block in rendered.blocks:
        if is_valid_rich_html(block.rich):
            rich_blocks.append(block.rich)
        else:
            rich_blocks.append(
                f"<p>{escape(block.plain)}</p>" if block.plain else ""
            )
    text = "".join(rich_blocks)
    safe_html = (
        rich_block_count(rendered.blocks) <= MAX_RICH_BLOCKS
        and len(text) <= MAX_RICH_MESSAGE_LENGTH
        and is_valid_rich_html(text)
    )
    plain_fallback = rendered.plain
    if not plain_fallback:
        plain_fallback = "I could not format a readable response. Please try again."
    return text if safe_html else plain_fallback, plain_fallback, safe_html


def guest_request_text(message, bot_username=None):
    text = (
        getattr(message, "text", None)
        or getattr(message, "caption", None)
        or ""
    )
    if latest_request_text(text, bot_username) == (
        "(The latest message only mentions the bot.)"
    ):
        return ""
    return text


async def answer_guest_query(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text,
    plain=False,
    sources=None,
    intent=None,
    request=None,
    previous_answer=None,
    request_timeout=None,
    plan=None,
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
        text = clean_user_text(text)[:4000]
        if not text:
            raise ValueError("Guest plain response cannot be empty.")
        safe_html = False
        plain_fallback = text
    else:
        text, plain_fallback, safe_html = _prepare_guest_answer(
            text,
            sources=sources,
            intent=intent,
            request=request,
            previous_answer=previous_answer,
            plan=plan,
        )
    result = InlineQueryResultArticle(
        id=str(update.update_id),
        title="Reply",
        input_message_content=InputTextMessageContent(
            message_text=plain_fallback,
        ),
    )
    delivery_started = time.perf_counter()
    delivery_succeeded = False
    request_timeouts = (
        {
            "read_timeout": request_timeout,
            "write_timeout": request_timeout,
            "connect_timeout": request_timeout,
            "pool_timeout": request_timeout,
        }
        if request_timeout is not None
        else {}
    )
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
                **request_timeouts,
            )
        else:
            sent = await context.bot.answer_guest_query(
                guest_query_id,
                result,
                **request_timeouts,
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
                **request_timeouts,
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
            "Telegram guest delivery (build_sha=%s, duration_ms=%.1f, "
            "success=%s).",
            getattr(
                getattr(context, "application", None),
                "bot_data",
                {},
            ).get("build_sha", "unknown"),
            (time.perf_counter() - delivery_started) * 1000,
            delivery_succeeded,
        )
    return sent


def _has_incomplete_guest_markup(text):
    if len(re.findall(r"(?m)^\s*(```+|~~~+)", text)) % 2:
        return True
    if re.search(r"!?\[[^\]\n]*(?:\]\([^)\n]*)?$", text):
        return True
    if re.search(r"(?i)\bhttps?://[^\s<>()]*$", text):
        return True
    lines = text.splitlines()
    for index in range(len(lines) - 1):
        if "|" not in lines[index]:
            continue
        columns = lines[index].strip().strip("|").split("|")
        separator = lines[index + 1].strip().strip("|").split("|")
        if (
            len(columns) >= 2
            and len(columns) == len(separator)
            and all(
                re.fullmatch(r"\s*:?-{3,}:?\s*", cell)
                for cell in separator
            )
            and all("|" in line for line in lines[index + 2 :])
            and not text.endswith("\n\n")
        ):
            return True
    return False


def _retry_after_seconds(error):
    delay = error.retry_after
    if hasattr(delay, "total_seconds"):
        delay = delay.total_seconds()
    return max(0.0, float(delay))


def _guest_search_status(event):
    if event.state == "searching":
        return "Searching…"
    if event.state == "reviewing":
        domains = tuple(event.domains or ())
        if domains:
            label = " and ".join(domains[:2])
            return f"Reviewing results from {label}."
        return "Reviewing search results."
    if event.state == "retrying":
        return "Trying a broader search…"
    return ""


class GuestEditStream:
    UPDATE_INTERVAL_SECONDS = 0.35
    MAX_PREVIEW_CHARS = 3500

    def __init__(
        self,
        bot,
        inline_message_id=None,
        initial_send=None,
        final_send=None,
        request=None,
        previous_answer=None,
        plan=None,
    ):
        self.bot = bot
        self.inline_message_id = inline_message_id
        self.initial_send = initial_send
        self.final_send = final_send
        self._request = request
        self._plan = plan
        self._text = ""
        self._status = ""
        self._changed = asyncio.Event()
        self._revision = 0
        self._last_preview = ""
        self._finished = False
        self._final_answer = ""
        self._final_sources = None
        self._final_request = request
        self._previous_answer = previous_answer
        self._preview_failed = False
        self._initial_attempted = False
        self._initial_rejected = False
        self._accepted_without_id = False
        self._delivery_unknown = False
        self._retry_after_delay = 0.0
        self.failure_reason = None

    async def set_status(self, status):
        if self._finished or self._text:
            return
        status = clean_user_text(status).replace("\n", " ").strip()
        if status and status != self._status:
            self._status = status
            self._revision += 1
            self._changed.set()

    async def add_text(self, text):
        if self._finished or not text:
            return
        self._text += text
        self._status = ""
        self._revision += 1
        self._changed.set()

    async def reset(self):
        if self._finished:
            return
        self._text = ""
        self._status = ""
        self._revision += 1
        self._changed.set()

    async def finish(
        self,
        answer,
        sources=None,
        request=None,
        previous_answer=None,
        plan=None,
    ):
        if self._finished:
            return
        self._final_answer = answer
        self._final_sources = sources
        self._final_request = request or self._request
        self._previous_answer = previous_answer or self._previous_answer
        self._plan = plan or self._plan
        self._finished = True
        self._revision += 1
        self._changed.set()

    def _preview_text(self):
        if self._text:
            if _has_incomplete_guest_markup(self._text):
                return ""
            rendered = render_answer(
                self._text,
                request=self._request,
                previous_answer=self._previous_answer,
                streaming=True,
                plan=self._plan,
            )
            preview = rendered.plain.strip()
        else:
            preview = self._status
        preview = clean_user_text(preview).strip()
        if not preview:
            return ""
        if len(preview) > self.MAX_PREVIEW_CHARS:
            preview = preview[: self.MAX_PREVIEW_CHARS - 1].rstrip() + "…"
        return preview

    async def run(self):
        while True:
            await self._changed.wait()
            self._changed.clear()
            await asyncio.sleep(self.UPDATE_INTERVAL_SECONDS)
            if self._finished:
                return await self._finalize()
            if self._preview_failed:
                continue
            revision = self._revision
            preview = self._preview_text()
            if not preview or preview == self._last_preview:
                continue
            if self.inline_message_id is None:
                await self._send_initial(preview, revision)
            else:
                await self._edit_preview(preview, revision)

    async def _send_initial(self, text, revision):
        if self.initial_send is None:
            self.failure_reason = "no_initial_sender"
            self._preview_failed = True
            return
        self._initial_attempted = True
        for attempt in range(2):
            try:
                sent = await self.initial_send(
                    text,
                    GUEST_STREAM_REQUEST_TIMEOUT_SECONDS,
                )
            except RetryAfter as error:
                delay = _retry_after_seconds(error)
                if attempt:
                    self._retry_after_delay = delay
                    self._initial_rejected = True
                    self.failure_reason = "initial_send_rate_limited"
                    logger.error(
                        "Guest stream initial send failed "
                        "(reason=retry_after_exhausted)."
                    )
                    return
                await asyncio.sleep(delay)
                if self._finished:
                    self._initial_rejected = True
                    return
                if revision != self._revision:
                    self._changed.set()
                    return
            except BadRequest as error:
                self._initial_rejected = True
                self._preview_failed = True
                self.failure_reason = "initial_send_rejected"
                logger.warning(
                    "Guest stream initial send rejected (reason=%s).",
                    type(error).__name__,
                )
                return
            except (
                TimedOut,
                NetworkError,
                asyncio.TimeoutError,
                TimeoutError,
            ) as error:
                self._delivery_unknown = True
                self._preview_failed = True
                self.failure_reason = "initial_send_unknown"
                logger.error(
                    "Guest stream initial send outcome unknown (reason=%s).",
                    type(error).__name__,
                )
                return
            except TelegramError as error:
                self._delivery_unknown = True
                self._preview_failed = True
                self.failure_reason = "initial_send_unknown"
                logger.error(
                    "Guest stream initial send failed ambiguously "
                    "(reason=%s).",
                    type(error).__name__,
                )
                return
            else:
                message_id = (
                    sent.get("inline_message_id")
                    if isinstance(sent, dict)
                    else getattr(sent, "inline_message_id", None)
                )
                if not message_id:
                    self._accepted_without_id = True
                    self._preview_failed = True
                    self.failure_reason = "initial_send_missing_inline_id"
                    logger.error(
                        "Guest stream initial send accepted without "
                        "a usable inline message ID."
                    )
                    return
                self.inline_message_id = message_id
                self._last_preview = text
                return

    async def _call_edit(self, text, rich_html=None):
        kwargs = dict(GUEST_STREAM_EDIT_TIMEOUTS)
        if rich_html is not None:
            kwargs["api_kwargs"] = {"rich_message": {"html": rich_html}}
        return await self.bot.edit_message_text(
            text=text,
            inline_message_id=self.inline_message_id,
            **kwargs,
        )

    async def _edit_preview(self, text, revision):
        try:
            result = await self._call_edit(text)
        except RetryAfter as error:
            delay = _retry_after_seconds(error)
            await asyncio.sleep(delay)
            if self._finished or revision != self._revision:
                return
            try:
                result = await self._call_edit(text)
            except RetryAfter as retry_error:
                self._retry_after_delay = _retry_after_seconds(retry_error)
                self._preview_failed = True
                self.failure_reason = "preview_rate_limited"
                logger.warning(
                    "Guest inline preview edit stopped "
                    "(reason=retry_after_exhausted)."
                )
                return
            except BadRequest as retry_error:
                self._preview_failed = True
                self.failure_reason = "preview_edit_rejected"
                logger.warning(
                    "Guest inline preview edit rejected (reason=%s).",
                    type(retry_error).__name__,
                )
                return
            except (
                TimedOut,
                NetworkError,
                asyncio.TimeoutError,
                TimeoutError,
            ) as retry_error:
                self._preview_failed = True
                self.failure_reason = "preview_edit_unknown"
                logger.warning(
                    "Guest inline preview edit outcome unknown "
                    "(reason=%s).",
                    type(retry_error).__name__,
                )
                return
            except TelegramError as retry_error:
                self._preview_failed = True
                self.failure_reason = "preview_edit_failed"
                logger.warning(
                    "Guest inline preview edit stopped (reason=%s).",
                    type(retry_error).__name__,
                )
                return
        except BadRequest as error:
            self._preview_failed = True
            self.failure_reason = "preview_edit_rejected"
            logger.warning(
                "Guest inline preview edit rejected (reason=%s).",
                type(error).__name__,
            )
            return
        except (
            TimedOut,
            NetworkError,
            asyncio.TimeoutError,
            TimeoutError,
        ) as error:
            self._preview_failed = True
            self.failure_reason = "preview_edit_unknown"
            logger.warning(
                "Guest inline preview edit outcome unknown (reason=%s).",
                type(error).__name__,
            )
            return
        except TelegramError as error:
            self._preview_failed = True
            self.failure_reason = "preview_edit_failed"
            logger.warning(
                "Guest inline preview edit stopped (reason=%s).",
                type(error).__name__,
            )
            return
        if result is False:
            self._preview_failed = True
            self.failure_reason = "preview_edit_rejected"
            logger.warning("Guest inline preview edit returned false.")
            return
        self._last_preview = text

    async def _edit_with_retry(self, text, rich_html=None):
        if self._retry_after_delay:
            await asyncio.sleep(self._retry_after_delay)
            self._retry_after_delay = 0.0
        try:
            return await self._call_edit(text, rich_html=rich_html)
        except RetryAfter as error:
            await asyncio.sleep(_retry_after_seconds(error))
            return await self._call_edit(text, rich_html=rich_html)

    async def _edit_plain(self, text):
        await self._edit_preview(clean_user_text(text).strip(), self._revision)

    async def _edit_final(self):
        if self.inline_message_id is None:
            self.failure_reason = "missing_inline_id"
            logger.error("Guest inline final edit has no usable message ID.")
            return False
        html, plain, safe_html = _prepare_guest_answer(
            self._final_answer,
            sources=self._final_sources,
            request=self._final_request,
            previous_answer=self._previous_answer,
            plan=self._plan,
        )
        try:
            if safe_html:
                try:
                    result = await self._edit_with_retry(plain, rich_html=html)
                except BadRequest as error:
                    logger.warning(
                        "Guest rich final edit rejected; retrying plain text "
                        "(reason=%s).",
                        type(error).__name__,
                    )
                    result = await self._edit_with_retry(plain)
            else:
                result = await self._edit_with_retry(plain)
        except BadRequest as error:
            self.failure_reason = "final_edit_rejected"
            logger.error(
                "Guest inline final edit rejected (reason=%s).",
                type(error).__name__,
            )
            return False
        except (
            TimedOut,
            NetworkError,
            asyncio.TimeoutError,
            TimeoutError,
        ) as error:
            self.failure_reason = "final_edit_unknown"
            logger.error(
                "Guest inline final edit outcome unknown (reason=%s).",
                type(error).__name__,
            )
            return False
        except TelegramError as error:
            self.failure_reason = "final_edit_failed"
            logger.error(
                "Guest inline final edit failed (reason=%s).",
                type(error).__name__,
            )
            return False
        if result is False:
            self.failure_reason = "final_edit_rejected"
            logger.error("Guest inline final edit returned false.")
            return False
        logger.info(
            "Guest inline final edit delivered (mode=%s).",
            "rich" if safe_html else "text",
        )
        return True

    async def _send_final_only(self):
        if self.final_send is None:
            self.failure_reason = "no_final_sender"
            logger.error("Guest final-only delivery has no sender.")
            return False
        if self._retry_after_delay:
            await asyncio.sleep(self._retry_after_delay)
            self._retry_after_delay = 0.0
        for attempt in range(2):
            try:
                sent = await self.final_send(
                    self._final_answer,
                    self._final_sources,
                    self._final_request,
                    self._previous_answer,
                    GUEST_STREAM_REQUEST_TIMEOUT_SECONDS,
                )
            except RetryAfter as error:
                if attempt:
                    self.failure_reason = "final_send_rate_limited"
                    logger.error(
                        "Guest final-only delivery failed "
                        "(reason=retry_after_exhausted)."
                    )
                    return False
                await asyncio.sleep(_retry_after_seconds(error))
            except BadRequest as error:
                self.failure_reason = "final_send_rejected"
                logger.error(
                    "Guest final-only delivery rejected (reason=%s).",
                    type(error).__name__,
                )
                return False
            except (
                TimedOut,
                NetworkError,
                asyncio.TimeoutError,
                TimeoutError,
            ) as error:
                self.failure_reason = "final_send_unknown"
                logger.error(
                    "Guest final-only delivery outcome unknown (reason=%s).",
                    type(error).__name__,
                )
                return False
            except TelegramError as error:
                self.failure_reason = "final_send_failed"
                logger.error(
                    "Guest final-only delivery failed (reason=%s).",
                    type(error).__name__,
                )
                return False
            else:
                if sent is None:
                    self.failure_reason = "final_send_no_response"
                    logger.error(
                        "Guest final-only delivery returned no response."
                    )
                    return False
                logger.info("Guest final-only answer delivered.")
                return True
        return False

    async def _finalize(self):
        if self.inline_message_id is not None:
            return await self._edit_final()
        if self._delivery_unknown or self._accepted_without_id:
            logger.error(
                "Guest stream final delivery not retried "
                "(reason=%s).",
                self.failure_reason,
            )
            return False
        if self._initial_attempted and not self._initial_rejected:
            logger.error(
                "Guest stream final delivery not retried "
                "(reason=%s).",
                self.failure_reason or "no_confirmed_initial_result",
            )
            return False
        return await self._send_final_only()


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
    reply_details = reply_context(guest_message)
    video_request = find_video_request(
        guest_message,
        request_text,
        getattr(context.bot, "username", None),
    )

    if not request_text.strip() and not reply_details:
        logger.warning("Guest update did not contain usable text.")
        await answer_guest_query(
            update,
            context,
            "I could not read a text message to answer.",
        )
        return

    reply_target = (
        guest_message.reply_to_message
        or getattr(guest_message, "external_reply", None)
    )
    reply_sender = (
        getattr(reply_target, "from_user", None)
        or getattr(reply_target, "sender_user", None)
    )
    previous_answer = (
        message_text(reply_target)
        if reply_target is not None
        and getattr(reply_sender, "is_bot", False)
        else None
    )
    reference = resolve_revision_target(
        guest_message,
        None,
        request_text,
        selected_quote=reply_details.selected_quote,
        parent_message=reply_details.parent_message,
    )
    plan_request = request_text
    if not plan_request.strip() and reply_details:
        plan_request = (
            reply_details.selected_quote
            or reply_details.parent_message
        )
    plan = choose_format(plan_request, reference=reference)
    search_client = context.application.bot_data.get("search_client")
    search_request = (
        None
        if video_request is not None
        else build_search_request(request_text)
    )
    search_outcome = None
    video_prompt = None
    video_failed = False
    edit_stream = None
    edit_task = None

    if GUEST_STREAM_EDIT_ENABLED and video_request is None:
        async def send_preview(text, timeout):
            return await answer_guest_query(
                update,
                context,
                text,
                plain=True,
                request=request_text,
                previous_answer=previous_answer,
                request_timeout=timeout,
            )

        async def send_final(
            final_answer,
            sources,
            request,
            previous,
            timeout,
        ):
            return await answer_guest_query(
                update,
                context,
                final_answer,
                sources=sources,
                request=request,
                previous_answer=previous,
                request_timeout=timeout,
                plan=plan,
            )

        edit_stream = GuestEditStream(
            context.bot,
            initial_send=send_preview,
            final_send=send_final,
            request=request_text,
            previous_answer=previous_answer,
            plan=plan,
        )
        edit_task = asyncio.create_task(edit_stream.run())

    if search_client is not None and search_request is not None:
        try:
            async def on_search_event(event):
                if edit_stream is not None:
                    await edit_stream.set_status(
                        _guest_search_status(event)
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
        system_content = SYSTEM_PROMPT
        reply_hint = reply_context_hint(
            reply_details,
            implicit_request=not request_text.strip() and bool(reply_details),
        )
        if reply_hint:
            system_content += "\n\n" + reply_hint
        if plan.model_hint:
            system_content += "\n\n" + plan.model_hint
        messages = [
            {
                "role": "system",
                "content": system_content,
            },
            await user_message(
                update,
                context,
                request_text,
                reply=reply_details,
            ),
        ]
        if video_request is not None:
            if not YOUTUBE_SUMMARIES_ENABLED:
                answer = video_failure_message("disabled")
                video_failed = True
            elif (
                video_request.status != "ok"
                or video_request.video_id is None
            ):
                answer = video_failure_message(video_request.status)
                video_failed = True
            else:
                transcript_outcome = await fetch_transcript(
                    video_request.video_id,
                    video_request.language,
                )
                if (
                    transcript_outcome.status == "ok"
                    and transcript_outcome.transcript is not None
                ):
                    video_prompt = build_video_prompt(
                        video_request,
                        transcript_outcome.transcript,
                    )
                    if video_prompt is None:
                        answer = video_failure_message("no_captions")
                        video_failed = True
                    else:
                        messages[0]["content"] += (
                            "\n\n" + video_prompt.system_hint
                        )
                        messages.append({
                            "role": "user",
                            "content": video_prompt.content,
                        })
                else:
                    answer = video_failure_message(
                        transcript_outcome.status
                    )
                    video_failed = True
        if search_outcome is not None:
            if search_outcome.status == "ok":
                messages.append({
                    "role": "user",
                    "content": format_search_evidence(search_outcome),
                })
            else:
                answer = search_failure_message(search_outcome)

        if (
            not video_failed
            and (
                search_outcome is None
                or search_outcome.status == "ok"
            )
        ):
            async def on_text_delta(text):
                if edit_stream is not None:
                    await edit_stream.add_text(text)

            async def on_text_reset():
                if edit_stream is not None:
                    await edit_stream.reset()

            answer = await generate_answer(
                messages,
                context.application.bot_data["model_client"],
                tool_handler=(
                    None
                    if video_request is not None
                    else lambda call: execute_profile_photo_tool(
                        call,
                        update,
                        context,
                    )
                ),
                on_text_delta=on_text_delta,
                on_text_reset=on_text_reset,
            )
    except Exception as error:
        log_generation_error(error)
        answer = "I could not generate a response. Please try again."

    if video_prompt is not None and not video_failed:
        answer = finalize_video_answer(
            answer,
            video_request,
            video_prompt,
        )

    if not isinstance(answer, str) or not answer.strip():
        answer = "I could not generate a response. Please try again."

    try:
        if edit_stream is not None:
            await edit_stream.finish(
                answer,
                sources=search_sources(search_outcome),
                request=request_text,
                previous_answer=previous_answer,
                plan=plan,
            )
            delivered = await edit_task
            if not delivered:
                logger.error(
                    "Guest stream final delivery was not confirmed "
                    "(reason=%s).",
                    edit_stream.failure_reason or "unknown",
                )
        else:
            await answer_guest_query(
                update,
                context,
                answer,
                sources=search_sources(search_outcome),
                request=request_text,
                previous_answer=previous_answer,
                plan=plan,
            )
    except Exception as error:
        logger.error(
            "Telegram guest answer delivery failed "
            "(stage=answer_guest_query, reason=%s).",
            type(error).__name__,
        )
