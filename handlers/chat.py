import asyncio
import logging
import time

from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
from services.conversation import (
    conversation_version,
    conversation_history,
    conversation_lock,
    history_messages,
    latest_request_text,
    lookup_history,
    record_turn,
    remember_group_message,
    scope_key,
)
from services.images import ImageUnavailable, attach_image, explicit_lookup, pending_image, request_image
from services.messaging import (
    RichMessageDraft,
    format_search_progress,
    send_answer,
)
from services.model import generate_answer, log_generation_error
from services.profile import (
    execute_profile_photo_tool,
    photo_followup,
    profile_photo_requested,
)
from services.search import (
    SearchOutcome,
    build_search_request,
    format_search_evidence,
    resolve_search_citations,
    search_failure_message,
)
from services.user import history_request, user_message

logger = logging.getLogger(__name__)


def _observe_background_task(task):
    if task.cancelled():
        return
    try:
        error = task.exception()
    except asyncio.CancelledError:
        return
    if error is not None:
        logger.warning(
            "Telegram typing task failed (%s).",
            type(error).__name__,
        )


async def _show_typing(context, chat_id):
    started = time.perf_counter()
    try:
        await context.bot.send_chat_action(
            chat_id=chat_id,
            action=ChatAction.TYPING,
        )
    except TelegramError as error:
        logger.debug(
            "Could not show typing indicator (%s).",
            type(error).__name__,
        )
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000
        if elapsed_ms >= 250:
            logger.warning(
                "Telegram chat action was slow or interrupted "
                "(duration_ms=%.1f).",
                elapsed_ms,
            )


async def _keep_typing(context, chat_id, answer_started):
    while not answer_started.is_set():
        await _show_typing(context, chat_id)
        try:
            await asyncio.wait_for(answer_started.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


async def chat(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    *,
    _queued=False,
    _received_at=None,
    _received_monotonic=None,
):
    if _received_at is None:
        _received_at = time.perf_counter()
    if _received_monotonic is None:
        _received_monotonic = time.monotonic()

    if update.guest_message is not None:
        return

    if not _queued:
        if not await is_addressed(update, context):
            remember_group_message(update, context)
            return
        request_queue = context.application.bot_data.get("user_request_queue")
        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        if request_queue is not None and user_id is not None:
            await request_queue.submit(
                user_id,
                lambda: chat(
                    update,
                    context,
                    _queued=True,
                    _received_at=_received_at,
                    _received_monotonic=_received_monotonic,
                ),
            )
            return

    current_text = update.effective_message.text or update.effective_message.caption or ""
    chat_started = _received_at
    lock = conversation_lock(context, update, per_user=True)
    async with lock:
        previous = pending_image(update, context, scope_key(update), current_text)
        if not current_text.strip():
            return
        media = request_image(update.effective_message) or previous
        context_started = time.perf_counter()
        model_timings = {}
        try:
            message_context = await user_message(
                update,
                context,
                current_text,
            )
            if media:
                message_context = await attach_image(message_context, context.bot, media)
            history = conversation_history(context, update)
            history_version = conversation_version(context, update)
            prior_messages = history_messages(history)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *prior_messages,
                message_context,
            ]
            logger.info(
                "Conversation context built (duration_ms=%.1f, prior_turns=%s).",
                (time.perf_counter() - context_started) * 1000,
                len(prior_messages) // 2,
            )
            answer_started = asyncio.Event()
            generation_started_at = time.perf_counter()
            message = update.effective_message
            preview = None
            if (
                update.guest_message is None
                and update.effective_chat.type == ChatType.PRIVATE
                and message.business_connection_id is None
            ):
                preview = RichMessageDraft(
                    message,
                    context.bot,
                    generation_started_at,
                )
            preview_task = (
                asyncio.create_task(preview.run())
                if preview is not None
                else None
            )
            typing_task = asyncio.create_task(
                _keep_typing(
                    context,
                    update.effective_chat.id,
                    answer_started,
                )
            )

            search_client = context.application.bot_data.get(
                "search_client"
            )
            request = latest_request_text(current_text, getattr(context.bot, "username", None))
            intent_text = "" if request == "(The latest message only mentions the bot.)" else request
            photo_needed = not media and (
                profile_photo_requested(intent_text)
                or (update.effective_chat.type == ChatType.PRIVATE
                    and photo_followup(intent_text, prior_messages))
            )
            search_request = None
            if not photo_needed and (not media or explicit_lookup(intent_text)):
                search_request = build_search_request(intent_text, lookup_history(history, update, context))
            search_outcome = None
            if search_client is not None and search_request is not None:
                try:
                    async def on_search_event(event):
                        if preview is not None:
                            status = format_search_progress(event)
                            if status:
                                await preview.set_status(status)

                    search_outcome = await search_client.search(
                        search_request,
                        on_event=on_search_event,
                    )
                except Exception as error:
                    logger.warning(
                        "Search request failed (%s).",
                        type(error).__name__,
                    )
                    search_outcome = SearchOutcome(
                        "http",
                        (),
                        search_request.query,
                    )
                if (
                    search_outcome is not None
                    and search_outcome.status == "ok"
                ):
                    messages.append({
                        "role": "user",
                        "content": format_search_evidence(
                            search_outcome
                        ),
                    })
                elif search_outcome is not None:
                    answer = search_failure_message(search_outcome)

            async def on_text_delta(text):
                if text.strip():
                    answer_started.set()
                if preview is not None:
                    await preview.add_text(text)

            async def on_text_reset():
                nonlocal typing_task
                had_answer_text = answer_started.is_set()
                answer_started.clear()
                if preview is not None:
                    await preview.reset()
                if had_answer_text:
                    if not typing_task.done():
                        typing_task.cancel()
                        try:
                            await asyncio.wait_for(
                                typing_task,
                                timeout=0.05,
                            )
                        except (
                            asyncio.CancelledError,
                            asyncio.TimeoutError,
                        ):
                            pass
                    typing_task = asyncio.create_task(
                        _keep_typing(
                            context,
                            update.effective_chat.id,
                            answer_started,
                        )
                    )

            if search_outcome is not None and search_outcome.status != "ok":
                await on_text_delta(answer)

            try:
                tool_handler = None
                if photo_needed:
                    tool_handler = lambda call: execute_profile_photo_tool(
                        call,
                        update,
                        context,
                    )
                if search_outcome is None or search_outcome.status == "ok":
                    if preview is not None and search_request is not None:
                        await preview.set_status("Writing the answer")
                    answer = await generate_answer(
                        messages,
                        context.application.bot_data["model_client"],
                        tool_handler=tool_handler,
                        timings=model_timings,
                        on_text_delta=on_text_delta,
                        on_text_reset=on_text_reset,
                    )
                if (
                    search_outcome is not None
                    and search_outcome.status == "ok"
                ):
                    answer = resolve_search_citations(
                        answer,
                        search_outcome,
                    )
            finally:
                answer_started.set()
                typing_task.cancel()
                typing_task.add_done_callback(_observe_background_task)
                if preview_task is not None:
                    preview_task.cancel()
                    try:
                        await asyncio.wait_for(preview_task, timeout=0.05)
                    except asyncio.CancelledError:
                        pass
                    except asyncio.TimeoutError:
                        logger.warning(
                            "Telegram rich draft handoff timed out."
                        )
        except ImageUnavailable as error:
            await update.effective_message.reply_text(str(error))
            return
        except Exception as error:
            log_generation_error(error)
            await update.message.reply_text("Something went wrong. Try again.")
            return

        if not answer.strip():
            await update.message.reply_text("No response received.")
            return

        try:
            delivery_started = time.perf_counter()
            await send_answer(
                update.message,
                answer,
                context.bot,
            )
            logger.info(
                "Telegram answer delivery (duration_ms=%.1f).",
                (time.perf_counter() - delivery_started) * 1000,
            )
            logger.info(
                "Chat end-to-end (duration_ms=%.1f, "
                "model_first_answer_text_ms=%s, "
                "telegram_first_preview_sent_ms=%s).",
                (time.perf_counter() - chat_started) * 1000,
                (
                    "%.1f" % model_timings["first_visible_text_ms"]
                    if model_timings.get("first_visible_text_ms") is not None
                    else "unavailable"
                ),
                (
                    "%.1f" % preview.first_preview_sent_ms
                    if preview is not None
                    and preview.first_preview_sent_ms is not None
                    else "unavailable"
                ),
            )
        except Exception as error:
            logger.error(
                "Telegram answer delivery failed (%s, duration_ms=%.1f).",
                type(error).__name__,
                (time.perf_counter() - delivery_started) * 1000,
            )
            return

        if history_version == conversation_version(context, update):
            record_turn(
                history,
                history_request(update, context, current_text),
                answer,
                speaker=getattr(update.effective_user, "id", None),
                at=_received_monotonic,
            )
