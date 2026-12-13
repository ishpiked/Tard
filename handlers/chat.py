import asyncio
import logging
import time
from uuid import uuid4

from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import (
    get_bot_username,
    is_addressed,
    strip_bot_mention,
)
from services.routing import (
    RouteKind,
    route_message,
    safe_link_domain,
    safe_research_label,
)
from services.conversation import (
    conversation_history,
    conversation_lock,
    history_messages,
    record_turn,
)
from services.messaging import RichMessageDraft, send_answer
from services.model import generate_answer, log_generation_error
from services.profile import (
    execute_profile_photo_tool,
    requester_photo_consent,
)
from services.user import user_message

logger = logging.getLogger(__name__)
BARE_MENTION_REPLY = "I’m here. What do you need?"


async def _show_typing(context, chat_id):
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


async def _keep_typing(context, chat_id, answer_started):
    while not answer_started.is_set():
        await _show_typing(context, chat_id)
        try:
            await asyncio.wait_for(answer_started.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


def _observe_background_task(task, stage):
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.warning(
            "Telegram background task failed (stage=%s, reason=%s).",
            stage,
            type(error).__name__,
        )


def _cancel_background_task(task, stage):
    if task is None:
        return
    task.add_done_callback(
        lambda completed: _observe_background_task(completed, stage)
    )
    if not task.done():
        task.cancel()


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.guest_message is not None:
        return
    if not await is_addressed(update, context):
        return

    bot_username = context.bot.username
    mention_request = None
    if update.effective_chat.type in (ChatType.GROUP, ChatType.SUPERGROUP):
        if not bot_username:
            bot_username = await get_bot_username(context)
        mention_request = strip_bot_mention(
            update.message.text,
            bot_username,
        )
    request_text = (
        update.message.text
        if mention_request is None
        else mention_request
    )
    standalone_mention = mention_request == ""

    chat_started = time.perf_counter()
    request_id = uuid4().hex[:12]
    lock = conversation_lock(context, update)
    async with lock:
        context_started = time.perf_counter()
        model_timings = {}
        preview = None
        preview_task = None
        typing_task = None
        answer_started = None
        route = None
        research_panel_active = False
        research_completed = False
        research_state = {
            "background_pending": False,
            "cancelled": False,
        }
        try:
            message_context = await user_message(
                update,
                context,
                request_text,
            )
            history = conversation_history(context, update)
            prior_messages = history_messages(history)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *prior_messages,
                message_context,
            ]
            route = route_message(
                update,
                request_text,
                bot_username,
                request_id=request_id,
            )
            if standalone_mention:
                logger.info(
                    "Bare group mention received "
                    "(request_id=%s, route=%s).",
                    request_id,
                    route.kind.value,
                )
                try:
                    delivered = await send_answer(
                        update.message,
                        BARE_MENTION_REPLY,
                        context.bot,
                        request_id=request_id,
                    )
                except Exception as error:
                    logger.error(
                        "Bare group mention reply failed "
                        "(request_id=%s, reason=%s).",
                        request_id,
                        type(error).__name__,
                    )
                    return
                if delivered:
                    record_turn(history, message_context, BARE_MENTION_REPLY)
                return
            retrieval_timings = {
                "fetch_ms": 0.0,
                "extraction_ms": 0.0,
                "exact_url_read": False,
                "evidence_chars": 0,
                "cache_hit": False,
            }
            logger.info(
                "Conversation context built (duration_ms=%.1f, prior_turns=%s).",
                (time.perf_counter() - context_started) * 1000,
                len(prior_messages) // 2,
            )
            answer_started = asyncio.Event()
            generation_started_at = time.perf_counter()
            message = update.effective_message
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
            if route.kind != RouteKind.CHAT:
                retrieval_started = time.perf_counter()
                research_panel_active = (
                    preview is not None
                    and route.kind in {
                        RouteKind.READ_URL,
                        RouteKind.SEARCH,
                        RouteKind.RESEARCH,
                    }
                )
                if research_panel_active:
                    is_link = route.kind == RouteKind.READ_URL
                    label = (
                        safe_link_domain(route.url or "")
                        if is_link
                        else safe_research_label(
                            update.message.text,
                            context.bot.username,
                        )
                    )
                    await preview.begin_research(label, is_link=is_link)

                async def on_retrieval_event(state, source):
                    nonlocal research_completed
                    if state == "complete":
                        research_state["background_pending"] = False
                        research_completed = research_panel_active
                        if preview is not None:
                            await preview.end_research()
                        return
                    if research_panel_active and preview is not None:
                        await preview.update_research_source(source, state)

                try:
                    web_result = await context.application.bot_data[
                        "web_service"
                    ].retrieve(
                        route,
                        request_id=request_id,
                        on_event=(
                            on_retrieval_event
                            if research_panel_active
                            else None
                        ),
                    )
                    research_state["background_pending"] = getattr(
                        web_result,
                        "background_refresh_pending",
                        False,
                    )
                    messages.append({
                        "role": "evidence",
                        "content": web_result.evidence_message(),
                    })
                    retrieval_timings.update({
                        "fetch_ms": getattr(web_result, "fetch_ms", 0.0),
                        "extraction_ms": getattr(
                            web_result,
                            "extraction_ms",
                            0.0,
                        ),
                        "exact_url_read": getattr(
                            web_result,
                            "exact_url_read",
                            False,
                        ),
                        "cache_hit": getattr(
                            web_result,
                            "cache_hit",
                            False,
                        ),
                        "evidence_chars": len(messages[-1]["content"]),
                    })
                    logger.info(
                        "Web retrieval completed "
                        "(request_id=%s, route=%s, documents=%s, "
                        "fetch_ms=%.1f, extraction_ms=%.1f, "
                        "exact_url_read=%s, cache_hit=%s, evidence_chars=%s, "
                        "duration_ms=%.1f).",
                        request_id,
                        route.kind.value,
                        len(web_result.documents),
                        retrieval_timings["fetch_ms"],
                        retrieval_timings["extraction_ms"],
                        retrieval_timings["exact_url_read"],
                        retrieval_timings["cache_hit"],
                        retrieval_timings["evidence_chars"],
                        (time.perf_counter() - retrieval_started) * 1000,
                    )
                except asyncio.CancelledError:
                    research_state["cancelled"] = True
                    raise
                except Exception as error:
                    logger.warning(
                        "Web retrieval failed "
                        "(request_id=%s, route=%s, reason=%s).",
                        request_id,
                        route.kind.value,
                        type(error).__name__,
                    )
                    messages.append({
                        "role": "evidence",
                        "content": (
                            "Web retrieval failed. No source was read or "
                            "verified. Do not invent citations or present "
                            "current facts as verified."
                        ),
                    })
                finally:
                    if (
                        research_panel_active
                        and preview is not None
                        and not research_state["background_pending"]
                        and not research_state["cancelled"]
                    ):
                        await preview.end_research()
                        research_completed = True

            async def on_text_delta(text):
                if text.strip():
                    answer_started.set()
                if preview is not None:
                    if research_panel_active and text.strip():
                        await preview.set_writing()
                    await preview.add_text(text)

            tool_handler = None
            if requester_photo_consent(update):
                tool_handler = lambda call: execute_profile_photo_tool(
                    call,
                    update,
                    context,
                )
            answer = await generate_answer(
                messages,
                context.application.bot_data["model_client"],
                tool_handler=tool_handler,
                timings=model_timings,
                on_text_delta=on_text_delta,
                request_id=request_id,
            )
            _cancel_background_task(typing_task, "typing")
            _cancel_background_task(preview_task, "answer_preview")
        except asyncio.CancelledError:
            if answer_started is not None:
                answer_started.set()
            _cancel_background_task(typing_task, "typing")
            _cancel_background_task(preview_task, "answer_preview")
            if preview is not None:
                await preview.terminate(
                    "Research cancelled."
                    if research_panel_active and not research_completed
                    else "Answer cancelled."
                )
            raise
        except Exception as error:
            if answer_started is not None:
                answer_started.set()
            _cancel_background_task(typing_task, "typing")
            _cancel_background_task(preview_task, "answer_preview")
            if preview is not None:
                await preview.terminate(
                    "Research unavailable."
                    if research_panel_active and not research_completed
                    else "Answer unavailable."
                )
            log_generation_error(error, request_id)
            await update.message.reply_text("Something went wrong. Try again.")
            return

        if not answer.strip():
            if preview is not None:
                await preview.terminate("No answer was available.")
            await update.message.reply_text("No response received.")
            return

        try:
            delivery_started = time.perf_counter()
            delivered = await send_answer(
                update.message,
                answer,
                context.bot,
                request_id=request_id,
            )
            if not delivered:
                if preview is not None:
                    await preview.terminate("Answer delivery failed.")
                return
            logger.info(
                "Telegram answer delivery (request_id=%s, "
                "duration_ms=%.1f).",
                request_id,
                (time.perf_counter() - delivery_started) * 1000,
            )
            logger.info(
                "Chat request complete (request_id=%s, route=%s, "
                "fetch_ms=%.1f, extraction_ms=%.1f, "
                "exact_url_read=%s, cache_hit=%s, evidence_chars=%s, "
                "model_evidence_chars=%s, model_evidence_tokens_estimate=%s, "
                "model_first_answer_text_ms=%s, "
                "delivery_ms=%.1f, duration_ms=%.1f, "
                "telegram_first_preview_sent_ms=%s, "
                "telegram_first_research_panel_sent_ms=%s).",
                request_id,
                route.kind.value,
                retrieval_timings["fetch_ms"],
                retrieval_timings["extraction_ms"],
                retrieval_timings["exact_url_read"],
                retrieval_timings["cache_hit"],
                retrieval_timings["evidence_chars"],
                model_timings.get("evidence_chars", 0),
                model_timings.get("evidence_tokens_estimate", 0),
                (
                    "%.1f" % model_timings["first_visible_text_ms"]
                    if model_timings.get("first_visible_text_ms") is not None
                    else "unavailable"
                ),
                (time.perf_counter() - delivery_started) * 1000,
                (time.perf_counter() - chat_started) * 1000,
                (
                    "%.1f" % preview.first_preview_sent_ms
                    if preview is not None
                    and preview.first_preview_sent_ms is not None
                    else "unavailable"
                ),
                (
                    "%.1f" % preview.first_panel_sent_ms
                    if preview is not None
                    and preview.first_panel_sent_ms is not None
                    else "unavailable"
                ),
            )
        except Exception as error:
            if preview is not None:
                await preview.terminate("Answer delivery failed.")
            logger.error(
                "Telegram answer delivery failed "
                "(request_id=%s, reason=%s, duration_ms=%.1f).",
                request_id,
                type(error).__name__,
                (time.perf_counter() - delivery_started) * 1000,
            )
            return

        record_turn(history, message_context, answer)
