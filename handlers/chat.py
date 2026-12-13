import asyncio
import logging
import time

from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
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

    chat_started = time.perf_counter()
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
                update.message.text,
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
                update.message.text,
                context.bot.username,
            )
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
                    logger.info(
                        "Web retrieval completed "
                        "(route=%s, documents=%s, duration_ms=%.1f).",
                        route.kind.value,
                        len(web_result.documents),
                        (time.perf_counter() - retrieval_started) * 1000,
                    )
                except asyncio.CancelledError:
                    research_state["cancelled"] = True
                    raise
                except Exception as error:
                    logger.warning(
                        "Web retrieval failed (route=%s, reason=%s).",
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
            log_generation_error(error)
            await update.message.reply_text("Something went wrong. Try again.")
            return

        if not answer.strip():
            if preview is not None:
                await preview.terminate("No answer was available.")
            await update.message.reply_text("No response received.")
            return

        try:
            delivery_started = time.perf_counter()
            await send_answer(update.message, answer, context.bot)
            logger.info(
                "Telegram answer delivery (duration_ms=%.1f).",
                (time.perf_counter() - delivery_started) * 1000,
            )
            logger.info(
                "Chat end-to-end (duration_ms=%.1f, "
                "model_first_answer_text_ms=%s, "
                "telegram_first_preview_sent_ms=%s, "
                "telegram_first_research_panel_sent_ms=%s).",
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
                "Telegram answer delivery failed (%s, duration_ms=%.1f).",
                type(error).__name__,
                (time.perf_counter() - delivery_started) * 1000,
            )
            return

        record_turn(history, message_context, answer)
