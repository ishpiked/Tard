import asyncio
import logging
import time

from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import (
    REQUEST_DEADLINE_SECONDS,
    SYSTEM_PROMPT,
    YOUTUBE_SUMMARIES_ENABLED,
)
from services.addressing import is_addressed
from services.formatting import (
    choose_format,
    resolve_revision_target,
)
from services.conversation import (
    conversation_history,
    conversation_lock,
    history_messages,
    record_turn,
    reply_context,
    reply_context_hint,
    should_use_history,
)
from services.messaging import (
    RichMessageDraft,
    format_search_progress,
    send_answer,
)
from services.model import generate_answer, log_generation_error
from services.profile import (
    execute_profile_photo_tool,
    profile_photo_requested,
)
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


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.guest_message is not None:
        return
    if not await is_addressed(update, context):
        return

    chat_started = time.perf_counter()
    loop = asyncio.get_running_loop()
    overall_deadline = loop.time() + REQUEST_DEADLINE_SECONDS
    lock = conversation_lock(context, update)
    async with lock:
        context_started = time.perf_counter()
        model_timings = {}
        try:
            current_request = update.message.text
            reply_details = reply_context(update.message)
            video_request = find_video_request(
                update.message,
                current_request,
                getattr(context.bot, "username", None),
            )
            message_context = await user_message(
                update,
                context,
                current_request,
                reply=reply_details,
            )
            history = conversation_history(context, update)
            prior_messages = (
                history_messages(history)
                if should_use_history(
                    current_request,
                    update.effective_message,
                )
                else []
            )
            previous_answer = next(
                (
                    item["content"]
                    for item in reversed(prior_messages)
                    if (
                        item.get("role") == "assistant"
                        and isinstance(item.get("content"), str)
                    )
                ),
                None,
            )
            reference = resolve_revision_target(
                update.message,
                history,
                current_request,
                selected_quote=reply_details.selected_quote,
                parent_message=reply_details.parent_message,
            )
            plan = choose_format(
                current_request,
                reference=reference,
            )
            video_prompt = None
            video_failed = False
            system_content = SYSTEM_PROMPT
            reply_hint = reply_context_hint(reply_details)
            if reply_hint:
                system_content += "\n\n" + reply_hint
            if plan.model_hint:
                system_content += "\n\n" + plan.model_hint
            messages = [
                {
                    "role": "system",
                    "content": system_content,
                },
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
            search_request = (
                None
                if video_request is not None
                else build_search_request(
                    current_request,
                    prior_messages,
                )
            )
            preview = None
            if (
                update.guest_message is None
                and update.effective_chat.type == ChatType.PRIVATE
                and message.business_connection_id is None
                and video_request is None
            ):
                preview = RichMessageDraft(
                    message,
                    context.bot,
                    generation_started_at,
                    request=current_request,
                    previous_answer=previous_answer,
                    plan=plan,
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
            search_outcome = None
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
                    remaining = max(overall_deadline - loop.time(), 0.01)
                    transcript_outcome = await fetch_transcript(
                        video_request.video_id,
                        video_request.language,
                        timeout_seconds=remaining,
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
                        overall_deadline=overall_deadline,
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
                if (
                    video_request is None
                    and profile_photo_requested(current_request)
                ):
                    tool_handler = lambda call: execute_profile_photo_tool(
                        call,
                        update,
                        context,
                    )
                if (
                    not video_failed
                    and (
                        search_outcome is None
                        or search_outcome.status == "ok"
                    )
                ):
                    answer = await generate_answer(
                        messages,
                        context.application.bot_data["model_client"],
                        tool_handler=tool_handler,
                        timings=model_timings,
                        on_text_delta=on_text_delta,
                        on_text_reset=on_text_reset,
                    )
            finally:
                answer_started.set()
                await typing_task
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
        except Exception as error:
            log_generation_error(error)
            await update.message.reply_text("Something went wrong. Try again.")
            return

        if not answer.strip():
            await update.message.reply_text("No response received.")
            return

        if video_prompt is not None and not video_failed:
            answer = finalize_video_answer(
                answer,
                video_request,
                video_prompt,
            )

        try:
            delivery_started = time.perf_counter()
            await send_answer(
                update.message,
                answer,
                context.bot,
                sources=search_sources(search_outcome),
                request=current_request,
                previous_answer=previous_answer,
                plan=plan,
            )
            logger.info(
                "Telegram answer delivery (build_sha=%s, duration_ms=%.1f).",
                context.application.bot_data.get("build_sha", "unknown"),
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

        record_turn(history, message_context, answer)
