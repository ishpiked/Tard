import logging
import time

from telegram import Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
from services.conversation import (
    conversation_history,
    conversation_lock,
    history_messages,
    record_turn,
)
from services.messaging import send_answer
from services.model import generate_answer, log_generation_error
from services.profile import execute_profile_photo_tool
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


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_addressed(update, context):
        return

    chat_started = time.perf_counter()
    lock = conversation_lock(context, update)
    async with lock:
        context_started = time.perf_counter()
        model_timings = {}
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
            logger.info(
                "Conversation context built (duration_ms=%.1f, prior_turns=%s).",
                (time.perf_counter() - context_started) * 1000,
                len(prior_messages) // 2,
            )
            await _show_typing(context, update.effective_chat.id)
            answer = await generate_answer(
                messages,
                context.application.bot_data["model_client"],
                tool_handler=lambda call: execute_profile_photo_tool(
                    call,
                    update,
                    context,
                ),
                timings=model_timings,
            )
        except Exception as error:
            log_generation_error(error)
            await update.message.reply_text("Something went wrong. Try again.")
            return

        if not answer.strip():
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
                "model_first_answer_text_ms=%s).",
                (time.perf_counter() - chat_started) * 1000,
                (
                    "%.1f" % model_timings["first_visible_text_ms"]
                    if model_timings.get("first_visible_text_ms") is not None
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
