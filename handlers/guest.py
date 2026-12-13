import logging
import re
import time

from telegram import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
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
)
from services.formatting import format_answer
from services.model import generate_answer, log_generation_error
from services.profile import execute_profile_photo_tool
from services.user import user_message

logger = logging.getLogger(__name__)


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

    text = format_answer(text)
    safe_html = True
    if len(text) > MAX_RICH_MESSAGE_LENGTH:
        logger.warning(
            "Guest rich fallback (reason=message_limit)."
        )
        text = plain_text(text)[:4000]
        safe_html = False
    elif not is_valid_rich_html(text):
        text = recover_rich_blocks(text)
        safe_html = is_valid_rich_html(text)
        if not safe_html:
            logger.warning(
                "Guest rich fallback (reason=local_validation)."
            )
            text = plain_text(text)

    plain_fallback = plain_text(text)[:4000]
    if not plain_fallback:
        plain_fallback = "I could not format a readable response. Please try again."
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
            await context.bot.answer_guest_query(
                guest_query_id,
                result,
                api_kwargs={"result": rich_result},
            )
        else:
            await context.bot.answer_guest_query(guest_query_id, result)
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
            await context.bot.answer_guest_query(guest_query_id, result)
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

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            await user_message(update, context, request_text),
        ]
        answer = await generate_answer(
            messages,
            context.application.bot_data["model_client"],
            tool_handler=lambda call: execute_profile_photo_tool(
                call,
                update,
                context,
            ),
        )
    except Exception as error:
        log_generation_error(error)
        answer = "I could not generate a response. Please try again."

    if not answer.strip():
        answer = "I could not generate a response. Please try again."

    try:
        await answer_guest_query(update, context, answer)
    except Exception as error:
        logger.error(
            "Telegram guest answer delivery failed "
            "(stage=answer_guest_query, reason=%s).",
            type(error).__name__,
        )
