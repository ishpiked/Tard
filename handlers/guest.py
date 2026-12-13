import logging
import re

from telegram import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.messaging import (
    MAX_RICH_MESSAGE_LENGTH,
    is_valid_rich_html,
    plain_text,
)
from services.formatting import format_answer
from services.model import generate_answer, log_generation_error
from services.user import user_message

logger = logging.getLogger(__name__)


def guest_request_text(message):
    parts = []
    replied_message = message.reply_to_message
    if replied_message is not None:
        replied_text = (
            getattr(replied_message, "text", None)
            or getattr(replied_message, "caption", None)
        )
        if replied_text:
            parts.append(
                "Message this guest interaction replies to:\n"
                f"{replied_text}\n"
                "The user invoked guest mode as a reply to this message. "
                "Treat its subject as the request and respond to it, unless "
                "the guest message below gives a different request."
            )

    external_reply = getattr(message, "external_reply", None)
    if not parts and external_reply is not None:
        replied_text = (
            getattr(external_reply, "text", None)
            or getattr(external_reply, "caption", None)
        )
        if replied_text:
            parts.append(
                "External message this guest interaction replies to:\n"
                f"{replied_text}\n"
                "Treat its subject as the request and respond to it, unless "
                "the guest message below gives a different request."
            )

    quote = getattr(message, "quote", None)
    quote_text = getattr(quote, "text", None)
    if quote_text and not any(quote_text in part for part in parts):
        parts.append(f"Quoted part of the replied-to message:\n{quote_text}")

    if message.text:
        parts.append(f"Guest message:\n{message.text}")
    return "\n\n".join(parts)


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
    safe_html = is_valid_rich_html(text)
    if not safe_html:
        logger.warning(
            "Guest response was not valid safe rich HTML; sending plain text."
        )
        text = plain_text(text)

    if len(text) > MAX_RICH_MESSAGE_LENGTH:
        logger.warning("Guest response exceeded Telegram's rich message limit.")
        text = plain_text(text)[:4000]
        safe_html = False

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
    except BadRequest:
        logger.warning(
            "Telegram rejected guest rich reply; using plain text."
        )
        result = InlineQueryResultArticle(
            id=str(update.update_id),
            title="Reply",
            input_message_content=InputTextMessageContent(
                message_text=plain_fallback,
            ),
        )
        await context.bot.answer_guest_query(guest_query_id, result)


async def guest_chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    guest_message = update.guest_message
    if guest_message is None or not guest_message.guest_query_id:
        logger.warning("Received guest update without a guest query identifier.")
        return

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
        request_text = guest_request_text(guest_message)

    if not request_text.strip():
        logger.warning("Guest update did not contain usable text.")
        await answer_guest_query(
            update,
            context,
            "I could not read a text message to answer.",
        )
        return

    try:
        answer = await generate_answer([
            {"role": "system", "content": SYSTEM_PROMPT},
            await user_message(update, context, request_text),
        ], context.application.bot_data["model_client"])
    except Exception as error:
        log_generation_error(error)
        answer = "I could not generate a response. Please try again."

    if not answer.strip():
        answer = "I could not generate a response. Please try again."

    try:
        await answer_guest_query(update, context, answer)
    except Exception as error:
        log_generation_error(error)
