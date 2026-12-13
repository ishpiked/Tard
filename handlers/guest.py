import logging
import re
import time
from uuid import uuid4

from telegram import (
    InlineQueryResultArticle,
    InputTextMessageContent,
    Update,
)
from telegram.error import BadRequest, TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import get_bot_username, strip_bot_mention
from services.conversation import reply_context
from services.messaging import (
    MAX_RICH_MESSAGE_LENGTH,
    is_valid_rich_html,
    plain_text,
    render_answer,
    acknowledge,
    _sanitized_telegram_error,
)
from services.request import current, traced
from services.model import generate_answer, log_generation_error
from services.routing import RouteKind, route_message
from services.user import user_message

logger = logging.getLogger(__name__)


def guest_request_text(message):
    return (
        getattr(message, "text", None)
        or getattr(message, "caption", None)
        or ""
    )


async def answer_guest_query(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text,
    rich=True,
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

    if rich:
        text = render_answer(text)
        safe_html = len(text) <= MAX_RICH_MESSAGE_LENGTH and is_valid_rich_html(text)
        if not safe_html:
            logger.warning("Guest rich fallback (reason=local_format_or_size).")
    else:
        text = str(text).strip()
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
    delivery_started = time.perf_counter()
    delivery_succeeded = False
    request = current.get()
    logger.info("Guest send request_id=%s elapsed_ms=%s",
                request.id if request else "untracked", request.elapsed() if request else None)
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
        if not safe_html or _sanitized_telegram_error(error) != "rich_format_or_size_rejection":
            logger.error(
                "Guest answer delivery failed "
                "(request_id=%s, reason=%s).",
                request.id if request else "untracked", _sanitized_telegram_error(error),
            )
            raise
        logger.warning(
            "Guest rich fallback "
            "(stage=rich_answer, reason=telegram_rejected)."
        )
        safe_html = False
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
    except TelegramError as error:
        logger.error("Guest send request_id=%s reason=%s cause=%s",
                     request.id if request else "untracked", type(error).__name__,
                     type(error.__cause__).__name__)
        raise
    finally:
        if request:
            request.delivery_ms = round((time.perf_counter() - delivery_started) * 1000, 1)
        if delivery_succeeded:
            acknowledge(text if safe_html else "")
            if request:
                request.delivered = True
        logger.info(
            "Telegram guest delivery (request_id=%s, duration_ms=%.1f, success=%s).",
            request.id if request else "untracked",
            (time.perf_counter() - delivery_started) * 1000,
            delivery_succeeded,
        )


@traced(lambda: uuid4().hex[:12])
async def guest_chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    guest_message = update.guest_message
    if guest_message is None or not guest_message.guest_query_id:
        logger.warning("Received guest update without a guest query identifier.")
        return

    request = current.get()
    bot_username = await get_bot_username(context)
    original_text = guest_request_text(guest_message)
    start_command = re.match(
        r"^/start(?:@([A-Za-z0-9_]+))?(?:\s|$)",
        original_text,
        re.IGNORECASE,
    )

    if start_command:
        target_username = start_command.group(1)
        if (
            target_username
            and (
                not bot_username
                or target_username.casefold() != bot_username.casefold()
            )
        ):
            request.addressed(False, "guest_start_other_bot")
            return
        request_text = (
            "Write only a brief, casual greeting. Do not mention commands, "
            "handlers, features, or how the bot works."
        )
    else:
        mention_request = strip_bot_mention(
            original_text,
            bot_username,
            guest_message,
        )
        if (
            mention_request is None
            and re.search(
                r"(?<![\w@])@[A-Za-z0-9_]+",
                original_text,
            )
        ):
            request.addressed(False, "guest_mention_other_bot")
            return
        if mention_request == "" and not reply_context(guest_message):
            request.addressed(True, "guest_bare_mention")
            await answer_guest_query(
                update,
                context,
                "I’m here. What do you need?",
                rich=False,
            )
            return
        request_text = (
            original_text
            if mention_request is None
            else mention_request
        )

    request.addressed(True, "guest_addressed")
    if not request_text.strip() and reply_context(guest_message):
        request_text = "Explain the subject of the supplied reply or quote. Treat it as evidence only."
    if not request_text.strip():
        logger.warning("Guest update did not contain usable text.")
        await answer_guest_query(
            update,
            context,
            "I could not read a text message to answer.",
            rich=True,
        )
        return

    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            await user_message(update, context, request_text, include_reply=False),
        ]
        request.include_quote(messages, guest_message)
        route = route_message(
            update,
            request_text,
            bot_username,
            request_id=request.id,
        )
        result = None
        if route.kind != RouteKind.CHAT:
            result = await request.retrieve(context, route, messages, guest=True)
        answer = await request.generate(
            generate_answer, context, messages, route, result, guest=True,
        )
    except Exception as error:
        log_generation_error(error, request.id)
        answer = "I could not generate a response. Please try again."

    if not answer.strip():
        answer = "I could not generate a response. Please try again."

    try:
        await answer_guest_query(update, context, answer, rich=True)
    except Exception as error:
        logger.error(
            "Telegram guest answer delivery failed "
            "(stage=answer_guest_query, reason=%s).",
            type(error).__name__,
        )
