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
from services.addressing import get_bot_username, strip_bot_mention
from services.conversation import reply_context
from services.messaging import (
    MAX_RICH_MESSAGE_LENGTH,
    is_valid_rich_html,
    plain_text,
    recover_rich_blocks,
)
from services.formatting import format_answer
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
            return
        request_text = (
            "Write only a brief, casual greeting. Do not mention commands, "
            "handlers, features, or how the bot works."
        )
    else:
        mention_request = strip_bot_mention(original_text, bot_username)
        if (
            mention_request is None
            and re.search(
                r"(?<![\w@])@[A-Za-z0-9_]+",
                original_text,
            )
        ):
            return
        if mention_request == "":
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

    if not request_text.strip() and not reply_context(guest_message):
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
            await user_message(update, context, request_text),
        ]
        route = route_message(
            update,
            request_text,
            context.bot.username,
        )
        if route.kind != RouteKind.CHAT:
            retrieval_started = time.perf_counter()
            try:
                web_result = await context.application.bot_data[
                    "web_service"
                ].retrieve(route, guest=True)
                messages.append({
                    "role": "evidence",
                    "content": web_result.evidence_message(),
                })
                logger.info(
                    "Guest web retrieval completed "
                    "(route=%s, documents=%s, duration_ms=%.1f).",
                    route.kind.value,
                    len(web_result.documents),
                    (time.perf_counter() - retrieval_started) * 1000,
                )
            except Exception as error:
                logger.warning(
                    "Guest web retrieval failed (route=%s, reason=%s).",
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
        answer = await generate_answer(
            messages,
            context.application.bot_data["model_client"],
        )
    except Exception as error:
        log_generation_error(error)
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
