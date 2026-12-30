import asyncio
import logging
import time

from telegram import Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from services.addressing import is_addressed
from services.budget import BUDGET_EXCEEDED_MESSAGE, INPUT_TOO_LARGE_MESSAGE, InputBudgetExceeded
from services.control import count, count_input
from services.conversation import history_cutoff, scope_key
from services.greetings import (
    GROUP_START, PRIVATE_START, greeting_messages, greeting_version,
    group_discussion, private_turns, remember_greeting,
)
from services.messaging import plain_text, send_answer
from services.model import BUDGET_LIMIT_MESSAGE, generate_answer, log_generation_error
from services.user import user_message

logger = logging.getLogger(__name__)


async def _typing(bot, chat_id, thread_id):
    try:
        await asyncio.wait_for(bot.send_chat_action(
            chat_id=chat_id, action=ChatAction.TYPING, message_thread_id=thread_id or None,
        ), 1)
    except (TelegramError, asyncio.TimeoutError) as error:
        logger.debug("Welcome indicator skipped (%s).", type(error).__name__)


def _allowed(update, data, group):
    control = data.get("control")
    if control and control.blocked(update):
        return False
    return not group or (control.welcomes if control else data.get("group_welcomes", True))


async def _messages(update, context, scope, group, cutoff):
    current = await user_message(update, context, "/start", include_reply=False, include_discussion=False)
    if group:
        discussion = await group_discussion(context, *scope, update.message, start_cutoff=cutoff)
        return greeting_messages(
            context, scope, current, GROUP_START, recent_group_discussion=discussion,
            group_name=(getattr(update.effective_chat, "title", None) or "")[:256],
        )
    return greeting_messages(
        context, scope, current, PRIVATE_START, recent_private_turns=private_turns(update, context, cutoff),
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE, *, _queued=False,
                _dedupe_claim=None, _received=None):
    received = time.time() if _received is None else _received
    claim = _dedupe_claim
    if not _queued:
        bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
        dedupe = bot_data.get("update_dedupe")
        update_id = getattr(update, "update_id", None)
        if dedupe is not None and update_id is not None:
            claim = dedupe.claim(("start", update_id))
            if claim is None:
                return
        try:
            if not await is_addressed(update, context):
                if claim is not None:
                    claim.commit()
                return
            request_queue = context.application.bot_data.get("user_request_queue")
            user_id = getattr(getattr(update, "effective_user", None), "id", None)
            if request_queue is not None and user_id is not None:
                async def _run_queued():
                    try:
                        await start(update, context, _queued=True, _dedupe_claim=claim, _received=received)
                    except BaseException:
                        if claim is not None:
                            claim.release()
                        raise
                    else:
                        if claim is not None:
                            claim.commit()

                async def _cancel_queued():
                    if claim is not None:
                        claim.release()

                queued = await request_queue.submit(
                    user_id,
                    _run_queued,
                    on_cancel=_cancel_queued,
                )
                if not queued:
                    if claim is not None:
                        claim.release()
                    await update.message.reply_text(
                        "I'm busy right now. Please try again in a moment."
                    )
                    return
                return
        except BaseException:
            if claim is not None:
                claim.release()
            raise

    own_claim = None if _queued else claim
    try:
        bot_data = context.application.bot_data
        group = getattr(update.effective_chat, "type", None) in {"group", "supergroup"}
        if not _allowed(update, bot_data, group):
            return
        budgets = bot_data.get("request_budgets")
        if budgets is not None and not budgets.allow(
            user_id=getattr(update.effective_user, "id", None),
            chat_id=getattr(update.effective_chat, "id", None),
        ):
            await update.message.reply_text(BUDGET_EXCEEDED_MESSAGE)
            return

        scope = scope_key(update)
        version = greeting_version(context, scope)
        cutoff = history_cutoff(update.message, received)
        try:
            count_input(context, update.message)
            _, messages = await asyncio.gather(
                _typing(context.bot, *scope),
                _messages(update, context, scope, group, cutoff),
            )
            if version != greeting_version(context, scope) or not _allowed(update, bot_data, group):
                return
            answer = await generate_answer(messages, bot_data["model_client"])
        except InputBudgetExceeded:
            await update.message.reply_text(INPUT_TOO_LARGE_MESSAGE)
            return
        except Exception as error:
            log_generation_error(error)
            answer = None
        if version != greeting_version(context, scope) or not _allowed(update, bot_data, group):
            return
        if not isinstance(answer, str) or not answer.strip() or answer == BUDGET_LIMIT_MESSAGE:
            answer = "Hey, I'm here. Give me a moment to get back up to speed."
        try:
            await send_answer(update.message, answer, context.bot)
        except (TelegramError, asyncio.TimeoutError) as error:
            # The greeting may already be visible. Never send a second message on timeout.
            logger.warning("Welcome delivery unconfirmed (%s).", type(error).__name__)
        else:
            count(context, "text out")
            if version == greeting_version(context, scope):
                remember_greeting(context, scope, plain_text(answer).strip())
    except BaseException:
        if own_claim is not None:
            own_claim.release()
            own_claim = None
        raise
    finally:
        if own_claim is not None:
            own_claim.commit()
