import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
from services.budget import BUDGET_EXCEEDED_MESSAGE, INPUT_TOO_LARGE_MESSAGE, InputBudgetExceeded
from services.messaging import send_answer
from services.control import count, count_input
from services.model import BUDGET_LIMIT_MESSAGE, generate_answer, log_generation_error
from services.user import user_message

logger = logging.getLogger(__name__)


async def _typing(bot, chat_id):
    try:
        await asyncio.wait_for(bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING), 1)
    except (TelegramError, asyncio.TimeoutError) as error:
        logger.debug("Welcome indicator skipped (%s).", type(error).__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE, *, _queued=False, _dedupe_claim=None):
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
                        await start(update, context, _queued=True, _dedupe_claim=claim)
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
        control = context.application.bot_data.get("control")
        if control and control.blocked(update):
            return
        if (getattr(update.effective_chat, "type", None) in {"group", "supergroup"}
                and not (control.welcomes if control else context.application.bot_data.get("group_welcomes", True))):
            return
        budgets = context.application.bot_data.get("request_budgets")
        if budgets is not None and not budgets.allow(
            user_id=getattr(update.effective_user, "id", None),
            chat_id=getattr(update.effective_chat, "id", None),
        ):
            await update.message.reply_text(BUDGET_EXCEEDED_MESSAGE)
            return

        try:
            count_input(context, update.message)
            _, message_context = await asyncio.gather(
                _typing(context.bot, update.effective_chat.id),
                user_message(
                    update,
                    context,
                    "Write only a brief, casual greeting for someone starting "
                    "a chat. Do not mention commands, handlers, features, or "
                    "how the bot works. Use the current time context to make "
                    "the greeting naturally time appropriate if it fits. Do "
                    "not mention the timestamp or assume the user's timezone.",
                ),
            )
            answer = await generate_answer([
                {"role": "system", "content": SYSTEM_PROMPT},
                message_context,
            ], context.application.bot_data["model_client"])
        except InputBudgetExceeded:
            await update.message.reply_text(INPUT_TOO_LARGE_MESSAGE)
            return
        except Exception as error:
            log_generation_error(error)
            answer = None
        if not isinstance(answer, str) or not answer.strip() or answer == BUDGET_LIMIT_MESSAGE:
            answer = "I'm here. I'm having trouble answering right now, so give me a moment and send your question."
        try:
            await send_answer(update.message, answer, context.bot)
        except (TelegramError, asyncio.TimeoutError) as error:
            # The greeting may already be visible. Never send a second message on timeout.
            logger.warning("Welcome delivery unconfirmed (%s).", type(error).__name__)
        else:
            count(context, "text out")
    except BaseException:
        if own_claim is not None:
            own_claim.release()
            own_claim = None
        raise
    finally:
        if own_claim is not None:
            own_claim.commit()
