import asyncio

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
from services.budget import BUDGET_EXCEEDED_MESSAGE, INPUT_TOO_LARGE_MESSAGE, InputBudgetExceeded
from services.messaging import send_answer
from services.model import generate_answer, log_generation_error
from services.user import user_message


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE, *, _queued=False):
    if not _queued:
        if not await is_addressed(update, context):
            return
        request_queue = context.application.bot_data.get("user_request_queue")
        user_id = getattr(getattr(update, "effective_user", None), "id", None)
        if request_queue is not None and user_id is not None:
            queued = await request_queue.submit(
                user_id,
                lambda: start(update, context, _queued=True),
            )
            if not queued:
                await update.message.reply_text(
                    "I'm busy right now. Please try again in a moment."
                )
            return

    budgets = context.application.bot_data.get("request_budgets")
    if budgets is not None and not budgets.allow(
        user_id=getattr(update.effective_user, "id", None),
        chat_id=getattr(update.effective_chat, "id", None),
    ):
        await update.message.reply_text(BUDGET_EXCEEDED_MESSAGE)
        return

    try:
        _, message_context = await asyncio.gather(
            context.bot.send_chat_action(
                chat_id=update.effective_chat.id,
                action=ChatAction.TYPING,
            ),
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
        if not answer.strip():
            await update.message.reply_text(
                "I could not generate a welcome message. Please try again."
            )
            return

        await send_answer(update.message, answer, context.bot)
    except InputBudgetExceeded:
        await update.message.reply_text(INPUT_TOO_LARGE_MESSAGE)
    except Exception as error:
        log_generation_error(error)
        await update.message.reply_text("Something went wrong. Try again.")
