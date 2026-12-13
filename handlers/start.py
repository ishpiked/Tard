import asyncio

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
from services.messaging import send_answer
from services.model import generate_answer, log_generation_error
from services.user import user_message


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_addressed(update, context):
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
                include_reply=False,
            ),
        )
        answer = await asyncio.wait_for(generate_answer([
            {"role": "system", "content": SYSTEM_PROMPT},
            message_context,
        ], context.application.bot_data["model_client"]), timeout=30)
        if not answer.strip():
            await update.message.reply_text(
                "I could not generate a welcome message. Please try again."
            )
            return

        await send_answer(update.message, answer, context.bot)
    except Exception as error:
        log_generation_error(error)
        await update.message.reply_text("Something went wrong. Try again.")
