import asyncio

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ContextTypes

from config.settings import SYSTEM_PROMPT
from services.addressing import is_addressed
from services.messaging import send_answer
from services.model import generate_answer, log_generation_error
from services.user import user_message


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_addressed(update, context):
        return

    history = context.user_data.setdefault("history", [])
    if len(history) > 11:
        del history[:-11]
    history.append({
        "role": "user",
        "content": update.message.text
    })

    try:
        _, message_context = await asyncio.gather(
            context.bot.send_chat_action(
                chat_id=update.effective_chat.id,
                action=ChatAction.TYPING,
            ),
            user_message(update, context, update.message.text),
        )
        answer = await generate_answer([
            {"role": "system", "content": SYSTEM_PROMPT},
            *history[:-1],
            message_context,
        ], context.application.bot_data["model_client"])
        if not answer.strip():
            history.pop()
            await update.message.reply_text("No response received.")
            return

        await send_answer(update.message, answer, context.bot)

        history.append({
            "role": "assistant",
            "content": answer
        })

        context.user_data["history"] = history[-12:]

    except Exception as error:
        history.pop()
        log_generation_error(error)
        await update.message.reply_text("Something went wrong. Try again.")
