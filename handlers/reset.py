from telegram import Update
from telegram.ext import ContextTypes

from services.addressing import is_addressed


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_addressed(update, context):
        return

    context.user_data.pop("history", None)
    await update.message.reply_text("Conversation cleared.")
