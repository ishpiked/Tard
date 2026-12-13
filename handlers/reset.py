from telegram import Update
from telegram.ext import ContextTypes

from services.addressing import is_addressed
from services.conversation import conversation_lock, reset_conversation


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await is_addressed(update, context):
        return

    async with conversation_lock(context, update):
        reset_conversation(context, update)
    await update.message.reply_text("Conversation cleared.")
