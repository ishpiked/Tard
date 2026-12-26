import logging

from telegram import Update
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from services.addressing import is_addressed
from services.conversation import conversation_lock, reset_conversation

logger = logging.getLogger(__name__)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
    dedupe = bot_data.get("update_dedupe")
    update_id = getattr(update, "update_id", None)
    claim = dedupe.claim(("reset", update_id)) if dedupe is not None and update_id is not None else None
    if dedupe is not None and update_id is not None and claim is None:
        return
    try:
        if not await is_addressed(update, context):
            return

        chat = update.effective_chat
        user = update.effective_user
        if chat is None or user is None:
            await update.message.reply_text(
                "I couldn't verify who requested the reset, so the conversation was not cleared."
            )
            return

        if chat.type in {"group", "supergroup"}:
            try:
                member = await context.bot.get_chat_member(chat.id, user.id)
            except TelegramError as error:
                logger.warning(
                    "Could not verify group reset permission (%s).",
                    type(error).__name__,
                )
                await update.message.reply_text(
                    "I couldn't verify group permissions, so the shared conversation was not cleared."
                )
                return
            if getattr(member, "status", None) not in {"administrator", "creator"}:
                await update.message.reply_text(
                    "Only a group admin can clear the shared conversation."
                )
                return

        async with conversation_lock(context, update, per_user=True):
            reset_conversation(context, update)
        await update.message.reply_text("Conversation cleared.")
    except BaseException:
        if claim is not None:
            claim.release()
        raise
    else:
        if claim is not None:
            claim.commit()
