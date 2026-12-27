import re

from telegram import Update
from telegram.constants import ChatType
from telegram.ext import ContextTypes, filters

from services.conversation import (
    _parent_text,
    bot_trigger_handles,
    contains_bot_trigger,
    has_message_content,
    strip_bot_triggers,
)
from services.images import image_file
from services.media import attachment
from services.youtube import subtitle_file


class ContextMedia(filters.MessageFilter):
    def filter(self, message):
        return bool(image_file(message) or attachment(message) or subtitle_file(message) or has_message_content(message))


async def is_addressed(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return False

    if chat.type not in (ChatType.GROUP, ChatType.SUPERGROUP):
        return True

    replied_message = message.reply_to_message
    bot_id = getattr(context.bot, "id", None)
    if (
        replied_message is not None
        and has_message_content(replied_message)
        and replied_message.from_user is not None
        and bot_id is not None
        and replied_message.from_user.id == bot_id
    ):
        return True

    # The application initializes the bot identity once at startup.
    current = _parent_text(message).strip()
    if not current:
        return False
    addressed = re.match(r"^/(?:ocr|transcribe|tts)@(\w+)(?:\s|$)", current, re.I)
    if addressed:
        return addressed[1].casefold() == (getattr(context.bot, "username", None) or "").casefold()

    return contains_bot_trigger(current, getattr(context.bot, "username", None))


__all__ = [
    "ContextMedia",
    "bot_trigger_handles",
    "contains_bot_trigger",
    "is_addressed",
    "strip_bot_triggers",
]
