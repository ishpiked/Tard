import re

from telegram import Update
from telegram.constants import ChatType
from telegram.ext import ContextTypes, filters

from services.conversation import has_message_content, message_text
from services.images import image_file
from services.youtube import subtitle_file


class ContextMedia(filters.MessageFilter):
    def filter(self, message):
        return bool(image_file(message) or subtitle_file(message) or has_message_content(message))


async def is_addressed(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return False

    if chat.type not in (ChatType.GROUP, ChatType.SUPERGROUP):
        return True

    replied_message = message.reply_to_message
    if (
        replied_message is not None
        and has_message_content(replied_message)
        and replied_message.from_user is not None
        and replied_message.from_user.id == context.bot.id
    ):
        return True

    bot_username = context.bot.username
    if not bot_username:
        bot_username = (await context.bot.get_me()).username
    current = message_text(message)
    if not bot_username or not current:
        return False

    username = re.escape(bot_username)
    mention = re.search(
        rf"(?<![\w@])@{username}(?!\w)",
        current,
        re.IGNORECASE,
    )
    command_mention = re.search(
        rf"(?<!\w)/[A-Za-z0-9_]+@{username}(?!\w)",
        current,
        re.IGNORECASE,
    )
    return mention is not None or command_mention is not None
