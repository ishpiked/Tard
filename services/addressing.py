import re

from telegram import Update
from telegram.constants import ChatType
from telegram.ext import ContextTypes

from services.conversation import has_message_content


async def get_bot_username(context: ContextTypes.DEFAULT_TYPE):
    username = context.bot.username
    if not username:
        username = (await context.bot.get_me()).username
    return username


def strip_bot_mention(text, bot_username):
    if not text or not bot_username:
        return None
    mention = re.compile(
        rf"(?<![\w@])@{re.escape(bot_username)}(?!\w)",
        re.IGNORECASE,
    )
    if mention.search(text) is None:
        return None
    return mention.sub("", text).strip()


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

    bot_username = await get_bot_username(context)
    if not bot_username or not message.text:
        return False

    username = re.escape(bot_username)
    mention = re.search(
        rf"(?<![\w@])@{username}(?!\w)",
        message.text,
        re.IGNORECASE,
    )
    command_mention = re.search(
        rf"(?<!\w)/[A-Za-z0-9_]+@{username}(?!\w)",
        message.text,
        re.IGNORECASE,
    )
    return mention is not None or command_mention is not None
