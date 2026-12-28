"""Observe only private starts and changes to the bot's own membership."""

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatType
from telegram.ext import ContextTypes

from services.events import is_member


logger = logging.getLogger(__name__)


def _event(update, bot_id):
    message = update.message
    if message is not None:
        actor = message.from_user
        if (message.chat.type == ChatType.PRIVATE and actor and not actor.is_bot
                and actor.id == message.chat.id and not message.forward_origin):
            return "First start", actor, message.date, None
        return None
    change = update.my_chat_member
    if not change or change.from_user.id == bot_id:
        return None
    old, new = change.old_chat_member, change.new_chat_member
    if old.user.id != bot_id or new.user.id != bot_id:
        return None
    chat = change.chat
    if chat.type == ChatType.PRIVATE:
        if new.status == "kicked" and old.status != "kicked" and change.from_user.id == chat.id:
            return "Bot blocked", change.from_user, change.date, None
    elif chat.type in (ChatType.GROUP, ChatType.SUPERGROUP):
        if not is_member(old) and is_member(new):
            return "Bot added to group", change.from_user, change.date, chat
        if is_member(old) and new.status in {"left", "kicked"}:
            return "Bot removed from group", change.from_user, change.date, chat
    return None


async def log_event(update: Update, context: ContextTypes.DEFAULT_TYPE):
    data = context.application.bot_data
    channel = data.get("log_channel")
    if channel is None:
        return
    try:
        event = _event(update, context.bot.id)
        if event is None:
            return
        claim = data["update_dedupe"].claim(("channel", update.update_id))
        if claim is None:
            return
        claim.commit()
        title, actor, date, group = event
        await asyncio.wait_for(channel.post(
            context.bot, title, actor, date, group=group, first_start=update.message is not None,
        ), timeout=30)
    except Exception as error:
        logger.warning("Log channel notification failed (%s).", type(error).__name__)
