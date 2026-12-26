"""Group-memory controls and Telegram message ingestion."""

import logging
import time

from telegram import Update
from telegram.constants import ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import GROUP_MEMORY_MAX_MESSAGES, GROUP_MEMORY_RETENTION_DAYS
from services.conversation import remember_group_activity
from services.group_memory import (
    DISCUSSION_SECONDS, clear_discussion, message_record, remember_discussion,
)


logger = logging.getLogger(__name__)


def _group_chat(chat):
    return getattr(chat, "type", None) in (ChatType.GROUP, ChatType.SUPERGROUP)


async def _is_admin(update, context):
    chat = update.effective_chat
    user = update.effective_user
    if chat is None or user is None:
        return False
    try:
        member = await context.bot.get_chat_member(chat_id=chat.id, user_id=user.id)
    except TelegramError as error:
        logger.warning("Group memory permission check failed (%s).", type(error).__name__)
        return False
    return getattr(member, "status", None) in {"administrator", "creator"}


def _clear_in_memory_context(context, chat_id):
    data = context.chat_data
    clear_discussion(data)
    histories = data.get("conversation_histories", {})
    versions = data.setdefault("conversation_versions", {})
    keys = set(histories) | set(versions)
    for key in keys:
        if isinstance(key, tuple) and key[0] == chat_id:
            versions[key] = versions.get(key, 0) + 1
            histories.pop(key, None)
    pending_images = data.get("pending_images", {})
    for key, pending in tuple(pending_images.items()):
        if isinstance(key, tuple) and key[0] == chat_id:
            pending_images.pop(key, None)
            pending[1].cancel()
    data.pop("group_event_replies", None)
    data.pop("group_activity_at", None)


async def memory_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
    dedupe = bot_data.get("update_dedupe")
    update_id = getattr(update, "update_id", None)
    claim = dedupe.claim(("memory", update_id)) if dedupe is not None and update_id is not None else None
    if dedupe is not None and update_id is not None and claim is None:
        return
    try:
        chat = update.effective_chat
        message = update.effective_message
        store = context.application.bot_data.get("group_memory_store")
        if chat is None or not _group_chat(chat):
            await message.reply_text("Group memory controls are available inside a group.")
            return
        if store is None or not store.available:
            await message.reply_text("Group memory storage is unavailable right now.")
            return

        action = context.args[0].casefold() if context.args else "status"
        if action in {"on", "enable", "enabled"}:
            if not await _is_admin(update, context):
                await message.reply_text("Only a group admin can change memory settings.")
                return
            try:
                was_enabled = await store.is_enabled(chat.id)
                await store.set_enabled(
                    chat.id,
                    True,
                    update.effective_user.id,
                    start_after_message_id=getattr(message, "message_id", None),
                )
            except Exception as error:
                logger.warning("Group memory command failed (%s).", type(error).__name__)
                await message.reply_text("Group memory storage is unavailable right now.")
                return
            if was_enabled:
                await message.reply_text("Group memory is already on.")
            else:
                await message.reply_text(
                    "Group memory is on. From now on, messages Telegram delivers to me "
                    "in this group may be saved for up to "
                    f"{GROUP_MEMORY_RETENTION_DAYS} days, with a limit of "
                    f"{GROUP_MEMORY_MAX_MESSAGES} messages. I will retrieve them only "
                    "when earlier group context helps answer a request. Nothing from "
                    "before now is imported. Use /memory off to pause collection or "
                    "/memory clear to erase saved group context."
                )
            return

        if action in {"off", "disable", "disabled"}:
            if not await _is_admin(update, context):
                await message.reply_text("Only a group admin can change memory settings.")
                return
            try:
                await store.set_enabled(chat.id, False, update.effective_user.id)
                clear_discussion(context.chat_data)
            except Exception as error:
                logger.warning("Group memory command failed (%s).", type(error).__name__)
                await message.reply_text("Group memory storage is unavailable right now.")
                return
            await message.reply_text(
                "Group memory collection is paused. Existing saved messages remain "
                "until retention expires; /memory clear erases them now."
            )
            return

        if action == "clear":
            if not await _is_admin(update, context):
                await message.reply_text("Only a group admin can clear group memory.")
                return
            try:
                await store.clear(chat.id)
            except Exception as error:
                logger.warning("Group memory command failed (%s).", type(error).__name__)
                await message.reply_text("Group memory storage is unavailable right now.")
                return
            _clear_in_memory_context(context, chat.id)
            await message.reply_text(
                "Saved group messages and Tard's group conversation context are cleared. "
                "The current on/off setting is unchanged."
            )
            return

        if action not in {"status", "help"}:
            await message.reply_text("Use /memory, /memory on, /memory off, or /memory clear.")
            return

        try:
            status = await store.status(chat.id)
            paused = await store.is_enabled(chat.id, default=None) is False
        except Exception as error:
            logger.warning("Group memory command failed (%s).", type(error).__name__)
            await message.reply_text("Group memory storage is unavailable right now.")
            return
        state = "on" if status["enabled"] else "off"
        discussion = (
            "Recent discussion is paused. " if paused else
            f"I can use recent messages from this topic for up to {DISCUSSION_SECONDS // 60} "
            "minutes when answering. Use /memory off to pause this. "
        )
        await message.reply_text(
            f"Saved group memory is {state}. {discussion}I can save messages Telegram delivers to me "
            f"for up to {GROUP_MEMORY_RETENTION_DAYS} days and {GROUP_MEMORY_MAX_MESSAGES} "
            "messages. Admins can use /memory on, /memory off, and /memory clear. "
            "Telegram privacy settings can limit which group messages I receive."
        )
    except BaseException:
        if claim is not None:
            claim.release()
        raise
    else:
        if claim is not None:
            claim.commit()


async def ingest_group_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Observe delivered group updates silently. Only opted in groups write to disk."""
    message = update.message or update.edited_message
    if message is None or not _group_chat(message.chat):
        return

    bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
    dedupe = bot_data.get("update_dedupe")
    update_id = getattr(update, "update_id", None)
    claim = dedupe.claim(("group_memory_ingest", update_id)) if dedupe is not None and update_id is not None else None
    if dedupe is not None and update_id is not None and claim is None:
        return

    is_edited = update.edited_message is not None
    try:
        if is_edited:
            remember_group_activity(update, context)

        store = bot_data.get("group_memory_store")
        chat_id = message.chat.id
        data = getattr(context, "chat_data", None)
        received = time.time()
        versions = data.get("conversation_versions", {}) if data is not None else {}
        scope = (chat_id, getattr(message, "message_thread_id", None) or 0)
        version = versions.get(scope, 0)
        epoch = data.get("discussion_epoch", 0) if data is not None else 0
        if is_edited and data is not None and getattr(message, "message_id", None):
            history = data.get("conversation_histories", {}).get(scope, [])
            history[:] = [turn for turn in history if turn.get("message_id") != message.message_id]
        enabled = await store.is_enabled(chat_id, default=None) if store is not None else None
        if enabled is not False:
            record = message_record(message, message.chat, getattr(context.bot, "id", None))
            if (data is not None and epoch == data.get("discussion_epoch", 0)
                    and version == data.get("conversation_versions", {}).get(scope, 0)):
                remember_discussion(data, message, record)
            if enabled and record:
                record["ingested_at"] = received
                await store.store_message(record)
            elif enabled and is_edited and getattr(message, "message_id", None) is not None:
                await store.delete_message(chat_id, message.message_id, ingested_at=received)
    except Exception as error:
        if claim is not None:
            claim.release()
        logger.warning("Group message ingestion failed (%s).", type(error).__name__)
        return
    except BaseException:
        if claim is not None:
            claim.release()
        raise
    else:
        if claim is not None:
            claim.commit()
