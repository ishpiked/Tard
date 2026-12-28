"""Group-memory controls and Telegram message ingestion."""

import asyncio
import logging
import time

from telegram import Update
from telegram.constants import ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import GROUP_MEMORY_MAX_MESSAGES, GROUP_MEMORY_RETENTION_DAYS
from services.conversation import remember_group_activity, scope_key, topic_id
from services.group_memory import (
    DISCUSSION_SECONDS, clear_discussion, discussion_stats, message_record, remember_discussion,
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
    data.pop("recordings", None)
    data.pop("group_activity_at", None)


async def _visibility(bot, chat_id):
    """Check permissions only on demand. They cannot confirm delivery."""
    checked = False
    try:
        me = await asyncio.wait_for(bot.get_me(), 4)
        if getattr(me, "can_read_all_group_messages", None) is True:
            return "Full access configured through BotFather"
        checked = True
    except (TelegramError, asyncio.TimeoutError, AttributeError):
        pass
    try:
        member = await asyncio.wait_for(bot.get_chat_member(chat_id=chat_id, user_id=bot.id), 4)
        if member.status in {"administrator", "creator"}:
            return "Full access configured through administrator rights"
        if checked:
            return "Limited by Telegram privacy or membership settings"
    except (TelegramError, asyncio.TimeoutError, AttributeError):
        pass
    return "Unknown, Telegram permissions could not be verified"


async def _memory_status(update, context, store):
    chat_id, topic = scope_key(update)
    visibility = await _visibility(context.bot, chat_id)
    saved = "unavailable"
    collection = "active"
    if store is not None:
        try:
            status = await store.status(chat_id)
            if status.get("available", store.available):
                saved = "on" if status["enabled"] else "off"
                saved += f" ({status['count']} saved in this group)"
            if await store.is_enabled(chat_id, default=None) is False:
                collection = "paused"
        except Exception as error:
            logger.warning("Group memory status failed (%s).", type(error).__name__)
            collection = "unknown"
    count, age = discussion_stats(context.chat_data, (chat_id, topic))
    latest = "none in the current window" if age is None else (
        f"{age} seconds ago" if age < 60 else f"{age // 60} minutes ago"
    )
    await update.effective_message.reply_text(
        f"Telegram visibility: {visibility}. Delivery can vary.\n"
        f"Recent discussion: {collection}, up to {DISCUSSION_SECONDS // 60} minutes.\n"
        f"Eligible messages observed in this topic: {count}. Latest: {latest}.\n"
        f"Saved group memory: {saved}.\n"
        f"Saved limits: {GROUP_MEMORY_RETENTION_DAYS} days and {GROUP_MEMORY_MAX_MESSAGES} messages.\n"
        "Admins can use /memory on, /memory off and /memory clear."
    )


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
        action = context.args[0].casefold() if context.args else "status"
        if action in {"status", "help"}:
            await _memory_status(update, context, store)
            return
        if store is None or not store.available:
            await message.reply_text("Group memory storage is unavailable right now.")
            return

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
                through_id = getattr(message, "message_id", None)
                await store.clear(chat.id, through_id=through_id)
            except Exception as error:
                logger.warning("Group memory command failed (%s).", type(error).__name__)
                await message.reply_text("Group memory storage is unavailable right now.")
                return
            _clear_in_memory_context(context, chat.id)
            if through_id:
                cutoffs = context.chat_data.setdefault("discussion_after", {})
                cutoffs[chat.id] = max(cutoffs.get(chat.id, 0), through_id)
            await message.reply_text(
                "Saved group messages and Tard's group conversation context are cleared. "
                "The current on/off setting is unchanged."
            )
            return

        await message.reply_text("Use /memory, /memory on, /memory off, or /memory clear.")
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
        scope = (chat_id, topic_id(message.chat, message))
        version = versions.get(scope, 0)
        epoch = data.get("discussion_epoch", 0) if data is not None else 0
        if is_edited and data is not None and getattr(message, "message_id", None):
            history = data.get("conversation_histories", {}).get(scope, [])
            history[:] = [turn for turn in history if turn.get("message_id") != message.message_id]
        record = message_record(message, message.chat, getattr(context.bot, "id", None))
        enabled = None
        if store is not None and (record or is_edited):
            enabled = await store.is_enabled(chat_id, default=None)
        current = data is None or epoch == data.get("discussion_epoch", 0)
        if current and enabled is not False and (record or is_edited):
            if data is not None and version == data.get("conversation_versions", {}).get(scope, 0):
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
