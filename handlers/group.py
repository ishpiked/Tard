import logging
import re
from datetime import datetime
from types import SimpleNamespace

from telegram import Update
from telegram.constants import ChatType
from telegram.ext import ContextTypes

from services.budget import InputBudgetExceeded
from services.control import count
from services.conversation import topic_id
from services.events import is_member
from services.formatting import format_answer
from services.greetings import (
    greeting_messages, greeting_version, group_discussion as _recent_discussion, remember_greeting,
)
from services.intent import GROUP_ARRIVAL, MEMBER_ARRIVAL
from services.group_memory import store_assistant_reply
from services.messaging import plain_text, send_answer
from services.model import BUDGET_LIMIT_MESSAGE, generate_answer, log_generation_error


logger = logging.getLogger(__name__)
_MEMBER_TOKEN = re.compile(r"\[\[TARD_MEMBER_(\d+)\]\]")
MEMBER_STATUS_FALLBACK_SECONDS = 1.0


def _is_group(chat):
    return getattr(chat, "type", None) in (ChatType.GROUP, ChatType.SUPERGROUP)


def _welcomes(data, chat_id=None):
    control = data.get("control")
    if control:
        return control.welcomes and chat_id not in control.bans
    return data.get("group_welcomes", True)


def _identity(user):
    if user is None:
        return None
    display_name = " ".join((getattr(user, "full_name", None) or "").split())
    username = getattr(user, "username", None)
    return {
        "user_id": getattr(user, "id", None),
        "display_name": display_name[:128] or "A group member",
        "username": username[:64] if username else None,
    }


def _group_title(chat):
    title = getattr(chat, "title", None) or getattr(chat, "full_name", None) or ""
    return " ".join(title.split())[:256]


def _event_text(answer, members):
    for index, member in enumerate(members):
        answer = answer.replace(f"[[TARD_MEMBER_{index}]]", member["display_name"])
    return plain_text(format_answer(answer)).strip()


async def _submit(context, payload, event_key, *, dedup_key=None):
    queue = context.application.bot_data.get("group_event_queue")
    if queue is None:
        await generate_group_event_response([payload], context)
        return True
    return await queue.submit(
        payload["chat_id"],
        event_key,
        payload["intent"],
        payload,
        lambda events: generate_group_event_response(events, context),
        dedup_key=dedup_key,
        scope_id=payload.get("thread_id"),
    )


async def bot_added(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
    if not _welcomes(bot_data):
        return
    dedupe = bot_data.get("update_dedupe")
    update_id = getattr(update, "update_id", None)
    claim = dedupe.claim(("group_bot_added", update_id)) if dedupe is not None and update_id is not None else None
    if dedupe is not None and update_id is not None and claim is None:
        return
    try:
        change = update.my_chat_member
        if change is None or not _is_group(change.chat):
            return
        if is_member(change.old_chat_member) or not is_member(change.new_chat_member):
            return

        bot_user = getattr(change.new_chat_member, "user", None)
        if bot_user is None or bot_user.id != getattr(context.bot, "id", None):
            return

        chat = change.chat
        actor = _identity(change.from_user)
        if actor is not None:
            actor = {
                "display_name": actor["display_name"],
                "username": actor["username"],
            }
        epoch, version = greeting_version(context, (chat.id, 0))
        payload = {
            "intent": GROUP_ARRIVAL,
            "chat_id": chat.id,
            "group_name": _group_title(chat),
            "thread_id": None,
            "added_by": actor,
            "members": [],
            "epoch": epoch,
            "version": version,
            "discussion": await _recent_discussion(context, chat.id, None, change),
            "source_message": None,
        }
        await _submit(
            context,
            payload,
            ("bot-membership", update.update_id),
        )
    except BaseException:
        if claim is not None:
            claim.release()
        raise
    else:
        if claim is not None:
            claim.commit()


async def member_status_changed(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
    if not _welcomes(bot_data):
        return
    dedupe = bot_data.get("update_dedupe")
    update_id = getattr(update, "update_id", None)
    claim = dedupe.claim(("group_member_status", update_id)) if dedupe is not None and update_id is not None else None
    if dedupe is not None and update_id is not None and claim is None:
        return
    try:
        change = update.chat_member
        if change is None or not _is_group(change.chat):
            return
        if is_member(change.old_chat_member) or not is_member(change.new_chat_member):
            return

        member = _identity(getattr(change.new_chat_member, "user", None))
        if (member is None or getattr(change.new_chat_member.user, "is_bot", False)
                or member["user_id"] == getattr(context.bot, "id", None)):
            return

        chat = change.chat
        epoch, version = greeting_version(context, (chat.id, 0))
        payload = {
            "intent": MEMBER_ARRIVAL,
            "chat_id": chat.id,
            "group_name": _group_title(chat),
            "thread_id": None,
            "added_by": None,
            "members": [member],
            "epoch": epoch,
            "version": version,
            "discussion": await _recent_discussion(context, chat.id, None, change),
            "source_message": None,
        }
        event_key = ("member-status", update.update_id, member["user_id"])
        dedup_key = ("member", member["user_id"])
        queue = context.application.bot_data.get("group_event_queue")
        if queue is not None:
            # The corresponding service message carries the actual forum topic.
            # Give it a moment to arrive before using this topicless fallback.
            queue.defer(
                lambda: _submit(
                    context,
                    payload,
                    event_key,
                    dedup_key=dedup_key,
                ),
                delay_seconds=MEMBER_STATUS_FALLBACK_SECONDS,
            )
        else:
            await _submit(
                context,
                payload,
                event_key,
                dedup_key=dedup_key,
            )
    except BaseException:
        if claim is not None:
            claim.release()
        raise
    else:
        if claim is not None:
            claim.commit()


async def new_members(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot_data = getattr(getattr(context, "application", None), "bot_data", {}) or {}
    if not _welcomes(bot_data):
        return
    dedupe = bot_data.get("update_dedupe")
    update_id = getattr(update, "update_id", None)
    claim = dedupe.claim(("group_new_members", update_id)) if dedupe is not None and update_id is not None else None
    if dedupe is not None and update_id is not None and claim is None:
        return
    try:
        message = update.effective_message
        chat = update.effective_chat
        if message is None or chat is None or not _is_group(chat):
            return

        thread_id = topic_id(chat, message)
        epoch, version = greeting_version(context, (chat.id, thread_id))
        discussion = await _recent_discussion(context, chat.id, thread_id, message)
        for user in getattr(message, "new_chat_members", ()) or ():
            member = _identity(user)
            if (member is None or getattr(user, "is_bot", False)
                    or member["user_id"] == getattr(context.bot, "id", None)):
                continue

            payload = {
                "intent": MEMBER_ARRIVAL,
                "chat_id": chat.id,
                "group_name": _group_title(chat),
                "thread_id": thread_id,
                "added_by": None,
                "members": [member],
                "epoch": epoch,
                "version": version,
                "discussion": discussion,
                "source_message": message,
            }
            await _submit(
                context,
                payload,
                ("member-message", message.message_id, member["user_id"]),
                dedup_key=("member", member["user_id"]),
            )
    except BaseException:
        if claim is not None:
            claim.release()
        raise
    else:
        if claim is not None:
            claim.commit()


def _member_tokens(answer, members):
    mentions = {}
    missing = []
    for index, member in enumerate(members):
        token = f"[[TARD_MEMBER_{index}]]"
        user_id = member.get("user_id")
        if not user_id:
            continue
        mentions[token] = (user_id, member["display_name"])
        if token in answer:
            answer = answer.replace(token, "", answer.count(token) - 1)
        else:
            missing.append(token)
    answer = _MEMBER_TOKEN.sub(
        lambda match: match.group(0) if match.group(0) in mentions else "",
        answer,
    ).strip()
    if missing:
        answer = " ".join(missing + ([answer] if answer else []))
    return answer, mentions


async def generate_group_event_response(events, context):
    if not events:
        return
    scope = events[0]["chat_id"], events[0].get("thread_id") or 0
    epoch, version = greeting_version(context, scope)
    events = [
        item for item in events
        if (item["chat_id"], item.get("thread_id") or 0) == scope
        and item.get("epoch", epoch) == epoch and item.get("version", version) == version
    ]
    if not events:
        return
    event = events[0]
    if not _welcomes(context.application.bot_data, event["chat_id"]):
        return
    intent = event["intent"]
    members_by_id = {}
    for item in events:
        for member in item.get("members", ()):
            members_by_id.setdefault(member.get("user_id"), member)
    members = [member for member in members_by_id.values() if member.get("user_id")]

    if intent == GROUP_ARRIVAL:
        metadata = {"added_by": event.get("added_by")}
    elif intent == MEMBER_ARRIVAL and members:
        metadata = {"members": [
            {
                "display_name": member["display_name"],
                "username": member.get("username"),
                "mention_token": f"[[TARD_MEMBER_{index}]]",
            }
            for index, member in enumerate(members)
        ]}
    else:
        logger.warning("Group event without a valid greeting target was skipped.")
        return

    current = {
        "role": "user",
        "content": "Current date and time at the bot host, including UTC offset: "
                   f"{datetime.now().astimezone().isoformat(timespec='seconds')}.",
    }
    messages = greeting_messages(
        context, scope, current, intent, group_name=event.get("group_name"),
        recent_group_discussion=event.get("discussion", []), **metadata,
    )
    budgets = context.application.bot_data.get("request_budgets")
    if budgets is not None and not budgets.allow(
        chat_id=event.get("chat_id"),
    ):
        logger.info("Group event skipped due to request budget.")
        return

    try:
        answer = await generate_answer(
            messages,
            context.application.bot_data["model_client"],
        )
    except InputBudgetExceeded:
        logger.info("Group event skipped due to input budget.")
        return
    except Exception as error:
        log_generation_error(error)
        logger.warning("Group event response could not be generated.")
        return

    if (epoch, version) != greeting_version(context, scope):
        return
    if not isinstance(answer, str) or not answer.strip() or answer == BUDGET_LIMIT_MESSAGE:
        logger.warning("Group event model returned no usable greeting.")
        return
    if intent == MEMBER_ARRIVAL:
        answer, native_mentions = _member_tokens(answer, members)
        if not answer.strip():
            logger.warning("Group event response had no readable content.")
            return

    source_message = next(
        (item.get("source_message") for item in reversed(events)
         if item.get("source_message") is not None),
        None,
    )
    if source_message is None:
        async def send_plain(text, **kwargs):
            kwargs.pop("do_quote", None)
            return await context.bot.send_message(
                chat_id=event["chat_id"],
                text=text,
                message_thread_id=event.get("thread_id"),
                **kwargs,
            )

        source_message = SimpleNamespace(
            chat_id=event["chat_id"],
            message_id=None,
            message_thread_id=event.get("thread_id"),
            business_connection_id=None,
            reply_text=send_plain,
        )

    try:
        if not _welcomes(context.application.bot_data, event["chat_id"]):
            return
        delivered = await send_answer(
            source_message,
            answer,
            context.bot,
            reply_to_original=event.get("source_message") is not None,
            native_mentions=(native_mentions if intent == MEMBER_ARRIVAL else None),
        )
        count(context, "text out")
        if (epoch, version) != greeting_version(context, scope):
            return
        remembered = _event_text(answer, members)
        remember_greeting(context, scope, remembered)
        try:
            await store_assistant_reply(
                context.application.bot_data.get("group_memory_store"),
                chat_id=event["chat_id"],
                thread_id=event.get("thread_id"),
                bot=context.bot,
                text=remembered,
                message_id=delivered[0] if isinstance(delivered, list) and delivered else None,
                reply_to_message_id=getattr(
                    event.get("source_message"), "message_id", None
                ),
            )
        except Exception as error:
            logger.warning(
                "Group event reply storage failed (%s).",
                type(error).__name__,
            )
    except Exception as error:
        logger.warning(
            "Group event delivery failed (%s).",
            type(error).__name__,
        )
