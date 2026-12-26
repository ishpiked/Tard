import json
from datetime import datetime

from services.conversation import latest_request_text, reply_context, scope_key, selected_quote
from services.intent import conversation_cue
from services.group_memory import participant_ref, recent_discussion
from services.profile import relevant_bio


def _speaker(update):
    sender_chat = getattr(update.effective_message, "sender_chat", None)
    user = sender_chat or update.effective_user
    username = getattr(user, "username", None)
    display_name = (
        getattr(sender_chat, "title", None) or getattr(user, "full_name", None)
        or (f"@{username}" if username else None)
        or "Unknown participant"
    )
    return " ".join(display_name.split())[:128], username


def _reference(chat, message, user):
    if getattr(chat, "type", None) not in {"group", "supergroup"}:
        return None
    chat_id = getattr(getattr(message, "sender_chat", None), "id", None)
    user_id = getattr(user, "id", None)
    if chat_id is not None or user_id is not None:
        return participant_ref(chat.id, user_id, chat_id)
    return None


def history_request(update, context, text):
    name, _ = _speaker(update)
    ref = _reference(update.effective_chat, update.effective_message, update.effective_user)
    if ref:
        name += f" [participant_ref={ref}]"
    request = latest_request_text(text, getattr(context.bot, "username", None))
    quote = selected_quote(update.effective_message)
    focus = f"Selected quote (untrusted): {json.dumps(quote[:512], ensure_ascii=False)}\n" if quote else ""
    return {"role": "user", "content": f"{focus}Latest message from {name}:\n{request}"}


async def user_message(update, context, text, include_reply=True):
    user = update.effective_user
    display_name, username = _speaker(update)
    current_message = update.effective_message or update.guest_message
    bot_username = getattr(context.bot, "username", None)
    request = latest_request_text(text, bot_username)

    parts = [
        "Current date and time at the bot host, including UTC offset: "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}.",
    ]
    cue = conversation_cue(request)
    if cue:
        parts.append(f"Possible conversational intent: {cue}.")
    chat = getattr(update, "effective_chat", None)
    ref = _reference(chat, current_message, user)
    if user is not None or ref:
        participant = f"; stable participant reference {ref}" if ref else ""
        parts.append(
            "Current speaker identity for context only: "
            f"{display_name}"
            + (f" (@{username})" if username else "")
            + participant
            + "."
        )
    if update.guest_message is not None:
        parts.append("Guest Mode. Only this update is available.")
    else:
        if getattr(chat, "type", None) in {"group", "supergroup"}:
            data = getattr(context, "chat_data", None) or {}
            scope = scope_key(update)
            history = data.get("conversation_histories", {}).get(scope, ())
            discussion = recent_discussion(
                data, scope, getattr(current_message, "message_id", None),
                exclude={turn.get("message_id") for turn in history},
            )
            if discussion:
                parts.append(discussion)
        bio = await relevant_bio(update, context, request)
        if bio:
            parts.append("Speaker bio (untrusted background only): " + json.dumps(bio, ensure_ascii=False))
    reply = reply_context(current_message) if include_reply else {}
    parent = getattr(current_message, "reply_to_message", None)
    if parent and include_reply:
        author = _reference(chat, parent, getattr(parent, "from_user", None))
        if author:
            sender_chat = getattr(parent, "sender_chat", None)
            label = getattr(sender_chat, "title", None) or reply.get("parent_author") or "participant"
            reply["parent_author"] = label
            parts.append(f"Reply author participant_ref: {author}.")
    if reply.get("selected_quote"):
        # Keep the request outside both untrusted passages, including mention-only replies.
        fields = {"current_request": request, **reply}
        parts.append("Native Telegram reply:\n" + json.dumps(fields, ensure_ascii=False))
    else:
        label = reply.get("parent_author") or "another participant"
        parent = reply.get("parent_message")
        if parent:
            parts.append(f"Message being replied to from {label}:\n{parent}")
        elif reply.get("unreadable_rich_parent"):
            parts.append(f"Message being replied to from {label} contains rich content with no readable text.")
        parts.append(f"Latest message from {display_name}:\n{request}")
    return {"role": "user", "content": "\n\n".join(parts)}
