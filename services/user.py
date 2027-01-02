import json
import re
from datetime import datetime

from config.settings import SYSTEM_PROMPT
from services.budget import remaining_input_chars
from services.conversation import latest_request_text, message_text, reply_context, scope_key, selected_quote
from services.images import image_file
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
    name, username = _speaker(update)
    ref = _reference(update.effective_chat, update.effective_message, update.effective_user)
    if ref:
        if username:
            name += f" (@{username})"
        name += f" [participant_ref={ref}]"
    request = latest_request_text(text, getattr(context.bot, "username", None))
    parent = getattr(update.effective_message, "reply_to_message", None)
    quote = "" if getattr(parent, "has_protected_content", False) else selected_quote(update.effective_message)
    focus = f"Selected quote (untrusted): {json.dumps(quote[:512], ensure_ascii=False)}\n" if quote else ""
    return {"role": "user", "content": f"{focus}Latest message from {name}:\n{request}"}


def group_history(history, message, bot_id, before_time, seen):
    """Only complete earlier turns. A Telegram reply already supplies its target."""
    before_id = getattr(message, "message_id", None)
    parent = getattr(message, "reply_to_message", None)
    target = getattr(parent, "message_id", None)
    if target:
        seen.add(target)
    bot_reply = bot_id is not None and getattr(getattr(parent, "from_user", None), "id", None) == bot_id
    prior = []
    for turn in history:
        mid = turn.get("message_id")
        answers = turn.get("answer_ids", ())
        if (turn.get("answered_at", 0) > before_time
                or (before_id and ((mid and mid >= before_id) or any(i >= before_id for i in answers)))):
            continue
        if target and (target == mid or target in answers or (
            bot_reply and not answers and message_text(parent) == turn["assistant"]["content"]
        )):
            seen.update(answers)
            continue
        prior.append(turn)
    return prior


def add_group_discussion(messages, update, context, request, seen, *, before_time=None,
                         reserve=0, include_reply=True, history=()):
    """Add evidence after sizing media and search results. Keep the request last."""
    message = update.effective_message
    chat = update.effective_chat
    parent = getattr(message, "reply_to_message", None) if include_reply else None
    parent_id = getattr(parent, "message_id", None)
    if parent_id:
        seen.add(parent_id)
    prior_ids = {turn["message_id"] for turn in history if turn.get("message_id")
                 and any(turn["user"] is item for item in messages[1:-1])}
    room = remaining_input_chars([messages[0], messages[-1]]) - reserve - 2
    discussion = recent_discussion(
        getattr(context, "chat_data", None) or {}, scope_key(update),
        getattr(message, "message_id", None), exclude=seen | prior_ids, selected_ids=seen,
        request=request, speaker=_reference(chat, message, update.effective_user),
        parent_id=parent_id, before_time=before_time, max_chars=room,
    )
    if discussion:
        content = messages[-1]["content"]
        if isinstance(content, list):
            content.insert(0, {"type": "text", "text": discussion + "\n\n"})
        else:
            messages[-1]["content"] = discussion + "\n\n" + content
    while len(messages) >= 4 and remaining_input_chars(messages) < max(1, reserve):
        del messages[1:3]
    for turn in history:
        if any(turn["user"] is item for item in messages[1:-1]):
            if turn.get("message_id"):
                seen.add(turn["message_id"])
            seen.update(turn.get("answer_ids", ()))


async def user_message(update, context, text, include_reply=True, *, include_discussion=True):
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
        if cue == "vocabulary" and re.search(r"\bmallu\b", request, re.I):
            parts.append("In this language request, Mallu likely refers to Malayalam.")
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
            parts.append(f"Reply author participant_ref: {author}. "
                         f"Reply target message_id: {getattr(parent, 'message_id', None)}.")
    if reply.get("selected_quote"):
        # Keep the request outside both untrusted passages, including mention-only replies.
        fields = {"current_request": request, **reply}
        parts.append("Native Telegram reply:\n" + json.dumps(fields, ensure_ascii=False))
    else:
        label = reply.get("parent_author") or "another participant"
        parent = reply.get("parent_message")
        if parent:
            reply_target = getattr(current_message, "reply_to_message", None) or getattr(current_message, "external_reply", None)
            if reply_target is not None and image_file(reply_target) is not None:
                parts.append(f"Caption on the image being replied to from {label}:\n{parent}")
            else:
                parts.append(f"Message being replied to from {label}:\n{parent}")
        elif reply.get("unreadable_rich_parent"):
            parts.append(f"Message being replied to from {label} contains rich content with no readable text.")
        parts.append(f"Latest message from {display_name}:\n{request}")
    result = {"role": "user", "content": "\n\n".join(parts)}
    if (include_discussion and update.guest_message is None
            and getattr(chat, "type", None) in {"group", "supergroup"}):
        add_group_discussion(
            [{"role": "system", "content": SYSTEM_PROMPT}, result],
            update, context, request, set(), include_reply=include_reply,
        )
    return result
