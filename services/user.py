import json
from datetime import datetime

from services.conversation import latest_request_text, reply_context, selected_quote
from services.intent import conversation_cue
from services.group_memory import participant_ref
from services.profile import relevant_bio


def _speaker(update):
    user = update.effective_user
    username = getattr(user, "username", None)
    display_name = (
        getattr(user, "full_name", None)
        or (f"@{username}" if username else None)
        or "Unknown participant"
    )
    return " ".join(display_name.split())[:128], username


def history_request(update, context, text):
    name, _ = _speaker(update)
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
    if user is not None:
        participant = ""
        chat = getattr(update, "effective_chat", None)
        if getattr(chat, "type", None) in {"group", "supergroup"}:
            participant = (
                "; stable participant reference "
                f"{participant_ref(chat.id, user.id)}"
            )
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
