from datetime import datetime

from services.conversation import latest_request_text, reply_context


async def user_message(
    update,
    context,
    text,
    include_reply=True,
    reply=None,
):
    user = update.effective_user
    username = getattr(user, "username", None)
    display_name = (
        getattr(user, "full_name", None)
        or (f"@{username}" if username else None)
        or "Unknown participant"
    )
    current_message = update.effective_message or update.guest_message
    bot_username = getattr(context.bot, "username", None)
    request = latest_request_text(text, bot_username)

    parts = [
        "Current date and time at the bot host, including UTC offset: "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}.",
    ]
    if user is not None:
        parts.append(
            "Current speaker identity for context only: "
            f"{display_name}"
            + (f" (@{username})" if username else "")
            + "."
        )
    if include_reply:
        details = reply if reply is not None else reply_context(current_message)
        if details.selected_quote:
            parts.append(
                "Selected excerpt from the replied-to message:\n"
                f"{details.selected_quote}"
            )
        if details.parent_message:
            parts.append(
                f"Message being replied to from {details.parent_sender}:\n"
                f"{details.parent_message}"
            )
        elif details.unreadable_parent:
            parts.append(
                f"Message being replied to from {details.parent_sender} "
                "contains rich content with no readable text."
            )
    parts.append(f"Latest message from {display_name}:\n{request}")
    return {"role": "user", "content": "\n\n".join(parts)}
