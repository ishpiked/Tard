import asyncio
import re
import time

from config.settings import BOT_ALIASES, GROUP_DISCUSSION_MAX_MESSAGES


MAX_HISTORY_TURNS = 6
MAX_HISTORY_CHARS = 12000
MAX_TURN_CHARS = 6000
MAX_REPLY_CONTEXT_CHARS = 6000
MAX_LATEST_REQUEST_CHARS = 6000
_IGNORED_RICH_FIELDS = {
    "type", "url", "id", "file_id", "media", "media_url", "emoji_id",
    "custom_emoji_id", "thumbnail", "thumbnail_url", "latitude",
    "longitude", "zoom", "unix_time", "date_time_format", "align",
    "valign", "is_header", "is_bordered", "is_striped", "is_compact",
    "is_open", "has_checkbox", "is_checked", "language", "style",
    "width", "height", "location", "source", "animation",
    "photo", "video", "audio", "document", "voice_note", "map",
    "media_group_id",
}


def _rich_text(value, *, separator="\n"):
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return separator.join(
            part for part in (_rich_text(item, separator=separator) for item in value) if part
        )
    if isinstance(value, dict):
        kind = value.get("type")
        if kind in {"custom_emoji"}:
            return _rich_text(value.get("alternative_text"), separator="")
        if kind == "mathematical_expression":
            return _rich_text(value.get("expression"), separator="")
        if kind == "button":
            button = value.get("button") or {}
            if hasattr(button, "to_dict"):
                button = button.to_dict()
            return _rich_text(button.get("text"), separator="") if isinstance(button, dict) else ""
        if kind in {"anchor", "thinking"}:
            return ""
        if kind == "paragraph" and value.get("text"):
            return _rich_text(value["text"], separator="")
        if kind == "url" and value.get("url"):
            # Preserve a numeric reference as a marker, not a number to read aloud.
            label = _rich_text(value.get("text"), separator="")
            return f"[{label}]" if re.fullmatch(r"\d{1,3}", label) else label
        if kind in {"anchor_link", "reference_link"}:
            return _rich_text(value.get("text"), separator="")
        if kind in {
            "plain", "bold", "italic", "underline", "strikethrough", "spoiler",
            "date_time", "text_mention", "subscript", "superscript", "marked",
            "code", "url", "email_address", "phone_number", "bank_card_number",
            "ton_address", "mention", "hashtag", "cashtag", "bot_command",
            "reference",
        }:
            return _rich_text(value.get("text") or value.get("name"), separator="")
        if kind == "table":
            cells = value.get("cells") or []
            return "\n".join(
                " | ".join(_rich_text(cell, separator="") for cell in row)
                for row in cells if isinstance(row, (list, tuple))
            )
        if kind in {"list", "details", "blockquote", "expandable_blockquote", "collage", "slideshow"}:
            parts = []
            if value.get("summary"):
                parts.append(_rich_text(value["summary"], separator=""))
            blocks = value.get("blocks") or value.get("items") or []
            parts.extend(
                _rich_text(item, separator=separator)
                for item in blocks
            )
            credit = value.get("credit")
            if credit:
                parts.append(_rich_text(credit, separator=""))
            return separator.join(part for part in parts if part)
        parts = []
        for key, item in value.items():
            if key in _IGNORED_RICH_FIELDS:
                continue
            if key == "cells" and isinstance(item, (list, tuple)):
                parts.append(_rich_text({"type": "table", "cells": item}, separator=separator))
                continue
            text = _rich_text(item, separator=separator)
            if text:
                parts.append(text)
        return separator.join(parts)
    if hasattr(value, "to_dict"):
        return _rich_text(value.to_dict(), separator=separator)
    return ""


def rich_message(message):
    value = getattr(message, "rich_message", None)
    if value is None:
        api_kwargs = getattr(message, "api_kwargs", {})
        value = api_kwargs.get("rich_message")
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    return value


def _truncate(text, limit, marker):
    if len(text) <= limit:
        return text
    content_limit = limit - len(marker)
    if content_limit <= 0:
        return text[-limit:]
    return text[-content_limit:].lstrip() + marker


def _parent_text(message):
    if message is None:
        return ""
    return (getattr(message, "text", None) or getattr(message, "caption", None)
            or _rich_text(rich_message(message)))


def message_text(message, *, full=False):
    text = _parent_text(message).strip()
    if full:
        return text
    return _truncate(
        text,
        MAX_REPLY_CONTEXT_CHARS,
        "\n[Earlier reply content truncated]",
    )


def has_message_content(message):
    return bool(message_text(message) or rich_message(message))


def _person_label(user):
    if user is None:
        return "another participant"
    name = " ".join((getattr(user, "full_name", None) or "another participant").split())[:128]
    username = getattr(user, "username", None)
    if username:
        return f"{name} (@{username})"
    return name


def selected_quote(message):
    """Only Telegram's TextQuote identifies a selection. Never infer one from prose."""
    quote = getattr(message, "quote", None)
    text = getattr(quote, "text", None)
    if text:
        return text
    # PTB 22.8 keeps newer TextQuote fields in api_kwargs.
    extras = getattr(quote, "api_kwargs", None) or {}
    rich = getattr(quote, "rich_texts", None) or extras.get("rich_texts")
    return _rich_text(rich, separator="")


def reply_context(message):
    target = getattr(message, "reply_to_message", None) or getattr(message, "external_reply", None)
    sender = (getattr(target, "from_user", None) or getattr(target, "sender_user", None)
              or getattr(getattr(target, "origin", None), "sender_user", None))
    quote = selected_quote(message)
    fields = {
        "selected_quote": quote or None,
        "parent_message": (_parent_text(target) if quote else message_text(target)) or None,
        "parent_author": _person_label(sender) if sender else None,
    }
    if not quote and not fields["parent_message"] and rich_message(target):
        fields["unreadable_rich_parent"] = True
    return fields


def remember_group_activity(update, context):
    chat = update.effective_chat
    message = update.effective_message
    user = update.effective_user
    if (getattr(chat, "type", None) not in ("group", "supergroup")
            or getattr(user, "is_bot", False) or getattr(message, "has_protected_content", False)
            or not (getattr(message, "text", None) or getattr(message, "caption", None))
            or (getattr(message, "text", None) or "").startswith("/")):
        return
    if getattr(context, "chat_data", None) is None:
        return
    activity = context.chat_data.setdefault("group_activity_at", {})
    key = scope_key(update)
    activity[key] = time.monotonic()
    # Keep search carryover blocked for active histories, without retaining
    # a permanent watermark for every topic the bot has ever observed.
    if len(activity) > GROUP_DISCUSSION_MAX_MESSAGES:
        histories = context.chat_data.get("conversation_histories", {})
        inactive = next((old for old in activity if old != key and old not in histories), None)
        if inactive is not None:
            del activity[inactive]


def bot_trigger_handles(bot_username=None, aliases=BOT_ALIASES):
    handles = []
    seen = set()
    for raw in ((bot_username,) if bot_username else ()) + tuple(aliases or ()):
        handle = (raw or "").strip().lstrip("@")
        if not handle:
            continue
        key = handle.casefold()
        if key not in seen:
            seen.add(key)
            handles.append(handle)
    return tuple(handles)


def _trigger_alternation(bot_username=None, aliases=BOT_ALIASES):
    handles = bot_trigger_handles(bot_username, aliases)
    if not handles:
        return ""
    return "|".join(re.escape(handle) for handle in sorted(handles, key=len, reverse=True))


def contains_bot_trigger(text, bot_username=None, aliases=BOT_ALIASES):
    """Match the bot username or configured alias case-insensitively with strict boundaries."""
    if not text:
        return False
    alt = _trigger_alternation(bot_username, aliases)
    if not alt:
        return False
    if re.search(rf"(?<![\w@])@(?:{alt})(?!(?:\w|\.[A-Za-z]))", text, re.IGNORECASE):
        return True
    return bool(
        re.search(
            rf"(?<!\w)/[A-Za-z0-9_]+@(?:{alt})(?!(?:\w|\.[A-Za-z]))",
            text,
            re.IGNORECASE,
        )
    )


def strip_bot_triggers(text, bot_username=None, aliases=BOT_ALIASES):
    """Remove recognized bot mentions while preserving unrelated usernames and prose."""
    if not text:
        return ""
    alt = _trigger_alternation(bot_username, aliases)
    if not alt:
        return text.strip()
    pattern = re.compile(
        rf"(?<![\w@])@(?:{alt})(?!(?:\w|\.[A-Za-z]))",
        re.IGNORECASE,
    )
    cleaned_lines = []
    fence = None
    for line in text.splitlines():
        # Preserve the literal body, including blank lines and indentation.
        if fence:
            cleaned_lines.append(line)
            if line.strip() == fence:
                fence = None
            continue
        if pattern.search(line):
            parts = re.split(r"(\x60[^\x60]*\x60)", line)
            for i in range(0, len(parts), 2):
                if pattern.search(parts[i]):
                    prose = pattern.sub("", parts[i])
                    prose = re.sub(r"[ \t]+([,.;:!?])", r"\1", prose)
                    parts[i] = re.sub(r"[ \t]{2,}", " ", prose)
            updated = "".join(parts)
            if updated != line:
                line = re.sub(r"^[ \t]*[,:;]+[ \t]*", "", updated).strip()
                if not line:
                    continue
        if opening := re.match(r"^\s*(\x60{3,}|~{3,})", line):
            fence = opening[1]
        cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


def latest_request_text(text, bot_username=None):
    text = strip_bot_triggers(text or "", bot_username)
    text = _truncate(
        text,
        MAX_LATEST_REQUEST_CHARS,
        "\n[Earlier request content truncated]",
    )
    return text or "(The latest message only mentions the bot.)"


def topic_id(chat, message):
    """A reply thread is not necessarily a Telegram forum topic."""
    thread = getattr(message, "message_thread_id", None) or 0
    kind = getattr(chat, "type", None)
    if kind not in {"group", "supergroup"}:
        return thread
    if kind == "group" or getattr(chat, "is_forum", None) is False:
        return 0
    # General (topic 1) also carries arbitrary reply thread IDs. Only
    # Telegram's topic flag identifies a message inside a named topic.
    if getattr(message, "is_topic_message", False) and thread > 1:
        return thread
    return 0


def history_cutoff(message, received):
    # Telegram dates have second precision. IDs disambiguate messages in
    # the same second, and receipt time also bounds locally generated answers.
    date = getattr(message, "date", None)
    return min(received, int(date.timestamp()) + 0.999999) if date else received


def scope_key(update):
    chat = update.effective_chat
    message = update.effective_message
    if chat is None:
        raise ValueError("A chat is required for conversation state.")
    return chat.id, topic_id(chat, message)


def conversation_history(context, update):
    histories = context.chat_data.setdefault("conversation_histories", {})
    return histories.setdefault(scope_key(update), [])


class _ScopedConversationLock:
    def __init__(self, locks, key):
        self._locks = locks
        self._key = key
        entry = locks.get(key)
        if entry is None:
            entry = {"lock": asyncio.Lock(), "refs": 0}
            locks[key] = entry
        self._entry = entry
        self._entry["refs"] += 1
        self._acquired = False

    async def __aenter__(self):
        try:
            await self._entry["lock"].acquire()
            self._acquired = True
        except BaseException:
            self._release_ref()
            raise
        return self._entry["lock"]

    async def __aexit__(self, exc_type, exc, tb):
        try:
            if self._acquired:
                self._entry["lock"].release()
        finally:
            self._release_ref()
        return False

    def _release_ref(self):
        self._entry["refs"] -= 1
        if (
            self._entry["refs"] <= 0
            and not self._entry["lock"].locked()
            and self._locks.get(self._key) is self._entry
        ):
            self._locks.pop(self._key, None)


def conversation_lock(context, update, *, per_user=False):
    # Lock by conversation scope (chat + topic). This serializes mutations to
    # the same history while allowing independent chats/topics to proceed.
    # The per_user flag is accepted for compatibility but not used for global
    # user-wide locking.
    locks = context.application.bot_data.setdefault(
        "conversation_locks",
        {},
    )
    key = scope_key(update)
    return _ScopedConversationLock(locks, key)


def conversation_version(context, update):
    versions = context.chat_data.setdefault("conversation_versions", {})
    return versions.get(scope_key(update), 0)


def history_messages(history):
    selected = []
    used_chars = 0
    for turn in reversed(history[-MAX_HISTORY_TURNS:]):
        user_message = turn["user"]
        assistant_message = turn["assistant"]
        turn_chars = sum(
            len(message.get("content", ""))
            for message in (user_message, assistant_message)
            if isinstance(message.get("content"), str)
        )
        if selected and used_chars + turn_chars > MAX_HISTORY_CHARS:
            break
        selected.append(turn)
        used_chars += turn_chars

    messages = []
    for turn in reversed(selected):
        messages.extend((turn["user"], turn["assistant"]))
    return messages


def lookup_history(history, update, context):
    """Never turn someone else's group conversation into an outbound query."""
    def request_for(turn):
        if turn.get("lookup_query"):
            request = {"role": "user", "content": turn["lookup_query"], "previous_search": True}
            if turn.get("lookup_plan"):
                request["lookup_plan"] = turn["lookup_plan"]
            return request
        return turn["user"]

    message = update.effective_message
    if getattr(message, "quote", None):
        return []
    parent = getattr(message, "reply_to_message", None) or getattr(message, "external_reply", None)
    if parent is not None:
        if getattr(parent, "has_protected_content", False):
            return []
        author = getattr(getattr(parent, "from_user", None), "id", None)
        if author and author == getattr(context.bot, "id", None):
            # Never search the bot's prose. Resolve an exact delivered reply
            # back to the original speaker's question in this conversation.
            target = getattr(parent, "message_id", None)
            speaker = speaker_key(update)
            for turn in reversed(history):
                if target and target in turn.get("answer_ids", ()):
                    return [request_for(turn)] if speaker and speaker == turn.get("speaker") else []
            return []
        if getattr(update.effective_chat, "type", None) in {"group", "supergroup"}:
            # Reply text is model context, not permission to send another
            # member's words to public search. Delivered research has its own scope.
            author_id = getattr(getattr(parent, "from_user", None), "id", None)
            if (not author_id or author_id != speaker_key(update)
                    or getattr(parent, "sender_chat", None) or getattr(parent, "has_protected_content", False)):
                return []
        text = message_text(parent)
        if text and len(text) <= 140 and "\n" not in text:
            return [{"role": "user", "content": f"Latest message from conversation:\n{text}"}]
        return []
    speaker = speaker_key(update)
    if speaker is None:
        return []
    recent = []
    last = history[-1] if history else None
    if last and last.get("at") is not None:
        activity = context.chat_data.get("group_activity_at", {})
        if activity.get(scope_key(update), 0) > last["at"]:
            return []
    for turn in reversed(history):
        if turn.get("speaker") != speaker:
            break
        recent.append(request_for(turn))
    return list(reversed(recent))


def speaker_key(update):
    sender_chat = getattr(getattr(update, "effective_message", None), "sender_chat", None)
    if sender_chat is not None:
        return ("chat", sender_chat.id)
    return getattr(getattr(update, "effective_user", None), "id", None)


def record_turn(history, user_message, answer, *, speaker=None, at=None,
                message_id=None, answer_ids=(), lookup_query="", lookup_plan=None):
    user_content = user_message["content"]
    if len(user_content) > MAX_TURN_CHARS:
        user_content = _truncate(
            user_content,
            MAX_TURN_CHARS,
            "\n[Earlier request context truncated]",
        )
    if len(answer) > MAX_TURN_CHARS:
        marker = "\n[Middle of earlier answer omitted]"
        half = (MAX_TURN_CHARS - len(marker)) // 2
        answer = (
            answer[:half]
            + marker
            + answer[-half:]
        )
    history.append({
        "at": time.monotonic() if at is None else at,
        "speaker": speaker,
        "message_id": message_id,
        "answer_ids": answer_ids,
        "lookup_query": lookup_query,
        "lookup_plan": lookup_plan,
        "answered_at": time.time(),
        "user": {"role": "user", "content": user_content},
        "assistant": {"role": "assistant", "content": answer},
    })
    history.sort(key=lambda turn: turn.get("at") or 0)
    del history[:-MAX_HISTORY_TURNS]


def reset_conversation(context, update):
    from services.group_memory import clear_discussion

    histories = context.chat_data.get("conversation_histories", {})
    key = scope_key(update)
    versions = context.chat_data.setdefault("conversation_versions", {})
    versions[key] = versions.get(key, 0) + 1
    histories.pop(key, None)
    pending_scripts = context.chat_data.get("recordings", {})
    for recording in tuple(pending_scripts):
        if recording[0] == key:
            del pending_scripts[recording]
    recent = context.chat_data.get("recent_recordings", {})
    for recording in tuple(recent):
        if recording[0] == key:
            recent.pop(recording)[2].cancel()
    clear_discussion(context.chat_data, key)
    if getattr(update.effective_chat, "type", None) in {"group", "supergroup"}:
        message_id = getattr(update.effective_message, "message_id", None)
        if message_id:
            cutoffs = context.chat_data.setdefault("discussion_after", {})
            cutoffs[key] = max(cutoffs.get(key, 0), message_id)
    pending = context.chat_data.get("pending_images", {}).pop(key, None)
    if pending:
        pending[1].cancel()
    context.chat_data.get("group_activity_at", {}).pop(key, None)
    store = getattr(getattr(context, "application", None), "bot_data", {}).get("research_memory")
    if store is not None:
        store.clear_scope(chat_id=key[0], thread_id=key[1])
