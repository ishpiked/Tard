import re
from dataclasses import dataclass

from telegram import Update
from telegram.constants import ChatType
from telegram.ext import ContextTypes

from config.settings import TARD_USERNAME_ALIAS_VERIFIED
from services.conversation import has_message_content


_CODE_SPAN = re.compile(r"```[\s\S]*?(?:```|$)|`[^`\n]*(?:`|$)")
_URL = re.compile(
    r"(?i)(?:\b(?:https?://|www\.)[^\s<>]+|"
    r"\b(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/[^\s<>]*)?)"
)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_MASKED_ENTITY_TYPES = {
    "code",
    "pre",
    "url",
    "text_link",
    "text_mention",
    "email",
}


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str

    def __bool__(self):
        return self.accepted

    def __eq__(self, other):
        if isinstance(other, bool):
            return self.accepted == other
        return super().__eq__(other)


async def get_bot_username(context: ContextTypes.DEFAULT_TYPE):
    username = context.bot.username
    if not username:
        username = (await context.bot.get_me()).username
    return username


def _matches_bot_username(value, bot_username):
    return bool(
        value
        and bot_username
        and value.casefold() == bot_username.casefold()
    )


def _verified_usernames(bot_username):
    usernames = [bot_username] if bot_username else []
    if TARD_USERNAME_ALIAS_VERIFIED:
        usernames.append("tard")
    return tuple(dict.fromkeys(
        username.casefold()
        for username in usernames
        if username
    ))


def _utf16_index(text, offset):
    units = 0
    for index, character in enumerate(text):
        if units >= offset:
            return index
        units += 2 if ord(character) > 0xFFFF else 1
    return len(text)


def _mask_ranges(text, ranges):
    characters = list(text)
    for start, end in ranges:
        for index in range(max(start, 0), min(end, len(characters))):
            if characters[index] not in "\r\n":
                characters[index] = " "
    return "".join(characters)


def _addressable_text(message, text):
    ranges = []
    entities = (
        getattr(message, "entities", None)
        or getattr(message, "caption_entities", None)
        or ()
    )
    for entity in entities:
        if getattr(entity, "type", None) not in _MASKED_ENTITY_TYPES:
            continue
        start = _utf16_index(text, getattr(entity, "offset", 0))
        end = _utf16_index(
            text,
            getattr(entity, "offset", 0) + getattr(entity, "length", 0),
        )
        ranges.append((start, end))
    masked = _mask_ranges(text, ranges)
    masked = _CODE_SPAN.sub(" ", masked)
    masked = _URL.sub(" ", masked)
    return _EMAIL.sub(" ", masked)


def _mention_pattern(usernames):
    if not usernames:
        return None
    alternatives = "|".join(re.escape(username) for username in usernames)
    return re.compile(
        rf"(?<![\w@])@(?:{alternatives})(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )


def _mentioned_by_entity(message, bot_username, bot_id=None):
    text = message.text or ""
    entities = getattr(message, "entities", None) or ()
    for entity in entities:
        entity_type = getattr(entity, "type", None)
        if entity_type == "mention":
            continue
        elif entity_type in ("bot_command", "text_mention"):
            # bot_command can be /cmd@BotName; text_mention targets a user object.
            if entity_type == "text_mention":
                user = getattr(entity, "user", None)
                if user is not None and getattr(user, "id", None) == bot_id:
                    return True
                continue
            start = _utf16_index(text, getattr(entity, "offset", 0))
            end = _utf16_index(
                text,
                getattr(entity, "offset", 0)
                + getattr(entity, "length", 0),
            )
            command = text[start:end]
            if "@" in command:
                _, mention = command.rsplit("@", 1)
                if _matches_bot_username(mention, bot_username):
                    return True
    return False


def strip_bot_mention(text, bot_username, message=None):
    if not text or not bot_username:
        return None
    usernames = _verified_usernames(bot_username)
    mention = _mention_pattern(usernames)
    if mention is None:
        return None
    safe_text = _addressable_text(message, text) if message is not None else _EMAIL.sub(
        " ",
        _URL.sub(" ", _CODE_SPAN.sub(" ", text)),
    )
    if mention.search(safe_text) is None:
        return None
    spans = [match.span() for match in mention.finditer(safe_text)]
    return _mask_ranges(text, spans).strip().lstrip(" \t\r\n.,!?;:").strip()


async def is_addressed(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat = update.effective_chat
    message = update.effective_message
    if chat is None or message is None:
        return Decision(False, "missing_chat_or_message")

    if chat.type not in (ChatType.GROUP, ChatType.SUPERGROUP):
        return Decision(True, "private_or_direct_chat")

    replied_message = message.reply_to_message
    if replied_message is not None:
        sender = replied_message.from_user
        if (
            sender is not None
            and sender.id == context.bot.id
            and has_message_content(replied_message)
        ):
            return Decision(True, "reply_to_bot_message")

    bot_username = await get_bot_username(context)
    if not bot_username:
        return Decision(False, "missing_bot_username")
    if not message.text:
        return Decision(False, "missing_text")

    if _mentioned_by_entity(message, bot_username, context.bot.id):
        return Decision(True, "mention_entity")

    usernames = _verified_usernames(bot_username)
    mention = _mention_pattern(usernames)
    addressable_text = _addressable_text(message, message.text)
    command_mention = re.search(
        rf"(?<!\w)/[A-Za-z0-9_]+@{re.escape(bot_username)}(?!\w)",
        message.text,
        re.IGNORECASE,
    )
    if (
        mention is not None and mention.search(addressable_text) is not None
    ) or command_mention is not None:
        return Decision(True, "mention_text")
    return Decision(False, "not_addressed")
