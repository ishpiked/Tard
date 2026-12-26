"""Short-lived Telegram image references for the current request."""

import asyncio
import base64
import re

from telegram.error import TelegramError

from services.intent import conversation_cue


MAX_IMAGE_BYTES = 5 * 1024 * 1024
_MIME = {"image/jpeg", "image/png", "image/webp"}
_PENDING_SECONDS = 120
_VISUAL_FOLLOWUP = re.compile(
    r"\b(?:this|that|these|those|here|image|pic|photo|screenshot|"
    r"solve|fix|error|answer|translate|read|click|reply|thoughts)\b|"
    r"^\s*(?:why|how come|how|what is it|explain it|is it real|what do you think)\W*$",
    re.I,
)


class ImageUnavailable(Exception):
    """Only user-safe explanations belong in this exception."""


def image_file(message):
    photos = getattr(message, "photo", None)
    if photos:
        usable = [item for item in photos if (item.file_size or 0) <= MAX_IMAGE_BYTES]
        return max(usable or photos, key=lambda item: item.width * item.height)
    document = getattr(message, "document", None)
    if document and document.mime_type in _MIME:
        return document
    return None


def request_image(message):
    direct = image_file(message)
    if direct:
        return direct
    parent = getattr(message, "reply_to_message", None) or getattr(message, "external_reply", None)
    return image_file(parent)


def pending_image(update, context, key, request):
    """Consume an uncaptioned private upload once, without retaining image bytes."""
    if update.effective_chat.type != "private":
        return None
    message = update.effective_message
    current = image_file(message)
    if not current and not context.chat_data.get("pending_images"):
        return None
    pending = context.chat_data.setdefault("pending_images", {})
    previous = pending.pop(key, None)
    if previous:
        previous[1].cancel()
    if current and not request.strip():
        timer = asyncio.get_running_loop().call_later(_PENDING_SECONDS, pending.pop, key, None)
        pending[key] = (current, timer)
    elif (previous and not current and not getattr(message, "reply_to_message", None)
          and not getattr(message, "external_reply", None) and not getattr(message, "quote", None)
          and conversation_cue(request) not in {"listening", "acknowledgement"}
          and _VISUAL_FOLLOWUP.search(request)):
        return previous[0]
    return None


def explicit_lookup(text):
    # Automatic price/compare triggers often refer to visible content.
    return bool(re.search(r"\b(?:search|look up|browse|google|check online|find sources|"
                          r"research|fact[ -]?check)\b", text, re.I))


def _mime(data):
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    raise ImageUnavailable("I couldn't read that file. Please send a JPEG, PNG or WebP image.")


async def _download(bot, media):
    if (media.file_size or 0) > MAX_IMAGE_BYTES:
        raise ImageUnavailable("Please send a smaller image, up to 5 MB.")
    file = await bot.get_file(media.file_id)
    if (getattr(file, "file_size", None) or 0) > MAX_IMAGE_BYTES:
        raise ImageUnavailable("Please send a smaller image, up to 5 MB.")
    return await file.download_as_bytearray()


async def attach_image(message, bot, media):
    try:
        data = await asyncio.wait_for(_download(bot, media), timeout=6)
    except (TelegramError, asyncio.TimeoutError, OSError, ValueError):
        raise ImageUnavailable("I couldn't open the image. Please resend it.") from None
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageUnavailable("Please send a smaller image, up to 5 MB.")
    mime = _mime(data)
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": message["content"]},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
        ],
    }
