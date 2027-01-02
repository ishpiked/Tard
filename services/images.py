"""Short-lived Telegram image references for the current request."""

import asyncio
import base64
import io
import re

from PIL import Image, ImageOps
from telegram.error import TelegramError

from services.intent import conversation_cue


MAX_IMAGE_BYTES = 5 * 1024 * 1024
_MAX_PIXELS = 24_000_000
_MAX_SIDE = 1600
_PENDING_SECONDS = 120
_VISUAL_FOLLOWUP = re.compile(
    r"\b(?:this|that|these|those|here|image|pic|photo|screenshot|"
    r"solve|fix|error|answer|translate|read|click|reply|thoughts|ocr|"
    r"transcribe|extract|describe|diagram|equation|handwriting|written|identify)\b|"
    r"\b(?:what(?:'s| is| does)|who is|where is|how (?:do|can) I) it\b|"
    r"\b(?:what do you see|can you see|rate it|which one)\b|"
    r"^\s*(?:please |can you )?(?:explain|summari[sz]e)(?: it)?\W*$|"
    r"^\s*(?:why|how come|how|what is it|explain it|is it real|what do you think)\W*$",
    re.I,
)


class ImageUnavailable(Exception):
    """Only user-safe explanations belong in this exception."""


def photo_sizes(photos, limit=MAX_IMAGE_BYTES):
    usable = [item for item in photos if (getattr(item, "file_size", None) or 0) <= limit]
    return tuple(sorted(usable, key=lambda item: item.width * item.height, reverse=True)[:3])


def _candidates(message):
    photos = getattr(message, "photo", None)
    if photos:
        return photo_sizes(photos) or (photos[0],)
    document = getattr(message, "document", None)
    mime = (getattr(document, "mime_type", None) or "").split(";")[0].strip().lower()
    name = (getattr(document, "file_name", None) or "").lower()
    if mime.startswith("image/") or (
        mime in {"", "application/octet-stream"} and name.endswith((".jpg", ".jpeg", ".png", ".webp"))
    ):
        return (document,)
    return ()


def image_file(message):
    candidates = _candidates(message)
    return candidates[0] if candidates else None


def request_image(message):
    direct = _candidates(message)
    if direct:
        return direct
    parent = getattr(message, "reply_to_message", None) or getattr(message, "external_reply", None)
    return _candidates(parent)


def pending_image(update, context, key, request):
    """Consume an uncaptioned private upload once, without retaining image bytes."""
    if update.effective_chat.type != "private":
        return None
    message = update.effective_message
    current = _candidates(message)
    if not current and not context.chat_data.get("pending_images"):
        return None
    pending = context.chat_data.setdefault("pending_images", {})
    previous = pending.pop(key, None)
    if previous:
        previous[1].cancel()
    if current and not request.strip() and not getattr(message, "has_protected_content", False):
        timer = asyncio.get_running_loop().call_later(_PENDING_SECONDS, pending.pop, key, None)
        pending[key] = (current, timer)
    elif (previous and not current and not getattr(message, "reply_to_message", None)
          and not getattr(message, "external_reply", None) and not getattr(message, "quote", None)
          and not getattr(message, "document", None)
          and not re.search(r"(?i)https?://|(?:youtube\.com|youtu\.be)/", request)
          and conversation_cue(request) not in {"listening", "acknowledgement"}
          and _VISUAL_FOLLOWUP.search(request)):
        return previous[0]
    return None


def explicit_lookup(text):
    # Automatic price/compare triggers often refer to visible content.
    return bool(re.search(
        r"\b(?:search|look (?:up|this up|that up|it up)|browse|google|check online|confirm online|"
        r"find sources|research|fact[ -]?check|verify|is (?:this|that|it)(?: \w{1,20})? (?:true|real|fake|legit|ai)|"
        r"what(?:'s| is) the source|where is this from|when did this happen)\b",
        text, re.I,
    ))


def _prepare_image(data, *, article=False):
    """Decode off the event loop, honor camera rotation and drop embedded metadata."""
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
            if article and (min(source.size) < 120 or max(source.size) > min(source.size) * 8
                            or source.width * source.height > _MAX_PIXELS or getattr(source, "is_animated", False)):
                raise ImageUnavailable("Unsuitable article image.")
            if source.width * source.height > _MAX_PIXELS:
                raise ImageUnavailable("That image is too large. Please send a smaller copy.")
            source.thumbnail((_MAX_SIDE, _MAX_SIDE), Image.Resampling.LANCZOS)
            image = ImageOps.exif_transpose(source)
            alpha = image.has_transparency_data
            if alpha:
                image = image.convert("RGBA")
                alpha = image.getchannel("A").getextrema()[0] < 255
                if not alpha:
                    image = image.convert("RGB")
            else:
                image = image.convert("RGB")
            image.info.clear()
            output = io.BytesIO()
            kind = "JPEG" if source.format == "JPEG" or (article and not alpha) else "PNG"
            save_kwargs = {"quality": 92} if kind == "JPEG" else {}
            image.save(output, format=kind, **save_kwargs)
            if output.tell() > MAX_IMAGE_BYTES:
                if alpha:
                    background = Image.new("RGB", image.size, "white")
                    background.paste(image, mask=image.getchannel("A"))
                    image = background
                output = io.BytesIO()
                kind = "JPEG"
                image.save(output, format=kind, quality=90)
    except (Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        raise ImageUnavailable("I couldn't read that file. Please send a JPEG, PNG or WebP image.") from None
    encoded = base64.b64encode(output.getbuffer()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{kind.lower()};base64,{encoded}"}}


async def _download(bot, media, limit):
    size_error = f"Please send a smaller image, up to {limit // (1024 * 1024)} MB."
    if (getattr(media, "file_size", None) or 0) > limit:
        raise ImageUnavailable(size_error)
    file = await bot.get_file(media.file_id)
    if (getattr(file, "file_size", None) or 0) > limit:
        raise ImageUnavailable(size_error)
    data = await file.download_as_bytearray()
    if len(data) > limit:
        raise ImageUnavailable(size_error)
    return await asyncio.to_thread(_prepare_image, data)


async def image_part(bot, candidates, limit=MAX_IMAGE_BYTES):
    error = ImageUnavailable("I couldn't open the image. Please resend it.")
    deadline = asyncio.get_running_loop().time() + 8
    for media in candidates:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            break
        try:
            return await asyncio.wait_for(_download(bot, media, limit), min(6, remaining))
        except ImageUnavailable as exc:
            error = exc
        except (TelegramError, asyncio.TimeoutError, OSError, ValueError):
            continue
    raise error


async def attach_image(message, bot, media):
    image = await image_part(bot, media if isinstance(media, tuple) else (media,))
    return {
        "role": "user",
        "content": [{"type": "text", "text": message["content"]}, image],
    }
