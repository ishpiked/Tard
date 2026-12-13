import asyncio
import base64
import json
import logging
import re

from telegram.constants import ChatType
from telegram.error import TelegramError

from config.settings import MAX_PROFILE_PHOTO_BYTES

logger = logging.getLogger(__name__)

_SELF_PROFILE_PHOTO = (
    r"(?:my\s+(?:own\s+)?(?:profile\s+)?"
    r"(?:photo|picture|image|avatar)|"
    r"(?:photo|picture|image|avatar)\s+of\s+me)"
)
_REQUESTER_PHOTO_REQUEST = re.compile(
    r"\b(?:analy[sz]e|describe|inspect|look at|review|"
    r"what(?:'s| is)\b.{0,25}\b(?:in|on))\b"
    rf"[\s\S]{{0,80}}\b{_SELF_PROFILE_PHOTO}\b"
    rf"|\b{_SELF_PROFILE_PHOTO}\b"
    r"[\s\S]{0,80}\b(?:analy[sz]e|describe|inspect|look at|review|show|"
    r"contain)\b",
    re.IGNORECASE,
)
_NEGATED_PHOTO_REQUEST = re.compile(
    r"\b(?:don't|do not|never|not|without|no)\b"
    r"[\s\S]{0,60}\b(?:profile\s+)?(?:photo|picture|image|avatar)\b"
    r"|\b(?:profile\s+)?(?:photo|picture|image|avatar)\b"
    r"[\s\S]{0,40}\b(?:don't|do not|never|not|without|no)\b",
    re.IGNORECASE,
)

PROFILE_PHOTO_TOOL = {
    "type": "function",
    "function": {
        "name": "get_profile_photo",
        "description": (
            "Retrieve only the requesting user's own profile photo after "
            "they explicitly ask for photo analysis. Never retrieve a "
            "replied-to person's photo."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["requester"],
                    "description": "The requesting user only.",
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
}


async def _profile_image_part(user_id, context):
    try:
        photos = await context.bot.get_user_profile_photos(
            user_id=user_id,
            limit=1,
        )
        if not photos.photos or not photos.photos[0]:
            return None

        photo = photos.photos[0][0]
        if photo.file_size and photo.file_size > MAX_PROFILE_PHOTO_BYTES:
            logger.warning("Telegram profile image exceeds the size limit.")
            return None

        file = await context.bot.get_file(photo.file_id)
        image_bytes = await file.download_as_bytearray()
    except TelegramError as error:
        logger.warning(
            "Could not retrieve Telegram profile image (%s).",
            type(error).__name__,
        )
        return None

    if len(image_bytes) > MAX_PROFILE_PHOTO_BYTES:
        logger.warning("Telegram profile image exceeds the size limit.")
        return None

    image_data = base64.b64encode(image_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/jpeg;base64,{image_data}",
        },
    }


def requester_photo_consent(update):
    if getattr(update, "guest_message", None) is not None:
        return False
    chat = getattr(update, "effective_chat", None)
    if chat is None or chat.type != ChatType.PRIVATE:
        return False
    message = getattr(update, "effective_message", None)
    if message is None or getattr(message, "business_connection_id", None):
        return False
    text = (
        getattr(message, "text", None)
        or getattr(message, "caption", None)
        or ""
    )
    return bool(
        _REQUESTER_PHOTO_REQUEST.search(text)
        and not _NEGATED_PHOTO_REQUEST.search(text)
    )


async def execute_profile_photo_tool(tool_call, update, context):
    name = tool_call.get("name")
    if name != "get_profile_photo":
        return {
            "content": "This requested context tool is unavailable.",
        }

    try:
        arguments = json.loads(tool_call.get("arguments", "{}"))
    except (TypeError, json.JSONDecodeError):
        return {
            "content": "The requested profile photo could not be identified.",
        }

    target = arguments.get("target") if isinstance(arguments, dict) else None
    if target != "requester":
        return {
            "content": "Only the requesting user's profile photo is available.",
        }

    if not requester_photo_consent(update):
        return {
            "content": (
                "Profile photo lookup requires an explicit request in a "
                "private chat."
            ),
        }

    user = update.effective_user
    label = "requester"
    if user is None:
        return {
            "content": f"No {label} profile photo is available in this update.",
        }

    try:
        image = await asyncio.wait_for(
            _profile_image_part(user.id, context),
            timeout=5,
        )
    except asyncio.TimeoutError:
        logger.warning("Telegram profile image retrieval timed out.")
        image = None

    if image is None:
        return {
            "content": f"No {label} profile photo is available in this update.",
        }
    return {
        "content": f"The {label} profile photo is attached in a separate message.",
        "image": image,
        "image_context": f"Relevant profile photo for the {label}.",
    }
