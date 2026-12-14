import asyncio
import base64
import json
import logging
import re

from telegram.error import TelegramError

from config.settings import MAX_PROFILE_PHOTO_BYTES

logger = logging.getLogger(__name__)

_PROFILE_PHOTO_TARGET = (
    r"(?:"
    r"profile\s*(?:photo|picture|avatar)"
    r"|(?:my|our|his|her|their|your|replied[- ]to)"
    r"\s+(?:profile\s*)?(?:photo|picture|avatar)"
    r"|(?:photo|picture|avatar)\s+(?:of|for)\s+"
    r"(?:me|my|our|him|her|them|you)"
    r")"
)
_PROFILE_PHOTO_ACTION = (
    r"(?:"
    r"what|who|which|where|how|why|describe|analyze|inspect|look|see|"
    r"check|tell|identify|explain|read|compare|show|open|view|find|"
    r"retrieve|fetch|download|use|can|could|would|please"
    r")"
)
_PROFILE_PHOTO_REQUEST = re.compile(
    rf"\b{_PROFILE_PHOTO_ACTION}\b[^.!?]*"
    rf"\b{_PROFILE_PHOTO_TARGET}\b"
    rf"|"
    rf"\b{_PROFILE_PHOTO_TARGET}\b[^.!?]*"
    rf"\b(?:what|who|which|where|describe|analyze|inspect|look|see|"
    rf"check|tell|identify|explain|read|compare|show|open|view|find|"
    rf"retrieve|fetch|download|use|please)\b",
    re.IGNORECASE,
)

PROFILE_PHOTO_TOOL = {
    "type": "function",
    "function": {
        "name": "get_profile_photo",
        "description": (
            "Retrieve a profile photo only when seeing it is necessary to "
            "answer the user's request. Never call for routine text requests."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["requester", "replied_to"],
                    "description": "Whose profile photo is relevant.",
                },
            },
            "required": ["target"],
            "additionalProperties": False,
        },
    },
}


def profile_photo_requested(text):
    return isinstance(text, str) and bool(
        _PROFILE_PHOTO_REQUEST.search(text)
    )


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


def _profile_target(target, update, context):
    if target == "requester":
        return update.effective_user, "requester"

    message = update.effective_message or update.guest_message
    replied = getattr(message, "reply_to_message", None)
    user = getattr(replied, "from_user", None)
    if user is None:
        external = getattr(message, "external_reply", None)
        user = getattr(external, "sender_user", None)
    if user is None or user.id in {
        getattr(update.effective_user, "id", None),
        getattr(context.bot, "id", None),
    }:
        return None, "replied-to person"
    return user, "replied-to person"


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
    if target not in {"requester", "replied_to"}:
        return {
            "content": "The requested profile photo could not be identified.",
        }

    user, label = _profile_target(target, update, context)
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
