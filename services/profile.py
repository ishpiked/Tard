import asyncio
import base64
import json
import logging
import re

from telegram.error import TelegramError

from config.settings import MAX_PROFILE_PHOTO_BYTES
from services.intent import conversation_cue

logger = logging.getLogger(__name__)

_PROFILE_PHOTO_TARGET = (
    r"(?:"
    r"pfp|(?:my|their|his|her) dp|display picture|profile\s*(?:photo|picture|avatar)"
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
    r"retrieve|fetch|download|use|rate|review|critique|roast|caption|match|improve|suggest|can|could|would|please"
    r")"
)
_PROFILE_PHOTO_REQUEST = re.compile(
    rf"\b{_PROFILE_PHOTO_ACTION}\b[^.!?]*"
    rf"\b{_PROFILE_PHOTO_TARGET}\b"
    rf"|"
    rf"\b{_PROFILE_PHOTO_TARGET}\b[^.!?]*"
    rf"\b(?:what|who|which|where|describe|analyze|inspect|look|see|"
    rf"check|tell|identify|explain|read|compare|show|open|view|find|"
    rf"retrieve|fetch|download|use|rate|review|critique|roast|caption|match|improve|suggest|please)\b",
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
    if not isinstance(text, str) or conversation_cue(text) == "editing" or re.search(
        r"\b(?:how (?:can|do) i (?:change|set|remove|hide)|(?:don't|do not|never) (?:access|use|read|check|look))\b",
        text, re.I,
    ):
        return False
    return bool(_PROFILE_PHOTO_REQUEST.search(text) or re.fullmatch(
        r"\s*(?:my |their |his |her )?(?:pfp|dp|avatar|profile picture)\s*\?+\s*", text, re.I
    ))


def photo_followup(request, prior_messages):
    if not prior_messages or not re.search(
        r"\b(?:crop|framing|background|lighting|contrast|colou?rs?|expression|outfit|"
        r"what (?:else|is|do you see) in (?:it|that)|zoom in)\b", request, re.I
    ) or re.search(r"\b(?:don't|do not|never|without)\b", request, re.I):
        return False
    previous = next((m["content"] for m in reversed(prior_messages) if m["role"] == "user"), "")
    return profile_photo_requested(previous.split(":\n")[-1])


async def relevant_bio(update, context, request):
    chat = getattr(update, "effective_chat", None)
    user = update.effective_user
    if (update.guest_message is not None or getattr(chat, "type", None) != "private"
            or user is None or chat.id != user.id or not hasattr(context.bot, "get_chat")):
        return None
    if not re.search(
        r"\b(?:my (?:telegram )?(?:bio|profile(?! (?:photo|picture|image|avatar))|interests|background)|about me|"
        r"based on (?:me|what you know)|personalize (?:it|this)|tailor (?:it|this) to me)\b",
        request, re.I,
    ) or re.search(r"\b(?:don't|do not|ignore|without|never)\b", request, re.I):
        return None
    try:
        details = await asyncio.wait_for(context.bot.get_chat(chat_id=chat.id), 1.5)
    except (TelegramError, asyncio.TimeoutError):
        return None
    bio = getattr(details, "bio", None)
    return bio.strip()[:512] if isinstance(bio, str) else None


async def _profile_image_part(user_id, context):
    try:
        photos = await context.bot.get_user_profile_photos(
            user_id=user_id,
            limit=1,
        )
        if not photos.photos or not photos.photos[0]:
            return None

        candidates = [photo for photo in photos.photos[0]
                      if (getattr(photo, "file_size", None) or 0) <= MAX_PROFILE_PHOTO_BYTES]
        if not candidates:
            logger.warning("Telegram profile image exceeds the size limit.")
            return None

        photo = max(candidates, key=lambda item: getattr(item, "width", 0) * getattr(item, "height", 0))
        file = await context.bot.get_file(photo.file_id)
        image_bytes = await file.download_as_bytearray()
    except TelegramError as error:
        logger.warning(
            "Could not retrieve Telegram profile image (%s).",
            type(error).__name__,
        )
        return None

    if not image_bytes or len(image_bytes) > MAX_PROFILE_PHOTO_BYTES:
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
        user = getattr(external, "sender_user", None) or getattr(getattr(external, "origin", None), "sender_user", None)
    if user is None or getattr(user, "is_bot", False) or user.id in {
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

    message = update.effective_message or update.guest_message
    request = getattr(message, "text", None) or getattr(message, "caption", "") or ""
    if target == "requester" and re.search(r"\b(?:their|his|her) (?:pfp|dp|avatar|photo|picture|profile)\b", request, re.I) and not re.search(
        r"\b(?:my|mine|both)\b", request, re.I
    ):
        return {"content": "The request concerns the replied-to person's photo only."}
    if target == "replied_to" and not re.search(
        r"\b(?:their|his|her|them|him|this person|replied[ -]to|both)\b", request, re.I
    ):
        return {"content": "No request to access the other person's photo."}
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
