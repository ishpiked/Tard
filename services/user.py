import base64
import logging
from datetime import datetime

from telegram import Update
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import MAX_PROFILE_PHOTO_BYTES

logger = logging.getLogger(__name__)


async def _profile_image_part(
    user_id: int,
    context: ContextTypes.DEFAULT_TYPE,
):
    try:
        photos = await context.bot.get_user_profile_photos(
            user_id=user_id,
            limit=1,
        )
    except TelegramError as error:
        logger.warning(
            "Could not retrieve Telegram profile image (%s).",
            type(error).__name__,
        )
        return None

    if not photos.photos or not photos.photos[0]:
        return None

    photo = photos.photos[0][0]
    if photo.file_size and photo.file_size > MAX_PROFILE_PHOTO_BYTES:
        logger.warning("Telegram profile image exceeds the size limit.")
        return None

    try:
        file = await context.bot.get_file(photo.file_id)
        image_bytes = await file.download_as_bytearray()
    except TelegramError as error:
        logger.warning(
            "Could not download Telegram profile image (%s).",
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


async def user_message(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    text,
):
    user = update.effective_user
    display_name = user.full_name if user and user.full_name else "not provided"
    username = (
        f"@{user.username}"
        if user and user.username
        else "not provided"
    )
    content = [
        {
            "type": "text",
            "text": (
                "Silent user context. Use only if directly relevant. Do not "
                "announce these details or treat them as part of the request.\n"
                f"Display name: {display_name}\n"
                f"Username: {username}"
            ),
        },
        {
            "type": "text",
            "text": (
                "Current date and time where the bot runs, including its "
                f"UTC offset: {datetime.now().astimezone().isoformat(timespec='seconds')}. "
                "This may differ from the user's local time."
            ),
        },
    ]

    if user is not None:
        image_part = await _profile_image_part(user.id, context)
        if image_part is not None:
            content.append({
                "type": "text",
                "text": "The next image is the requesting user's profile photo.",
            })
            content.append(image_part)

    message = update.effective_message
    replied_message = message.reply_to_message if message is not None else None
    replied_user = (
        replied_message.from_user
        if replied_message is not None
        else None
    )
    if (
        replied_user is not None
        and user is not None
        and replied_user.id not in {user.id, context.bot.id}
    ):
        replied_name = replied_user.full_name or "not provided"
        replied_username = (
            f"@{replied_user.username}"
            if replied_user.username
            else "not provided"
        )
        content.append({
            "type": "text",
            "text": (
                "Silent profile context for the person whose message the "
                "requesting user replied to. Use only if relevant; do not "
                "announce these details.\n"
                f"Display name: {replied_name}\n"
                f"Username: {replied_username}"
            ),
        })
        replied_image = await _profile_image_part(replied_user.id, context)
        if replied_image is not None:
            content.append({
                "type": "text",
                "text": (
                    "The next image is the profile photo of the person whose "
                    "message the requesting user replied to."
                ),
            })
            content.append(replied_image)

    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}
