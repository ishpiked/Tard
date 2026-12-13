from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from services.addressing import is_addressed


async def set_zone(update, context):
    if not await is_addressed(update, context):
        return
    name = " ".join(context.args)
    try:
        zone = ZoneInfo(name)
    except (ValueError, ZoneInfoNotFoundError):
        await update.message.reply_text("Use an IANA timezone such as /timezone Asia/Kolkata.")
        return
    context.user_data["timezone"] = zone.key
    await update.message.reply_text(f"Using {zone.key} for news until the next restart.")
