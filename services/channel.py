"""Private operator notifications, independent of conversations and model calls."""

import asyncio
import re
import sqlite3
from contextlib import closing
from datetime import timezone
from html import escape

from telegram.constants import ChatType
from telegram.error import RetryAfter

from services.messaging import is_valid_rich_html, retry_seconds, rich_message_payload


def _label(value):
    # Keep untrusted names on one line and prevent direction overrides.
    value = re.sub(r"[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]", " ", value or "")
    return escape(" ".join(value.split())[:256] or "Unknown")


def event_html(event, actor, date, group=None):
    stamp = date.astimezone(timezone.utc)
    user_id = int(actor.id)
    person = f"<b>{_label(actor.full_name)}</b>"
    if re.fullmatch(r"[A-Za-z0-9_]+", actor.username or ""):
        # Bind the handle to the account that triggered the event, even after a rename.
        person += f' · <a href="tg://user?id={user_id}">@{actor.username}</a>'
    person += f"<br/>User ID · <code>{user_id}</code>"
    if group is None:
        body = f"<blockquote>{person}</blockquote>"
    else:
        action = "Added by" if event == "Bot added to group" else "Removed by"
        body = (
            f"<blockquote><b>{_label(group.title)}</b>"
            f"<br/>Group ID · <code>{int(group.id)}</code></blockquote>"
            f"<p>{action} {person}</p>"
        )
    return (
        f"<h3>{escape(event)}</h3>{body}"
        f'<footer><tg-time unix="{int(stamp.timestamp())}" format="DT">'
        f"{stamp:%d %b %Y} · {stamp:%H:%M:%S} UTC</tg-time></footer>"
    )


class LogChannel:
    def __init__(self, channel_id, path):
        self.channel_id = channel_id
        self.path = path
        self._verified = False
        self._lock = asyncio.Lock()

    def _first_start(self, bot_id, user_id):
        # Atomically reserve the first start before sending. A timeout can mean
        # Telegram accepted the post, so never replay it on a later /start.
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS bot_starts ("
                "bot_id INTEGER NOT NULL, user_id INTEGER NOT NULL, "
                "PRIMARY KEY (bot_id, user_id)) WITHOUT ROWID"
            )
            return db.execute(
                "INSERT OR IGNORE INTO bot_starts (bot_id, user_id) VALUES (?, ?)",
                (bot_id, user_id),
            ).rowcount == 1

    async def post(self, bot, event, actor, date, *, group=None, first_start=False):
        html = event_html(event, actor, date, group)
        if not is_valid_rich_html(html):
            raise ValueError("Invalid channel message.")
        params = {
            "chat_id": self.channel_id,
            "rich_message": rich_message_payload(html, skip_entity_detection=True),
        }
        async with self._lock:
            if not self._verified:
                target = await bot.get_chat(self.channel_id)
                if target.type != ChatType.CHANNEL or target.id != self.channel_id:
                    raise ValueError("LOG_CHANNEL_ID must point to a channel.")
                self._verified = True
            if first_start and not await asyncio.to_thread(self._first_start, bot.id, actor.id):
                return
            try:
                await bot.do_api_request("sendRichMessage", params)
            except RetryAfter as error:
                delay = retry_seconds(error)
                if delay > 10:
                    raise
                await asyncio.sleep(delay)
                await bot.do_api_request("sendRichMessage", params)
