"""Bot scoped administration. Conversation contents never enter these tables."""
import asyncio
import logging
import sqlite3
from collections import Counter
from contextlib import closing

from services.events import is_member

logger = logging.getLogger(__name__)


def count(context, event):
    control = context.application.bot_data.get("control")
    if control:
        control.totals[event] += 1


def count_input(context, message):
    if getattr(message, "text", None) or getattr(message, "caption", None):
        count(context, "text in")
    if (getattr(message, "video", None) or getattr(message, "video_note", None)
            or (getattr(getattr(message, "document", None), "mime_type", "") or "").startswith("video/")):
        count(context, "video in")


def _number(data, key):
    value = data.get(key) if isinstance(data, dict) else getattr(data, key, None)
    return value if type(value) is int and 0 <= value <= 10**9 else 0


class Control:
    def __init__(self, path, bot_id, owner, budgets):
        self.path, self.bot_id, self.owner = path, bot_id, owner
        self.budgets = budgets
        self.welcomes = False
        self.bans = set()
        self.contacts = {}
        self.totals = Counter()
        self.usage = {}
        self._changed = set()
        self._write = asyncio.Lock()
        self._maintenance = None
        self._saved = None

    def _open(self):
        return closing(sqlite3.connect(self.path, timeout=4))

    def _load(self):
        with self._open() as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS bot_contacts (
                    bot INTEGER, chat INTEGER, username TEXT, active INTEGER,
                    PRIMARY KEY(bot, chat));
                CREATE TABLE IF NOT EXISTS bot_options (
                    bot INTEGER, name TEXT, value INTEGER, PRIMARY KEY(bot, name));
                CREATE TABLE IF NOT EXISTS bot_totals (
                    bot INTEGER, name TEXT, value INTEGER, PRIMARY KEY(bot, name));
                CREATE TABLE IF NOT EXISTS bot_usage (
                    bot INTEGER, provider TEXT, model TEXT, mode TEXT, calls INTEGER,
                    reported INTEGER, inputs INTEGER, outputs INTEGER, tokens INTEGER,
                    PRIMARY KEY(bot, provider, model, mode));
            """)
            args = (self.bot_id,)
            self.contacts = {cid: (name, bool(active)) for cid, name, active in db.execute(
                "SELECT chat, username, active FROM bot_contacts WHERE bot=?", args)}
            self.totals.update(dict(db.execute("SELECT name,value FROM bot_totals WHERE bot=?", args)))
            for p, m, mode, *values in db.execute(
                    "SELECT provider,model,mode,calls,reported,inputs,outputs,tokens FROM bot_usage WHERE bot=?", args):
                self.usage[p, m, mode] = tuple(values)
            for key, value in db.execute("SELECT name,value FROM bot_options WHERE bot=?", args):
                if key == "welcomes":
                    self.welcomes = bool(value)
                elif key.startswith("ban/"):
                    self.bans.add(int(key[4:]))
                elif key in self.budgets.limits:
                    self.budgets.set_limit(key, value)

    async def start(self):
        await asyncio.to_thread(self._load)
        self._maintenance = asyncio.create_task(self._maintain())

    async def _maintain(self):
        while True:
            await asyncio.sleep(15)
            try:
                await self.flush()
            except sqlite3.Error as error:
                logger.warning("Could not save bot totals (%s).", type(error).__name__)

    async def close(self):
        if self._maintenance:
            self._maintenance.cancel()
            await asyncio.gather(self._maintenance, return_exceptions=True)
        await self.flush()

    def _save(self, contacts, totals, usage):
        with self._open() as db, db:
            db.executemany("INSERT OR REPLACE INTO bot_contacts VALUES (?,?,?,?)", contacts)
            db.executemany("INSERT OR REPLACE INTO bot_totals VALUES (?,?,?)", totals)
            db.executemany("INSERT OR REPLACE INTO bot_usage VALUES (?,?,?,?,?,?,?,?,?)", usage)

    async def flush(self):
        async with self._write:
            snapshot = (self.totals.copy(), self.usage.copy())
            if not self._changed and snapshot == self._saved:
                return
            changed, self._changed = self._changed, set()
            try:
                await asyncio.to_thread(
                    self._save,
                    [(self.bot_id, cid, *self.contacts[cid]) for cid in changed],
                    [(self.bot_id, key, value) for key, value in self.totals.items()],
                    [(self.bot_id, *key, *value) for key, value in self.usage.items()],
                )
                self._saved = snapshot
            except BaseException:
                self._changed.update(changed)
                raise

    def _option(self, key, value):
        with self._open() as db, db:
            if value is None:
                db.execute("DELETE FROM bot_options WHERE bot=? AND name=?", (self.bot_id, key))
            else:
                db.execute("INSERT OR REPLACE INTO bot_options VALUES (?,?,?)", (self.bot_id, key, value))

    async def change(self, key, value):
        async with self._write:
            if key == "welcomes":
                await asyncio.to_thread(self._option, key, int(bool(value)))
                self.welcomes = bool(value)
            elif key in self.budgets.limits and 1 <= value <= 1000000:
                await asyncio.to_thread(self._option, key, value)
                self.budgets.set_limit(key, value)
            elif key in {"ban", "unban"} and 0 < abs(value) < 2**52 and value not in {self.owner, self.bot_id}:
                await asyncio.to_thread(self._option, f"ban/{value}", 1 if key == "ban" else None)
                (self.bans.add if key == "ban" else self.bans.discard)(value)
            else:
                raise ValueError("Invalid setting.")

    def blocked(self, update):
        message = update.effective_message or update.guest_message
        return any(getattr(item, "id", None) in self.bans for item in (
            update.effective_user, update.effective_chat, getattr(message, "sender_chat", None),
            getattr(message, "chat", None), getattr(message, "from_user", None),
        ))

    def register(self, cid, username, active):
        contact = (username, active)
        if self.contacts.get(cid) != contact:
            self.contacts[cid] = contact
            self._changed.add(cid)

    def observe(self, update):
        change = update.my_chat_member
        msg = update.message
        if change:
            chat = change.chat
            active = is_member(change.new_chat_member)
        elif msg and not getattr(msg, "business_connection_id", None):
            chat = msg.chat
            active = True
        else:
            return
        if chat.type == "private":
            if not msg and chat.id not in self.contacts:
                return
            if msg and (not msg.from_user or msg.from_user.id != chat.id or msg.from_user.is_bot):
                return
        elif chat.type not in {"group", "supergroup"}:
            return
        if msg and msg.migrate_to_chat_id:
            active = False
        actor = msg.from_user if msg and chat.type == "private" else chat
        self.register(chat.id, getattr(actor, "username", None), active)

    def _eligible_chats(self):
        return (cid for cid, (_, active) in self.contacts.items() if active and cid not in self.bans)

    def audience_counts(self):
        """Count reachable chats without creating recipient snapshots for panel views."""
        users = groups = 0
        for cid in self._eligible_chats():
            if cid > 0:
                users += 1
            else:
                groups += 1
        return {"users": users, "groups": groups, "all": users + groups}

    def audience(self, target):
        if target not in {"groups", "users", "all"}:
            raise ValueError("Unknown broadcast audience.")
        return tuple(cid for cid in self._eligible_chats()
                     if target == "all" or (cid > 0) == (target == "users"))

    def api(self, provider, model, mode, usage=None):
        key = provider, model, mode
        calls, reported, inputs, outputs, tokens = self.usage.get(key, (0, 0, 0, 0, 0))
        prompt = _number(usage, "prompt_tokens") or _number(usage, "input_tokens")
        completion = _number(usage, "completion_tokens") or _number(usage, "output_tokens")
        total = _number(usage, "total_tokens") or prompt + completion
        self.usage[key] = (calls + 1, reported + bool(total), inputs + prompt, outputs + completion, tokens + total)
