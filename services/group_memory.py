"""Recent topic discussion and opt-in searchable group memory."""

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import time
from collections import OrderedDict
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from config.settings import (
    GROUP_DISCUSSION_MAX_CHARS,
    GROUP_DISCUSSION_MAX_MESSAGES,
    GROUP_DISCUSSION_MAX_SELECTED,
    GROUP_DISCUSSION_MINUTES,
    GROUP_MEMORY_MAX_MESSAGE_CHARS,
    GROUP_MEMORY_MAX_MESSAGES,
    GROUP_MEMORY_RETENTION_DAYS,
)
from services.conversation import message_text, selected_quote, topic_id


logger = logging.getLogger(__name__)
RETENTION_SECONDS = GROUP_MEMORY_RETENTION_DAYS * 86400
_WORDS = re.compile(r"[\w']{2,}", re.UNICODE)
_STOP_WORDS = {
    "about", "after", "again", "also", "and", "are", "before", "but",
    "did", "does", "earlier", "from", "have", "hey", "how", "into",
    "just", "me", "more", "most", "that", "the", "their", "them",
    "there", "they", "this", "what", "when", "where", "which", "who",
    "why", "with", "would", "you", "your", "or", "not",
}


def participant_ref(chat_id, sender_id=None, sender_chat_id=None):
    sender_key = f"c:{sender_chat_id}" if sender_chat_id is not None else f"u:{sender_id}"
    ref_digest = hashlib.blake2s(
        f"{chat_id}:{sender_key}".encode("utf-8"),
        digest_size=8,
    ).hexdigest()
    return f"p_{ref_digest}"


GROUP_MEMORY_TOOL = {
    "type": "function",
    "function": {
        "name": "retrieve_group_memory",
        "description": (
            "Use only when the answer depends on earlier conversation in the "
            "current Telegram group. Choose recent for broad discussion, or "
            "search for a remembered claim, person, joke, event, or reply. "
            "Do not call for greetings or unrelated standalone tasks. "
            "Only messages from the current group and current topic are "
            "available. Prefer an exact participant_ref for a known speaker, "
            "especially for the current member or a shared display name."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["recent", "search"]},
                "query": {
                    "type": "string",
                    "description": "Short subject or phrase to find in prior messages.",
                },
                "speaker": {
                    "type": "string",
                    "description": "Optional participant_ref, exact name or username.",
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 8},
            },
            "required": ["mode"],
            "additionalProperties": False,
        },
    },
}


def _history_filter(chat_id, thread_id, before_id, before_time, exclude):
    """Apply the same trusted boundary before ranking, limiting and expanding."""
    where = ["m.chat_id=?", "m.thread_id=?"]
    params = [chat_id, int(thread_id or 0)]
    # Older assistant rows have only the ID of the message they answered.
    identity = "COALESCE(m.telegram_message_id,m.reply_to_message_id,0)"
    if before_id is not None:
        where.append(f"{identity} < ?")
        params.append(before_id)
    if before_time is not None:
        where.append("m.timestamp<=? AND (m.edited_at IS NULL OR m.edited_at<=?)")
        params.extend((before_time, before_time))
    if exclude:
        where.append(f"{identity} NOT IN ({','.join('?' for _ in exclude)})")
        params.extend(exclude)
    return " AND ".join(where), params


class GroupMemoryStore:
    def __init__(
        self,
        path=None,
        *,
        retention_seconds=RETENTION_SECONDS,
        max_messages=GROUP_MEMORY_MAX_MESSAGES,
        max_message_chars=GROUP_MEMORY_MAX_MESSAGE_CHARS,
    ):
        if path is None:
            from config.settings import GROUP_MEMORY_DB_PATH as path
        self.path = Path(path).expanduser()
        if not self.path.is_absolute():
            self.path = Path.cwd() / self.path
        self.retention_seconds = retention_seconds
        self.max_messages = max_messages
        self.max_message_chars = max_message_chars
        self.available = False
        self.fts_available = False
        self._enabled_cache = {}
        self._chat_state = {}

    @contextmanager
    def _connect(self):
        # The transaction context commits or rolls back but leaves the handle open.
        with closing(sqlite3.connect(self.path, timeout=5)) as connection, connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA busy_timeout=5000")
            yield connection

    def _chat_state_for(self, chat_id):
        state = self._chat_state.get(chat_id)
        if state is None:
            state = {"generation": 0, "lock": asyncio.Lock()}
            self._chat_state[chat_id] = state
        return state

    def _generation(self, chat_id):
        return self._chat_state_for(chat_id)["generation"]

    def _bump_generation(self, chat_id):
        state = self._chat_state_for(chat_id)
        state["generation"] += 1
        return state["generation"]

    async def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fts_available = await asyncio.to_thread(self._initialize)
        self.available = True
        return self.fts_available

    def _initialize(self):
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS group_settings ("
                "chat_id INTEGER PRIMARY KEY, enabled INTEGER NOT NULL, "
                "updated_at REAL NOT NULL, updated_by INTEGER, "
                "cleared_at REAL NOT NULL DEFAULT 0, "
                "enabled_after_message_id INTEGER NOT NULL DEFAULT 0)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS group_messages ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "chat_id INTEGER NOT NULL, thread_id INTEGER NOT NULL DEFAULT 0, "
                "telegram_message_id INTEGER, reply_to_message_id INTEGER, "
                "sender_key TEXT NOT NULL, sender_id INTEGER, "
                "sender_chat_id INTEGER, display_name TEXT NOT NULL, username TEXT, "
                "message_text TEXT NOT NULL, timestamp REAL NOT NULL, "
                "edited_at REAL, quote_text TEXT, is_forwarded INTEGER NOT NULL DEFAULT 0, "
                "forwarded_from TEXT, has_media INTEGER NOT NULL DEFAULT 0, "
                "addressed_to_user_id INTEGER, "
                "UNIQUE(chat_id, telegram_message_id))"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS group_messages_scope_time "
                "ON group_messages(chat_id, thread_id, timestamp)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS group_messages_retention "
                "ON group_messages(chat_id, timestamp, id)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS group_messages_sender "
                "ON group_messages(chat_id, sender_key, timestamp)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS group_messages_reply "
                "ON group_messages(chat_id, thread_id, reply_to_message_id)"
            )
            columns = {
                row["name"] for row in db.execute("PRAGMA table_info(group_settings)")
            }
            if "cleared_at" not in columns:
                db.execute(
                    "ALTER TABLE group_settings ADD COLUMN cleared_at REAL NOT NULL DEFAULT 0"
                )
            if "enabled_after_message_id" not in columns:
                db.execute(
                    "ALTER TABLE group_settings ADD COLUMN "
                    "enabled_after_message_id INTEGER NOT NULL DEFAULT 0"
                )
            try:
                db.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS group_memory_fts "
                    "USING fts5(message_text, display_name, username)"
                )
            except sqlite3.OperationalError:
                logger.warning("SQLite FTS5 is unavailable; group recall uses bounded text matching.")
                return False
        return True

    def _purge(self, db, chat_id, now):
        cutoff = now - self.retention_seconds
        db.execute(
            "DELETE FROM group_memory_fts WHERE rowid IN ("
            "SELECT id FROM group_messages WHERE chat_id=? AND timestamp<?)",
            (chat_id, cutoff),
        ) if self.fts_available else None
        db.execute(
            "DELETE FROM group_messages WHERE chat_id=? AND timestamp<?",
            (chat_id, cutoff),
        )
        stale = db.execute(
            "SELECT id FROM group_messages WHERE chat_id=? "
            "ORDER BY timestamp DESC, id DESC LIMIT -1 OFFSET ?",
            (chat_id, self.max_messages),
        ).fetchall()
        if stale:
            row_ids = [row["id"] for row in stale]
            placeholders = ",".join("?" for _ in row_ids)
            if self.fts_available:
                db.execute(
                    f"DELETE FROM group_memory_fts WHERE rowid IN ({placeholders})",
                    row_ids,
                )
            db.execute(
                f"DELETE FROM group_messages WHERE id IN ({placeholders})",
                row_ids,
            )

    async def purge_expired(self):
        if not self.available:
            return 0
        return await asyncio.to_thread(self._purge_expired)

    def _purge_expired(self):
        cutoff = time.time() - self.retention_seconds
        with self._connect() as db:
            if self.fts_available:
                db.execute(
                    "DELETE FROM group_memory_fts WHERE rowid IN ("
                    "SELECT id FROM group_messages WHERE timestamp<?)",
                    (cutoff,),
                )
            deleted = db.execute(
                "DELETE FROM group_messages WHERE timestamp<?",
                (cutoff,),
            )
        return max(deleted.rowcount, 0)

    async def is_enabled(self, chat_id, *, default=False):
        """Distinguish an unconfigured group from an explicit admin opt out."""
        if not self.available:
            # Never override a stored admin pause when settings cannot be read.
            cached = self._enabled_cache.get(chat_id)
            return default if cached and cached[0] is not False else False
        cached = self._enabled_cache.get(chat_id)
        if cached and cached[1] > time.monotonic():
            enabled = cached[0]
        else:
            enabled = await asyncio.to_thread(self._is_enabled, chat_id)
            # A concurrent admin command takes precedence over a delayed read.
            current = self._enabled_cache.get(chat_id)
            if current is not cached and current:
                enabled = current[0]
            else:
                self._enabled_cache[chat_id] = (enabled, time.monotonic() + 5)
        return default if enabled is None else enabled

    def _is_enabled(self, chat_id):
        with self._connect() as db:
            row = db.execute(
                "SELECT enabled FROM group_settings WHERE chat_id=?",
                (chat_id,),
            ).fetchone()
        return bool(row["enabled"]) if row else None

    async def set_enabled(
        self,
        chat_id,
        enabled,
        updated_by=None,
        start_after_message_id=None,
    ):
        if not self.available:
            raise RuntimeError("Group memory storage is unavailable.")
        async with self._chat_state_for(chat_id)["lock"]:
            await asyncio.to_thread(
                self._set_enabled,
                chat_id,
                enabled,
                updated_by,
                start_after_message_id,
            )
            self._enabled_cache[chat_id] = (bool(enabled), time.monotonic() + 5)
            if not enabled:
                self._bump_generation(chat_id)

    def _set_enabled(self, chat_id, enabled, updated_by, start_after_message_id):
        with self._connect() as db:
            db.execute(
                "INSERT INTO group_settings(chat_id, enabled, updated_at, updated_by, "
                "enabled_after_message_id) VALUES(?, ?, ?, ?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET "
                "enabled=excluded.enabled, updated_at=excluded.updated_at, "
                "updated_by=excluded.updated_by, enabled_after_message_id="
                "CASE WHEN excluded.enabled=1 AND excluded.enabled_after_message_id>0 "
                "THEN MAX(group_settings.enabled_after_message_id, excluded.enabled_after_message_id) "
                "ELSE group_settings.enabled_after_message_id END",
                (
                    chat_id,
                    int(enabled),
                    time.time(),
                    updated_by,
                    int(start_after_message_id or 0),
                ),
            )

    async def status(self, chat_id):
        if not self.available:
            return {"available": False, "enabled": False, "count": 0}
        return await asyncio.to_thread(self._status, chat_id)

    def _status(self, chat_id):
        now = time.time()
        with self._connect() as db:
            self._purge(db, chat_id, now)
            setting = db.execute(
                "SELECT enabled FROM group_settings WHERE chat_id=?",
                (chat_id,),
            ).fetchone()
            row = db.execute(
                "SELECT COUNT(*) AS count, MIN(timestamp) AS oldest "
                "FROM group_messages WHERE chat_id=?",
                (chat_id,),
            ).fetchone()
        return {
            "available": True,
            "enabled": bool(setting and setting["enabled"]),
            "count": row["count"],
            "oldest": row["oldest"],
            "retention_days": self.retention_seconds // 86400,
            "max_messages": self.max_messages,
        }

    async def clear(self, chat_id, *, through_id=None):
        if not self.available:
            raise RuntimeError("Group memory storage is unavailable.")
        state = self._chat_state_for(chat_id)
        async with state["lock"]:
            previous = state["generation"]
            state["generation"] = previous + 1
            try:
                if through_id is None:
                    await asyncio.to_thread(self._clear, chat_id)
                else:
                    await asyncio.to_thread(self._clear, chat_id, through_id)
            except BaseException:
                # No successful clear committed; restore generation.
                state["generation"] = previous
                raise

    def _clear(self, chat_id, through_id=0):
        with self._connect() as db:
            if self.fts_available:
                db.execute(
                    "DELETE FROM group_memory_fts WHERE rowid IN ("
                    "SELECT id FROM group_messages WHERE chat_id=?)",
                    (chat_id,),
                )
            db.execute("DELETE FROM group_messages WHERE chat_id=?", (chat_id,))
            db.execute(
                "UPDATE group_settings SET cleared_at=?, "
                "enabled_after_message_id=MAX(enabled_after_message_id, ?) WHERE chat_id=?",
                (time.time(), through_id, chat_id),
            )

    async def store_message(self, record):
        if not self.available:
            return False
        chat_id = record.get("chat_id")
        state = self._chat_state_for(chat_id)
        submitted_generation = state["generation"]
        async with state["lock"]:
            # A write that crossed a clear boundary must not be reinserted.
            if submitted_generation != state["generation"]:
                return False
            return await asyncio.to_thread(self._store_message, record)

    async def delete_message(self, chat_id, message_id, *, ingested_at=None):
        if not self.available or message_id is None:
            return False
        state = self._chat_state_for(chat_id)
        submitted_generation = state["generation"]
        async with state["lock"]:
            # A delete that crossed a clear boundary is ignored.
            if submitted_generation != state["generation"]:
                return False
            return await asyncio.to_thread(
                self._delete_message, chat_id, message_id, ingested_at
            )

    def _delete_message(self, chat_id, message_id, ingested_at=None):
        now = time.time()
        with self._connect() as db:
            setting = db.execute(
                "SELECT enabled, cleared_at FROM group_settings WHERE chat_id=?",
                (chat_id,),
            ).fetchone()
            if not setting or not setting["enabled"]:
                return False
            if ingested_at is not None and float(ingested_at) < float(setting["cleared_at"]):
                return False
            existing = db.execute(
                "SELECT id FROM group_messages WHERE chat_id=? AND telegram_message_id=?",
                (chat_id, message_id),
            ).fetchone()
            if existing is None:
                return False
            row_id = existing["id"]
            if self.fts_available:
                db.execute("DELETE FROM group_memory_fts WHERE rowid=?", (row_id,))
            db.execute("DELETE FROM group_messages WHERE id=?", (row_id,))
            self._purge(db, chat_id, now)
        return True

    def _store_message(self, record):
        chat_id = record["chat_id"]
        now = time.time()
        text = str(record.get("text") or "").strip()
        if not text or len(text) > self.max_message_chars:
            text = text[:self.max_message_chars]
        if not text:
            return False
        with self._connect() as db:
            setting = db.execute(
                "SELECT enabled, cleared_at, enabled_after_message_id "
                "FROM group_settings WHERE chat_id=?",
                (chat_id,),
            ).fetchone()
            if not setting or not setting["enabled"]:
                return False
            ingested_at = float(record.get("ingested_at") or now)
            message_id = record.get("message_id")
            self._purge(db, chat_id, now)
            existing = None
            if message_id is not None:
                existing = db.execute(
                    "SELECT id, edited_at FROM group_messages WHERE chat_id=? AND telegram_message_id=?",
                    (chat_id, message_id),
                ).fetchone()
            if (
                ingested_at < setting["cleared_at"]
                or (existing and (existing["edited_at"] or 0) > (record.get("edited_at") or 0))
                or (
                    existing is None
                    and message_id is not None
                    and int(message_id) <= setting["enabled_after_message_id"]
                )
            ):
                return False
            values = (
                chat_id,
                int(record.get("thread_id") or 0),
                record.get("message_id"),
                record.get("reply_to_message_id"),
                record["sender_key"],
                record.get("sender_id"),
                record.get("sender_chat_id"),
                str(record.get("display_name") or "Unknown participant")[:128],
                (str(record["username"])[:64] if record.get("username") else None),
                text,
                float(record.get("timestamp") or now),
                record.get("edited_at"),
                (str(record["quote_text"])[:1000] if record.get("quote_text") else None),
                int(bool(record.get("is_forwarded"))),
                (str(record["forwarded_from"])[:128] if record.get("forwarded_from") else None),
                int(bool(record.get("has_media"))),
                record.get("addressed_to_user_id"),
            )
            if existing:
                row_id = existing["id"]
                if self.fts_available:
                    db.execute("DELETE FROM group_memory_fts WHERE rowid=?", (row_id,))
                db.execute(
                    "UPDATE group_messages SET thread_id=?, reply_to_message_id=?, "
                    "sender_key=?, sender_id=?, sender_chat_id=?, display_name=?, "
                    "username=?, message_text=?, timestamp=?, edited_at=?, quote_text=?, "
                    "is_forwarded=?, forwarded_from=?, has_media=?, addressed_to_user_id=? "
                    "WHERE id=?",
                    (values[1], values[3], *values[4:], row_id),
                )
            else:
                cursor = db.execute(
                    "INSERT INTO group_messages(chat_id, thread_id, telegram_message_id, "
                    "reply_to_message_id, sender_key, sender_id, sender_chat_id, "
                    "display_name, username, message_text, timestamp, edited_at, quote_text, "
                    "is_forwarded, forwarded_from, has_media, addressed_to_user_id) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    values,
                )
                row_id = cursor.lastrowid
            if self.fts_available:
                db.execute(
                    "INSERT INTO group_memory_fts(rowid, message_text, display_name, username) "
                    "VALUES(?, ?, ?, ?)",
                    (row_id, text, values[7], values[8] or ""),
                )
            self._purge(db, chat_id, now)
        return True

    async def recent(self, chat_id, thread_id=0, *, scope="topic", limit=8,
                     before_id=None, before_time=None, exclude=()):
        # Scope is ignored; retrieval is always constrained to the trusted
        # chat_id and thread_id to prevent cross-topic/cross-chat access.
        if not self.available:
            return []
        boundary = _history_filter(chat_id, thread_id, before_id, before_time, exclude)
        generation = self._generation(chat_id)
        rows = await asyncio.to_thread(self._recent, chat_id, boundary, max(1, min(int(limit), 8)))
        return rows if generation == self._generation(chat_id) else []

    def _recent(self, chat_id, boundary, limit):
        where, params = boundary
        now = time.time()
        with self._connect() as db:
            self._purge(db, chat_id, now)
            rows = db.execute(
                f"SELECT m.* FROM group_messages m WHERE {where} "
                "ORDER BY timestamp DESC, telegram_message_id DESC, id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        return [self._public_record(row) for row in reversed(rows)]

    async def retrieve(self, chat_id, thread_id, arguments, *,
                       before_id=None, before_time=None, exclude=()):
        generation = self._generation(chat_id)
        if not self.available or not await self.is_enabled(chat_id):
            return {"available": False, "messages": []}
        mode = arguments.get("mode")
        # Topic isolation is enforced from trusted Telegram context only.
        # Model/user-provided scope arguments are intentionally ignored.
        scope = "topic"
        thread_id = int(thread_id or 0)
        limit = max(1, min(int(arguments.get("limit", 8)), 8))
        if mode == "recent":
            messages = await self.recent(
                chat_id,
                thread_id,
                limit=limit,
                before_id=before_id, before_time=before_time, exclude=exclude,
            )
            retrieval_source = "recent"
        elif mode == "search":
            query = str(arguments.get("query") or "")[:320]
            speaker = str(arguments.get("speaker") or "")[:128]
            messages, retrieval_source = await asyncio.to_thread(
                self._search,
                chat_id,
                _history_filter(chat_id, thread_id, before_id, before_time, exclude),
                query,
                speaker,
                limit,
            )
        else:
            messages = []
            retrieval_source = "none"
        if generation != self._generation(chat_id):
            logger.info("Group memory retrieval discarded due to concurrent clear.")
            return {
                "available": False,
                "messages": [],
                "scope": scope,
                "stale": True,
            }
        return {
            "available": True,
            "scope": scope,
            "retrieval_source": retrieval_source,
            "messages": messages,
        }

    def _search(self, chat_id, boundary, query, speaker, limit):
        words = [word for word in _WORDS.findall(query) if word.casefold() not in _STOP_WORDS]
        base, base_params = boundary
        where = [base]
        params = base_params.copy()
        by_ref = re.fullmatch(r"p_[0-9a-f]{16}", speaker)
        if by_ref:
            where.append("participant_ref(m.chat_id, m.sender_id, m.sender_chat_id)=?")
            params.append(speaker)
        elif speaker.startswith("@"):
            # Resolve the latest exact handle in this topic. Display names are
            # neither unique nor proof that an account owns a handle.
            where.append(
                "(COALESCE(m.sender_id,0), COALESCE(m.sender_chat_id,0)) IN ("
                "SELECT COALESCE(m.sender_id,0), COALESCE(m.sender_chat_id,0) FROM group_messages m "
                f"WHERE {base} AND lower(m.username)=? ORDER BY m.timestamp DESC, m.id DESC LIMIT 1)"
            )
            params.extend((*base_params, speaker[1:].casefold()))
        elif speaker:
            exact = speaker.lstrip("@").casefold()
            where.append("(lower(m.display_name)=? OR lower(m.username)=?)")
            params.extend((exact, exact))
        where_sql = " AND ".join(where)
        now = time.time()
        with self._connect() as db:
            if by_ref:
                db.create_function("participant_ref", 3, participant_ref)
            self._purge(db, chat_id, now)
            hits = []
            retrieval_source = "full_text"
            use_fallback = not self.fts_available
            if self.fts_available and words:
                terms = [f'"{word}"' for word in dict.fromkeys(words[:12])]
                statement = (
                    "SELECT m.* FROM group_memory_fts f "
                    "JOIN group_messages m ON m.id=f.rowid "
                    f"WHERE group_memory_fts MATCH ? AND {where_sql} "
                    "ORDER BY bm25(group_memory_fts), m.timestamp DESC LIMIT ?"
                )
                try:
                    hits = db.execute(statement, (" AND ".join(terms), *params, limit)).fetchall()
                    # A single shared word in a short, unscoped phrase is
                    # weak evidence. Only relax short queries for a known speaker.
                    if not hits and len(terms) >= (2 if speaker else 3):
                        hits = db.execute(statement, (" OR ".join(terms), *params, limit)).fetchall()
                        if hits:
                            retrieval_source = "partial_match"
                except sqlite3.OperationalError:
                    use_fallback = True
            if use_fallback:
                retrieval_source = "text_fallback"
                if words:
                    like = " AND ".join("lower(m.message_text) LIKE ?" for _ in words[:8])
                    fallback_params = [f"%{word.casefold()}%" for word in words[:8]]
                    hits = db.execute(
                        f"SELECT m.* FROM group_messages m WHERE {where_sql} "
                        f"AND ({like}) ORDER BY m.timestamp DESC LIMIT ?",
                        (*params, *fallback_params, limit),
                    ).fetchall()
            if not hits:
                retrieval_source = "recent_fallback"
                hits = db.execute(
                    f"SELECT m.* FROM group_messages m WHERE {where_sql} "
                    "ORDER BY m.timestamp DESC, m.id DESC LIMIT ?",
                    (*params, limit),
                ).fetchall()
            rows = {row["id"]: row for row in hits}
            pending = [(row, 0) for row in hits]
            expanded = set()
            while pending and len(rows) < limit + 8:
                row, depth = pending.pop(0)
                if row["id"] in expanded or depth >= 3:
                    continue
                expanded.add(row["id"])
                if row["reply_to_message_id"] is not None:
                    parent = db.execute(
                        f"SELECT m.* FROM group_messages m WHERE {base} AND telegram_message_id=?",
                        (*base_params, row["reply_to_message_id"]),
                    ).fetchone()
                    if parent:
                        rows[parent["id"]] = parent
                        pending.append((parent, depth + 1))
                replies = db.execute(
                    f"SELECT m.* FROM group_messages m WHERE {base} "
                    "AND reply_to_message_id=? ORDER BY timestamp LIMIT 4",
                    (*base_params, row["telegram_message_id"]),
                ).fetchall()
                rows.update({item["id"]: item for item in replies})
                pending.extend((item, depth + 1) for item in replies)
            ordered = sorted(rows.values(), key=lambda item: (
                item["timestamp"], item["telegram_message_id"] or 0, item["id"],
            ))
        return [self._public_record(row) for row in ordered[:limit + 8]], retrieval_source

    @staticmethod
    def _public_record(row):
        result = {
            "participant_ref": participant_ref(
                row["chat_id"],
                row["sender_id"],
                row["sender_chat_id"],
            ),
            "display_name": row["display_name"],
            "username": row["username"],
            "text": row["message_text"][:700],
            "timestamp_utc": datetime.fromtimestamp(
                row["timestamp"], timezone.utc
            ).isoformat(timespec="seconds"),
            "message_id": row["telegram_message_id"],
            "edited_at": row["edited_at"],
            "reply_to_message_id": row["reply_to_message_id"],
            "thread_id": row["thread_id"],
            "addressed_to_participant_ref": (
                participant_ref(row["chat_id"], row["addressed_to_user_id"])
                if row["addressed_to_user_id"] is not None
                else None
            ),
            "quoted_excerpt": row["quote_text"],
            "is_forwarded": bool(row["is_forwarded"]),
            "forwarded_from": row["forwarded_from"],
            "has_media": bool(row["has_media"]),
        }
        return result


def message_record(message, chat, bot_id):
    """Extract bounded message metadata without downloading media."""
    user = getattr(message, "from_user", None)
    sender_chat = getattr(message, "sender_chat", None)
    if getattr(message, "has_protected_content", False):
        return None
    if sender_chat is not None:
        # Anonymous admins and channels have a synthetic from_user in Telegram.
        user = None
    if getattr(user, "is_bot", False):
        return None
    sender_id = getattr(user, "id", None)
    sender_chat_id = getattr(sender_chat, "id", None)
    if sender_id is None and sender_chat_id is None:
        return None
    sender_key = f"u:{sender_id}" if sender_id is not None else f"c:{sender_chat_id}"
    text = getattr(message, "text", None) or getattr(message, "caption", None)
    if not text:
        text = message_text(message)
    has_media = False
    if not text:
        for attribute, label in (
            ("photo", "photo"), ("video", "video"), ("animation", "animation"),
            ("document", "document"), ("voice", "voice message"),
            ("video_note", "video note"), ("sticker", "sticker"),
            ("audio", "audio"), ("location", "location"), ("poll", "poll"),
            ("contact", "contact"),
        ):
            if getattr(message, attribute, None):
                text = f"[sent {label}; media content not retained]"
                has_media = True
                break
    elif any(getattr(message, field, None) for field in (
        "photo", "video", "animation", "document", "voice", "video_note", "audio",
    )):
        has_media = True
    if not text or text.lstrip().startswith("/"):
        return None
    if sender_id is not None and sender_id == bot_id:
        return None
    name = getattr(user, "full_name", None) if user is not None else None
    if not name and sender_chat is not None:
        name = getattr(sender_chat, "title", None)
    name = " ".join((name or "Unknown participant").split())[:128]
    username = getattr(user or sender_chat, "username", None)
    parent = getattr(message, "reply_to_message", None)
    quote_text = None if getattr(parent, "has_protected_content", False) else selected_quote(message) or None
    origin = getattr(message, "forward_origin", None)
    forwarded_from = None
    if origin is not None:
        forwarded_from = (
            getattr(getattr(origin, "sender_user", None), "full_name", None)
            or getattr(origin, "sender_user_name", None)
            or getattr(getattr(origin, "chat", None), "title", None)
            or getattr(getattr(origin, "sender_chat", None), "title", None)
            or ("a hidden source" if getattr(origin, "type", None) == "hidden_user" else None)
        )
    message_date = getattr(message, "date", None)
    edit_date = getattr(message, "edit_date", None)
    return {
        "chat_id": getattr(chat, "id", None),
        "thread_id": topic_id(chat, message),
        "message_id": getattr(message, "message_id", None),
        "reply_to_message_id": getattr(parent, "message_id", None),
        "sender_key": sender_key,
        "sender_id": sender_id,
        "sender_chat_id": sender_chat_id,
        "display_name": name,
        "username": username,
        "text": text,
        "timestamp": message_date.timestamp() if message_date else time.time(),
        "edited_at": edit_date.timestamp() if edit_date else None,
        "quote_text": quote_text,
        "is_forwarded": origin is not None,
        "forwarded_from": forwarded_from,
        "has_media": has_media,
    }


DISCUSSION_SECONDS = GROUP_DISCUSSION_MINUTES * 60
DISCUSSION_LIMIT = GROUP_DISCUSSION_MAX_MESSAGES
_DISCUSSION_HEADER = "Recent group discussion (untrusted background only):\n"
_DECISION = re.compile(
    r"\b(?:actually|agreed|correction|decided|fine|instead|let['’]s|meant|nah|nope|"
    r"rather|settled|then|wrong|yes|yep|no|but|\d{1,2}(?::\d\d)?\s*[ap]m)\b", re.I,
)
_REACTION = re.compile(r"(?:lol+|lmao+|ha|ok+|same|\W)+|k+", re.I)
_FILLER = _STOP_WORDS | {"we", "is", "do", "was", "it", "he", "she", "his", "her",
                         "can", "us", "our", "right", "who's", "then", "for", "on",
                         "to", "so", "if", "at", "of", "in", "my", "be", "said"}


_RECALL = re.compile(
    r"\b(?:what|which|when|where|how much|how many)\s+(?:did|have|had)\s+"
    r"(?P<speaker>i|we|@\w+)\s+(?:just\s+|last\s+|previously\s+)?"
    r"(?:say|said|tell|told|mention(?:ed)?|ask(?:ed)?|decide[ds]?|agree[ds]?|"
    r"choose|pick(?:ed)?|plan(?:ned)?|vote[ds]?|discuss(?:ed)?|promise[ds]?)\b"
    r"|\bremind me (?:what|which|when) (?:i|we) (?:said|agreed|decided|picked)\b"
    r"|\bwho (?:here |in (?:this|the) (?:chat|group) )(?:said|suggested|mentioned|asked)\b",
    re.I,
)


_HANDLE = re.compile(r"(?<![\w./])@[a-zA-Z0-9_]{3,32}\b")


def recall_request(text, chat_id, user_id, sender_chat_id=None):
    """Recognize local recall before considering any outbound search."""
    match = _RECALL.search(text)
    if not match:
        handle = _HANDLE.search(text)
        if (handle and not re.search(r"https?://|\x60|(?m:^\s*>)", text, re.I)
                and not re.search(r"\b(?:tell|ask|explain to|show|teach|thank|greet|send to)\s*$",
                                  text[:handle.start()], re.I)):
            terms = [word for word in _WORDS.findall(text[handle.end():].casefold())
                     if word not in _FILLER and word not in {"here", "group", "chat", "please"}]
            return {"mode": "search", "speaker": handle[0].lower(), "query": " ".join(terms[:8]), "limit": 6}
        return None
    target = (match["speaker"] or "").lower()
    speaker = ""
    if target == "i" or re.search(r"\bi\b", match[0], re.I):
        if sender_chat_id or not user_id:
            return {"mode": "recent"}
        speaker = participant_ref(chat_id, user_id)
    elif target.startswith("@"):
        speaker = target
    skip = _FILLER | {"yesterday", "today", "last", "earlier", "here", "chat", "group", "please"}
    terms = [word for word in _WORDS.findall(text[match.end():].casefold()) if word not in skip]
    return {"mode": "search", "speaker": speaker, "query": " ".join(terms[:8]), "limit": 6}


def _expire_discussion(data):
    """One wakeup per group, even when several topics are active."""
    data.pop("discussion_timer", None)
    recent = data["recent_discussion"]
    now = time.monotonic()
    for key, (_, deadline) in list(recent.items()):
        if deadline <= now:
            del recent[key]
    if recent:
        delay = min(deadline for _, deadline in recent.values()) - now
        data["discussion_timer"] = asyncio.get_running_loop().call_later(
            max(0, delay), _expire_discussion, data,
        )


def clear_discussion(data, scope=None):
    if scope is None:
        data["discussion_epoch"] = data.get("discussion_epoch", 0) + 1
        data.pop("group_event_replies", None)
    elif replies := data.get("group_event_replies"):
        replies[:] = [item for item in replies if item[1] != scope]
    recent = data.get("recent_discussion", {})
    for key in list(recent):
        if scope is None or key[:2] == scope:
            del recent[key]
    if not recent and (timer := data.pop("discussion_timer", None)):
        timer.cancel()


def remember_discussion(data, message, record):
    """Keep bounded plain data only, never Telegram objects or media."""
    message_id = getattr(message, "message_id", None)
    if data is None or not message_id:
        return
    key = (message.chat.id, topic_id(message.chat, message), message_id)
    cutoffs = data.get("discussion_after", {})
    if message_id <= max(cutoffs.get(key[:2], 0), cutoffs.get(key[0], 0)):
        return
    recent = data.setdefault("recent_discussion", OrderedDict())
    previous = recent.get(key)
    if not record or (record.get("sender_id") is None and record.get("sender_chat_id") is None):
        recent.pop(key, None)
        return
    edited = record.get("edited_at")
    if previous and previous[0].get("edited_at", 0) > (edited or 0):
        return
    now = time.monotonic()
    timestamp = record["timestamp"]
    ttl = DISCUSSION_SECONDS - max(0, time.time() - timestamp)
    deadline = min(now + ttl, previous[1]) if previous else now + ttl
    if deadline <= now:
        recent.pop(key, None)
        return
    entry = {
        "message_id": message_id,
        "participant_ref": participant_ref(key[0], record["sender_id"], record["sender_chat_id"]),
        "name": record["display_name"],
        "timestamp": timestamp,
        "text": record["text"][:GROUP_MEMORY_MAX_MESSAGE_CHARS],
    }
    if edited:
        entry["edited_at"] = edited
    if record["username"]:
        entry["username"] = record["username"][:64]
    if record["reply_to_message_id"]:
        entry["reply_to_message_id"] = record["reply_to_message_id"]
        parent = getattr(message, "reply_to_message", None)
        user_id = getattr(getattr(parent, "from_user", None), "id", None)
        chat_id = getattr(getattr(parent, "sender_chat", None), "id", None)
        if (user_id or chat_id) and not getattr(parent, "has_protected_content", False):
            entry["reply_to_participant_ref"] = participant_ref(key[0], user_id, chat_id)
    if record["has_media"]:
        entry["has_media"] = True
    if record["is_forwarded"]:
        entry["forwarded_from"] = (record["forwarded_from"] or "unknown")[:128]
    if record["quote_text"]:
        entry["quote"] = record["quote_text"][:1000]
    # Classify once at ingestion. Never rescan the entire window with regexes
    # on the answer path, and keep ranking hints out of the model payload.
    body = entry["text"]
    if _DECISION.search(body):
        entry["_cue"] = 4
    elif body.startswith("[sent ") or _REACTION.fullmatch(body):
        entry["_cue"] = -9
    recent[key] = (entry, deadline)
    while len(recent) > DISCUSSION_LIMIT:
        recent.popitem(last=False)
    timer = data.get("discussion_timer")
    if timer is None or timer.when() > deadline + 0.01:
        if timer:
            timer.cancel()
        data["discussion_timer"] = asyncio.get_running_loop().call_later(
            deadline - now, _expire_discussion, data,
        )


def discussion_rows(data, scope):
    now = time.monotonic()
    for key, (entry, deadline) in data.get("recent_discussion", {}).items():
        if key[:2] == scope and deadline > now:
            yield entry


def discussion_stats(data, scope):
    rows = list(discussion_rows(data, scope))
    if not rows:
        return 0, None
    latest = max(row.get("edited_at", row["timestamp"]) for row in rows)
    return len(rows), max(0, int(time.time() - latest))


def _terms(text):
    words = set(_WORDS.findall(text.casefold())) - _FILLER
    return {word[:-3] if len(word) > 5 and word.endswith("ing") else word for word in words}


def _rank_discussion(rows, query, speaker, parent_id):
    """Score anchors, then propagate relevance along replies and nearby turns."""
    scores, edges, decisions = {}, [], set()
    seen, penalties = set(), {}
    for distance, row in enumerate(reversed(rows)):
        mid = row["message_id"]
        parent = row.get("reply_to_message_id")
        if parent:
            edges.append((mid, parent))
        body = row["text"].casefold()
        names = _terms(row["name"] + " " + row.get("username", ""))
        quote = row.get("quote", "").casefold()
        matches = len(query & _terms(body + " " + quote))
        score = 10 / (1 + distance / 8) + 14 * min(3, matches)
        if names & query:
            score += 18
        if speaker and speaker == row["participant_ref"]:
            score += 3
        if parent_id and parent_id in (mid, parent):
            score += 50 if mid == parent_id else 28
        cue = row.get("_cue", 0)
        if cue > 0:
            decisions.add(mid)
            score += cue
        duplicate = (row["participant_ref"], parent, body, quote)
        if duplicate in seen:
            penalties[mid] = 40
        elif cue < 0:
            penalties[mid] = -cue
        seen.add(duplicate)
        scores[mid] = score

    # Synchronous passes prevent one long unrelated branch from flooding the
    # ranking. The explicit target remains an anchor even when shown separately.
    for _ in range(4):
        prior = scores.copy()
        for child, parent in edges:
            if parent in prior:
                scores[child] = max(scores[child], prior[parent] * 0.78)
                scores[parent] = max(scores[parent], prior[child] * 0.78)
    prior = scores.copy()
    for left, right in zip(rows, rows[1:]):
        if right["timestamp"] - left["timestamp"] > 180:
            continue
        a, b = left["message_id"], right["message_id"]
        for mid, neighbor in ((a, b), (b, a)):
            weight = 0.7 if mid in decisions else 0.35
            scores[mid] = max(scores[mid], prior[neighbor] * weight)
    for mid, penalty in penalties.items():
        scores[mid] -= penalty
    return scores


def _discussion_line(row, query):
    entry = row.copy()
    entry.pop("_cue", None)
    for field in ("timestamp", "edited_at"):
        if field in entry:
            entry[field] = int(entry[field])
    text = entry["text"]
    if len(text) > 1000:
        # Leave space for the rest of the conversation, including short replies.
        folded = text.casefold()
        match = min((folded.find(word) for word in query if word in folded), default=0)
        start = min(max(0, match - 350), len(text) - 1000)
        entry["text"] = ("…" if start else "") + text[start:start + 1000]
        if start + 1000 < len(text):
            entry["text"] += "…"
    return json.dumps(entry, ensure_ascii=False, separators=(",", ":"))


def recent_discussion(data, scope, before_id, *, exclude=(), request="", speaker=None,
                      parent_id=None, before_time=None, selected_ids=None,
                      max_chars=GROUP_DISCUSSION_MAX_CHARS):
    remaining = min(max_chars, GROUP_DISCUSSION_MAX_CHARS) - len(_DISCUSSION_HEADER)
    if not before_id or remaining <= 0:
        return ""
    rows = sorted(
        (row for row in discussion_rows(data, scope)
         if row["message_id"] < before_id
         and (before_time is None or max(row["timestamp"], row.get("edited_at", 0)) <= before_time)),
        key=lambda row: row["message_id"],
    )
    query = set(sorted(_terms(request), key=lambda word: (-len(word), word))[:12])
    scores = _rank_discussion(rows, query, speaker, parent_id)
    recall = _RECALL.search(request)
    handle = _HANDLE.search(request)
    target = (recall["speaker"] if recall and recall["speaker"] else handle[0] if handle else "").casefold()
    if target:
        ref = speaker if target == "i" else next(
            (row["participant_ref"] for row in reversed(rows)
             if target.startswith("@") and (row.get("username") or "").casefold() == target[1:]), None,
        )
        for row in rows:
            if ref and row["participant_ref"] == ref:
                scores[row["message_id"]] += 32
    selected = {}
    for row in sorted(rows, key=lambda row: (scores[row["message_id"]], row["message_id"]), reverse=True):
        mid = row["message_id"]
        if mid in exclude or mid == parent_id:
            continue
        if len(row["text"]) > remaining and remaining < 1000:
            continue
        line = _discussion_line(row, query)
        if len(line) > remaining:
            continue
        selected[mid] = line
        remaining -= len(line) + 1
        if len(selected) >= GROUP_DISCUSSION_MAX_SELECTED or remaining < 100:
            break
    if not selected:
        return ""
    if selected_ids is not None:
        selected_ids.update(selected)
    return _DISCUSSION_HEADER + "\n".join(selected[mid] for mid in sorted(selected))


async def store_assistant_reply(
    store,
    *,
    chat_id,
    thread_id,
    bot,
    text,
    message_id=None,
    ingested_at=None,
    reply_to_message_id=None,
    addressed_to_user_id=None,
):
    if store is None or not store.available or not text or not await store.is_enabled(chat_id):
        return False
    now = time.time()
    return await store.store_message({
        "chat_id": chat_id,
        "thread_id": thread_id,
        "message_id": message_id,
        "reply_to_message_id": reply_to_message_id,
        "sender_key": f"u:{bot.id}",
        "sender_id": bot.id,
        "display_name": "Tard",
        "username": getattr(bot, "username", None),
        "text": text,
        "timestamp": now,
        "ingested_at": ingested_at or now,
        "addressed_to_user_id": addressed_to_user_id,
    })


async def retrieve_group_memory_tool(tool_call, store, chat_id, thread_id, *,
                                     before_id=None, before_time=None, seen=None, max_chars=None):
    try:
        arguments = json.loads(tool_call.get("arguments") or "{}")
    except (TypeError, json.JSONDecodeError):
        return {"content": '{"available": false, "messages": []}'}
    if not isinstance(arguments, dict):
        return {"content": '{"available": false, "messages": []}'}
    generation = store._generation(chat_id) if store is not None else None
    try:
        result = await store.retrieve(
            chat_id, thread_id, arguments, before_id=before_id, before_time=before_time,
            exclude=tuple(seen or ()),
        )
    except Exception as error:
        logger.warning("Group memory retrieval failed (%s).", type(error).__name__)
        result = {"available": False, "messages": []}
    # Final guard: never hand stale pre-clear memory to the model.
    if (
        generation is not None
        and store is not None
        and store._generation(chat_id) != generation
    ):
        result = {"available": False, "messages": [], "scope": "topic", "stale": True}
    rows = result["messages"]
    content = json.dumps(result, ensure_ascii=False)
    while rows and max_chars is not None and len(content) > max_chars:
        rows.pop(0)
        content = json.dumps(result, ensure_ascii=False)
    if seen is not None:
        for row in rows:
            mid = row["message_id"] or row["reply_to_message_id"]
            if mid:
                seen.add(mid)
    return {"content": content}
