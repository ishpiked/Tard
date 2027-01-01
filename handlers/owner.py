"""Private conversational controls and the optional button panel."""
import asyncio
import logging
import re
import secrets
import time
from collections import deque
from html import escape

from telegram import InlineKeyboardMarkup
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError
from telegram.ext import ApplicationHandlerStop

from services import admin, broadcast
from services.conversation import message_text, selected_quote
from services.messaging import is_valid_rich_html, plain_text, reply_answer, retry_seconds, rich_message_payload

logger = logging.getLogger(__name__)
_CANCEL_SECONDS = 5
_HOME = [("Dashboard", "home")]
_BACK = [("Cancel", "home")]
_AUDIENCES = {"users": "Private chats", "groups": "Groups", "all": "All chats"}
_RECIPIENT = {"users": "private chat", "groups": "group", "all": "chat"}
_USAGE_VIEWS = {"usage": "By API", "modes": "By mode", "details": "API and mode"}
_SCOPES = {"user": "User", "chat": "Chat", "global": "Global"}
_BUTTON_STYLES = {"broadcast": "primary", "confirm": "success", "stop": "danger"}
_LABELS = {
    "nvidia": "NVIDIA", "openrouter": "OpenRouter", "ocr": "Document reading",
    "speech": "Voice generation", "transcribe": "Transcription", "identify": "Song recognition",
    "narration": "Voice scripts",
    "intent": "Intent detection", "frames": "Video frames", "tool": "Tools",
}


def _page(title, *blocks, highlight="", footer=""):
    card = f"<blockquote>{highlight}</blockquote>" if highlight else ""
    body = "".join(f"<p>{block}</p>" for block in blocks if block)
    return f"<h3>{title}</h3>{card}{body}" + (f"<footer>{footer}</footer>" if footer else "")


def _quantity(number, unit):
    return f"{number:,} {unit}" + ("" if number == 1 else "s")


def _percent(value, total):
    percent = f"{100 * value / total:.1f}".removesuffix(".0")
    if value and percent == "0":
        percent = "&lt;0.1"
    elif value < total and percent == "100":
        percent = "&gt;99.9"
    return f"{percent}%"


def _meter(value, total):
    filled = round(12 * value / total)
    return f"<code>{'█' * filled}{'░' * (12 - filled)}</code>  {_percent(value, total)}"


def _pagination(route, offset, size, count):
    nav = []
    if offset:
        nav.append(("Previous", f"{route}/{offset - size}"))
    if offset + size < count:
        nav.append(("Next", f"{route}/{offset + size}"))
    if not nav:
        return "", []
    return f"Page {offset // size + 1} of {(count + size - 1) // size}", [nav]


def _summary(state, progress=""):
    users = sum(cid > 0 for cid in state.contacts)
    groups = len(state.contacts) - users
    reach = state.audience_counts()["all"]
    totals = state.totals
    tokens = sum(row[-1] for row in state.usage.values())
    token_line = f"Reported tokens <b>{tokens:,}</b>" if tokens else "No token reports yet"
    if progress:
        highlight = f"<b>Broadcast in progress</b><br/>{progress}"
    else:
        highlight = f"<b>Broadcast reach</b> · {_quantity(reach, 'chat')}"
        if state.contacts:
            highlight += f"<br/>{_meter(reach, len(state.contacts))} eligible"
    return (
        "<h2>Tard · Overview</h2>"
        f"<p>Users <b>{users:,}</b> · Groups <b>{groups:,}</b></p>"
        f"<blockquote>{highlight}</blockquote>"
        "<h4>All time activity</h4>"
        f"<p>Text inputs <b>{totals['text in']:,}</b><br/>"
        f"Text replies <b>{totals['text out']:,}</b><br/>"
        f"Voice notes <b>{totals['voice notes']:,}</b><br/>{token_line}</p>"
        "<hr/>"
        f"<p>Group welcomes <b>{'on' if state.welcomes else 'off'}</b> · {len(state.bans):,} blocked</p>"
        f'<footer>Updated <tg-time unix="{int(time.time())}" format="t">just now</tg-time></footer>'
    )


def _activity(state):
    totals = state.totals
    reach = state.audience_counts()
    inactive = sum(not available for _, available in state.contacts.values())
    excluded = len(state.contacts) - reach["all"] - inactive
    return _page(
        "Activity · All time",
        f"<b>Media</b><br/>Videos received · <b>{totals['video in']:,}</b><br/>"
        f"Transcripts · <b>{totals['transcripts']:,}</b><br/>Voice notes generated · <b>{totals['voice notes']:,}</b><br/>"
        f"Songs identified · <b>{totals['songs matched']:,}</b>",
        f"<b>Broadcast audience</b><br/>{_quantity(reach['users'], 'private chat')} · "
        f"{_quantity(reach['groups'], 'group')}<br/>"
        f"{inactive:,} inactive · {excluded:,} excluded by bans",
        highlight=f"<b>Text messages</b><br/>{totals['text in']:,} received · {totals['text out']:,} sent",
        footer="Incoming text includes captions.",
    )


def _usage(state, view, offset):
    combined = {}
    for (provider, _, mode), values in state.usage.items():
        key = {"usage": (provider,), "modes": (mode,), "details": (provider, mode)}[view]
        existing = combined.get(key, (0, 0, 0, 0, 0))
        combined[key] = tuple(a + b for a, b in zip(existing, values))
    records = sorted(combined.items(), key=lambda pair: (-pair[1][-1], pair[0]))
    overall = sum(row[-1] for _, row in records)
    size = 4
    blocks = []
    for key, (calls, reported, inputs, outputs, total) in records[offset:offset + size]:
        label = " · ".join(escape(_LABELS.get(k, k.capitalize())) for k in key)
        tokens = _quantity(total, "token") if reported else "No token data"
        lines = [f"<b>{label}</b>"]
        if 0 < reported < calls:
            lines.extend((tokens, f"Usage from {reported:,} of {calls:,} calls"))
        else:
            lines.append(f"{tokens} · {_quantity(calls, 'call')}")
        if inputs or outputs:
            partial = " (partial)" if inputs + outputs < total else ""
            lines.append(f"{inputs:,} in · {outputs:,} out{partial}")
        if total and len(records) > 1:
            lines[-1] += f" · <b>{_percent(total, overall)}</b>"
        blocks.append("<br/>".join(lines))
    footer, nav = _pagination(view, offset, size, len(records))
    if not blocks:
        blocks.append("Usage will appear after the first API call.")
    title = {"usage": "Tokens by API", "modes": "Tokens by mode", "details": "Tokens by API and mode"}[view]
    highlight = ""
    if records:
        calls = sum(row[0] for _, row in records)
        reported = sum(row[1] for _, row in records)
        highlight = f"<b>Share of {overall:,} reported tokens</b>" if overall else "<b>No token reports yet</b>"
        highlight += f"<br/>{reported:,} of {_quantity(calls, 'call')} reported usage"
    switch = [(label, f"{key}/0") for key, label in _USAGE_VIEWS.items() if key != view]
    return _page(title, *blocks, highlight=highlight, footer=footer), nav + [switch, _HOME]


def _access(state, offset, note):
    size = 8
    ids = sorted(state.bans, key=lambda cid: (cid < 0, abs(cid)))
    users = sum(cid > 0 for cid in ids)
    listing = "<br/>".join(f"{'User' if cid > 0 else 'Group'} · <code>{cid}</code>"
                           for cid in ids[offset:offset + size])
    footer, nav = _pagination("access", offset, size, len(ids))
    html = _page(
        "Access", note, listing,
        highlight=(f"<b>Blocked</b> · {_quantity(users, 'user')} · {_quantity(len(ids) - users, 'group')}"
                   if ids else "No blocked users or groups."),
        footer=footer or "Blocks apply to bot use and broadcasts.",
    )
    return html, nav + [[("Ban user", "ban/user"), ("Unban user", "unban/user")],
                        [("Ban group", "ban/group"), ("Unban group", "unban/group")], _HOME]


def _blocked(state, kind, page):
    ids = sorted(cid for cid in state.bans if kind in {"all", "chats"} or (cid > 0) == (kind == "users"))
    if not ids:
        return f"No blocked {kind if kind in {'users', 'groups'} else 'users or groups'}."
    size = 35
    last = (len(ids) + size - 1) // size
    page = min(last, max(1, page))
    rows = [f"<b>{len(ids):,}</b> blocked · page {page} of {last}" if last > 1 else f"<b>{len(ids):,}</b> blocked"]
    for cid in ids[(page - 1) * size:page * size]:
        name = state.contacts.get(cid, (None, False))[0]
        label = "User" if cid > 0 else "Group"
        if name and re.fullmatch(r"[a-zA-Z0-9_]{1,32}", name):
            label += " @" + name
        rows.append(f"{label} · <code>{cid}</code>")
    if page < last:
        noun = "bans" if kind == "all" else "blocked " + kind
        rows.append(f"Ask for <b>{noun} page {page + 1}</b> to see more.")
    return "<br/>".join(rows)


def _draft_body(text):
    if not text.strip() or len(text) > 3000:
        return None
    body = escape(text).replace("\n", "<br>")
    return body if is_valid_rich_html(f"<p>{body}</p>") else None


async def _send(bot, chat_id, html, *, message_id=None, buttons=None):
    if not is_valid_rich_html(html):
        raise ValueError("Invalid panel markup.")
    params = {"chat_id": chat_id, "rich_message": rich_message_payload(html, skip_entity_detection=True)}
    if buttons is not None:
        params["reply_markup"] = {"inline_keyboard": buttons}
    # Bound the SDK read itself as well as the overall call. Broadcast delivery
    # retains its own pacing and never retries an unconfirmed send.
    timeouts = {"read_timeout": 12, "connect_timeout": 7} if buttons is not None else {}
    try:
        if message_id:
            return await asyncio.wait_for(bot.edit_message_text(
                text=None, chat_id=params.pop("chat_id"), message_id=message_id, api_kwargs=params, **timeouts,
            ), 20)
        return await asyncio.wait_for(bot.do_api_request("sendRichMessage", params, **timeouts), 20)
    except BadRequest:
        if buttons is None:
            raise
        # A definite rejection permits a standard Telegram panel with the same actions.
        options = dict(chat_id=chat_id, text=plain_text(html), disable_web_page_preview=True,
                       reply_markup=InlineKeyboardMarkup.de_json(params["reply_markup"], bot), **timeouts)
        if message_id:
            return await asyncio.wait_for(bot.edit_message_text(message_id=message_id, **options), 20)
        return await asyncio.wait_for(bot.send_message(**options), 20)


class Panel:
    def __init__(self, state):
        self.state = state
        self.lock = asyncio.Lock()
        self.message_id = None
        self.nonce = ""
        self.expires = 0
        self.waiting = ""
        self.draft = None
        self.pending = None
        self.prompts = deque(maxlen=32)
        self.report = None
        self.last_turn = None
        self.task = None
        self.cancel = asyncio.Event()
        self.receipts = deque(maxlen=20)
        self.broadcast_thread = None
        self.finished = 0
        self.scheduled = False
        self.result = ""
        self.progress = ""
        self.actions = set()
        self.timer = None

    def report_delivered(self, message, topic, ids):
        if message.message_id == self.last_turn and ids:
            self.report = (message.message_thread_id, topic, time.monotonic() + 180, tuple(ids))

    def report_followup(self, message, parent, standalone):
        if not self.report:
            return None
        thread, topic, expiry, ids = self.report
        if (thread != message.message_thread_id or time.monotonic() >= expiry
                or not (standalone or parent and parent.message_id in ids)):
            return None
        return admin.report_followup(message.text, topic)

    def clear(self):
        self.waiting = ""
        self.draft = None
        self.pending = None
        self.actions.clear()
        self.nonce = ""
        if self.timer:
            self.timer.cancel()

    async def close(self):
        self.clear()
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def expire_later(self):
        self.expires = time.monotonic() + 600
        if self.timer:
            self.timer.cancel()
        self.timer = asyncio.get_running_loop().call_later(600, self.clear)

    async def render(self, bot, html, rows):
        nonce = secrets.token_hex(6)
        buttons = []
        for row in rows:
            buttons.append([])
            for label, action in row:
                button = {"text": label, "callback_data": f"op:{nonce}:{action}"}
                if action in _BUTTON_STYLES:
                    button["style"] = _BUTTON_STYLES[action]
                buttons[-1].append(button)
        result = await _send(bot, self.state.owner, html, message_id=self.message_id, buttons=buttons)
        if not self.message_id:
            self.message_id = result["message_id"] if isinstance(result, dict) else result.message_id
        self.nonce = nonce
        self.actions = {action for row in rows for _, action in row}
        self.expire_later()

    async def show(self, bot, action, note=""):
        state = self.state
        self.waiting = ""
        self.draft = None
        sending = self.sending
        route, _, value = action.partition("/")
        if action == "home":
            html = _summary(state, self.progress if sending else "")
            label = "Disable welcomes" if state.welcomes else "Enable welcomes"
            broadcast = "View broadcast progress" if sending else "New broadcast"
            rows = [[("Activity", "activity"), ("Token usage", "usage/0")],
                    [("Access", "access"), ("Rate limits", "limits")],
                    [(label, "toggle"), ("Refresh", "home")],
                    [(broadcast, "broadcast")], [("Close", "close")]]
        elif action == "activity":
            html, rows = _activity(state), [[("Refresh", "activity")], _HOME]
        elif route in _USAGE_VIEWS:
            html, rows = _usage(state, route, int(value))
        elif action == "limits":
            seconds = state.budgets.window_seconds
            period = "second" if seconds == 1 else f"{seconds:g} seconds"
            limits = "<br/>".join(f"{_SCOPES[key]} · <b>{limit:,}</b>"
                                  for key, limit in state.budgets.limits.items())
            html = _page("Rate limits", note,
                         highlight=f"<b>Requests per {period}</b><br/>{limits}",
                         footer="Tap a value to edit it. Changes apply immediately.")
            rows = []
            for key, limit in state.budgets.limits.items():
                step = admin.STEPS[key]
                rows.append([(f"−{step}", f"limit/{key}/-{step}"), (f"{_SCOPES[key]} · {limit:,}", f"set/{key}"),
                             (f"+{step}", f"limit/{key}/{step}")])
            rows.append(_HOME)
        elif route == "set":
            self.waiting = action
            html = _page(f"{_SCOPES[value]} limit", note,
                         "Reply to this panel with a number from 1 to 1,000,000.",
                         highlight=f"Current limit · <b>{state.budgets.limits[value]:,}</b> per "
                                   f"{state.budgets.window_seconds:g} s")
            rows = [[("Cancel", "limits")]]
        elif route == "access":
            html, rows = _access(state, int(value or 0), note)
        elif route in {"ban", "unban"}:
            self.waiting = action
            sign = "positive user" if value == "user" else "negative group"
            html = _page(f"{route.title()} {value}", note,
                         highlight=f"Reply to this panel with the <b>{sign} ID</b>.",
                         footer="This changes access to Tard only.")
            rows = [[("Cancel", "access")]]
        elif route == "broadcast":
            if sending:
                html = _page("Stopping broadcast" if self.cancel.is_set() else "Sending broadcast",
                             highlight=self.progress, footer="Delivered messages stay in their chats.")
                controls = [("Refresh", "broadcast/status")]
                if not self.cancel.is_set():
                    controls.append(("Stop sending", "stop"))
                rows = [controls, _HOME]
            else:
                reach = state.audience_counts()
                html = _page("Broadcast · 1 of 3", note,
                             f"<b>Last broadcast</b><br/>{self.result}" if self.result else "",
                             highlight=f"<b>Audience</b><br/>{_quantity(reach['all'], 'chat')} available",
                             footer="Only active, unblocked chats are included.")
                rows = [[(f"{label} · {reach[key]:,}", f"compose/{key}")]
                        for key, label in _AUDIENCES.items()] + [_HOME]
        elif route == "compose":
            recipients = state.audience_counts()[value]
            if not recipients:
                return await self.show(bot, "broadcast", "No eligible chats in that audience.")
            self.waiting = action
            html = _page("Broadcast · 2 of 3", note,
                         "Reply to this panel with your message.",
                         highlight=f"<b>{_AUDIENCES[value]}</b> · {_quantity(recipients, 'recipient')}",
                         footer="Up to 3,000 characters. Review before sending.")
            rows = [[("Change audience", "broadcast")], _BACK]
        else:
            return
        await self.render(bot, html, rows)

    async def input(self, bot, text):
        action = self.waiting
        if not action:
            return
        verb, target = action.split("/")
        if verb == "set":
            limit = admin.limit_value(text)
            if limit is None:
                return await self.show(bot, action, "That limit is invalid.")
            await self.state.change(target, limit)
            return await self.show(bot, "limits", f"{_SCOPES[target]} limit set to <b>{limit:,}</b>.")
        if verb == "compose":
            audience = self.state.audience(target)
            if not audience:
                return await self.show(bot, "broadcast", "No eligible chats in that audience.")
            body = _draft_body(text)
            if not body:
                return await self.show(bot, action, "Send a text message of 1 to 3,000 characters.")
            self.draft = (f"<p>{body}</p>", audience)
            self.waiting = ""
            preview = _page("Broadcast · 3 of 3", body,
                            highlight=f"<b>Review</b> · {_AUDIENCES[target]}<br/>"
                                      f"{_quantity(len(audience), 'recipient')}",
                            footer="Only the message above will be sent.")
            return await self.render(bot, preview, [
                [(f"Send to {len(audience):,}", "confirm")],
                [("Replace text", action), ("Cancel", "home")],
            ])
        if not admin.valid_id(text, target, self.state):
            return await self.show(bot, action, "That ID is invalid or reserved.")
        await self.state.change(verb, int(text))
        await self.show(bot, "access", f"Access {'blocked' if verb == 'ban' else 'restored'} for <code>{text}</code>.")

    @property
    def sending(self):
        return self.task is not None and not self.task.done() and not self.result

    def broadcast_control(self, message, parent, standalone):
        if self.broadcast_thread != message.message_thread_id:
            return None
        related = parent and parent.message_id in self.receipts and not message.external_reply
        recent = self.finished and time.monotonic() - self.finished < 90
        if related or (standalone and (self.sending or (recent and not (self.draft or self.pending or self.waiting)))):
            return broadcast.control(message.text)

    def start_broadcast(self, bot, *, thread=None, receipts=(), delay=0, audience_name=None):
        if not self.draft or self.sending:
            return False
        draft = self.draft
        self.clear()
        self.prompts.extend(self.receipts)
        self.receipts.clear()
        self.receipts.extend(receipts)
        self.broadcast_thread = thread
        self.finished = 0
        self.scheduled = delay > 0
        self.result = ""
        count = len(draft[1])
        self.progress = f"{_meter(0, count)}<br/>0 of {count:,} processed"
        self.cancel.clear()
        self.task = asyncio.create_task(self.broadcast(bot, *draft, delay=delay, audience_name=audience_name))
        return True

    def broadcast_status(self):
        if self.sending:
            label = "Stopping" if self.cancel.is_set() else "Queued" if self.scheduled else "Sending"
            return f"{label} · {self.progress.partition('<br/>')[2]}"
        if self.draft:
            return f"The draft is ready for <b>{_quantity(len(self.draft[1]), 'chat')}</b>. Nothing sent yet."
        reach = self.state.audience_counts()
        status = (f"I can reach <b>{_quantity(reach['users'], 'private chat')}</b> and "
                  f"<b>{_quantity(reach['groups'], 'group')}</b>.")
        return status + (f"<br/>Last broadcast · {self.result}" if self.result else "")

    async def respond(self, bot, message, request, *, suggested=False):
        """Complete a direct owner request in the conversation, under the same lock as buttons."""
        state = self.state
        action, value = request
        verb, _, target = action.partition("/")

        async def say(body):
            return await reply_answer(message, f"<p>{body}</p>", bot)

        async def ask(body, kind=action, detail=value, *, preview=False):
            ids = await reply_answer(message, body, bot) if preview else await say(body)
            if not ids:
                raise ValueError("Missing Telegram prompt ID.")
            self.pending = admin.Pending(kind, detail, ids[0], message.message_thread_id)
            self.prompts.append(ids[0])
            self.expire_later()

        async def approve(description, change):
            await ask(description + " Reply here with <b>yes</b> or <b>cancel</b>.", "approve", change)

        if verb == "blocks":
            return await say(_blocked(state, target, value))
        if action == "welcomestatus":
            return await say(f"Group welcomes are <b>{'on' if state.welcomes else 'off'}</b>.")
        if action == "status":
            ids = await say(self.broadcast_status())
            if self.sending or (self.result and not self.draft):
                self.receipts.extend(ids)
            return
        if action == "confirm":
            if self.pending and self.pending.action.startswith(("approve", "handle/", "review/")):
                return await say("Reply directly to the latest preview to confirm it.")
            return await say("There’s no current preview to confirm.")
        if action == "deliver":
            if not self.draft or self.sending:
                return await say("That preview expired. Nothing sent.")
            preview_id = self.pending.message_id
            audience_name = _RECIPIENT[self.pending.action.split("/")[1]]
            count = len(self.draft[1])
            ids = await say(f"I’ll send it to <b>{_quantity(count, audience_name)}</b> in {_CANCEL_SECONDS:g} seconds. "
                            "Reply <b>stop</b> to cancel.")
            if not ids or not self.start_broadcast(
                    bot, thread=message.message_thread_id, receipts=(preview_id, *ids),
                    delay=_CANCEL_SECONDS, audience_name=audience_name):
                self.clear()
                return await say("I couldn’t start the broadcast. Nothing sent.")
            return
        if action == "stop" and self.sending:
            self.cancel.set()
            if self.scheduled:
                # The worker acknowledges cancellation as soon as the wait is interrupted.
                return
            return await say("I’m stopping the remaining deliveries. Messages already sent will stay in their chats.")
        if action == "finished":
            return await say(f"That broadcast already ended. {self.result}<br/>I can’t recall delivered messages.")
        if action == "stop" and not (self.draft or self.waiting.startswith("compose/") or
                                     self.pending and self.pending.action.startswith(("compose/", "audience"))):
            return await say("There’s no broadcast to cancel.")
        if action == "clarify":
            return await say("Which setting do you want to change?")
        if verb in {"compose", "audience"} and self.sending:
            return await say(self.broadcast_status())

        self.clear()
        self.message_id = None
        if action in {"cancel", "stop"}:
            return await say("Cancelled. Nothing else will happen.")
        if action == "welcomes":
            if suggested:
                return await approve(f"Turn group welcomes <b>{'on' if value else 'off'}</b>?", request)
            status = "on" if value else "off"
            if state.welcomes == value:
                return await say(f"Group welcomes are already <b>{status}</b>.")
            await state.change("welcomes", value)
            return await ask(f"Group welcomes are <b>{status}</b> now.", "changed/welcomes", ("welcomes", not value))
        if verb in {"set", "adjust"}:
            if not target:
                return await ask("Which limit should I change? <b>Per user</b>, <b>per chat</b> or <b>global</b>?")
            current = state.budgets.limits[target]
            period = f"{state.budgets.window_seconds:g} seconds"
            label = _SCOPES[target]
            if verb == "adjust":
                amount = admin.limit_value(value[1:]) if value[1:] else admin.STEPS[target]
                limit = current + (amount if value[0] == "+" else -amount) if amount else None
            else:
                limit = admin.limit_value(value)
            if not limit or not 1 <= limit <= 1_000_000:
                return await ask(f"The {label.lower()} limit is <b>{current:,}</b> requests per {period}. "
                                 "What should I set it to? Pick a number from 1 to 1,000,000.", "set/" + target, "")
            if current == limit:
                return await say(f"The {label.lower()} limit is already <b>{limit:,}</b> requests per {period}.")
            if suggested:
                return await approve(f"Change the {label.lower()} limit from <b>{current:,}</b> to "
                                     f"<b>{limit:,}</b> requests per {period}?", ("set/" + target, str(limit)))
            await state.change(target, limit)
            return await ask(f"I changed the {label.lower()} limit from <b>{current:,}</b> to "
                             f"<b>{limit:,}</b> requests per {period}.", "changed/" + target, ("set/" + target, str(current)))
        if verb == "handle":
            action, handle, cid = value
            verb, _, kind = action.partition("/")
            if admin.contact_id(state, handle, kind) != cid:
                return await say("That username changed since the preview. Nothing changed. Send the numeric ID instead.")
            value = str(cid)
            target = kind
        if verb in {"ban", "unban"}:
            if value.startswith("@"):
                cid = admin.contact_id(state, value, target)
                if cid is None:
                    return await ask("I can’t match that username to a single chat. Send the numeric Telegram ID.", action, "")
                change = "Block bot access for" if verb == "ban" else "Restore bot access for"
                return await ask(f"{change} <b>{escape(value)}</b> (<code>{cid}</code>)? "
                                 "Reply here with <b>yes</b> or <b>cancel</b>.", "handle/" + target, (action, value, cid))
            if not admin.valid_id(value, target, state):
                kind = {"user": "positive user ID", "group": "negative group ID", "": "user or group ID"}[target]
                prefix = "That ID is invalid or reserved. " if value else ""
                return await ask(f"{prefix}Send the {kind} or a known @username.", action, "")
            cid = int(value)
            blocked = verb == "ban"
            if suggested:
                change = "Block bot access for" if blocked else "Restore bot access for"
                return await approve(f"{change} <code>{cid}</code>?", request)
            outcome = "blocked" if blocked else "restored"
            if (cid in state.bans) == blocked:
                return await say(f"Bot access for <code>{cid}</code> is already <b>{outcome}</b>.")
            await state.change(verb, cid)
            undo = "unban" if blocked else "ban"
            return await ask(f"Bot access for <code>{cid}</code> is <b>{outcome}</b>.",
                             "changed/access", (undo + "/" + target, value))
        if action == "audience":
            return await ask("Who should get it? <b>Private chats</b>, <b>groups</b> or <b>everyone</b>?"
                             + (" I’ve kept your text." if value else ""))
        if verb == "compose":
            recipients = state.audience(target)
            if not recipients:
                return await say("There are no active, unblocked chats in that audience.")
            body = _draft_body(value)
            if not body:
                return await ask(f"Send the message for <b>{_AUDIENCES[target].lower()}</b> next, "
                                 "up to 3,000 characters.", action, "")
            preview = (f"<p><b>{_AUDIENCES[target]}</b> · {_quantity(len(recipients), 'recipient')}</p>"
                       f"<blockquote>{body}</blockquote>"
                       "<p>Reply here with <b>send it</b> to confirm. You can also change the audience, "
                       "replace the text or cancel.</p>")
            await ask(preview, "review/" + target, value, preview=True)
            self.draft = (f"<p>{body}</p>", recipients)
            return
        raise ValueError("Unknown owner request.")

    async def open(self, bot, request):
        self.clear()
        self.message_id = None
        await self.show(bot, request[0])

    async def click(self, bot, query):
        action = (query.data or "").split(":")[-1]
        if (not self.nonce or time.monotonic() > self.expires or query.message.message_id != self.message_id
                or action not in self.actions or query.data != f"op:{self.nonce}:{action}"):
            await query.answer("Expired. Send “open dashboard” for a new panel.")
            return
        self.actions.clear()
        try:
            await asyncio.wait_for(query.answer(), 3)
        except (TelegramError, asyncio.TimeoutError) as error:
            # Stopping Telegram's button spinner is independent of executing the validated action.
            logger.warning("Owner button acknowledgement unavailable (%s).", type(error).__name__)
        if action == "close":
            self.clear()
            return await self.render(bot, "<p>Panel closed.</p>", [])
        if action == "toggle":
            await self.state.change("welcomes", not self.state.welcomes)
            action = "home"
        elif action.startswith("limit/"):
            _, key, step = action.split("/")
            await self.state.change(key, min(1000000, max(1, self.state.budgets.limits[key] + int(step))))
            action = "limits"
        elif action == "stop":
            self.cancel.set()
            action = "broadcast"
        elif action == "confirm" and self.start_broadcast(
                bot, thread=query.message.message_thread_id, receipts=(query.message.message_id,)):
            action = "broadcast"
        await self.show(bot, action)

    async def broadcast(self, bot, html, audience, *, delay=0, audience_name=None):
        sent = failed = 0
        if delay:
            try:
                await asyncio.wait_for(self.cancel.wait(), delay)
            except asyncio.TimeoutError:
                pass
            self.scheduled = False
        for index, cid in enumerate(audience, 1):
            if self.cancel.is_set():
                break
            for attempt in range(2):
                name, active = self.state.contacts.get(cid, (None, False))
                if not active or cid in self.state.bans or self.cancel.is_set():
                    break
                try:
                    await _send(bot, cid, html)
                    sent += 1
                except RetryAfter as error:
                    delay = retry_seconds(error)
                    if not attempt and delay <= 30:
                        try:
                            await asyncio.wait_for(self.cancel.wait(), delay)
                        except asyncio.TimeoutError:
                            pass
                        continue
                    failed += 1
                    self.cancel.set()
                except Forbidden:
                    self.state.register(cid, name, False)
                    failed += 1
                except Exception:
                    # A timeout may mean delivery succeeded. Never retry it.
                    failed += 1
                break
            self.progress = (f"{_meter(index, len(audience))}<br/><b>{index:,} of {len(audience):,}</b> processed<br/>"
                             f"{sent:,} sent · {failed:,} failed or unconfirmed")
            if index < len(audience):
                await asyncio.sleep(0.07)
        self.finished = time.monotonic()
        skipped = len(audience) - sent - failed
        self.result = (f"{sent:,} sent · {skipped:,} skipped"
                       f"<br/>{failed:,} failed or unconfirmed")
        stopped = self.cancel.is_set()
        summary = _page("Broadcast stopped" if stopped else "Broadcast complete", highlight=self.result)
        try:
            async with self.lock:
                # Leave any new owner workflow alone if they navigated away during delivery.
                if "broadcast/status" in self.actions:
                    return await self.render(bot, summary, [[("New broadcast", "broadcast")], _HOME])
            if audience_name:
                if stopped and not (sent or failed):
                    summary = "<p>Cancelled before delivery. <b>Nothing sent.</b></p>"
                else:
                    lines = [f"Sent to <b>{_quantity(sent, audience_name)}</b>."]
                    if skipped:
                        lines.append(f"{skipped:,} skipped.")
                    if failed:
                        lines.append(f"{failed:,} failed or unconfirmed.")
                    summary = "<p>" + " ".join(lines) + "</p>"
            receipt = await _send(bot, self.state.owner, summary)
            mid = receipt.get("message_id") if isinstance(receipt, dict) else getattr(receipt, "message_id", None)
            if mid and self.task is asyncio.current_task():
                self.receipts.append(mid)
        except Exception as error:
            logger.warning("Owner summary unavailable (%s).", type(error).__name__)


async def guard(update, context):
    data = context.application.bot_data
    state = data.get("control")
    if state:
        state.observe(update)
        if state.blocked(update):
            raise ApplicationHandlerStop
    query = update.callback_query
    message = query.message if query else update.message
    if not message or message.chat.type != "private":
        return
    user = query.from_user if query else message.from_user
    if (not user or user.is_bot or user.id != message.chat.id
            or getattr(message, "business_connection_id", None)):
        return
    command = (message.text or "").strip() if not query else ""
    parent = getattr(message, "reply_to_message", None)
    direct = (not query and not message.forward_origin and not getattr(message, "via_bot", None)
              and not getattr(message, "sender_chat", None))
    standalone = not (parent or getattr(message, "external_reply", None) or getattr(message, "quote", None))
    if direct and standalone and re.fullmatch(r"what(?:'s| is) my telegram (?:user )?id[?.!]*", command, re.I):
        await context.bot.send_message(user.id, f"Your Telegram user ID is {user.id}.", read_timeout=12)
        raise ApplicationHandlerStop
    candidate = admin.parse(command, getattr(context.bot, "username", None)) if direct and command else None
    if not state or user.id != state.owner:
        if direct:
            context.owner_question = admin.question(command, candidate)
        return
    panel = data["panel"]
    buttons = getattr(getattr(parent, "reply_markup", None), "inline_keyboard", ())
    old_panel = (getattr(getattr(parent, "from_user", None), "id", None) == context.bot.id
                 and any(str(b.callback_data).startswith("op:") for row in buttons for b in row))
    try:
        async with panel.lock:
            if query:
                panel.report = None
                await panel.click(context.bot, query)
                raise ApplicationHandlerStop
            if panel.expires and time.monotonic() >= panel.expires:
                panel.clear()
            current = parent and parent.message_id == panel.message_id
            pending = panel.pending
            replying = bool(pending and parent and parent.message_id == pending.message_id
                            and pending.thread == message.message_thread_id
                            and not getattr(message, "external_reply", None))
            previous_prompt = parent and parent.message_id in panel.prompts and not replying
            request = None
            suggested = False
            if direct:
                panel.last_turn = message.message_id
            followup = panel.report_followup(message, parent, standalone) if direct and command else None
            panel.report = None
            control = panel.broadcast_control(message, parent, standalone) if direct and command else None
            if control:
                request = ("finished" if control == "stop" and not panel.sending else control, "")
            elif direct and command and not previous_prompt and not (current and panel.waiting):
                question = admin.question(command, candidate)
                if (pending and (standalone or replying) and pending.thread == message.message_thread_id
                        and message.message_id > pending.message_id and (replying or not question)):
                    request = admin.followup(pending, command, replying=replying)
                if not request:
                    if (pending and standalone and pending.thread == message.message_thread_id
                            and pending.action.startswith(("adjust/", "set/", "ban/", "unban/"))):
                        # A later bare number must not answer a question the owner has moved past.
                        panel.clear()
                    question = question or (followup if not candidate else None)
                    if question:
                        panel.report = (message.message_thread_id, question, time.monotonic() + 180, ())
                        context.owner_question = question
                        return
                    if candidate and candidate[0].startswith("reference/"):
                        # The owner's own words choose the audience. Quoted text is only draft material.
                        draft = ""
                        if (parent and not current and not old_panel and not replying
                                and not getattr(parent, "has_protected_content", False)
                                and not getattr(message, "external_reply", None)):
                            draft = selected_quote(message) or message_text(parent, full=True)
                        audience = candidate[0].split("/")[1]
                        request = ("compose/" + audience if audience else "audience", draft)
                    elif candidate and (standalone or candidate[0] in admin.READ_ONLY or
                                        candidate[0] in {"status", "confirm", "welcomestatus"} or
                                        candidate[0].startswith("blocks/") or (replying and candidate[0] == "stop")):
                        request = candidate
                    elif (standalone and not (panel.waiting or panel.draft)
                          and (not pending or pending.action.startswith("changed/"))):
                        request = await admin.suggest(data.get("model_client"), command)
                        suggested = bool(request)
            if request or (current and panel.waiting and direct):
                dedupe = data.get("update_dedupe")
                if dedupe is not None:
                    claim = dedupe.claim(("owner", update.update_id))
                    if claim is None:
                        raise ApplicationHandlerStop
                    claim.commit()
                if not request:
                    await panel.input(context.bot, command)
                elif request[0] in admin.READ_ONLY:
                    await panel.open(context.bot, request)
                else:
                    await panel.respond(context.bot, message, request, suggested=suggested)
            elif panel.waiting:
                await context.bot.send_message(state.owner, "Reply directly to the current panel, or tap Cancel.")
            elif old_panel or current:
                await context.bot.send_message(state.owner, "Send “open dashboard” to see the controls.")
            elif previous_prompt:
                await reply_answer(message, "<p>That request is no longer active. I haven’t made any changes.</p>", context.bot)
            elif replying and pending.action.startswith(("review/", "approve", "handle/", "compose/")):
                await reply_answer(message, "<p>I haven’t confirmed anything. Reply with <b>cancel</b> to discard it.</p>",
                                   context.bot)
            else:
                return
    except ApplicationHandlerStop:
        raise
    except Exception as error:
        logger.warning("Owner request failed (%s, cause=%s).",
                       type(error).__name__, type(error.__cause__).__name__)
        try:
            await context.bot.send_message(
                state.owner, "I couldn’t confirm the result. Ask me for the current status before trying again.",
                read_timeout=12,
            )
        except Exception:
            pass
    raise ApplicationHandlerStop
