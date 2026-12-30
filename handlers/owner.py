"""Private, unlisted owner controls. No administrative input reaches the model."""
import asyncio
import logging
import re
import secrets
import time
from html import escape

from telegram import InlineKeyboardMarkup
from telegram.error import BadRequest, Forbidden, RetryAfter, TelegramError
from telegram.ext import ApplicationHandlerStop

from services.conversation import message_text, selected_quote
from services.messaging import is_valid_rich_html, plain_text, retry_seconds, rich_message_payload

logger = logging.getLogger(__name__)
_HOME = [("Dashboard", "home")]
_BACK = [("Cancel", "home")]
_AUDIENCES = {"users": "Private chats", "groups": "Groups", "all": "All chats"}
_USAGE_VIEWS = {"usage": "By API", "modes": "By mode", "details": "API and mode"}
_SCOPES = {"user": "User", "chat": "Chat", "global": "Global"}
_STEPS = {"user": 1, "chat": 5, "global": 10}
_BUTTON_STYLES = {"broadcast": "primary", "confirm": "success", "stop": "danger"}
_LABELS = {
    "nvidia": "NVIDIA", "openrouter": "OpenRouter", "ocr": "Document reading",
    "speech": "Voice generation", "transcribe": "Transcription", "identify": "Song recognition",
    "narration": "Voice scripts",
    "intent": "Intent detection", "frames": "Video frames", "tool": "Tools",
}


_AUDIENCE = r"(?:all )?(?:the )?(?:users|private chats|groups|group chats|chats)|everyone|everybody|all"
_BROADCAST = re.compile(
    rf"^(?:/?broadcast|announce|send (?:out )?a broadcast|send(?= (?:this|that|it) to (?:{_AUDIENCE})\b))"
    rf"(?: (?P<ref>this|that|it)(?: message)?(?= to (?:{_AUDIENCE})\b|[:：,.\n!?]| (?:please|pls|plz)$|$))?"
    rf"(?: to (?P<target>{_AUDIENCE}))?"
    r"(?=$|[\s:：,.!?])(?:\s*[:：,]\s*|\s+)?(?P<body>.*)$", re.I | re.S,
)
_READ_ONLY = {"home", "activity", "usage/0", "modes/0", "details/0", "access", "limits", "broadcast"}


def _owner_request(text, username):
    """Parse a direct request locally. Draft text never goes to a classifier."""
    text = re.sub(r"^/owner(?:@" + re.escape(username or "") + r")?(?:\s+|$)", "", text, flags=re.I)
    if not text:
        return "home", ""
    handle = re.escape(username or "tard")
    lead = re.match(
        rf"^(?:(?:hey|yo|ok(?:ay)?|tard|@(?:tard|{handle})|bro|please|pls|plz|just|"
        r"(?:can|could|will|would) (?:you|u)|i (?:want|need) (?:you )?to)[,\s]+)+", text, re.I,
    )
    if lead:
        text = text[lead.end():]
    command = " ".join(text.casefold().replace("’", "'").split()).removeprefix("/").rstrip(".!")
    command = re.sub(r"(?:,? (?:please|pls|plz|bro|rn|right now))+(?=\??$)", "", command)
    if lead and re.search(r"\b(?:can|could|will|would) (?:you|u)\b", lead[0], re.I):
        command = command.removesuffix("?")
    view = re.sub(
        r"^(?:(?:show|give|get|send|tell|pull up|open|display|check|fetch)(?: me)? |"
        r"gimme |let me see |i (?:want to|wanna) see |what(?:'?s| are| is) )?(?:about )?"
        r"(?:(?:the|my|your|our|this|all|current|overall|total|bot(?:'s)?|tard(?:'s)?) )*",
        "", command.rstrip("?"),
    )
    for route, pattern in (
        ("home", r"(?:owner |admin |control )?(?:panel|dashboard)|stats?|statistics|overview|"
                 r"(?:stats|statistics) (?:for|of) (?:the |this )?bot|enable|disable|"
                 r"(?:user|group)(?: and (?:group|user))? counts?|"
                 r"how many (?:users|groups|chats)(?: and (?:users|groups|chats))?"
                 r"(?: (?:(?:do )?(?:you|we) have|does (?:the bot|this bot|tard) have|are there|use (?:you|this bot)))?"),
        ("activity", r"activity(?: stats)?|usage stats|message stats|media stats|voice stats"),
        ("usage/0", r"tokens?(?: usage| stats| (?:by|per) api| burned| burnt| used)?|api usage|"
                    r"how many tokens (?:(?:have|did) (?:you|we) (?:use|burn|used|burnt|burned)|"
                    r"(?:were |are )?(?:used|burned|burnt))"),
        ("modes/0", r"(?:tokens?|usage)(?: usage)? (?:by|per) mode"),
        ("details/0", r"(?:tokens?|usage)(?: usage)? (?:by|per) api and mode"),
        ("access", r"access|bans?|ban list|(?:blocked|banned) (?:chats|users|groups)"),
        ("limits", r"(?:rate )?limits?"),
        ("broadcast", r"broadcast(?: status| progress| menu| panel)?"),
    ):
        if re.fullmatch(pattern, view):
            return route, ""

    if re.fullmatch(r"(?:stop|cancel) (?:the |my )?broadcast", command):
        return "stop", ""
    broadcast = _BROADCAST.fullmatch(text)
    if broadcast:
        target = (broadcast["target"] or "").casefold()
        audience = ("groups" if "group" in target else "users" if "user" in target or "private" in target
                    else "all")
        draft = broadcast["body"].strip()
        if not draft.strip(".!?") or (broadcast["ref"] and draft.lower() in {"please", "pls", "plz"}):
            if broadcast["ref"]:
                return "reference/" + audience, ""
            return ("compose/" + audience if target else "broadcast"), ""
        return "compose/" + audience, draft

    welcomes = (r"(?:the )?(?:group )?(?:welcom(?:e|ing)(?: (?:messages?|msgs?)|s)?|greetings?)"
                r"(?: (?:in|for) (?:all )?(?:groups?|group chats?|new members))?")
    match = re.fullmatch(r"(enable|disable|turn on|turn off|switch on|switch off|stop|start) " + welcomes, command)
    if match:
        return "welcomes", match[1] in {"enable", "turn on", "switch on", "start"}
    match = re.fullmatch(r"(?:(?:turn|switch|set) )?" + welcomes + r" (?:to )?(on|off)", command)
    if match:
        return "welcomes", match[1] == "on"
    match = re.fullmatch(r"(unban|ban|block|unblock)(?: (?:the )?(user|group))?(?: (?:with )?id)?(?:[: ]+(-?\d+))?", command)
    if match:
        if not match[2] and not match[3]:
            return "access", ""
        verb = "unban" if match[1].startswith("un") else "ban"
        kind = match[2] or ("group" if match[3].startswith("-") else "user")
        return f"{verb}/{kind}", match[3] or ""

    command = re.sub(r"\b(rate limit|limit) (?:for|per) (?:each )?(user|chat)s?\b", r"\2 \1", command)
    command = re.sub(r"\bper[ -](user|chat)\b", r"\1", command)
    match = re.fullmatch(r"(?:(?:set|change) )?(?:the )?(user|chat|global) (?:rate )?limit(?: (?:to )?([\d,]+))?", command)
    if match:
        return "set/" + match[1], match[2] or ""
    match = re.fullmatch(r"(increase|decrease|raise|lower|reduce|bump|set|change) (?:the )?"
                         r"(?:(user|chat|global) )?(?:rate )?limit(?: (by|to) (\d{1,7}))?", command)
    if match:
        if not match[2]:
            return "limits", ""
        if match[3] == "to":
            return "set/" + match[2], match[4]
        if match[1] not in {"set", "change"}:
            sign = 1 if match[1] in {"increase", "raise", "bump"} else -1
            return "adjust/" + match[2], sign * int(match[4] or _STEPS[match[2]])
    return None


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
        self.task = None
        self.cancel = asyncio.Event()
        self.result = ""
        self.progress = ""
        self.actions = set()
        self.timer = None

    def clear(self):
        self.waiting = ""
        self.draft = None
        self.actions.clear()
        self.nonce = ""
        if self.timer:
            self.timer.cancel()

    async def close(self):
        self.clear()
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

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
        self.expires = time.monotonic() + 600
        if self.timer:
            self.timer.cancel()
        self.timer = asyncio.get_running_loop().call_later(600, self.clear)

    async def show(self, bot, action, note=""):
        state = self.state
        self.waiting = ""
        self.draft = None
        sending = self.task is not None and not self.task.done()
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
                step = _STEPS[key]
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
            if re.fullmatch(r"[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2}", text):
                text = text.replace(",", "")
            if not re.fullmatch(r"[1-9][0-9]{0,6}", text) or int(text) > 1_000_000:
                return await self.show(bot, action, "That limit is invalid.")
            await self.state.change(target, int(text))
            return await self.show(bot, "limits", f"{_SCOPES[target]} limit set to <b>{int(text):,}</b>.")
        if verb == "compose":
            audience = self.state.audience(target)
            if not audience:
                return await self.show(bot, "broadcast", "No eligible chats in that audience.")
            body = escape(text).replace("\n", "<br>")
            html = f"<p>{body}</p>"
            if not 0 < len(text) <= 3000 or not is_valid_rich_html(html):
                return await self.show(bot, action, "Send a text message of 1 to 3,000 characters.")
            self.draft = (html, audience)
            self.waiting = ""
            preview = _page("Broadcast · 3 of 3", body,
                            highlight=f"<b>Review</b> · {_AUDIENCES[target]}<br/>"
                                      f"{_quantity(len(audience), 'recipient')}",
                            footer="Only the message above will be sent.")
            return await self.render(bot, preview, [
                [(f"Send to {len(audience):,}", "confirm")],
                [("Replace text", action), ("Cancel", "home")],
            ])
        if (not re.fullmatch(r"-?[1-9][0-9]{0,15}", text) or (target == "group") != text.startswith("-")
                or abs(int(text)) >= 2**52 or int(text) in {self.state.owner, self.state.bot_id}):
            return await self.show(bot, action, "That ID is invalid or reserved.")
        await self.state.change(verb, int(text))
        await self.show(bot, "access", f"Access {'blocked' if verb == 'ban' else 'restored'} for <code>{text}</code>.")

    async def open(self, bot, request):
        action, value = request
        self.clear()
        self.message_id = None
        if action == "stop":
            if self.task and not self.task.done():
                self.cancel.set()
            return await self.show(bot, "broadcast")
        if action == "welcomes":
            await self.state.change("welcomes", value)
            return await self.show(bot, "home")
        if action.startswith("adjust/"):
            target = action.split("/")[1]
            action, value = "set/" + target, str(self.state.budgets.limits[target] + value)
        if action.startswith("compose/") and self.task and not self.task.done():
            return await self.show(bot, "broadcast")
        if value:
            self.waiting = action
            return await self.input(bot, value)
        await self.show(bot, action)

    async def click(self, bot, query):
        action = (query.data or "").split(":")[-1]
        if (not self.nonce or time.monotonic() > self.expires or query.message.message_id != self.message_id
                or action not in self.actions or query.data != f"op:{self.nonce}:{action}"):
            await query.answer("Expired. Send “stats” for a new panel.")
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
        elif action == "confirm" and self.draft and (not self.task or self.task.done()):
            draft, self.draft = self.draft, None
            self.result = ""
            count = len(draft[1])
            self.progress = f"{_meter(0, count)}<br/>0 of {count:,} processed"
            self.cancel.clear()
            self.task = asyncio.create_task(self.broadcast(bot, *draft))
            action = "broadcast"
        await self.show(bot, action)

    async def broadcast(self, bot, html, audience):
        sent = failed = 0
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
            await asyncio.sleep(0.07)
        self.result = (f"{sent:,} sent · {len(audience) - sent - failed:,} skipped"
                       f"<br/>{failed:,} failed or unconfirmed")
        summary = _page("Broadcast stopped" if self.cancel.is_set() else "Broadcast complete",
                        highlight=self.result)
        try:
            async with self.lock:
                # Leave any new owner workflow alone if they navigated away during delivery.
                if "broadcast/status" in self.actions:
                    return await self.render(bot, summary, [[("New broadcast", "broadcast")], _HOME])
            await _send(bot, self.state.owner, summary)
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
    if direct and standalone and re.fullmatch(
        r"(?:am i (?:the |your )?(?:bot )?owner|check (?:my )?owner access|"
        r"what(?:'s| is) my telegram (?:user )?id)[?.!]*", command, re.I,
    ):
        status = "Owner access confirmed." if state and user.id == state.owner else "No owner access on this account."
        await context.bot.send_message(user.id, f"{status}\nYour Telegram user ID is {user.id}.", read_timeout=12)
        raise ApplicationHandlerStop
    if not state or user.id != state.owner:
        return
    panel = data["panel"]
    buttons = getattr(getattr(parent, "reply_markup", None), "inline_keyboard", ())
    old_panel = (getattr(getattr(parent, "from_user", None), "id", None) == context.bot.id
                 and any(str(b.callback_data).startswith("op:") for row in buttons for b in row))
    current = parent and parent.message_id == panel.message_id
    request = None
    if direct and command and not (current and panel.waiting):
        candidate = _owner_request(command, getattr(context.bot, "username", None))
        if candidate and candidate[0].startswith("reference/"):
            # Only the owner's typed instruction selects the audience. A reply is untrusted draft text.
            draft = ""
            if (parent and not current and not old_panel and not getattr(parent, "has_protected_content", False)
                    and not getattr(message, "external_reply", None)):
                draft = selected_quote(message) or message_text(parent, full=True)
            request = ("compose/" + candidate[0].split("/")[1], draft)
        elif candidate and (standalone or candidate[0] in _READ_ONLY):
            request = candidate
    if not (query or request or current or old_panel or panel.waiting):
        return
    try:
        async with panel.lock:
            if query:
                await panel.click(context.bot, query)
            elif request:
                dedupe = data.get("update_dedupe")
                if dedupe is not None:
                    claim = dedupe.claim(("owner", update.update_id))
                    if claim is None:
                        raise ApplicationHandlerStop
                    claim.commit()
                await panel.open(context.bot, request)
            elif (parent and parent.message_id == panel.message_id and panel.waiting
                  and time.monotonic() < panel.expires and direct):
                await panel.input(context.bot, command)
            elif panel.waiting:
                await context.bot.send_message(state.owner, "Reply directly to the current panel, or tap Cancel.")
            elif old_panel or current:
                await context.bot.send_message(state.owner, "Send “stats” to open the dashboard.")
    except ApplicationHandlerStop:
        raise
    except Exception as error:
        logger.warning("Owner panel action failed (%s, cause=%s).",
                       type(error).__name__, type(error.__cause__).__name__)
        try:
            await context.bot.send_message(
                state.owner, "I couldn't confirm the panel update. Send “stats” to check the current state.",
                read_timeout=12,
            )
        except Exception:
            pass
    raise ApplicationHandlerStop
