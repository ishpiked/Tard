"""Private, unlisted owner controls. No administrative input reaches the model."""
import asyncio
import logging
import re
import secrets
import time
from collections import Counter
from html import escape

from telegram.error import Forbidden, RetryAfter
from telegram.ext import ApplicationHandlerStop

from services.messaging import is_valid_rich_html, retry_seconds, rich_message_payload

logger = logging.getLogger(__name__)
_HOME = [("Dashboard", "home")]
_BACK = [("Cancel", "home")]
_AUDIENCES = {"users": "Private chats", "groups": "Groups", "all": "All chats"}


def _table(headers, rows):
    return ("<table><tr>" + "".join(f"<th>{escape(h)}</th>" for h in headers) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row)
                      + "</tr>" for row in rows) + "</table>")


def _summary(state):
    totals = state.totals
    users = sum(cid > 0 for cid in state.contacts)
    groups = len(state.contacts) - users
    tokens = sum(row[-1] for row in state.usage.values())
    return (
        "<h3>Tard · Owner dashboard</h3>"
        f"<p><b>{tokens:,}</b> reported tokens</p>"
        + _table(("Reach", "Known", "Eligible"), [
            ("Private users", users, len(state.audience("users"))),
            ("Groups", groups, len(state.audience("groups"))),
        ])
        + _table(("Activity", "Total"), [
            (key.capitalize(), f"{totals[key]:,}")
            for key in ("text in", "text out", "video in", "transcripts", "voice notes", "songs matched")
        ])
        + f"<footer>{len(state.bans)} blocked · Group welcomes {'on' if state.welcomes else 'off'}</footer>"
    )


def _usage(state, page):
    combined = {}
    by_api, by_mode = Counter(), Counter()
    for (provider, model, mode), values in state.usage.items():
        key = provider, mode
        existing = combined.get(key, (0, 0, 0, 0, 0))
        combined[key] = tuple(a + b for a, b in zip(existing, values))
        if values[1]:
            by_api[provider] += values[-1]
            by_mode[mode] += values[-1]
    records = sorted(combined.items())
    size = 6
    rows = []
    for (provider, mode), (calls, reported, inputs, outputs, total) in records[page:page+size]:
        rows.append((f"{provider} · {mode}", f"{reported}/{calls}", f"{inputs:,}", f"{outputs:,}",
                     f"{total:,}" if reported else "N/A"))
    def line(counter):
        return " · ".join(f"{escape(k)} {v:,}" for k, v in sorted(counter.items())) or "No reports yet"
    body = ("<h3>Reported tokens</h3>"
            f"<p><b>By API</b> {line(by_api)}</p><p><b>By mode</b> {line(by_mode)}</p>")
    if rows:
        body += _table(("API · mode", "Reports", "In", "Out", "Total"), rows)
    body += "<footer>Reports show calls with token data over total calls. Missing usage is never estimated.</footer>"
    nav = []
    if page:
        nav.append(("Previous", f"usage/{page-size}"))
    if page + size < len(records):
        nav.append(("Next", f"usage/{page+size}"))
    return body, ([nav] if nav else []) + [_HOME]


async def _send(bot, chat_id, html, *, message_id=None, buttons=None):
    if not is_valid_rich_html(html):
        raise ValueError("Invalid panel markup.")
    params = {"chat_id": chat_id, "rich_message": rich_message_payload(html, skip_entity_detection=True)}
    if buttons is not None:
        params["reply_markup"] = {"inline_keyboard": buttons}
    if message_id:
        # PTB 22.x omits None fields. Rich edits supply rich_message instead of text.
        return await asyncio.wait_for(bot.edit_message_text(
            text=None, chat_id=params.pop("chat_id"), message_id=message_id, api_kwargs=params,
        ), 18)
    return await asyncio.wait_for(bot.do_api_request("sendRichMessage", params), 18)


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
        buttons = [[{"text": label, "callback_data": f"op:{nonce}:{action}"}
                    for label, action in row] for row in rows]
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
        if action == "home":
            self.draft = None
            html = _summary(state) + note + self.result
            label = "Disable" if state.welcomes else "Enable"
            rows = [[("Token usage", "usage/0"), ("Rate limits", "limits")],
                    [("Access", "access"), ("Broadcast", "broadcast")],
                    [(label + " group welcomes", "toggle")], [("Refresh", "home"), ("Close", "close")]]
        elif action.startswith("usage/"):
            html, rows = _usage(state, int(action.split("/")[1]))
        elif action == "limits":
            html = (f"<h3>Rate limits</h3><p>Requests per {state.budgets.window_seconds:g} seconds. "
                    "Changes apply immediately and preserve recent usage.</p>")
            rows = []
            for key, value in state.budgets.limits.items():
                step = {"user": 1, "chat": 5, "global": 10}[key]
                rows.append([(f"−{step}", f"limit/{key}/-{step}"), (f"{key.title()} · {value}", "limits"),
                             (f"+{step}", f"limit/{key}/{step}")])
            rows.append(_HOME)
        elif action == "access":
            html = ("<h3>Access</h3>" + note + f"<p><b>{len(state.bans)}</b> blocked IDs</p>"
                    + "".join(f"<p>{'User' if n > 0 else 'Group'} <code>{n}</code></p>"
                              for n in sorted(state.bans)[:12])
                    + "<footer>Blocks apply to bot use and broadcasts. Telegram membership stays unchanged.</footer>")
            rows = [[("Ban user", "ban/user"), ("Unban user", "unban/user")],
                    [("Ban group", "ban/group"), ("Unban group", "unban/group")], _HOME]
        elif action.startswith(("ban/", "unban/")):
            verb, kind = action.split("/")
            self.waiting = action
            html = (f"<h3>{verb.title()} {kind}</h3>" + note +
                    f"<p>Reply to this panel with the {'positive user' if kind == 'user' else 'negative group'} ID.</p>")
            rows = [_BACK]
        elif action == "broadcast":
            if self.task and not self.task.done():
                html = "<h3>Sending broadcast</h3><p>Stopping leaves delivered copies in place.</p>"
                rows = [[("Stop sending", "stop")], _HOME]
            else:
                html = "<h3>Broadcast</h3><p>Select recipients. Blocked and inactive chats are excluded.</p>"
                rows = [[(f"{label} · {len(state.audience(key))}", f"compose/{key}")]
                        for key, label in _AUDIENCES.items()] + [_BACK]
        elif action.startswith("compose/"):
            self.waiting = action
            html = ("<h3>Compose · " + _AUDIENCES[action.split("/")[1]] + "</h3>" + note +
                    "<p>Reply to this panel with up to 3,000 characters. Review the preview before sending.</p>")
            rows = [_BACK]
        else:
            return
        await self.render(bot, html, rows)

    async def input(self, bot, text):
        action = self.waiting
        if not action:
            return
        verb, target = action.split("/")
        if verb == "compose":
            audience = self.state.audience(target)
            if not audience:
                return await self.show(bot, "home", "<p>No eligible recipients.</p>")
            html = "<p>" + escape(text).replace("\n", "<br>") + "</p>"
            if not 0 < len(text) <= 3000 or not is_valid_rich_html(html):
                return await self.show(bot, action, "<p>Send a shorter text message.</p>")
            self.draft = (html, audience)
            self.waiting = ""
            return await self.render(bot, f"<h3>Preview · {_AUDIENCES[target]}</h3>{html}"
                                     f"<footer>{len(audience)} recipients</footer>",
                                     [[(f"Send to {len(audience)}", "confirm")], _BACK])
        if (not re.fullmatch(r"-?[1-9][0-9]{0,15}", text) or (target == "group") != text.startswith("-")
                or abs(int(text)) >= 2**52 or int(text) in {self.state.owner, self.state.bot_id}):
            return await self.show(bot, action, "<p>That ID is invalid or reserved.</p>")
        await self.state.change(verb, int(text))
        await self.show(bot, "access", f"<p>Access {'blocked' if verb == 'ban' else 'restored'} for <code>{text}</code>.</p>")

    async def click(self, bot, query):
        action = (query.data or "").split(":")[-1]
        if (not self.nonce or time.monotonic() > self.expires or query.message.message_id != self.message_id
                or action not in self.actions or query.data != f"op:{self.nonce}:{action}"):
            await query.answer("Expired. Open /owner again.")
            return
        self.actions.clear()
        await query.answer()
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
            action = "home"
        elif action == "confirm" and self.draft and (not self.task or self.task.done()):
            draft, self.draft = self.draft, None
            self.result = ""
            self.cancel.clear()
            self.task = asyncio.create_task(self.broadcast(bot, *draft))
            action = "broadcast"
        await self.show(bot, action)

    async def broadcast(self, bot, html, audience):
        sent = failed = 0
        for cid in audience:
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
            await asyncio.sleep(0.07)
        self.result = (f"<p><b>Broadcast</b> · {sent} sent · {failed} failed or unconfirmed · "
                       f"{len(audience)-sent-failed} skipped</p>")
        try:
            await _send(bot, self.state.owner, self.result)
        except Exception as error:
            logger.warning("Owner summary unavailable (%s).", type(error).__name__)


async def guard(update, context):
    data = context.application.bot_data
    state = data.get("control")
    if not state:
        return
    state.observe(update)
    if state.blocked(update):
        raise ApplicationHandlerStop
    query = update.callback_query
    message = query.message if query else update.message
    if not message or message.chat.type != "private" or message.chat.id != state.owner:
        return
    user = query.from_user if query else message.from_user
    if not user or user.id != state.owner or getattr(message, "business_connection_id", None):
        return
    panel = data["panel"]
    command = (message.text or "").strip() if not query else ""
    parent = getattr(message, "reply_to_message", None)
    opening = command.casefold() in {"/owner", f"/owner@{getattr(context.bot, 'username', '')}".casefold()}
    buttons = getattr(getattr(parent, "reply_markup", None), "inline_keyboard", ())
    old_panel = (getattr(getattr(parent, "from_user", None), "id", None) == context.bot.id
                 and any(str(b.callback_data).startswith("op:") for row in buttons for b in row))
    current = parent and parent.message_id == panel.message_id
    if not (query or opening or current or old_panel or panel.waiting):
        return
    try:
        async with panel.lock:
            if query:
                await panel.click(context.bot, query)
            elif message.forward_origin is None and opening:
                panel.clear()
                panel.message_id = None
                await panel.show(context.bot, "home")
            elif (parent and parent.message_id == panel.message_id and panel.waiting
                  and time.monotonic() < panel.expires and not message.forward_origin):
                await panel.input(context.bot, command)
            elif panel.waiting:
                await context.bot.send_message(state.owner, "Reply directly to the current panel, or tap Cancel.")
            elif old_panel or current:
                await context.bot.send_message(state.owner, "Open /owner and select an action first.")
    except Exception as error:
        logger.warning("Owner panel action failed (%s).", type(error).__name__)
        try:
            await context.bot.send_message(state.owner, "I couldn't refresh the panel. Open /owner to check the current state.")
        except Exception:
            pass
    raise ApplicationHandlerStop
