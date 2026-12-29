import asyncio
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telegram import Update, User
from telegram.error import RetryAfter, TimedOut
from telegram.ext import ExtBot

from bot import build_application
from handlers.channel import log_event
from handlers.group import bot_added
from handlers.start import start
from services.channel import LogChannel, event_html
from services.dedupe import UpdateDedupe
from services.messaging import is_valid_rich_html


class ChannelTests(unittest.IsolatedAsyncioTestCase):
    channel_id = -1001234567890
    actor = {"id": 17, "first_name": "Alex <b> &\nKai", "is_bot": False, "username": "alex_17"}
    bot = {"id": 99, "first_name": "Tard", "is_bot": True}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.sqlite3"
        with patch("bot.LOG_CHANNEL_ID", self.channel_id):
            self.app = build_application("99:placeholder")
        self.app.bot._bot_user = User(99, "Tard", True, username="TheTardBot")
        self.reset_store()
        self.context = SimpleNamespace(application=self.app, bot=self.app.bot)
        self.send = AsyncMock(return_value={"message_id": 1})
        self.target = SimpleNamespace(id=self.channel_id, type="channel")
        self.check = AsyncMock(return_value=self.target)
        self.enter_patch(ExtBot, "get_chat", self.check)
        self.enter_patch(ExtBot, "do_api_request", self.send)

    def enter_patch(self, cls, name, mock):
        replacement = patch.object(cls, name, mock)
        replacement.start()
        self.addCleanup(replacement.stop)

    def reset_store(self):
        self.app.bot_data.update(
            update_dedupe=UpdateDedupe(), log_channel=LogChannel(self.channel_id, self.path),
        )

    def command(self, uid=1, *, actor=None, kind="private", field="message"):
        actor = actor or self.actor
        return Update.de_json({"update_id": uid, field: {
            "message_id": uid, "date": 1700000000, "from": actor,
            "chat": {"id": actor["id"] if kind == "private" else -50, "type": kind},
            "text": "/start private_payload",
            "entities": [{"type": "bot_command", "offset": 0, "length": 6}],
        }}, self.app.bot)

    def change(self, uid, old, new, kind="supergroup", *, actor=None, user=None):
        def member(status):
            data = {"user": user or self.bot, "status": status}
            if status == "kicked":
                data["until_date"] = 0
            if status == "administrator":
                data.update(can_be_edited=False, is_anonymous=False, can_manage_chat=True,
                            can_delete_messages=True, can_manage_video_chats=False,
                            can_restrict_members=False, can_promote_members=False,
                            can_change_info=False, can_invite_users=False,
                            can_post_stories=False, can_edit_stories=False, can_delete_stories=False)
            return data
        return Update.de_json({"update_id": uid, "my_chat_member": {
            "chat": {"id": 17 if kind == "private" else -50, "type": kind, "title": "Tea <&>"},
            "from": actor or self.actor, "date": 1700000000,
            "old_chat_member": member(old), "new_chat_member": member(new),
        }}, self.app.bot)

    def matching(self, update, group=-5):
        return [h for h in self.app.handlers[group] if h.check_update(update)]

    async def dispatch(self, update):
        handler, = self.matching(update)
        self.assertIs(handler.callback, log_event)
        self.assertFalse(handler.block)
        await handler.callback(update, self.context)

    def output(self):
        result = []
        for call in self.send.await_args_list:
            method, params = call.args
            self.assertEqual(method, "sendRichMessage")
            self.assertEqual(params["chat_id"], self.channel_id)
            rich = params["rich_message"]
            self.assertTrue(rich["skip_entity_detection"])
            self.assertTrue(is_valid_rich_html(rich["html"]))
            self.assertTrue(rich["html"].endswith(
                '<footer><tg-time unix="1700000000" format="DT">'
                '14 Nov 2023 · 22:13:20 UTC</tg-time></footer>'
            ))
            result.append(rich["html"])
        return result

    async def test_first_private_start_survives_concurrency_and_restart(self):
        self.assertIs(self.matching(self.command(), 0)[0].callback, start)
        self.assertFalse(self.matching(self.command(kind="group")))
        self.assertFalse(self.matching(self.command(field="edited_message")))
        await asyncio.gather(*(self.dispatch(self.command(i)) for i in range(1, 6)))
        self.reset_store()
        await self.dispatch(self.command(6))
        await self.dispatch(self.command(7, actor=dict(self.actor, id=18, username=None)))
        first, second = self.output()
        self.assertTrue(first.startswith(
            '<h3>First start</h3><blockquote><b>Alex &lt;b&gt; &amp; Kai</b> · '
            '<a href="tg://user?id=17">@alex_17</a><br/>User ID · <code>17</code></blockquote>'
        ))
        self.assertNotIn("private_payload", first)
        self.assertIn("<b>Alex &lt;b&gt; &amp; Kai</b><br/>User ID · <code>18</code>", second)
        self.assertNotIn("<a ", second)
        db = sqlite3.connect(self.path)
        try:
            self.assertEqual(db.execute("SELECT * FROM bot_starts ORDER BY user_id").fetchall(),
                             [(99, 17), (99, 18)])
        finally:
            db.close()

    async def test_transitions_and_replayed_updates(self):
        added = self.change(1, "left", "member", "group")
        self.assertIs(self.matching(added, 0)[0].callback, bot_added)
        for update in (
            added, added, self.change(2, "member", "administrator"),
            self.change(3, "administrator", "member"), self.change(4, "member", "kicked"),
            self.change(5, "kicked", "left"), self.change(6, "left", "administrator"),
            self.change(7, "member", "left"), self.change(8, "member", "left", actor=self.bot),
            self.change(9, "member", "kicked", "private"), self.change(10, "kicked", "member", "private"),
            self.change(11, "member", "kicked", "private"), self.change(12, "left", "member", "channel"),
            self.change(13, "member", "left", user=self.actor),
        ):
            await self.dispatch(update)
        output = self.output()
        self.assertEqual([s.split("</h3>")[0][4:] for s in output], [
            "Bot added to group", "Bot removed from group", "Bot added to group",
            "Bot removed from group", "Bot blocked", "Bot blocked",
        ])
        for html in output:
            self.assertIn("<code>17</code>", html)
            self.assertNotIn("<code>99</code>", html)
        for html, action in zip(output[:4], ("Added by", "Removed by") * 2):
            self.assertIn(
                "<blockquote><b>Tea &lt;&amp;&gt;</b><br/>Group ID · <code>-50</code></blockquote>"
                f"<p>{action} <b>Alex &lt;b&gt; &amp; Kai</b>", html,
            )
        for html in output[4:]:
            self.assertIn("<h3>Bot blocked</h3><blockquote><b>Alex", html)
            self.assertNotIn("Group", html)
        self.check.assert_awaited_once()

    def test_long_names_and_invalid_handle_cannot_add_links_or_rows(self):
        actor = SimpleNamespace(id=17, full_name="Kai\n\u202e</b><br/>" + "a" * 300,
                                username='fake</a><a href="https://example.com">')
        group = SimpleNamespace(id=-50, title="Tea &\nCoffee <club>")
        html = event_html("Bot removed from group", actor, self.command().message.date, group)
        self.assertTrue(is_valid_rich_html(html))
        self.assertIn("<b>Tea &amp; Coffee &lt;club&gt;</b>", html)
        self.assertIn("Removed by <b>Kai &lt;/b&gt;&lt;br/&gt;", html)
        self.assertEqual(html.count("<br/>"), 2)
        self.assertNotIn("a" * 257, html)
        self.assertNotIn("\u202e", html)
        self.assertNotIn("href=", html)

    async def test_channel_errors_are_private_and_timeouts_are_not_replayed(self):
        self.target.type = "supergroup"
        with self.assertLogs("handlers.channel", level="WARNING"):
            await self.dispatch(self.command())
        self.send.assert_not_awaited()
        self.target.type = "channel"
        self.send.side_effect = TimedOut("private_payload")
        with self.assertLogs("handlers.channel", level="WARNING") as captured:
            await self.dispatch(self.command(2))
        self.assertNotIn("private_payload", str(captured.output))
        await self.dispatch(self.command(3))
        self.send.assert_awaited_once()
        self.send.side_effect = [RetryAfter(0), {"message_id": 12}]
        await self.dispatch(self.change(4, "member", "kicked"))
        self.assertEqual(self.send.await_count, 3)

    def test_disabled_by_default(self):
        with patch("bot.LOG_CHANNEL_ID", ""):
            self.assertNotIn(-5, build_application("99:placeholder").handlers)
