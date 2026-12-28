import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from telegram import Bot, Update
from telegram.error import Forbidden, TimedOut
from telegram.ext import ApplicationHandlerStop

from bot import command_menu
from handlers.owner import Panel, guard
from services.budget import RequestBudgets
from services.control import Control
from services.messaging import is_valid_rich_html


class OwnerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "control.sqlite"
        self.state = Control(self.path, 90, 12, RequestBudgets())
        await self.state.start()
        self.addAsyncCleanup(self.state.close)
        self.panel = Panel(self.state)
        self.addAsyncCleanup(self.panel.close)
        self.bot = NS(id=90, do_api_request=AsyncMock(return_value={"message_id": 22}), send_message=AsyncMock())
        async def edit(*, text, chat_id, message_id, api_kwargs):
            self.assertIsNone(text)
            return await self.bot.do_api_request("editMessageText", dict(api_kwargs, chat_id=chat_id, message_id=message_id))
        self.bot.edit_message_text = edit
        self.ctx = NS(bot=self.bot, application=NS(bot_data={"control": self.state, "panel": self.panel}))
        self.client = Bot("90:TEST_TOKEN")

    def update(self, user=12, chat=None, text="/owner", reply=False, button=None):
        actor = {"id": user, "first_name": "A", "is_bot": False, "username": "sample"}
        chat = chat or user
        message = {"message_id": 22 if button else 24, "date": 100, "from": actor, "text": text,
                   "chat": {"type": "private" if chat > 0 else "supergroup", "id": chat, "username": "sample"}}
        if reply:
            message["reply_to_message"] = dict(message, message_id=22)
        if button:
            item = {"callback_query": {"id": "abc", "from": actor, "chat_instance": "x",
                                       "message": message, "data": button}}
        else:
            item = {"message": message}
        return Update.de_json({"update_id": 11, **item}, self.client)

    async def admin(self, **kwargs):
        with self.assertRaises(ApplicationHandlerStop), patch("telegram.CallbackQuery.answer", AsyncMock()):
            await guard(self.update(**kwargs), self.ctx)
        self.bot.send_message.assert_not_awaited()

    def button(self, action):
        payload = self.bot.do_api_request.await_args.args[1]
        self.assertTrue(is_valid_rich_html(payload["rich_message"]["html"]))
        return next(b["callback_data"] for row in payload["reply_markup"]["inline_keyboard"]
                    for b in row if b["callback_data"].endswith(":" + action))

    async def test_private_only_hidden_replay_protected_controls(self):
        self.assertNotIn("owner", dict(command_menu()))
        await guard(self.update(user=13), self.ctx)
        await guard(self.update(chat=-100), self.ctx)
        self.bot.do_api_request.assert_not_awaited()
        await self.admin()
        toggle = self.button("toggle")
        await guard(self.update(user=13, button=toggle), self.ctx)
        await guard(self.update(chat=-100, button=toggle), self.ctx)
        self.assertFalse(self.state.welcomes)
        await self.admin(button=toggle)
        await self.admin(button=toggle)
        self.assertTrue(self.state.welcomes)
        await self.admin(button=self.button("limits"))
        limit = self.state.budgets.limits["user"]
        await self.admin(button=self.button("limit/user/-1"))
        self.assertEqual(self.state.budgets.limits["user"], max(1, limit - 1))
        await self.admin(button=self.button("home"))
        await self.admin(button=self.button("access"))
        for kind, cid in (("group", -100), ("user", 13)):
            await self.admin(button=self.button("ban/" + kind))
            await self.admin(reply=True, text=str(cid))
            with self.assertRaises(ApplicationHandlerStop):
                await guard(self.update(user=13, chat=cid, text="hello"), self.ctx)
            self.assertNotIn(cid, self.state.audience("all"))
            await self.admin(button=self.button("unban/" + kind))
            await self.admin(reply=True, text=str(cid))
            await guard(self.update(user=13, chat=cid, text="hello"), self.ctx)
        await self.admin(button=self.button("ban/user"))
        await self.admin(reply=True, text="12")
        self.assertNotIn(12, self.state.bans)

    async def test_broadcast_snapshot_escapes_text_and_rechecks_eligibility(self):
        self.state.register(-100, None, True)
        self.state.register(13, None, True)
        self.state.register(14, None, False)
        await self.admin()
        await self.admin(button=self.button("broadcast"))
        await self.admin(button=self.button("compose/users"))
        await self.admin(text="hello <world>", reply=True)
        confirm = self.button("confirm")
        self.assertIsNone(self.panel.task)
        await self.state.change("ban", 13)
        self.state.register(15, None, True)
        await self.admin(button=confirm)
        await self.panel.task
        await self.admin(button=confirm)
        posts = [call.args[1]["chat_id"] for call in self.bot.do_api_request.await_args_list
                 if call.args[0] == "sendRichMessage"
                 and "hello &lt;world&gt;" in call.args[1]["rich_message"]["html"]]
        self.assertEqual(posts, [12])
        self.assertIn("1 skipped", self.panel.result)

    async def test_forbidden_inactive_timeout_no_duplicate(self):
        for cid in (42, 43):
            self.state.register(cid, None, True)
        self.bot.do_api_request.side_effect = [Forbidden("blocked"), TimedOut(), {}]
        await self.panel.broadcast(self.bot, "<p>Test</p>", (42, 43))
        self.assertEqual(self.bot.do_api_request.await_count, 3)
        self.assertEqual(self.state.audience("users"), (43,))
        self.assertIn("2 failed", self.panel.result)

    async def test_persist_usage_bans_and_settings(self):
        self.state.observe(self.update())
        self.state.api("munito", "chat", "chat", NS(prompt_tokens=13, completion_tokens=4, total_tokens=17))
        self.state.api("groq", "tts", "speech")
        self.state.totals["voice notes"] += 1
        await self.state.change("ban", -200)
        await self.state.change("global", 155)
        await self.state.change("welcomes", True)
        await self.state.flush()
        saved = Control(self.path, 90, 12, RequestBudgets())
        await asyncio.to_thread(saved._load)
        self.assertEqual(saved.contacts[12], ("sample", True))
        self.assertTrue(saved.welcomes)
        self.assertEqual(saved.budgets.limits["global"], 155)
        self.assertEqual(saved.bans, {-200})
        self.assertEqual(saved.totals["voice notes"], 1)
        self.assertEqual(saved.usage["munito", "chat", "chat"], (1, 1, 13, 4, 17))
        self.assertEqual(saved.usage["groq", "tts", "speech"], (1, 0, 0, 0, 0))
        await self.admin()
        await self.admin(button=self.button("usage/0"))
        self.button("home")
        other = Control(self.path, 91, 12, RequestBudgets())
        await asyncio.to_thread(other._load)
        self.assertFalse(other.contacts or other.usage or other.bans)
