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
from services.dedupe import UpdateDedupe
from services.messaging import is_valid_rich_html, plain_text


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

    def update(self, user=12, chat=None, text="/owner", reply=False, button=None, **fields):
        actor = {"id": user, "first_name": "A", "is_bot": False, "username": "sample"}
        chat = chat or user
        message = {"message_id": 22 if button else 24, "date": 100, "from": actor, "text": text,
                   "chat": {"type": "private" if chat > 0 else "supergroup", "id": chat, "username": "sample"}}
        if reply:
            message["reply_to_message"] = dict(message, message_id=22)
        message.update(fields)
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

    def screen(self):
        payload = self.bot.do_api_request.await_args.args[1]
        html = payload["rich_message"]["html"]
        self.assertTrue(is_valid_rich_html(html))
        self.assertNotIn("<table", html)
        for row in payload["reply_markup"]["inline_keyboard"]:
            for item in row:
                self.assertLessEqual(len(item["callback_data"].encode()), 64)
        return plain_text(html)

    def button(self, action):
        self.screen()
        payload = self.bot.do_api_request.await_args.args[1]
        return next(b["callback_data"] for row in payload["reply_markup"]["inline_keyboard"]
                    for b in row if b["callback_data"].endswith(":" + action))

    async def test_panel_highlights_one_summary_and_reserves_snapshots_for_review(self):
        self.state.register(14, None, False)
        self.state.register(-28, None, True)
        self.state.bans.add(-28)
        self.state.totals["text in"] = 1234567
        with patch.object(self.state, "audience", side_effect=AssertionError("Premature snapshot")):
            await self.admin()
            self.assertIn("Text inputs 1,234,567", self.screen())
            payload = self.bot.do_api_request.await_args.args[1]
            html = payload["rich_message"]["html"]
            self.assertEqual(html.count("<blockquote>"), 1)
            self.assertIn("<h2>", html)
            self.assertIn("<tg-time ", html)
            rows = payload["reply_markup"]["inline_keyboard"]
            self.assertEqual([b["text"] for row in rows for b in row if b.get("style")], ["New broadcast"])
            await self.admin(button=self.button("broadcast"))
            self.assertIn("Broadcast · 1 of 3", self.screen())
            await self.admin(button=self.button("compose/users"))
            self.assertIn("Broadcast · 2 of 3", self.screen())
        await self.admin(text="A <quick> update", reply=True)
        self.assertIn("Broadcast · 3 of 3", self.screen())
        self.assertEqual(self.panel.draft, ("<p>A &lt;quick&gt; update</p>", (12,)))
        self.assertEqual(self.state.audience_counts(), {"users": 1, "groups": 0, "all": 1})
        self.assertEqual(self.bot.do_api_request.await_args.args[1]["reply_markup"]
                         ["inline_keyboard"][0][0]["style"], "success")

    async def test_dashboard_separates_known_chats_reach_and_activity(self):
        self.state.register(13, None, False)
        self.state.register(-25, None, True)
        self.state.totals.update({"text in": 1520, "text out": 1470, "video in": 110,
                                  "transcripts": 24, "voice notes": 15, "songs matched": 7})
        await self.admin()
        self.assertIn("Users 2 · Groups 1", self.screen())
        self.assertIn("Broadcast reach · 2 chats", self.screen())
        self.assertIn("66.7% eligible", self.screen())
        self.assertIn("Updated", self.screen())
        self.assertIn("Text replies 1,470", self.screen())
        self.assertIn("No token reports yet", self.screen())
        await self.admin(button=self.button("activity"))
        screen = self.screen()
        for value in ("1,520 received · 1,470 sent", "Videos received · 110", "Transcripts · 24",
                      "Voice notes generated · 15", "Songs identified · 7", "1 private chat · 1 group"):
            self.assertIn(value, screen)
        await self.admin(button=self.button("home"))
        await self.admin(button=self.button("usage/0"))
        self.assertIn("first API call", self.screen())

    async def test_usage_breakdowns_preserve_missing_reports_and_page_details(self):
        for model, mode in (("a", "chat"), ("b", "chat"), ("a", "intent")):
            self.state.api("nvidia", model, mode, {"input_tokens": 400, "output_tokens": 20})
        self.state.api("nvidia", "b", "intent")
        self.state.api("munito", "c", "chat", {"total_tokens": 210})
        self.state.api("munito", "c", "research", {"total_tokens": 100})
        self.state.api("groq", "tts", "speech")
        await self.admin()
        self.assertIn("Reported tokens 1,570", self.screen())
        await self.admin(button=self.button("usage/0"))
        self.assertIn("NVIDIA\n1,260 tokens\nUsage from 3 of 4 calls\n1,200 in · 60 out", self.screen())
        self.assertIn("Groq\nNo token data · 1 call", self.screen())
        self.assertIn("80.3%", self.screen())
        self.assertIn("Share of 1,570 reported tokens", self.screen())
        self.assertIn("5 of 7 calls reported usage", self.screen())
        self.assertNotIn("█", self.screen())
        await self.admin(button=self.button("modes/0"))
        self.assertIn("Chat\n1,050 tokens · 3 calls", self.screen())
        self.assertIn("800 in · 40 out (partial)", self.screen())
        await self.admin(button=self.button("details/0"))
        self.assertIn("NVIDIA · Chat\n840 tokens · 2 calls", self.screen())
        self.assertIn("Page 1 of 2", self.screen())
        await self.admin(button=self.button("details/4"))
        self.assertIn("Groq · Voice generation", self.screen())
        self.assertIn("Page 2 of 2", self.screen())
        await self.admin(button=self.button("details/0"))
        self.button("home")

    async def test_all_blocked_ids_reachable_and_exact_limits_persist(self):
        self.state.bans.update(range(101, 115))
        self.state.bans.add(-27)
        await self.admin()
        await self.admin(button=self.button("access"))
        self.assertIn("14 users · 1 group", self.screen())
        await self.admin(button=self.button("access/8"))
        self.assertIn("Group · -27", self.screen())
        await self.admin(button=self.button("access/0"))
        self.assertIn("User · 101", self.screen())
        await self.admin(button=self.button("home"))
        await self.admin(button=self.button("limits"))
        original = self.state.budgets.limits
        await self.admin(button=self.button("set/chat"))
        for value in ("1.5", "0", "1000001", "-3", "1,25"):
            await self.admin(text=value, reply=True)
            self.assertEqual(self.state.budgets.limits, original)
            self.assertEqual(self.panel.waiting, "set/chat")
        await self.admin(text="1,250", reply=True)
        self.assertIn("Chat limit set to 1,250", self.screen())
        self.assertEqual(self.state.budgets.limits, dict(original, chat=1250))
        self.assertFalse(self.panel.waiting)
        await self.admin(button=self.button("set/global"))
        await self.admin(button=self.button("limits"))
        self.assertFalse(self.panel.waiting)
        saved = Control(self.path, 90, 12, RequestBudgets())
        await asyncio.to_thread(saved._load)
        self.assertEqual(saved.budgets.limits["chat"], 1250)

    async def test_broadcast_replacement_requires_new_confirmation(self):
        await self.admin()
        await self.admin(button=self.button("broadcast"))
        await self.admin(button=self.button("compose/groups"))
        self.assertIn("No eligible chats", self.screen())
        await self.admin(button=self.button("compose/users"))
        await self.admin(text="first", reply=True)
        stale = self.button("confirm")
        await self.admin(button=self.button("compose/users"))
        self.assertIsNone(self.panel.draft)
        await self.admin(text="revised\n<message>", reply=True)
        await self.admin(button=stale)
        self.assertIsNone(self.panel.task)
        self.assertIn("revised\n<message>", self.screen())
        self.assertIn("1 recipient", self.screen())
        await self.admin(button=self.button("home"))
        self.assertIsNone(self.panel.draft)

    async def test_private_text_routes_share_panel_validation(self):
        await self.admin(text="Can you show me the bot's stats?")
        self.assertIn("Users 1", self.screen())
        await self.admin(text="tokens by mode")
        self.assertIn("first API call", self.screen())
        await self.admin(text="please enable group welcome messages")
        self.assertTrue(self.state.welcomes)
        await self.admin(text="Could you turn off welcomes?")
        self.assertFalse(self.state.welcomes)
        await self.admin(text="set rate limit for users to 12")
        await self.admin(text="increase user rate limit by 5")
        self.assertEqual(self.state.budgets.limits["user"], 17)
        await self.admin(text="decrease user limit by 20")
        self.assertEqual(self.state.budgets.limits["user"], 17)
        for kind, cid in (("group", -200), ("user", 18)):
            await self.admin(text=f"ban {kind} {cid}")
            self.assertIn(cid, self.state.bans)
            await self.admin(text=f"unban {cid}")
            self.assertNotIn(cid, self.state.bans)
        await self.admin(text="ban user 12")
        self.assertNotIn(12, self.state.bans)

    async def test_only_direct_owner_requests_can_change_settings(self):
        for extra in ({"user": 13}, {"chat": -100}, {"reply": True}, {"business_connection_id": "x"},
                      {"forward_origin": {"type": "hidden_user", "date": 150, "sender_user_name": "Someone"}},
                      {"via_bot": {"id": 54, "first_name": "Another bot", "is_bot": True}}):
            await guard(self.update(text="enable welcomes", **extra), self.ctx)
        for text in ("what are football stats?", "should I ban user 18?", "explain how to enable welcomes"):
            await guard(self.update(text=text), self.ctx)
        self.bot.do_api_request.assert_not_awaited()
        self.assertFalse(self.state.welcomes)
        self.ctx.application.bot_data["update_dedupe"] = UpdateDedupe()
        before = self.state.budgets.limits["user"]
        for _ in range(2):
            await self.admin(text="increase user limit by 2")
        self.assertEqual(self.state.budgets.limits["user"], before + 2)

    async def test_broadcast_text_is_only_a_review_draft(self):
        await self.admin(text="broadcast status")
        self.assertIn("Audience", self.screen())
        self.assertIsNone(self.panel.draft)
        self.state.register(-55, None, True)
        self.state.register(14, None, True)
        await self.admin(text="Broadcast to groups: Hello <everyone>\nSecond line")
        self.assertIn("Hello <everyone>\nSecond line", self.screen())
        self.assertIn("1 recipient", self.screen())
        self.button("confirm")
        self.assertEqual(list(self.panel.draft[1]), [-55])
        self.assertIsNone(self.panel.task)
        await self.admin(text="cancel broadcast")
        self.assertIsNone(self.panel.draft)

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
        self.assertIn("Broadcast complete", self.screen())
        self.assertIn("1 sent · 1 skipped", self.screen())
        self.button("broadcast")
        await self.admin(button=confirm)
        posts = [call.args[1]["chat_id"] for call in self.bot.do_api_request.await_args_list
                 if call.args[0] == "sendRichMessage"
                 and "hello &lt;world&gt;" in call.args[1]["rich_message"]["html"]]
        self.assertEqual(posts, [12])
        self.assertIn("1 skipped", self.panel.result)

    async def test_stop_broadcast_preserves_another_open_workflow(self):
        for cid in (-5, -6):
            self.state.register(cid, None, True)
        await self.admin()
        await self.admin(button=self.button("broadcast"))
        await self.admin(button=self.button("compose/groups"))
        await self.admin(text="Update", reply=True)
        started, release = asyncio.Event(), asyncio.Event()

        async def send(method, params):
            if method == "sendRichMessage" and params["chat_id"] == -5:
                started.set()
                await release.wait()
            return {"message_id": 22}

        self.bot.do_api_request.side_effect = send
        await self.admin(button=self.button("confirm"))
        await asyncio.wait_for(started.wait(), 1)
        await self.admin(button=f"op:{self.panel.nonce}:broadcast/status")
        self.assertIn("0 of 2 processed", self.screen())
        await self.admin(button=self.button("stop"))
        self.assertIn("Stopping broadcast", self.screen())
        await self.admin(button=self.button("home"))
        await self.admin(button=self.button("limits"))
        await self.admin(button=self.button("set/user"))
        release.set()
        await asyncio.wait_for(self.panel.task, 2)
        self.assertEqual(self.panel.waiting, "set/user")
        method, payload = self.bot.do_api_request.await_args.args
        self.assertEqual((method, payload["chat_id"]), ("sendRichMessage", 12))
        self.assertIn("Broadcast stopped", payload["rich_message"]["html"])
        self.assertIn("1 sent · 1 skipped", self.panel.result)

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
