import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
import openai
from telegram import Bot, Update
from telegram.error import BadRequest, Forbidden, TimedOut
from telegram.ext import ApplicationHandlerStop

from bot import build_application, command_menu
from handlers.chat import chat
from handlers.owner import Panel, guard
from services.budget import RequestBudgets
from services.control import Control
from services.dedupe import UpdateDedupe
from services.messaging import is_valid_rich_html, plain_text
from services.model import ModelClients
from services.routing import Decision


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
        async def edit(*, text, chat_id, message_id, api_kwargs, **timeouts):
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

    async def ask(self, text, answer, **fields):
        update = self.update(text=text, **fields)
        context = NS(bot=self.bot, application=self.ctx.application, chat_data={})
        context.application.bot_data["model_client"] = object()
        with (
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.route_turn") as route,
            patch("services.reports.generate_answer", return_value=answer) as model,
        ):
            await guard(update, context)
            await chat(update, context)
        route.assert_not_awaited()
        model.assert_awaited_once()
        messages = model.await_args.args[0]
        payload = self.bot.do_api_request.await_args.args[1]
        self.assertNotIn("reply_markup", payload)
        self.assertEqual(payload["reply_parameters"], {"message_id": 24})
        html = payload["rich_message"]["html"]
        self.assertTrue(is_valid_rich_html(html))
        self.assertNotIn("conversation_histories", context.chat_data)
        return json.loads(messages[0]["content"].split("Verified facts: ")[1]), html

    def screen(self):
        payload = self.bot.do_api_request.await_args.args[1]
        html = payload["rich_message"]["html"]
        self.assertTrue(is_valid_rich_html(html))
        self.assertNotIn("<table", html)
        for row in payload["reply_markup"]["inline_keyboard"]:
            for item in row:
                self.assertLessEqual(len(item["callback_data"].encode()), 64)
        return plain_text(html)

    def answer(self):
        method, payload = self.bot.do_api_request.await_args.args
        self.assertEqual(method, "sendRichMessage")
        self.assertEqual(payload["chat_id"], self.state.owner)
        self.assertNotIn("reply_markup", payload)
        self.assertIn("reply_parameters", payload)
        html = payload["rich_message"]["html"]
        self.assertTrue(is_valid_rich_html(html))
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

    async def test_dispatcher_and_telegram_wire_format_without_owner_command(self):
        requests = []
        app = build_application("90:TEST_TOKEN")
        app.bot_data.update(self.ctx.application.bot_data)

        async def telegram_api(url, method, request_data=None, **options):
            endpoint = url.rsplit("/", 1)[1]
            requests.append((endpoint, request_data.json_parameters, options))
            if endpoint == "getMe":
                result = {"id": 90, "is_bot": True, "first_name": "Tard", "username": "Tardbot"}
            elif endpoint == "answerCallbackQuery":
                result = True
            else:
                result = {"message_id": 22, "date": 100, "chat": {"id": 12, "type": "private"}}
            return 200, json.dumps({"ok": True, "result": result}).encode()

        app.bot_data["model_client"] = object()
        with (
            patch("telegram.request.HTTPXRequest.do_request", side_effect=telegram_api),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("services.reports.generate_answer", return_value="I’m in **0** groups.") as model,
        ):
            async with app:
                await app.process_update(self.update(text="Hey Tard, show me your stats"))
                model.assert_awaited_once()
                endpoint, fields, _ = requests[-1]
                self.assertEqual(endpoint, "sendRichMessage")
                self.assertNotIn("reply_markup", fields)
                self.assertIn("<b>0</b>", json.loads(fields["rich_message"])["html"])
                await app.process_update(self.update(text="could you pause group greetings?"))
                self.assertIn("<b>off</b>", json.loads(requests[-1][1]["rich_message"])["html"])
                self.assertNotIn("reply_markup", requests[-1][1])
                await app.process_update(self.update(text="raise the rate limit by 4"))
                await app.process_update(self.update(text="per chat"))
                self.assertIn("to <b>34</b>", json.loads(requests[-1][1]["rich_message"])["html"])
                self.assertEqual(self.state.budgets.limits["chat"], 34)
                model.assert_awaited_once()
                await app.process_update(self.update(text="open my dashboard"))
                endpoint, fields, options = requests[-1]
                self.assertEqual(endpoint, "sendRichMessage")
                self.assertEqual(options["read_timeout"], 12)
                self.assertIn("Broadcast reach", json.loads(fields["rich_message"])["html"])
                markup = json.loads(fields["reply_markup"])
                action = markup["inline_keyboard"][0][0]["callback_data"]
                callback = Update.de_json(self.update(button=action).to_dict(), app.bot)
                await app.process_update(callback)
                self.assertEqual([call[0] for call in requests[-2:]], ["answerCallbackQuery", "editMessageText"])
                self.assertIn("Activity", json.loads(requests[-1][1]["rich_message"])["html"])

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

    async def test_private_transcript_stats_group_preview_and_stop_via_dispatcher(self):
        app = build_application("90:TEST_TOKEN")
        app.bot_data.update(self.ctx.application.bot_data, model_client=object(), update_dedupe=UpdateDedupe())
        for cid in (15, 16, -81, -82):
            self.state.register(cid, None, True)
        sent = []
        bot_user = {"id": 90, "is_bot": True, "first_name": "Tard", "username": "Tardbot"}

        async def telegram_api(url, method, request_data=None, **kwargs):
            result = bot_user
            if url.endswith("/sendRichMessage"):
                params = request_data.json_parameters
                cid = int(params["chat_id"])
                body = json.loads(params["rich_message"])["html"]
                result = {"message_id": 101 + 2 * len(sent), "date": 101, "from": bot_user,
                          "chat": {"id": cid, "type": "private" if cid > 0 else "supergroup"},
                          "text": plain_text(body)}
                sent.append(result)
            return 200, json.dumps({"ok": True, "result": result}).encode()

        async def say(mid, text, parent=None):
            raw = self.update(text=text, message_id=mid).to_dict()
            raw["update_id"] = mid
            if parent:
                raw["message"]["reply_to_message"] = parent
            await app.process_update(Update.de_json(raw, app.bot))
            return sent[-1]

        with (
            patch("telegram.request.HTTPXRequest.do_request", side_effect=telegram_api),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.route_turn") as ordinary_chat,
            patch("services.reports.generate_answer", side_effect=[
                "You are.", "Stats on what exactly?", "I have zero visibility into my own numbers.",
            ]) as report,
        ):
            async with app:
                self.assertIn("You are", (await say(100, "whos' the owner"))["text"])
                self.assertIn("2 groups", (await say(102, "what're the stats"))["text"])
                self.assertIn("2 groups", (await say(104, "about your"))["text"])
                self.assertEqual(report.await_count, 3)
                preview = await say(106, 'broadcast "hi" in every groups')
                self.assertIn("Groups · 2 recipients", preview["text"])
                self.assertEqual(self.panel.draft, ("<p>hi</p>", (-81, -82)))
                self.assertIsNone(self.panel.task)
                receipt = await say(108, "send", preview)
                self.assertIn("2 groups in 5 seconds", receipt["text"])
                self.assertTrue(self.panel.scheduled)
                await say(110, "stop", receipt)
                await asyncio.wait_for(self.panel.task, 1)
                self.assertIn("0 sent · 2 skipped", self.panel.result)
                self.assertIn("Nothing sent", sent[-1]["text"])
                self.assertTrue(all(item["chat"]["id"] == 12 for item in sent))
                ordinary_chat.assert_not_awaited()

    async def test_only_the_selected_groups_receive_literal_text_and_late_stop_reports_delivery(self):
        for cid in (13, 14, -40, -41):
            self.state.register(cid, None, True)
        self.state.bans.add(-41)
        await self.admin(text='broadcast "hi" in every groups')
        self.assertEqual(self.panel.draft, ("<p>hi</p>", (-40,)))
        self.bot.do_api_request.return_value = {"message_id": 26}
        with patch("handlers.owner._CANCEL_SECONDS", 0):
            await self.admin(text="send", reply=True)
        await self.panel.task
        self.assertIn("Sent to <b>1 group</b>", self.bot.do_api_request.await_args.args[1]["rich_message"]["html"])
        deliveries = [(c.args[1]["chat_id"], c.args[1]["rich_message"]["html"])
                      for c in self.bot.do_api_request.await_args_list if c.args[1]["chat_id"] != 12]
        self.assertEqual(deliveries, [(-40, "<p>hi</p>")])
        receipt = {"message_id": 26, "date": 77, "text": "sending", "chat": {"id": 12, "type": "private"},
                   "from": {"id": 90, "is_bot": True, "first_name": "Tard"}}
        await self.admin(text="stop", message_id=28, reply_to_message=receipt)
        self.assertIn("already ended", self.answer())
        self.assertIn("1 sent", self.answer())
        self.assertFalse(self.panel.cancel.is_set())

    async def test_missing_scope_keeps_only_the_body_and_never_defaults_to_all(self):
        self.state.register(-22, None, True)
        await self.admin(text='broadcast "Keep THIS" to the mods')
        self.assertIsNone(self.panel.draft)
        self.assertIn("Who should get it", self.answer())
        await self.admin(text="only groups")
        self.assertEqual(self.panel.draft, ("<p>Keep THIS</p>", (-22,)))
        await self.admin(text="actually only send it to users")
        self.assertEqual(self.panel.draft, ("<p>Keep THIS</p>", (12,)))
        await self.admin(text="stop")
        self.assertIsNone(self.panel.draft)
        self.assertIsNone(self.panel.task)
        with self.assertRaises(ValueError):
            self.state.audience("unknown")

    async def test_cannot_stop_a_new_run_from_an_old_receipt_or_forward(self):
        self.state.register(-9, None, True)
        parent = {"message_id": 22, "date": 77, "text": "preview", "chat": {"id": 12, "type": "private"},
                  "from": {"id": 90, "is_bot": True, "first_name": "Tard"}}
        self.bot.do_api_request.side_effect = ({"message_id": mid} for mid in range(22, 50, 2))
        await self.admin(text='broadcast "first" to groups', message_id=21)
        with patch("handlers.owner._CANCEL_SECONDS", 0):
            await self.admin(text="send", message_id=23, reply_to_message=parent)
        await self.panel.task
        old = dict(parent, message_id=24)
        await self.admin(text='broadcast "second" to groups', message_id=29)
        preview = dict(parent, message_id=self.panel.pending.message_id)
        await self.admin(text="send", message_id=31, reply_to_message=preview)
        current = dict(parent, message_id=self.panel.receipts[-1])
        await self.admin(text="stop", message_id=33, reply_to_message=old)
        self.assertIn("no longer active", self.answer())
        for fields in ({"user": 13}, {"message_thread_id": 55}, {"business_connection_id": "x"},
                       {"forward_origin": {"type": "hidden_user", "date": 150, "sender_user_name": "A"}}):
            await guard(self.update(text="stop", message_id=35, reply_to_message=current, **fields), self.ctx)
        self.assertFalse(self.panel.cancel.is_set())
        await self.admin(text="wait, stop it", message_id=37, reply_to_message=current)
        await asyncio.wait_for(self.panel.task, 1)
        self.assertIn("0 sent · 1 skipped", self.panel.result)

    async def test_no_delivery_when_the_countdown_notice_times_out(self):
        await self.admin(text='broadcast "hi" to users')
        self.bot.do_api_request.side_effect = TimedOut()
        with self.assertRaises(ApplicationHandlerStop):
            await guard(self.update(text="send", reply=True), self.ctx)
        self.assertIsNone(self.panel.task)

    async def test_private_report_followups_are_short_lived_and_scoped(self):
        await self.ask("what're your stats?", "I have **1** user.")
        self.state.register(-12, None, True)
        self.state.api("groq", "tts", "speech", {"total_tokens": 34})
        facts, _ = await self.ask("what about groups?", "Just **1** group.")
        self.assertEqual(facts["known_groups"], 1)
        facts, _ = await self.ask("and tokens?", "I've used **34** tokens.")
        self.assertIn("groq", facts["usage_breakdown"])
        facts, _ = await self.ask("by mode?", "**34** on speech.", reply=True)
        self.assertIn("speech", facts["usage_breakdown"])
        for fields in ({"message_thread_id": 19}, {"user": 14}, {"chat": -13}):
            await self.ask("stats", "**1** group.")
            ctx = NS(bot=self.bot, application=self.ctx.application)
            await guard(self.update(text="about your", **fields), ctx)
            self.assertFalse(getattr(ctx, "owner_question", None))
        await self.ask("stats", "**1** group.")
        await guard(self.update(text="tell me about Mars"), self.ctx)
        await guard(self.update(text="about your"), self.ctx)
        self.assertFalse(getattr(self.ctx, "owner_question", None))
        await self.ask("stats", "**1** group.")
        with patch("handlers.owner.time.monotonic", return_value=self.panel.report[2] + 1):
            await guard(self.update(text="about your"), self.ctx)
        self.assertFalse(getattr(self.ctx, "owner_question", None))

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
        await self.admin(text="open the bot's dashboard")
        self.assertIn("Users 1", self.screen())
        await self.admin(button=self.button("usage/0"))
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

    async def test_conversational_controls_without_a_command(self):
        for text in ("yo tard show me stats", "Can u show me all your stats please?",
                     "show me how many users you have", "how many users and groups do we have?",
                     "what are your stats?"):
            with self.subTest(text=text):
                facts, html = await self.ask(text, "Just **1** user so far.")
                self.assertEqual(facts["known_users"], 1)
                self.assertIn("Just <b>1</b> user", html)
        await self.admin(text="hey bro, open the admin panel")
        self.assertIn("Users 1", self.screen())
        facts, _ = await self.ask("could you show me your stats?", "Just you.", reply=True)
        self.assertEqual(facts["known_groups"], 0)
        self.state.api("groq", "tts", "speech")
        self.state.api("nvidia", "test", "chat", {"total_tokens": 100})
        facts, _ = await self.ask("how many tokens have you burned?", "**100** reported.")
        self.assertEqual(facts["usage_breakdown"]["nvidia"]["tokens"], 100)
        facts, _ = await self.ask("gimme token usage per mode please", "**100** for chat.")
        self.assertEqual(facts["usage_breakdown"]["speech"]["reports"], 0)
        await self.admin(text="yo, switch on welcome messages in all groups")
        self.assertTrue(self.state.welcomes)
        await self.admin(text="can u switch group greetings off?")
        self.assertFalse(self.state.welcomes)
        await self.admin(text="bump the per user rate limit to 34")
        self.assertEqual(self.state.budgets.limits["user"], 34)
        await self.admin(text="increase the rate limit by 3")
        self.assertIn("Which limit", self.answer())
        self.assertEqual(self.state.budgets.limits["user"], 34)
        await self.admin(text="per user")
        self.assertIn("from 34 to 37", self.answer())
        self.assertEqual(self.state.budgets.limits["user"], 37)

    async def test_owner_identity_is_verified_and_does_not_volunteer_ids(self):
        for prompt in ("who's the owner", "am i the owner?", "who owns you?", "check my owner access"):
            facts, html = await self.ask(prompt, "You are. Who else gets to boss me around?")
            self.assertEqual(facts, {"speaker_is_owner": True})
            self.assertIn("Who else", html)
            self.assertNotIn("12", html)
        facts, _ = await self.ask("who's your owner?", "I keep that private.", user=13)
        self.assertEqual(facts, {"speaker_is_owner": False})
        with self.assertRaises(ApplicationHandlerStop):
            await guard(self.update(user=13, text="what's my Telegram ID?"), self.ctx)
        self.assertIn("13", self.bot.send_message.await_args.args[1])
        self.assertNotIn("12", self.bot.send_message.await_args.args[1])
        self.ctx.application.bot_data.clear()
        facts, _ = await self.ask("am i the owner?", "No owner access here.")
        self.assertEqual(facts, {"speaker_is_owner": False})

    async def test_stats_are_current_and_do_not_leak_contacts_or_touch_drafts(self):
        self.state.register(-34567, "other_group", True)
        self.state.register(-89123, "blocked_group", True)
        self.state.bans.add(-89123)
        self.state.api("nvidia", "test", "chat", {"total_tokens": 5569})
        await self.admin(text="broadcast to groups: Private draft")
        draft, nonce = self.panel.draft, self.panel.nonce
        facts, html = await self.ask("show me your stats", "You're my only user. I'm in **2 groups**.\n"
                                     "I've used **5,569** reported tokens.")
        self.assertEqual(facts["reported_tokens"], 5569)
        self.assertEqual(facts["eligible_broadcast_chats"], 2)
        self.assertIn("<b>5,569</b>", html)
        for value in ("other_group", "blocked_group", "34567", "89123", "Private draft"):
            self.assertNotIn(value, str(facts))
        self.assertEqual((self.panel.draft, self.panel.nonce), (draft, nonce))
        _, html = await self.ask("stats", "I have 92,801 users.")
        self.assertNotIn("92,801", html)
        self.assertIn("5,569", html)

    async def test_model_can_recognize_an_unusual_question_but_cannot_grant_access(self):
        self.ctx.application.bot_data["model_client"] = object()
        self.state.totals["transcripts"] = 41
        for uid in (12, 13):
            update = self.update(user=uid, text="Are you getting much transcription work lately?")
            ctx = NS(bot=self.bot, application=self.ctx.application, chat_data={})
            with (
                patch("handlers.chat._keep_typing", AsyncMock()),
                patch("services.media.decide", return_value=Decision("botinfo", "text")),
                patch("handlers.chat.plan_request") as web,
                patch("services.reports.generate_answer", return_value="I’ve done **41** transcripts.") as model,
            ):
                await guard(update, ctx)
                await chat(update, ctx)
            web.assert_not_called()
            model.assert_awaited_once()
            facts = json.loads(model.await_args.args[0][0]["content"].split("Verified facts: ")[1])
            html = self.bot.do_api_request.await_args.args[1]["rich_message"]["html"]
            if uid == 12:
                self.assertEqual(facts["transcripts"], 41)
                self.assertIn("<b>41</b>", html)
            else:
                self.assertEqual(facts, {"speaker_is_owner": False})
                self.assertNotIn("41", html)
        self.assertFalse(self.state.bans)

    async def test_owner_questions_do_not_resolve_from_forwarded_or_group_text(self):
        for extra in ({"chat": -12}, {"business_connection_id": "x"},
                      {"forward_origin": {"type": "hidden_user", "date": 150, "sender_user_name": "A"}}):
            ctx = NS(bot=self.bot, application=self.ctx.application)
            await guard(self.update(text="show me your stats", **extra), ctx)
            self.assertFalse(getattr(ctx, "owner_question", None))
        self.bot.do_api_request.assert_not_awaited()

    async def test_reply_broadcast_uses_only_the_selected_unprotected_text(self):
        self.state.register(-55, None, True)
        parent = {"message_id": 42, "date": 77, "text": "ban user 45\nNews <here>",
                  "chat": {"id": 12, "type": "private"}, "from": {"id": 12, "is_bot": False, "first_name": "A"}}
        await self.admin(text="can you broadcast this to all groups?", reply_to_message=parent)
        self.assertEqual(self.panel.draft, ("<p>ban user 45<br>News &lt;here&gt;</p>", (-55,)))
        self.assertFalse(self.state.bans)
        self.assertIsNone(self.panel.task)
        await self.admin(text="send this to everyone", reply_to_message=parent,
                         quote={"text": "News", "position": 12})
        self.assertEqual(self.panel.draft[0], "<p>News</p>")
        await self.admin(text="broadcast this", reply_to_message=dict(parent, has_protected_content=True))
        self.assertIsNone(self.panel.draft)
        self.assertNotIn("News", self.answer())
        await self.admin(text="broadcast this to groups: New build!\nReady?")
        self.assertEqual(self.panel.draft, ("<p>New build!<br>Ready?</p>", (-55,)))
        await self.admin(text="broadcast this is a test")
        self.assertIsNone(self.panel.draft)
        await self.admin(text="everyone")
        self.assertEqual(self.panel.draft[0], "<p>this is a test</p>")

    async def test_stalled_button_acknowledgement_does_not_discard_action(self):
        await self.admin(text="open dashboard")
        self.assertEqual(self.bot.do_api_request.await_args.kwargs["read_timeout"], 12)
        toggle = self.button("toggle")
        with self.assertRaises(ApplicationHandlerStop), patch("telegram.CallbackQuery.answer", side_effect=TimedOut()):
            await guard(self.update(button=toggle), self.ctx)
        self.assertTrue(self.state.welcomes)
        await self.admin(button=toggle)
        self.assertTrue(self.state.welcomes)

    async def test_only_explicit_panel_rejection_falls_back_with_keyboard(self):
        self.bot.do_api_request.side_effect = BadRequest("unsupported rich message")
        self.bot.send_message.return_value = NS(message_id=77)
        with self.assertRaises(ApplicationHandlerStop):
            await guard(self.update(text="dashboard"), self.ctx)
        self.assertEqual(self.panel.message_id, 77)
        kwargs = self.bot.send_message.await_args.kwargs
        self.assertIn("Broadcast reach", kwargs["text"])
        self.assertTrue(kwargs["reply_markup"].inline_keyboard[0][0].callback_data.endswith(":activity"))
        self.bot.do_api_request.side_effect = TimedOut()
        with self.assertRaises(ApplicationHandlerStop):
            await guard(self.update(text="dashboard"), self.ctx)
        self.assertNotIn("reply_markup", self.bot.send_message.await_args.kwargs)
        self.assertEqual(self.bot.do_api_request.await_count, 2)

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
        self.assertIn("I can reach", self.answer())
        self.assertIsNone(self.panel.draft)
        self.state.register(-55, None, True)
        self.state.register(14, None, True)
        await self.admin(text="Broadcast to groups: Hello <everyone>\nSecond line")
        self.assertIn("Hello <everyone>\nSecond line", self.answer())
        self.assertIn("1 recipient", self.answer())
        self.assertIn("send it", self.answer())
        self.assertEqual(list(self.panel.draft[1]), [-55])
        self.assertIsNone(self.panel.task)
        await self.admin(text="cancel broadcast")
        self.assertIsNone(self.panel.draft)

    async def test_setting_dialogues_and_local_ban_list(self):
        await self.admin(text="Start welcoming new members in groups")
        self.assertTrue(self.state.welcomes)
        await self.admin(text="are group welcomes on?")
        self.assertIn("on", self.answer())
        await self.admin(text="set the global rate limit")
        self.assertIn("1,000,000", self.answer())
        await self.admin(text="make it 1,500")
        self.assertEqual(self.state.budgets.limits["global"], 1500)
        await self.admin(text="set the limit to 45")
        await self.admin(text="per group")
        self.assertEqual(self.state.budgets.limits["chat"], 45)
        await self.admin(text="block a group")
        await self.admin(text="45")
        self.assertFalse(self.state.bans)
        await self.admin(text="-45")
        self.state.bans.update(range(1000, 1040))
        await self.admin(text="show me the banned users")
        self.assertIn("page 1 of 2", self.answer())
        self.assertNotIn("-45", self.answer())
        await self.admin(text="blocked users page 2")
        self.assertIn("1039", self.answer())
        await self.admin(text="list blocked groups")
        self.assertIn("-45", self.answer())
        self.assertNotIn("1039", self.answer())
        await self.admin(text="restore access for group -45")
        self.assertNotIn(-45, self.state.bans)

    async def test_usernames_require_a_unique_match_and_an_explicit_reply(self):
        self.state.register(83, "TestUser", True)
        self.state.register(84, "testuser", True)
        await self.admin(text="ban @testuser")
        self.assertIn("numeric Telegram ID", self.answer())
        self.assertFalse(self.state.bans)
        self.state.register(84, None, True)
        await self.admin(text="block @TESTUSER")
        self.assertIn("83", self.answer())
        await self.admin(text="yes")
        self.assertFalse(self.state.bans)
        await self.admin(text="yes", reply=True)
        self.assertIn(83, self.state.bans)
        await self.admin(text="unban @testuser")
        await self.admin(text="cancel")
        self.assertIn(83, self.state.bans)

    async def test_natural_language_proposal_is_grounded_and_needs_approval(self):
        calls = []

        def respond(request):
            body = json.loads(request.content)
            calls.append(json.loads(body["messages"][1]["content"]))
            result = json.dumps({"operation": "set", "scope": "user"})
            return httpx.Response(200, json={"choices": [{"message": {"content": result}}],
                                            "usage": {"total_tokens": 53}})

        provider = openai.AsyncOpenAI(api_key="test", base_url="https://model.test/",
                                      http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)))
        self.addAsyncCleanup(provider.close)
        clients = ModelClients(munito=provider)
        clients.usage = self.state
        self.ctx.application.bot_data["model_client"] = clients
        request = "Give each person room for 37 requests"
        for fields in ({"user": 13}, {"chat": -12}, {"reply": True},
                       {"forward_origin": {"type": "hidden_user", "date": 150, "sender_user_name": "A"}}):
            await guard(self.update(text=request, **fields), self.ctx)
        self.assertEqual(calls, [])
        await self.admin(text=request)
        self.assertEqual(calls, [{"request": "give each person room for [target] requests"}])
        self.assertEqual(sum(v[-1] for v in self.state.usage.values()), 53)
        self.assertIn("to 37", self.answer())
        self.assertEqual(self.state.budgets.limits["user"], 12)
        await self.admin(text="yes", reply=True)
        self.assertEqual(self.state.budgets.limits["user"], 37)
        await self.admin(text="broadcast to users: " + request)
        self.assertEqual(len(calls), 1)

    async def test_model_cannot_supply_ids_values_or_broadcasts(self):
        self.ctx.application.bot_data["model_client"] = object()
        for result in ("", "[]", "broken", '{"operation":"broadcast","scope":"all"}',
                       '{"operation":"set","scope":"user","amount":1}', '{"operation":"ban","scope":""}',
                       '{"operation":["set"],"scope":"user"}'):
            with patch("services.admin.classify_json", return_value=result):
                await guard(self.update(text="Give each person room for 37 requests"), self.ctx)
            self.assertIsNone(self.panel.pending)
        self.assertFalse(self.state.bans)
        self.assertEqual(self.state.budgets.limits["user"], 12)
        self.bot.do_api_request.assert_not_awaited()

    async def test_plain_chat_broadcast_edit_confirm_and_replay(self):
        self.state.register(-55, None, True)
        self.state.register(-56, None, True)
        await self.admin(text="start a broadcast")
        self.assertIn("Who should get it", self.answer())
        await self.admin(text="everyone")
        await self.admin(text="ban user 45", reply=True)
        self.assertFalse(self.state.bans)
        self.assertIn("3 recipients", self.answer())
        self.bot.do_api_request.return_value = {"message_id": 26}
        await self.admin(text="groups only")
        self.assertIn("2 recipients", self.answer())
        self.bot.do_api_request.return_value = {"message_id": 28}
        await self.admin(text="replace it with News <here>", message_id=27)
        self.assertIn("News <here>", self.answer())
        self.assertEqual(self.panel.draft, ("<p>News &lt;here&gt;</p>", (-55, -56)))
        await self.admin(text="confirm broadcast", message_id=29)
        self.assertIsNone(self.panel.task)
        self.assertIn("latest preview", self.answer())
        parent = {"message_id": 28, "date": 77, "text": "preview", "chat": {"id": 12, "type": "private"},
                  "from": {"id": 90, "is_bot": True, "first_name": "Tard"}}
        for fields in ({"user": 13}, {"chat": -12}):
            await guard(self.update(text="send it", message_id=31, reply_to_message=parent, **fields), self.ctx)
        await self.admin(text="send it", message_id=31, reply_to_message=dict(parent, message_id=26))
        self.assertIn("no longer active", self.answer())
        self.assertIsNone(self.panel.task)
        self.state.bans.add(-55)
        self.state.register(-57, None, True)
        with patch("handlers.owner._CANCEL_SECONDS", 0):
            await self.admin(text="send it", message_id=32, reply_to_message=parent)
        await self.admin(text="send it", message_id=32, reply_to_message=parent)
        await self.panel.task
        posts = [call.args[1]["chat_id"] for call in self.bot.do_api_request.await_args_list
                 if call.args[1]["chat_id"] < 0]
        self.assertEqual(posts, [-56])
        await self.admin(text="broadcast status")
        self.assertIn("1 sent · 1 skipped", self.answer())

    async def test_owner_confirmations_expire_and_ignore_forwarded_text(self):
        self.state.register(-24, None, True)
        await self.admin(text="broadcast to groups: Big news")
        await self.admin(text="send it", reply=True,
                         forward_origin={"type": "hidden_user", "date": 150, "sender_user_name": "A"})
        self.assertIsNone(self.panel.task)
        self.panel.expires = 1
        await self.admin(text="confirm broadcast", reply=True)
        self.assertIsNone(self.panel.draft)
        self.assertIsNone(self.panel.task)

    async def test_undo_and_short_corrections_require_the_specific_receipt(self):
        await self.admin(text="increase chat limit by 10")
        self.assertEqual(self.state.budgets.limits["chat"], 40)
        await guard(self.update(text="undo that"), self.ctx)
        self.assertEqual(self.state.budgets.limits["chat"], 40)
        await self.admin(text="actually make it 52", reply=True)
        self.assertEqual(self.state.budgets.limits["chat"], 52)
        await self.admin(text="undo that", reply=True)
        self.assertEqual(self.state.budgets.limits["chat"], 40)
        await self.admin(text="enable group welcomes")
        await self.admin(text="turn them back off", reply=True)
        self.assertFalse(self.state.welcomes)
        await self.admin(text="ban group -181")
        await self.admin(text="undo", reply=True)
        self.assertNotIn(-181, self.state.bans)

    async def test_username_reassignment_never_redirects_a_confirmed_ban(self):
        self.state.register(123, "someone", True)
        await self.admin(text="block @someone")
        self.state.register(123, "someone_else", True)
        self.state.register(124, "someone", True)
        await self.admin(text="yes", reply=True)
        self.assertFalse(self.state.bans)
        self.assertIn("username changed", self.answer())

    async def test_next_text_is_draft_only_and_failed_preview_cannot_send(self):
        await self.admin(text="broadcast to users")
        await self.admin(text="disable welcomes")
        self.assertEqual(self.panel.draft, ("<p>disable welcomes</p>", (12,)))
        self.assertFalse(self.panel.waiting)
        self.bot.do_api_request.side_effect = TimedOut()
        with self.assertRaises(ApplicationHandlerStop):
            await guard(self.update(text="replace it with New version"), self.ctx)
        self.assertIsNone(self.panel.draft)
        self.assertIsNone(self.panel.pending)
        self.assertIsNone(self.panel.task)

    async def test_unknown_audiences_do_not_fall_back_to_everyone(self):
        self.state.register(-19, None, True)
        for text in ("broadcast to the admins: hello", "broadcast to all groups except one: hello"):
            await self.admin(text=text)
            self.assertIsNone(self.panel.draft)
            self.assertIn("Who should get it", self.answer())
        await self.admin(text="broadcast to groups only: And more")
        self.assertEqual(self.panel.draft, ("<p>And more</p>", (-19,)))
        await self.admin(text="send it to all of my users instead")
        self.assertEqual(self.panel.draft, ("<p>And more</p>", (12,)))

    async def test_unrelated_turn_dismisses_pending_ban(self):
        await self.admin(text="ban user")
        await guard(self.update(text="Tell me about Saturn"), self.ctx)
        await guard(self.update(text="8324"), self.ctx)
        self.assertIsNone(self.panel.pending)
        self.assertFalse(self.state.bans)

    async def test_chat_stop_interrupts_remaining_broadcast_deliveries(self):
        self.state.register(-111, None, True)
        self.state.register(-112, None, True)
        await self.admin(text="announce to groups: hello")
        started, release = asyncio.Event(), asyncio.Event()

        async def deliver(method, params, **kwargs):
            if params["chat_id"] == -111:
                started.set()
                await release.wait()
            return {"message_id": 26}

        self.bot.do_api_request.side_effect = deliver
        with patch("handlers.owner._CANCEL_SECONDS", 0):
            await self.admin(text="send it", reply=True)
        await asyncio.wait_for(started.wait(), 1)
        await self.admin(text="broadcast progress")
        self.assertIn("0 of 2 processed", self.answer())
        await self.admin(text="stop broadcast")
        release.set()
        await asyncio.wait_for(self.panel.task, 2)
        self.assertIn("1 sent · 1 skipped", self.panel.result)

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

        async def send(method, params, **timeouts):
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
