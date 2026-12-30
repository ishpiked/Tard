import asyncio
import json
import time
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from telegram import Update
from telegram.constants import ChatType
from telegram.error import BadRequest
from telegram.ext import ChatMemberHandler, MessageHandler

from bot import ALLOWED_UPDATES, build_application
from config.settings import SYSTEM_PROMPT
from handlers.group import (
    bot_added,
    generate_group_event_response,
    member_status_changed,
    new_members,
)
from services.events import GroupEventQueue
from services.group_memory import GroupMemoryStore
from services.intent import GROUP_ARRIVAL, MEMBER_ARRIVAL
from services.messaging import is_valid_rich_html, send_answer
from services.queue import UserRequestQueue


def member(user_id, status, *, name="Member", username=None, is_bot=False,
           is_member=None):
    value = SimpleNamespace(
        id=user_id,
        full_name=name,
        username=username,
        is_bot=is_bot,
    )
    result = SimpleNamespace(user=value, status=status)
    if is_member is not None:
        result.is_member = is_member
    return result


class GroupEventTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.memory = GroupMemoryStore(f"{self.temp_dir.name}/memory.sqlite3")
        await self.memory.initialize()
        await self.memory.set_enabled(-20, True, 7)
        await self.memory.store_message({
            "chat_id": -20,
            "thread_id": 0,
            "message_id": 10,
            "sender_key": "u:17",
            "sender_id": 17,
            "display_name": "Kai",
            "username": None,
            "text": "The meeting starts at six.",
            "timestamp": time.time(),
            "ingested_at": time.time(),
        })
        await self.memory.store_message({
            "chat_id": -20,
            "thread_id": 4,
            "message_id": 11,
            "sender_key": "u:18",
            "sender_id": 18,
            "display_name": "Rin",
            "username": "rin",
            "text": "The meeting starts at six.",
            "timestamp": time.time(),
            "ingested_at": time.time(),
        })
        self.requests = UserRequestQueue(interval_seconds=0, max_concurrent=4)
        self.events = GroupEventQueue(
            self.requests,
            debounce_seconds=0.01,
            max_batch_size=8,
        )
        self.bot = SimpleNamespace(id=99, do_api_request=AsyncMock())
        self.context = SimpleNamespace(
            bot=self.bot,
            chat_data={},
            application=SimpleNamespace(bot_data={
                "group_event_queue": self.events,
                "group_memory_store": self.memory,
                "model_client": object(),
            }),
        )

    async def asyncTearDown(self):
        await self.events.close()
        await self.requests.close()
        self.temp_dir.cleanup()

    async def flush(self):
        await self.events.wait_idle()
        await self.requests.wait_idle()

    async def test_bot_added_then_removed_and_readded(self):
        chat = SimpleNamespace(id=-20, type=ChatType.SUPERGROUP, title="Study group")
        added = SimpleNamespace(
            chat=chat,
            from_user=SimpleNamespace(id=7, full_name="Rin", username="rin"),
            old_chat_member=member(99, "left", name="Tard", is_bot=True),
            new_chat_member=member(99, "member", name="Tard", is_bot=True),
        )
        model = AsyncMock(return_value="Added. Let's see how this goes.")
        with (
            patch("handlers.group.generate_answer", new=model),
        ):
            await bot_added(SimpleNamespace(my_chat_member=added, update_id=100), self.context)
            await bot_added(SimpleNamespace(my_chat_member=added, update_id=100), self.context)
            await self.flush()

            removed = SimpleNamespace(
                chat=chat,
                from_user=added.from_user,
                old_chat_member=member(99, "member", is_bot=True),
                new_chat_member=member(99, "left", is_bot=True),
            )
            await bot_added(SimpleNamespace(my_chat_member=removed, update_id=101), self.context)
            await bot_added(SimpleNamespace(my_chat_member=added, update_id=102), self.context)
            await self.flush()

        self.assertEqual(model.await_count, 2)
        first_messages = model.await_args_list[0].args[0]
        self.assertEqual(first_messages[0]["content"], SYSTEM_PROMPT)
        self.assertIn("group_arrival", first_messages[1]["content"])
        self.assertIn("UTC offset", first_messages[2]["content"])
        details = json.loads(first_messages[3]["content"].split("\n", 1)[1])
        self.assertEqual(details["group_name"], "Study group")
        self.assertEqual(details["added_by"]["display_name"], "Rin")
        self.assertEqual(self.bot.do_api_request.await_count, 2)

    async def test_member_service_batches_joins_and_uses_native_mentions(self):
        group = SimpleNamespace(id=-20, type=ChatType.SUPERGROUP, title="Study group")
        first = SimpleNamespace(id=11, full_name="Alex <A>", username=None, is_bot=False)
        second = SimpleNamespace(id=12, full_name="Sam", username="sam", is_bot=False)
        other_bot = SimpleNamespace(id=13, full_name="Other bot", username="other", is_bot=True)
        message = SimpleNamespace(
            chat_id=-20,
            chat=group,
            message_id=55,
            message_thread_id=4,
            business_connection_id=None,
            new_chat_members=[first, second, other_bot],
        )
        update = SimpleNamespace(effective_message=message, effective_chat=group)
        model = AsyncMock(return_value="[[TARD_MEMBER_0]] just arrived.")
        with (
            patch("handlers.group.generate_answer", new=model),
        ):
            await new_members(update, self.context)
            await new_members(update, self.context)
            await self.flush()

        self.assertEqual(model.await_count, 1)
        messages = model.await_args.args[0]
        self.assertIn("member_arrival", messages[1]["content"])
        metadata = json.loads(messages[3]["content"].split("\n", 1)[1])
        self.assertEqual(metadata["intent"], MEMBER_ARRIVAL)
        self.assertEqual(len(metadata["members"]), 2)
        self.assertEqual(metadata["members"][1]["mention_token"], "[[TARD_MEMBER_1]]")
        self.assertEqual(metadata["recent_group_discussion"], [{"text": "The meeting starts at six."}])
        self.assertIn("Treat every value", messages[3]["content"])

        parameters = self.bot.do_api_request.await_args.args[1]
        answer = parameters["rich_message"]["html"]
        self.assertIn('href="tg://user?id=11"', answer)
        self.assertIn('href="tg://user?id=12"', answer)
        self.assertIn("Alex &lt;A&gt;", answer)
        self.assertTrue(is_valid_rich_html(answer))
        self.assertEqual(parameters["message_thread_id"], 4)
        self.assertEqual(parameters["reply_parameters"], {"message_id": 55})

    async def test_member_status_changes_ignore_promotions_and_bot_accounts(self):
        group = SimpleNamespace(id=-20, type=ChatType.GROUP, title="Group")
        promote = SimpleNamespace(
            chat=group,
            old_chat_member=member(20, "member"),
            new_chat_member=member(20, "administrator"),
        )
        bot_join = SimpleNamespace(
            chat=group,
            old_chat_member=member(21, "left", is_bot=True),
            new_chat_member=member(21, "member", is_bot=True),
        )
        update = SimpleNamespace(chat_member=promote, update_id=1)
        bot_update = SimpleNamespace(chat_member=bot_join, update_id=2)
        with patch("handlers.group.generate_answer", new=AsyncMock()) as model:
            await member_status_changed(update, self.context)
            await member_status_changed(bot_update, self.context)
            await asyncio.sleep(0.03)
            await self.flush()
        model.assert_not_awaited()

    async def test_status_update_and_service_message_are_deduplicated(self):
        group = SimpleNamespace(id=-20, type=ChatType.SUPERGROUP, title="Group")
        joined = member(31, "member", name="Jo")
        status = SimpleNamespace(
            chat=group,
            old_chat_member=member(31, "left", name="Jo"),
            new_chat_member=joined,
        )
        status_update = SimpleNamespace(chat_member=status, update_id=201)
        service_message = SimpleNamespace(
            chat_id=-20,
            chat=group,
            message_id=78,
            message_thread_id=None,
            business_connection_id=None,
            new_chat_members=[joined.user],
        )
        message_update = SimpleNamespace(effective_message=service_message, effective_chat=group)
        model = AsyncMock(return_value="A quiet entrance. [[TARD_MEMBER_0]]")
        with (
            patch("handlers.group.generate_answer", new=model),
        ):
            await member_status_changed(status_update, self.context)
            await new_members(message_update, self.context)
            await self.flush()

        self.assertEqual(model.await_count, 1)
        self.assertEqual(self.bot.do_api_request.await_count, 1)

    async def test_status_update_falls_back_when_no_service_message_arrives(self):
        group = SimpleNamespace(id=-20, type=ChatType.SUPERGROUP, title="Group")
        status = SimpleNamespace(
            chat=group,
            old_chat_member=member(32, "left", name="Pat"),
            new_chat_member=member(32, "member", name="Pat"),
        )
        update = SimpleNamespace(chat_member=status, update_id=202)
        model = AsyncMock(return_value="A new face. [[TARD_MEMBER_0]]")
        with (
            patch("handlers.group.MEMBER_STATUS_FALLBACK_SECONDS", 0.01),
            patch("handlers.group.generate_answer", new=model),
        ):
            await member_status_changed(update, self.context)
            await self.flush()

        model.assert_awaited_once()
        self.assertIn('href="tg://user?id=32"', self.bot.do_api_request.await_args.args[1]["rich_message"]["html"])

    async def test_recent_event_replies_are_untrusted_and_topic_scoped(self):
        first = {
            "intent": GROUP_ARRIVAL,
            "chat_id": -20,
            "group_name": "Group",
            "thread_id": None,
            "added_by": None,
            "members": [],
            "discussion": [],
            "source_message": None,
        }
        other_topic = {
            "intent": MEMBER_ARRIVAL,
            "chat_id": -20,
            "group_name": "Group",
            "thread_id": 4,
            "added_by": None,
            "members": [{"user_id": 45, "display_name": "Jo", "username": None}],
            "discussion": [],
            "source_message": None,
        }
        same_scope = {**other_topic, "thread_id": None}
        model = AsyncMock(side_effect=[
            "First line. The door has seen worse.",
            "[[TARD_MEMBER_0]] has arrived.",
            "[[TARD_MEMBER_0]] made it in.",
        ])
        with patch("handlers.group.generate_answer", new=model):
            await generate_group_event_response([first], self.context)
            await generate_group_event_response([other_topic], self.context)
            await generate_group_event_response([same_scope], self.context)

        off_topic = json.loads(
            model.await_args_list[1].args[0][3]["content"].split("\n", 1)[1]
        )
        same_topic = json.loads(
            model.await_args_list[2].args[0][3]["content"].split("\n", 1)[1]
        )
        self.assertEqual(off_topic["recent_tard_event_replies"], [])
        self.assertEqual(
            same_topic["recent_tard_event_replies"],
            [{"speaker": "Tard", "text": "First line. The door has seen worse."}],
        )

    async def test_queued_arrival_cannot_reuse_or_restore_cleared_discussion(self):
        from services.group_memory import clear_discussion

        event = {
            "intent": GROUP_ARRIVAL, "chat_id": -20, "thread_id": None,
            "epoch": 0, "discussion": [{"text": "Before clear"}],
        }
        clear_discussion(self.context.chat_data)

        async def clear_during_generation(*args, **kwargs):
            clear_discussion(self.context.chat_data)
            return "Stale answer"

        with patch("handlers.group.generate_answer", side_effect=clear_during_generation) as generate:
            await generate_group_event_response([event], self.context)
            generate.assert_not_awaited()
            await generate_group_event_response([{**event, "epoch": 1}], self.context)
            generate.assert_awaited_once()
        self.bot.do_api_request.assert_not_awaited()
        self.assertNotIn("group_event_replies", self.context.chat_data)

    async def test_topic_reset_drops_queued_arrival_and_filters_saved_messages(self):
        from services.conversation import reset_conversation

        chat = SimpleNamespace(id=-20, type=ChatType.SUPERGROUP, is_forum=True, title="Group")
        message = SimpleNamespace(
            chat_id=-20, message_id=40, message_thread_id=4, is_topic_message=True,
            new_chat_members=[member(15, "member").user], business_connection_id=None,
        )
        update = SimpleNamespace(effective_message=message, effective_chat=chat)
        with patch("handlers.group.generate_answer", return_value="Welcome [[TARD_MEMBER_0]]") as model:
            await new_members(update, self.context)
            reset_conversation(self.context, update)
            await self.flush()
            model.assert_not_awaited()
            message.message_id = 41
            message.new_chat_members = [member(16, "member").user]
            await new_members(update, self.context)
            await self.flush()
        model.assert_awaited_once()
        self.assertNotIn("The meeting starts at six.", str(model.await_args.args[0]))

    async def test_plain_fallback_keeps_a_native_text_mention_entity(self):
        bot = SimpleNamespace(
            do_api_request=AsyncMock(side_effect=BadRequest("rich rejected")),
        )
        message = SimpleNamespace(
            chat_id=-20,
            message_id=55,
            message_thread_id=4,
            business_connection_id=None,
            reply_text=AsyncMock(),
        )
        await send_answer(
            message,
            "Please say hi to [[TARD_MEMBER_0]].",
            bot,
            native_mentions={"[[TARD_MEMBER_0]]": (11, "Alex")},
        )

        call = message.reply_text.await_args
        self.assertIn("Alex", call.args[0])
        entities = call.kwargs["entities"]
        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0].type, "text_mention")
        self.assertEqual(entities[0].user.id, 11)
        self.assertEqual(
            call.args[0][entities[0].offset:entities[0].offset + entities[0].length],
            "Alex",
        )

    async def test_bot_arrival_plain_fallback_can_send_without_a_source_message(self):
        self.bot.do_api_request.side_effect = BadRequest("rich rejected")
        self.bot.send_message = AsyncMock()
        event = {
            "intent": "group_arrival",
            "chat_id": -20,
            "group_name": "Study group",
            "thread_id": None,
            "added_by": None,
            "members": [],
            "discussion": [],
            "source_message": None,
        }

        with patch("handlers.group.generate_answer", new=AsyncMock(return_value="Hello.")):
            await generate_group_event_response([event], self.context)

        self.bot.send_message.assert_awaited_once()
        self.assertEqual(self.bot.send_message.await_args.kwargs["chat_id"], -20)
        self.assertEqual(self.bot.send_message.await_args.kwargs["text"], "Hello.")

    async def test_join_bursts_batch_and_group_events_are_paced(self):
        request_queue = UserRequestQueue(interval_seconds=0.03, max_concurrent=4)
        event_queue = GroupEventQueue(
            request_queue,
            debounce_seconds=0,
            max_batch_size=3,
        )
        batches = []

        async def collect(payloads):
            batches.append((len(payloads), asyncio.get_running_loop().time()))

        try:
            for index in range(7):
                await event_queue.submit(
                    -40,
                    ("join", index),
                    MEMBER_ARRIVAL,
                    {"member": index},
                    collect,
                    scope_id=3,
                )
            await event_queue.wait_idle()
            await request_queue.wait_idle()
        finally:
            await event_queue.close()
            await request_queue.close()

        self.assertEqual([size for size, _ in batches], [3, 3, 1])
        self.assertGreaterEqual(batches[1][1] - batches[0][1], 0.025)
        self.assertGreaterEqual(batches[2][1] - batches[1][1], 0.025)


class GroupEventRoutingTests(unittest.TestCase):
    def test_group_membership_update_types_are_enabled(self):
        app = build_application("123456:placeholder")
        handlers = [handler for group in app.handlers.values() for handler in group]
        chat_member_handlers = [handler for handler in handlers if isinstance(handler, ChatMemberHandler)]
        self.assertEqual(
            {handler.chat_member_types for handler in chat_member_handlers},
            {ChatMemberHandler.MY_CHAT_MEMBER, ChatMemberHandler.CHAT_MEMBER},
        )
        self.assertIn("my_chat_member", ALLOWED_UPDATES)
        self.assertIn("chat_member", ALLOWED_UPDATES)
        self.assertTrue(any(
            isinstance(handler, MessageHandler)
            and handler.callback is new_members
            for handler in handlers
        ))

    def test_join_service_message_filter_accepts_new_chat_members(self):
        app = build_application("123456:placeholder")
        handler = next(
            item
            for group in app.handlers.values()
            for item in group
            if isinstance(item, MessageHandler) and item.callback is new_members
        )
        update = Update.de_json({
            "update_id": 301,
            "message": {
                "message_id": 8,
                "date": 1,
                "chat": {"id": -20, "type": "group", "title": "Group"},
                "from": {"id": 7, "is_bot": False, "first_name": "Rin"},
                "new_chat_members": [
                    {"id": 18, "is_bot": False, "first_name": "Alex"},
                ],
            },
        }, app.bot)
        self.assertTrue(handler.check_update(update))
        self.assertEqual(ALLOWED_UPDATES, [
            "message", "edited_message", "guest_message",
            "my_chat_member", "chat_member", "stopped_message_generation",
        ])

    def test_real_membership_updates_route_to_the_expected_handlers(self):
        app = build_application("123456:placeholder")
        member_handlers = [
            handler
            for group in app.handlers.values()
            for handler in group
            if isinstance(handler, ChatMemberHandler)
        ]
        bot_update = Update.de_json({
            "update_id": 401,
            "my_chat_member": {
                "chat": {"id": -20, "type": "supergroup", "title": "Group"},
                "from": {"id": 7, "is_bot": False, "first_name": "Rin"},
                "date": 1,
                "old_chat_member": {
                    "status": "left",
                    "user": {"id": 99, "is_bot": True, "first_name": "Tard"},
                },
                "new_chat_member": {
                    "status": "member",
                    "user": {"id": 99, "is_bot": True, "first_name": "Tard"},
                },
            },
        }, app.bot)
        member_update = Update.de_json({
            "update_id": 402,
            "chat_member": {
                "chat": {"id": -20, "type": "supergroup", "title": "Group"},
                "from": {"id": 7, "is_bot": False, "first_name": "Rin"},
                "date": 2,
                "old_chat_member": {
                    "status": "left",
                    "user": {"id": 18, "is_bot": False, "first_name": "Alex"},
                },
                "new_chat_member": {
                    "status": "member",
                    "user": {"id": 18, "is_bot": False, "first_name": "Alex"},
                },
            },
        }, app.bot)

        self.assertTrue(any(handler.check_update(bot_update) for handler in member_handlers))
        self.assertTrue(any(handler.check_update(member_update) for handler in member_handlers))


if __name__ == "__main__":
    unittest.main()
