import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from services.dedupe import UpdateDedupe
from handlers.chat import chat
from handlers.start import start
from handlers.reset import reset
from handlers.memory import memory_command, ingest_group_message
from handlers.guest import guest_chat
from handlers.group import bot_added, new_members


class UpdateDedupeTests(unittest.IsolatedAsyncioTestCase):
    def test_claim_commit_blocks_duplicate_until_ttl(self):
        dedupe = UpdateDedupe(ttl_seconds=10, max_entries=10)
        first = dedupe.claim(("chat", 1), now=100.0)
        self.assertIsNotNone(first)
        first.commit()
        self.assertIsNone(dedupe.claim(("chat", 1), now=101.0))
        again = dedupe.claim(("chat", 1), now=111.0)
        self.assertIsNotNone(again)

    def test_claim_release_allows_retry(self):
        dedupe = UpdateDedupe(ttl_seconds=10, max_entries=10)
        first = dedupe.claim(("chat", 1), now=100.0)
        self.assertIsNotNone(first)
        first.release()
        second = dedupe.claim(("chat", 1), now=100.1)
        self.assertIsNotNone(second)

    def test_in_progress_blocks_concurrent_duplicate(self):
        dedupe = UpdateDedupe(ttl_seconds=10, max_entries=10)
        first = dedupe.claim(("chat", 1), now=100.0)
        self.assertIsNotNone(first)
        self.assertIsNone(dedupe.claim(("chat", 1), now=100.1))
        first.commit()

    def test_different_scopes_same_update_are_independent(self):
        dedupe = UpdateDedupe(ttl_seconds=10, max_entries=10)
        chat_claim = dedupe.claim(("chat", 1), now=100.0)
        ingest_claim = dedupe.claim(("group_memory_ingest", 1), now=100.0)
        self.assertIsNotNone(chat_claim)
        self.assertIsNotNone(ingest_claim)

    def test_bounded_eviction(self):
        dedupe = UpdateDedupe(ttl_seconds=1000, max_entries=2)
        c1 = dedupe.claim(("x", 1), now=1.0); c1.commit()
        c2 = dedupe.claim(("x", 2), now=2.0); c2.commit()
        c3 = dedupe.claim(("x", 3), now=3.0); c3.commit()
        self.assertLessEqual(dedupe.size(), 2)
        self.assertIsNotNone(dedupe.claim(("x", 1), now=4.0))

    def test_ttl_prunes_completed_entries(self):
        dedupe = UpdateDedupe(ttl_seconds=10, max_entries=100)
        c1 = dedupe.claim(("x", 1), now=1.0); c1.commit()
        c2 = dedupe.claim(("x", 2), now=20.0); c2.commit()
        self.assertIsNotNone(dedupe.claim(("x", 1), now=21.0))


def _chat_update(update_id=100, text="hello", user_id=7, chat_id=-10):
    message = SimpleNamespace(
        text=text,
        caption=None,
        reply_text=AsyncMock(),
        chat_id=chat_id,
        message_thread_id=None,
        reply_to_message=None,
        external_reply=None,
        quote=None,
        message_id=55,
        business_connection_id=None,
    )
    return SimpleNamespace(
        update_id=update_id,
        guest_message=None,
        effective_message=message,
        message=message,
        effective_chat=SimpleNamespace(id=chat_id, type="supergroup"),
        effective_user=SimpleNamespace(id=user_id, full_name="U", username="u"),
    )


def _context():
    return SimpleNamespace(
        application=SimpleNamespace(bot_data={
            "update_dedupe": UpdateDedupe(ttl_seconds=300, max_entries=100),
            "conversation_histories": {},
            "conversation_versions": {},
            "conversation_locks": {},
            "model_client": object(),
        }),
        bot=SimpleNamespace(
            id=999,
            username="tardbot",
            send_chat_action=AsyncMock(),
            get_me=AsyncMock(return_value=SimpleNamespace(username="tardbot")),
        ),
        chat_data={},
        args=[],
    )


class HandlerDedupeTests(unittest.IsolatedAsyncioTestCase):
    async def test_chat_duplicate_update_does_not_generate_twice(self):
        update = _chat_update(update_id=42)
        context = _context()
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(return_value="ok")) as gen,
            patch("handlers.chat.send_answer", AsyncMock()) as send,
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            await chat(update, context)
            await chat(update, context)
        self.assertEqual(gen.await_count, 1)
        self.assertEqual(send.await_count, 1)

    async def test_chat_concurrent_duplicate_only_one_generation(self):
        update = _chat_update(update_id=77)
        context = _context()
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_answer(*args, **kwargs):
            started.set()
            await release.wait()
            return "ok"

        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", side_effect=slow_answer) as gen,
            patch("handlers.chat.send_answer", AsyncMock()) as send,
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            t1 = asyncio.create_task(chat(update, context))
            await started.wait()
            t2 = asyncio.create_task(chat(update, context))
            await asyncio.sleep(0)
            release.set()
            await asyncio.gather(t1, t2)
        self.assertEqual(gen.await_count, 1)
        self.assertEqual(send.await_count, 1)

    async def test_same_update_different_handlers_both_run(self):
        update = _chat_update(update_id=99)
        update.effective_chat = SimpleNamespace(id=-100, type="supergroup")
        update.effective_message.chat = SimpleNamespace(id=-100, type="supergroup")
        update.message = update.effective_message
        update.edited_message = None
        context = _context()
        store = SimpleNamespace(
            available=True,
            is_enabled=AsyncMock(return_value=True),
            store_message=AsyncMock(return_value=True),
            delete_message=AsyncMock(return_value=False),
        )
        context.application.bot_data["group_memory_store"] = store
        context.bot.id = 999

        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(return_value="ok")) as gen1,
            patch("handlers.chat.send_answer", AsyncMock()) as send1,
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
            patch("handlers.memory.message_record", return_value={"chat_id": -100, "message_id": 55, "text": "hello"}),
        ):
            await ingest_group_message(update, context)
            await chat(update, context)
        # ingest stored the user message; chat stored assistant reply (different operation)
        self.assertEqual(store.store_message.await_count, 2)
        self.assertEqual(gen1.await_count, 1)
        self.assertEqual(send1.await_count, 1)

        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(return_value="ok")) as gen2,
            patch("handlers.chat.send_answer", AsyncMock()) as send2,
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
            patch("handlers.memory.message_record", return_value={"chat_id": -100, "message_id": 55, "text": "hello"}),
        ):
            await ingest_group_message(update, context)
            await chat(update, context)
        self.assertEqual(store.store_message.await_count, 2)  # no new ingest or assistant-reply store
        self.assertEqual(gen2.await_count, 0)
        self.assertEqual(send2.await_count, 0)

    async def test_different_update_same_message_id_not_suppressed(self):
        context = _context()
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(return_value="ok")) as gen,
            patch("handlers.chat.send_answer", AsyncMock()),
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            await chat(_chat_update(update_id=1), context)
            await chat(_chat_update(update_id=2), context)
        self.assertEqual(gen.await_count, 2)

    async def test_failed_processing_releases_claim(self):
        update = _chat_update(update_id=500)
        context = _context()
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(side_effect=RuntimeError("boom"))),
            patch("handlers.chat.send_answer", AsyncMock()),
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            await chat(update, context)
        # handled (error reply sent) => committed; duplicate suppressed
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(return_value="ok")) as gen2,
            patch("handlers.chat.send_answer", AsyncMock()),
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            await chat(update, context)
        self.assertEqual(gen2.await_count, 0)

    async def test_cancelled_processing_releases_claim(self):
        update = _chat_update(update_id=501)
        context = _context()
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.user_message", AsyncMock(side_effect=asyncio.CancelledError())),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await chat(update, context)

        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat._keep_typing", AsyncMock()),
            patch("handlers.chat.generate_answer", AsyncMock(return_value="ok")) as gen2,
            patch("handlers.chat.send_answer", AsyncMock()),
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            await chat(update, context)
        self.assertEqual(gen2.await_count, 1)

    async def test_start_duplicate_suppressed(self):
        update = _chat_update(update_id=900, text="/start")
        update.message.text = "/start"
        context = _context()
        with (
            patch("handlers.start.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.start.generate_answer", AsyncMock(return_value="hi")) as gen,
            patch("handlers.start.send_answer", AsyncMock()),
            patch("handlers.start.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
        ):
            await start(update, context)
            await start(update, context)
        self.assertEqual(gen.await_count, 1)

    async def test_failed_typing_does_not_block_start_or_retry_a_timed_out_delivery(self):
        update = _chat_update(update_id=912, text="/start")
        context = _context()
        context.bot.send_chat_action.side_effect = asyncio.TimeoutError()
        with (
            patch("handlers.start.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.start.user_message", return_value={"role": "user", "content": "hello"}),
            patch("handlers.start.generate_answer", return_value="Good to see you.") as gen,
            patch("handlers.start.send_answer", side_effect=asyncio.TimeoutError()) as send,
        ):
            await start(update, context)
            await start(update, context)
        gen.assert_awaited_once()
        send.assert_awaited_once_with(update.message, "Good to see you.", context.bot)
        update.message.reply_text.assert_not_awaited()

    async def test_reset_duplicate_suppressed(self):
        update = _chat_update(update_id=901, text="/reset", chat_id=10)
        update.effective_chat = SimpleNamespace(id=10, type="private")
        update.message.text = "/reset"
        context = _context()
        with patch("handlers.reset.is_addressed", AsyncMock(return_value=True)):
            await reset(update, context)
            await reset(update, context)
        self.assertEqual(update.message.reply_text.await_count, 1)

    async def test_memory_duplicate_suppressed(self):
        update = _chat_update(update_id=902, text="/memory")
        update.effective_chat = SimpleNamespace(id=-100, type="supergroup")
        context = _context()
        store = SimpleNamespace(
            available=True,
            status=AsyncMock(return_value={"enabled": False, "count": 0}),
            is_enabled=AsyncMock(return_value=False),
        )
        context.application.bot_data["group_memory_store"] = store
        with patch("handlers.memory._is_admin", AsyncMock(return_value=True)):
            await memory_command(update, context)
            await memory_command(update, context)
        self.assertEqual(store.status.await_count, 1)

    async def test_guest_duplicate_suppressed(self):
        update = SimpleNamespace(
            update_id=700,
            guest_message=SimpleNamespace(
                guest_query_id="gq1",
                text="hello",
                caption=None,
                reply_to_message=None,
                external_reply=None,
                quote=None,
            ),
            effective_user=SimpleNamespace(id=1, full_name="G", username="g"),
            effective_chat=SimpleNamespace(id=0, type="private"),
        )
        context = _context()
        with (
            patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", False),
            patch("handlers.guest.answer_guest_query", AsyncMock()) as answer,
            patch("handlers.guest._generate_guest", AsyncMock()) as gen,
        ):
            await guest_chat(update, context)
            await guest_chat(update, context)
        self.assertEqual(gen.await_count, 1)
        answer.assert_not_awaited()

    async def test_guest_direct_timeout_keeps_the_duplicate_guard(self):
        update = SimpleNamespace(update_id=701, guest_message=SimpleNamespace(
            guest_query_id="gq2", text="hello", caption=None,
        ))
        context = _context()
        with (
            patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", False),
            patch("handlers.guest._generate_guest", side_effect=asyncio.TimeoutError()) as gen,
        ):
            await guest_chat(update, context)
            await guest_chat(update, context)
        gen.assert_awaited_once()

    async def test_group_event_duplicate_suppressed(self):
        context = _context()
        update = SimpleNamespace(
            update_id=800,
            my_chat_member=SimpleNamespace(
                chat=SimpleNamespace(id=-100, type="supergroup", title="T"),
                old_chat_member=SimpleNamespace(status="left"),
                new_chat_member=SimpleNamespace(status="member", user=SimpleNamespace(id=999)),
                from_user=SimpleNamespace(id=1, full_name="A", username="a"),
            ),
        )
        context.bot = SimpleNamespace(id=999)
        with patch("handlers.group._submit", AsyncMock(return_value=True)) as submit:
            await bot_added(update, context)
            await bot_added(update, context)
        self.assertEqual(submit.await_count, 1)

    async def test_new_members_duplicate_suppressed(self):
        context = _context()
        msg = SimpleNamespace(
            message_thread_id=None,
            message_id=10,
            new_chat_members=[SimpleNamespace(id=5, is_bot=False, full_name="N", username="n")],
        )
        update = SimpleNamespace(update_id=801, effective_message=msg, effective_chat=SimpleNamespace(id=-100, type="supergroup", title="T"))
        context.bot = SimpleNamespace(id=999)
        with patch("handlers.group._submit", AsyncMock(return_value=True)) as submit, patch("handlers.group._recent_discussion", AsyncMock(return_value=[])):
            await new_members(update, context)
            await new_members(update, context)
        self.assertEqual(submit.await_count, 1)


if __name__ == "__main__":
    unittest.main()
