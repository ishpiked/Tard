import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bot import MAX_CONCURRENT_UPDATES, build_application
from handlers.chat import chat
from handlers.guest import guest_chat
from handlers.start import start
from services.messaging import RichMessageDraft, stop_message_generation
from services.queue import UserRequestQueue


class UserRequestQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_pacing_counts_time_spent_on_the_previous_reply(self):
        queue = UserRequestQueue()
        now = 100.0
        started = []

        async def advance(seconds):
            nonlocal now
            now += seconds

        async def job():
            started.append(now)
            await advance(0.25 if len(started) == 1 else 35)

        with (patch("services.queue.time", SimpleNamespace(monotonic=lambda: now)),
              patch("services.queue.asyncio.sleep", advance)):
            for _ in range(3):
                await queue.submit(11, job)
                await queue.wait_idle()
            await queue.close()
        self.assertEqual(started, [100, 130, 165])

    async def test_default_queue_keeps_every_accepted_turn_past_sixty_seconds(self):
        queue = UserRequestQueue()
        now = 100.0
        events = []

        async def advance(seconds):
            nonlocal now
            now += seconds

        async def job(index):
            events.append((index, now))
            if index == 1:
                await advance(72)

        with (patch("services.queue.time", SimpleNamespace(monotonic=lambda: now)),
              patch("services.queue.asyncio.sleep", advance)):
            for index in range(3):
                self.assertTrue(await queue.submit(7, lambda i=index: job(i)))
            await queue.wait_idle()
            await queue.close()
        self.assertEqual(events, [(0, 100), (1, 130), (2, 202)])

    async def test_waiting_head_counts_toward_capacity_and_releases_global_slot(self):
        queue = UserRequestQueue(interval_seconds=30, max_concurrent=1, max_pending_per_user=1)
        self.addAsyncCleanup(queue.close)
        waiting, other, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
        await queue.submit(1, AsyncMock())
        await queue.wait_idle()
        await queue.submit(1, AsyncMock(), on_wait=waiting.set, on_cancel=cancelled.set)
        await asyncio.wait_for(waiting.wait(), 1)
        self.assertEqual(queue.pending_count_for_user(1), 1)
        self.assertFalse(await queue.submit(1, AsyncMock()))
        self.assertTrue(await queue.submit(2, AsyncMock(side_effect=other.set)))
        await asyncio.wait_for(other.wait(), 1)
        await queue.close()
        self.assertTrue(cancelled.is_set())

    async def test_group_event_pacing_rechecks_an_early_wakeup(self):
        queue = UserRequestQueue(interval_seconds=5)
        started = []
        now = 100.0

        async def job():
            started.append(now)

        async def early_wakeup(delay):
            nonlocal now
            now += min(delay, 4)

        with (
            patch("services.queue.time", SimpleNamespace(monotonic=lambda: now)),
            patch("services.queue.asyncio.sleep", early_wakeup),
        ):
            for _ in range(2):
                await queue.submit(("group-event", -1), job)
            await queue.wait_idle()
            await queue.close()
        self.assertEqual(started, [100, 105])

    async def test_same_user_is_ordered_and_paced(self):
        queue = UserRequestQueue(interval_seconds=0.04, max_concurrent=4)
        started = []

        async def job(value):
            started.append((value, asyncio.get_running_loop().time()))

        for value in range(3):
            await queue.submit(10, lambda value=value: job(value))
        await queue.wait_idle()
        await queue.close()

        self.assertEqual([value for value, _ in started], [0, 1, 2])
        for (_, previous), (_, current) in zip(started, started[1:]):
            self.assertGreaterEqual(current - previous, 0.035)

    async def test_pacing_survives_an_idle_gap_after_the_previous_reply(self):
        queue = UserRequestQueue(interval_seconds=0.05, max_concurrent=2)
        started = []

        async def job():
            started.append(asyncio.get_running_loop().time())

        await queue.submit(11, job)
        await queue.wait_idle()
        await asyncio.sleep(0.01)
        await queue.submit(11, job)
        await queue.wait_idle()
        await queue.close()

        self.assertEqual(len(started), 2)
        self.assertGreaterEqual(started[1] - started[0], 0.045)

    async def test_different_users_run_at_the_same_time(self):
        queue = UserRequestQueue(interval_seconds=0, max_concurrent=2)
        both_started = asyncio.Event()
        release = asyncio.Event()
        started_users = []

        async def job(user_id):
            started_users.append(user_id)
            if len(started_users) == 2:
                both_started.set()
            await release.wait()

        await queue.submit(21, lambda: job(21))
        await queue.submit(22, lambda: job(22))
        try:
            await asyncio.wait_for(both_started.wait(), timeout=0.2)
        finally:
            release.set()
        await queue.wait_idle()
        await queue.close()

        self.assertCountEqual(started_users, [21, 22])

    async def test_global_concurrency_is_bounded(self):
        queue = UserRequestQueue(interval_seconds=0, max_concurrent=3)
        active = 0
        peak = 0

        async def job():
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1

        for user_id in range(12):
            await queue.submit(user_id, job)
        await queue.wait_idle()
        await queue.close()

        self.assertEqual(peak, 3)
        self.assertEqual(active, 0)

    async def test_close_cancels_jobs_and_rejects_new_requests(self):
        queue = UserRequestQueue(interval_seconds=0, max_concurrent=1)
        entered = asyncio.Event()
        cancelled = asyncio.Event()
        pending_cleaned = asyncio.Event()

        async def job():
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        await queue.submit(31, job)
        await asyncio.wait_for(entered.wait(), timeout=0.2)
        await queue.submit(31, job, on_cancel=pending_cleaned.set)
        await queue.close()

        self.assertTrue(cancelled.is_set())
        self.assertTrue(pending_cleaned.is_set())
        self.assertFalse(await queue.submit(31, job))

    async def test_guest_query_is_acknowledged_before_it_waits(self):
        events = []
        submitted = {}

        class FakeQueue:
            async def submit(self, user_id, callback, *, on_cancel=None):
                events.append("queued")
                submitted.update(
                    user_id=user_id,
                    callback=callback,
                    on_cancel=on_cancel,
                )
                return True

        class FakeEditStream:
            def __init__(self, *args):
                pass

            async def run(self):
                await asyncio.Event().wait()

        async def acknowledge(*args, **kwargs):
            events.append("acknowledged")
            return SimpleNamespace(inline_message_id="inline-id")

        message = SimpleNamespace(
            guest_query_id="guest-query",
            text="hello",
            caption=None,
        )
        update = SimpleNamespace(
            update_id=1,
            guest_message=message,
            effective_user=SimpleNamespace(id=18),
        )
        context = SimpleNamespace(
            bot=SimpleNamespace(username="tardbot"),
            application=SimpleNamespace(
                bot_data={"user_request_queue": FakeQueue()}
            ),
        )

        with (
            patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", True),
            patch("handlers.guest.answer_guest_query", side_effect=acknowledge),
            patch("handlers.guest.GuestEditStream", FakeEditStream),
        ):
            await guest_chat(update, context)
            with patch("handlers.guest._generate_guest", new=AsyncMock()) as generate:
                await submitted["callback"]()

        self.assertEqual(events, ["acknowledged", "queued"])
        self.assertEqual(submitted["user_id"], 18)
        generate.assert_awaited_once()

    async def test_single_user_flood_is_rejected_immediately(self):
        queue = UserRequestQueue(
            interval_seconds=0,
            max_concurrent=1,
            max_pending_per_user=2,
            max_pending_global=10,
            max_queue_wait_seconds=10,
        )
        release = asyncio.Event()
        started = []

        async def job(name):
            started.append(name)
            await release.wait()

        self.assertTrue(await queue.submit(1, lambda: job("first")))
        await asyncio.sleep(0)  # let worker dequeue/start the first job
        self.assertTrue(await queue.submit(1, lambda: job("queued-1")))
        self.assertTrue(await queue.submit(1, lambda: job("queued-2")))

        rejected = False

        async def rejected_job():
            nonlocal rejected
            rejected = True

        began = asyncio.get_running_loop().time()
        accepted = await queue.submit(1, rejected_job)
        elapsed = asyncio.get_running_loop().time() - began

        self.assertFalse(accepted)
        self.assertLess(elapsed, 0.05)
        self.assertEqual(queue.pending_count_for_user(1), 2)
        self.assertEqual(queue.pending_count(), 2)

        release.set()
        await queue.wait_idle()
        await queue.close()

        self.assertFalse(rejected)
        self.assertEqual(started, ["first", "queued-1", "queued-2"])

    async def test_multi_user_flood_respects_global_limit(self):
        queue = UserRequestQueue(
            interval_seconds=0,
            max_concurrent=1,
            max_pending_per_user=2,
            max_pending_global=3,
            max_queue_wait_seconds=10,
        )
        release = asyncio.Event()
        started = []

        async def job(name):
            started.append(name)
            await release.wait()

        self.assertTrue(await queue.submit(1, lambda: job("u1-active")))
        await asyncio.sleep(0)  # let worker dequeue/start the active job
        self.assertTrue(await queue.submit(1, lambda: job("u1-pending")))
        self.assertTrue(await queue.submit(2, lambda: job("u2-pending")))
        self.assertTrue(await queue.submit(3, lambda: job("u3-pending")))

        accepted = await queue.submit(4, lambda: job("u4-rejected"))
        self.assertFalse(accepted)
        self.assertEqual(queue.pending_count(), 3)

        release.set()
        await queue.wait_idle()
        await queue.close()

        self.assertNotIn("u4-rejected", started)
        self.assertEqual(len(started), 4)

    async def test_stale_request_expires_without_running(self):
        queue = UserRequestQueue(
            interval_seconds=0,
            max_concurrent=1,
            max_pending_per_user=2,
            max_pending_global=10,
            max_queue_wait_seconds=0.05,
        )
        release = asyncio.Event()
        ran = []
        cancelled = asyncio.Event()

        async def blocker():
            ran.append("blocker")
            await release.wait()

        async def stale():
            ran.append("stale")

        self.assertTrue(await queue.submit(1, blocker))
        self.assertTrue(await queue.submit(1, stale, on_cancel=cancelled.set))

        await asyncio.sleep(0.08)
        release.set()
        await queue.wait_idle()
        await queue.close()

        self.assertEqual(ran, ["blocker"])
        self.assertTrue(cancelled.is_set())
        self.assertEqual(queue.pending_count(), 0)

    async def test_expired_request_cancellation_runs_once(self):
        queue = UserRequestQueue(
            interval_seconds=0,
            max_concurrent=1,
            max_pending_per_user=2,
            max_pending_global=10,
            max_queue_wait_seconds=0.05,
        )
        release = asyncio.Event()
        cancel_count = 0

        async def blocker():
            await release.wait()

        def on_cancel():
            nonlocal cancel_count
            cancel_count += 1

        await queue.submit(1, blocker)
        await queue.submit(1, lambda: None, on_cancel=on_cancel)
        await asyncio.sleep(0.08)
        release.set()
        await queue.wait_idle()
        await queue.close()

        self.assertEqual(cancel_count, 1)

    async def test_recovery_after_overload(self):
        queue = UserRequestQueue(
            interval_seconds=0,
            max_concurrent=1,
            max_pending_per_user=1,
            max_pending_global=1,
            max_queue_wait_seconds=10,
        )
        release = asyncio.Event()
        ran = []

        async def blocker():
            ran.append("blocker")
            await release.wait()

        async def later():
            ran.append("later")

        self.assertTrue(await queue.submit(1, blocker))
        await asyncio.sleep(0)  # let worker dequeue/start the blocker
        self.assertTrue(await queue.submit(2, blocker))
        self.assertFalse(await queue.submit(3, later))
        self.assertEqual(queue.pending_count(), 1)

        release.set()
        await queue.wait_idle()

        self.assertTrue(await queue.submit(3, later))
        await queue.wait_idle()
        await queue.close()

        self.assertEqual(ran, ["blocker", "blocker", "later"])

    async def test_shutdown_cleans_pending_without_running_callbacks(self):
        queue = UserRequestQueue(
            interval_seconds=0,
            max_concurrent=1,
            max_pending_per_user=3,
            max_pending_global=10,
            max_queue_wait_seconds=10,
        )
        release = asyncio.Event()
        started = []
        cancel_counts = {"a": 0, "b": 0}

        async def blocker():
            started.append("blocker")
            await release.wait()

        def cancel_a():
            cancel_counts["a"] += 1

        def cancel_b():
            cancel_counts["b"] += 1

        await queue.submit(1, blocker)
        await queue.submit(1, lambda: started.append("a"), on_cancel=cancel_a)
        await queue.submit(1, lambda: started.append("b"), on_cancel=cancel_b)

        while "blocker" not in started:
            await asyncio.sleep(0)
        await queue.close()

        self.assertEqual(started, ["blocker"])
        self.assertEqual(cancel_counts, {"a": 1, "b": 1})
        self.assertEqual(queue.pending_count(), 0)


class ApplicationConcurrencyTests(unittest.TestCase):
    def test_update_processor_uses_the_configured_concurrency(self):
        app = build_application("123456:placeholder")
        self.assertEqual(
            app.update_processor.max_concurrent_updates,
            MAX_CONCURRENT_UPDATES,
        )


class StartHandlerQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_uses_the_same_per_user_queue(self):
        submitted = []

        class FakeQueue:
            async def submit(self, user_id, callback, **kwargs):
                submitted.append((user_id, callback))
                return True

        update = SimpleNamespace(effective_user=SimpleNamespace(id=41))
        context = SimpleNamespace(
            application=SimpleNamespace(
                bot_data={"user_request_queue": FakeQueue()}
            )
        )
        with patch("handlers.start.is_addressed", new=AsyncMock(return_value=True)):
            await start(update, context)

        self.assertEqual(len(submitted), 1)
        self.assertEqual(submitted[0][0], 41)

    async def test_start_rejects_when_queue_is_saturated(self):
        class FakeQueue:
            async def submit(self, user_id, callback, **kwargs):
                return False

        message = SimpleNamespace(reply_text=AsyncMock())
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=41),
            message=message,
        )
        context = SimpleNamespace(
            application=SimpleNamespace(
                bot_data={"user_request_queue": FakeQueue()}
            )
        )
        with patch("handlers.start.is_addressed", new=AsyncMock(return_value=True)):
            await start(update, context)

        message.reply_text.assert_awaited_once()


class ChatHandlerQueueTests(unittest.IsolatedAsyncioTestCase):
    def conversation(self, seconds, kind="private"):
        queue = UserRequestQueue(interval_seconds=seconds)
        self.addAsyncCleanup(queue.close)
        message = SimpleNamespace(text="Hello", caption=None, chat_id=15, message_id=2,
                                  reply_to_message=None, message_thread_id=None, business_connection_id=None,
                                  reply_text=AsyncMock())
        update = SimpleNamespace(guest_message=None, effective_message=message, message=message,
                                 effective_user=SimpleNamespace(id=15, full_name="Sam"),
                                 effective_chat=SimpleNamespace(id=15, type=kind))
        context = SimpleNamespace(application=SimpleNamespace(bot_data={"user_request_queue": queue,
                                                                       "model_client": object()}),
                                  bot=SimpleNamespace(id=1, username="TardBot", do_api_request=AsyncMock(),
                                                      send_chat_action=AsyncMock()), chat_data={})
        return queue, update, context

    async def test_wait_refreshes_thinking_and_keeps_one_draft_through_fallback(self):
        queue, update, context = self.conversation(0.24)
        frames = []

        async def api(method, params):
            frames.append((params["draft_id"], params["rich_message"]["html"]))

        async def generate(*args, on_text_delta, on_text_reset, **kwargs):
            self.assertGreaterEqual(len(frames), 2)
            await on_text_delta("First try.")
            await on_text_reset()
            await on_text_delta("Complete fallback.")
            while not any("Complete fallback." in html for _, html in frames):
                await asyncio.sleep(0.01)
            return "Complete fallback."

        context.bot.do_api_request.side_effect = api
        with (patch.object(RichMessageDraft, "THINKING_DELAY_SECONDS", 0.005),
              patch.object(RichMessageDraft, "REFRESH_SECONDS", 0.055),
              patch("handlers.chat.generate_answer", side_effect=generate) as answer,
              patch("handlers.chat.send_answer", return_value=(3,)) as send):
            await queue.submit(15, AsyncMock())
            await queue.wait_idle()
            await chat(update, context)
            await asyncio.sleep(0.09)
            self.assertTrue(frames)
            self.assertTrue(all("tg-thinking" in html for _, html in frames))
            answer.assert_not_awaited()
            await asyncio.wait_for(queue.wait_idle(), 2)
        self.assertEqual(len({identifier for identifier, _ in frames}), 1)
        self.assertIn("Complete fallback.", frames[-1][1])
        send.assert_awaited_once()
        self.assertEqual(send.await_args.args[1], "Complete fallback.")
        self.assertFalse(context.application.bot_data["rich_drafts"])

    async def test_stop_during_wait_skips_only_that_turn(self):
        queue, update, context = self.conversation(0.25)
        frames = asyncio.Queue()
        context.bot.do_api_request.side_effect = lambda method, params: frames.put_nowait(params)
        with (patch("handlers.chat.generate_answer", return_value="Done.") as answer,
              patch("handlers.chat.send_answer", return_value=(4,)) as send):
            await queue.submit(15, AsyncMock())
            await queue.wait_idle()
            await chat(update, context)
            await chat(update, context)
            frame = await asyncio.wait_for(frames.get(), 1)
            stopped = {"chat": {"id": 15}, "draft_id": frame["draft_id"]}
            await stop_message_generation(SimpleNamespace(api_kwargs={"stopped_message_generation": stopped}), context)
            await asyncio.wait_for(queue.wait_idle(), 2)
        answer.assert_awaited_once()
        send.assert_awaited_once()
        self.assertFalse(context.application.bot_data["rich_drafts"])

    async def test_waiting_group_uses_typing_without_a_draft(self):
        queue, update, context = self.conversation(30, "supergroup")
        typing = asyncio.Event()
        context.bot.send_chat_action.side_effect = lambda **kwargs: typing.set()
        await queue.submit(15, AsyncMock())
        await queue.wait_idle()
        with patch("handlers.chat.is_addressed", return_value=True):
            await chat(update, context)
            await asyncio.wait_for(typing.wait(), 1)
        context.bot.do_api_request.assert_not_awaited()
        await queue.close()

    async def test_chat_rejects_when_queue_is_saturated(self):
        class FakeQueue:
            async def submit(self, user_id, callback, **kwargs):
                return False

        message = SimpleNamespace(reply_text=AsyncMock())
        update = SimpleNamespace(
            guest_message=None,
            effective_user=SimpleNamespace(id=41),
            effective_message=message,
        )
        context = SimpleNamespace(
            application=SimpleNamespace(
                bot_data={"user_request_queue": FakeQueue()}
            )
        )
        with patch("handlers.chat.is_addressed", new=AsyncMock(return_value=True)):
            await chat(update, context)

        message.reply_text.assert_awaited_once()


class GuestQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_overloaded_guest_does_not_run_generation_inline(self):
        events = []

        class FakeQueue:
            async def submit(self, user_id, callback, *, on_cancel=None):
                events.append("queued")
                return False

        async def answer(*args, **kwargs):
            events.append("answered")
            return SimpleNamespace(inline_message_id="inline-id")

        edit = SimpleNamespace(
            run=AsyncMock(),
            finish=AsyncMock(),
        )
        message = SimpleNamespace(
            guest_query_id="guest-query",
            text="hello",
            caption=None,
        )
        update = SimpleNamespace(
            update_id=1,
            guest_message=message,
            effective_user=SimpleNamespace(id=18),
        )
        context = SimpleNamespace(
            bot=SimpleNamespace(username="tardbot"),
            application=SimpleNamespace(bot_data={"user_request_queue": FakeQueue()}),
        )

        with (
            patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", True),
            patch("handlers.guest.answer_guest_query", side_effect=answer),
            patch("handlers.guest.GuestEditStream", return_value=edit),
            patch("handlers.guest._generate_guest", new=AsyncMock()) as generate,
        ):
            await guest_chat(update, context)

        self.assertEqual(events, ["answered", "queued"])
        edit.finish.assert_awaited_once()
        generate.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
