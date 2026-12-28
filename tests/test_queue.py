import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bot import MAX_CONCURRENT_UPDATES, build_application
from handlers.chat import chat
from handlers.guest import guest_chat
from handlers.start import start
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
            await advance(0.25 if len(started) == 1 else 2)

        with (patch("services.queue.time", SimpleNamespace(monotonic=lambda: now)),
              patch("services.queue.asyncio.sleep", advance)):
            for _ in range(3):
                await queue.submit(11, job)
                await queue.wait_idle()
            await queue.close()
        self.assertEqual(started, [100, 101, 103])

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
