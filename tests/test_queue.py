import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from bot import MAX_CONCURRENT_UPDATES, build_application
from handlers.guest import guest_chat
from handlers.start import start
from services.queue import UserRequestQueue


class UserRequestQueueTests(unittest.IsolatedAsyncioTestCase):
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


if __name__ == "__main__":
    unittest.main()
