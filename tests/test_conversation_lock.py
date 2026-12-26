import asyncio
import unittest
from types import SimpleNamespace

from services.conversation import conversation_lock


def make_update(chat_id, thread_id=None, user_id=1):
    return SimpleNamespace(
        effective_chat=SimpleNamespace(id=chat_id),
        effective_message=SimpleNamespace(message_thread_id=thread_id),
        effective_user=SimpleNamespace(id=user_id),
    )


def make_context():
    return SimpleNamespace(application=SimpleNamespace(bot_data={}))


class ConversationLockTests(unittest.IsolatedAsyncioTestCase):
    async def test_same_scope_is_serialized(self):
        context = make_context()
        order = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def first():
            async with conversation_lock(context, make_update(-100, 7, user_id=1)):
                order.append("first-in")
                entered.set()
                await release.wait()
                order.append("first-out")

        async def second():
            await entered.wait()
            async with conversation_lock(context, make_update(-100, 7, user_id=2)):
                order.append("second")

        t1 = asyncio.create_task(first())
        t2 = asyncio.create_task(second())
        await entered.wait()
        await asyncio.sleep(0)
        self.assertEqual(order, ["first-in"])
        release.set()
        await asyncio.gather(t1, t2)
        self.assertEqual(order, ["first-in", "first-out", "second"])

    async def test_independent_chats_do_not_contend(self):
        context = make_context()
        entered = asyncio.Event()
        release = asyncio.Event()
        second_entered = asyncio.Event()

        async def first():
            async with conversation_lock(context, make_update(-100, 1, user_id=1)):
                entered.set()
                await release.wait()

        async def second():
            await entered.wait()
            async with conversation_lock(context, make_update(-200, 1, user_id=1)):
                second_entered.set()

        t1 = asyncio.create_task(first())
        t2 = asyncio.create_task(second())
        await asyncio.wait_for(second_entered.wait(), timeout=0.2)
        release.set()
        await asyncio.gather(t1, t2)

    async def test_independent_topics_do_not_contend(self):
        context = make_context()
        entered = asyncio.Event()
        release = asyncio.Event()
        second_entered = asyncio.Event()

        async def first():
            async with conversation_lock(context, make_update(-100, 10, user_id=1)):
                entered.set()
                await release.wait()

        async def second():
            await entered.wait()
            async with conversation_lock(context, make_update(-100, 11, user_id=1)):
                second_entered.set()

        t1 = asyncio.create_task(first())
        t2 = asyncio.create_task(second())
        await asyncio.wait_for(second_entered.wait(), timeout=0.2)
        release.set()
        await asyncio.gather(t1, t2)

    async def test_cancellation_releases_lock_and_cleans_registry(self):
        context = make_context()
        entered = asyncio.Event()
        release = asyncio.Event()

        async def holder():
            async with conversation_lock(context, make_update(-100, 1)):
                entered.set()
                await release.wait()

        task = asyncio.create_task(holder())
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        locks = context.application.bot_data["conversation_locks"]
        self.assertEqual(locks, {})

        # lock is usable after cancellation
        async with conversation_lock(context, make_update(-100, 1)):
            pass

    async def test_exception_releases_lock_and_cleans_registry(self):
        context = make_context()

        with self.assertRaises(RuntimeError):
            async with conversation_lock(context, make_update(-100, 1)):
                raise RuntimeError("boom")

        locks = context.application.bot_data["conversation_locks"]
        self.assertEqual(locks, {})

    async def test_registry_reclaimed_after_completed_requests(self):
        context = make_context()
        update = make_update(-100, 1)

        async with conversation_lock(context, update):
            locks = context.application.bot_data["conversation_locks"]
            self.assertEqual(len(locks), 1)

        locks = context.application.bot_data["conversation_locks"]
        self.assertEqual(locks, {})

    async def test_waiting_task_prevents_eviction_and_still_runs(self):
        context = make_context()
        first_entered = asyncio.Event()
        release = asyncio.Event()
        second_ran = asyncio.Event()

        async def first():
            async with conversation_lock(context, make_update(-100, 1)):
                first_entered.set()
                await release.wait()

        async def second():
            await first_entered.wait()
            async with conversation_lock(context, make_update(-100, 1)):
                second_ran.set()

        t1 = asyncio.create_task(first())
        t2 = asyncio.create_task(second())
        await first_entered.wait()
        await asyncio.sleep(0)
        # while second is waiting, entry must still exist
        locks = context.application.bot_data["conversation_locks"]
        self.assertEqual(len(locks), 1)
        release.set()
        await asyncio.gather(t1, t2)
        self.assertTrue(second_ran.is_set())
        self.assertEqual(context.application.bot_data["conversation_locks"], {})


if __name__ == "__main__":
    unittest.main()