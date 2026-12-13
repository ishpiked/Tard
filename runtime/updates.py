import asyncio
import logging
from uuid import uuid4
from collections import defaultdict

from telegram.ext import BaseUpdateProcessor

from services.request import Request, received

logger = logging.getLogger(__name__)


class UpdateQueue(asyncio.Queue):
    """PTB creates a task for each dequeued update before applying its semaphore."""

    def __init__(self):
        super().__init__(maxsize=64)
        self.slots = asyncio.Semaphore(16)

    async def get(self):
        await self.slots.acquire()
        try:
            return await super().get()
        except BaseException:
            self.slots.release()
            raise

    def task_done(self):
        super().task_done()
        self.slots.release()


class OrderedUpdates(BaseUpdateProcessor):
    def __init__(self):
        super().__init__(16)
        self.locks = defaultdict(asyncio.Lock)
        self.pending = defaultdict(int)

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_process_update(self, update, coroutine):
        message = update.guest_message or update.effective_message
        key = (message.chat_id, message.message_thread_id) if message else None
        request = Request(uuid4().hex[:12])
        token = received.set(request)
        logger.info("Update received request_id=%s guest=%s topic=%s", request.id,
                    bool(update.guest_message), bool(message and message.message_thread_id))
        self.pending[key] += 1
        try:
            async with self.locks[key]:
                await coroutine
        finally:
            received.reset(token)
            self.pending[key] -= 1
            if not self.pending[key]:
                del self.pending[key], self.locks[key]
