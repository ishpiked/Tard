"""Fair per-user request pacing with bounded cross-user concurrency."""

import asyncio
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class _Request:
    callback: object
    queued_at: float
    on_cancel: object = None
    started: bool = False


@dataclass
class _UserQueue:
    pending: deque = field(default_factory=deque)
    last_started: float | None = None
    worker: asyncio.Task | None = None


class UserRequestQueue:
    def __init__(self, interval_seconds=5.0, max_concurrent=16):
        if interval_seconds < 0:
            raise ValueError("interval_seconds cannot be negative.")
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least one.")
        self.interval_seconds = interval_seconds
        self._active = asyncio.Semaphore(max_concurrent)
        self._users = {}
        self._last_started = OrderedDict()
        self._closed = False

    async def submit(self, user_id, callback, *, on_cancel=None):
        """Queue one request and return without occupying an update worker."""
        if self._closed:
            return False
        now = time.monotonic()
        self._prune_last_started(now)
        state = self._users.get(user_id)
        if state is None:
            state = _UserQueue(last_started=self._last_started.get(user_id))
            self._users[user_id] = state
        state.pending.append(_Request(callback, now, on_cancel))
        if state.worker is None or state.worker.done():
            state.worker = asyncio.create_task(self._run_user(user_id, state))
        return True

    def _prune_last_started(self, now):
        if self.interval_seconds <= 0:
            self._last_started.clear()
            return
        cutoff = now - self.interval_seconds
        while self._last_started:
            user_id, started = next(iter(self._last_started.items()))
            if started > cutoff:
                break
            self._last_started.pop(user_id, None)

    async def _run_user(self, user_id, state):
        request = None
        try:
            while state.pending and not self._closed:
                request = state.pending.popleft()
                if state.last_started is not None:
                    delay = state.last_started + self.interval_seconds - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)

                async with self._active:
                    started = time.monotonic()
                    state.last_started = started
                    request.started = True
                    if self.interval_seconds > 0:
                        self._last_started[user_id] = started
                        self._last_started.move_to_end(user_id)
                    logger.info(
                        "Request queue start (wait_ms=%.1f, pending=%s).",
                        (started - request.queued_at) * 1000,
                        len(state.pending),
                    )
                    try:
                        await request.callback()
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        logger.error(
                            "Queued request failed (%s).",
                            type(error).__name__,
                        )
                request = None
        finally:
            if request is not None and not request.started:
                await self._run_on_cancel(request)
            if self._users.get(user_id) is state:
                if self._closed or not state.pending:
                    self._users.pop(user_id, None)
                elif state.worker is asyncio.current_task():
                    state.worker = asyncio.create_task(self._run_user(user_id, state))

    async def _run_on_cancel(self, request):
        if request.on_cancel is None:
            return
        try:
            result = request.on_cancel()
            if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                await result
        except Exception as error:
            logger.warning(
                "Queued request cleanup failed (%s).",
                type(error).__name__,
            )

    async def wait_idle(self):
        while self._users:
            workers = [state.worker for state in self._users.values() if state.worker]
            if not workers:
                await asyncio.sleep(0)
                continue
            await asyncio.gather(*workers, return_exceptions=True)

    async def close(self):
        if self._closed:
            return
        self._closed = True
        workers = [state.worker for state in self._users.values() if state.worker]
        pending = [request for state in self._users.values() for request in state.pending]
        for state in self._users.values():
            state.pending.clear()
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await asyncio.gather(*(
            self._run_on_cancel(request)
            for request in pending
        ))
        self._users.clear()
        self._last_started.clear()
