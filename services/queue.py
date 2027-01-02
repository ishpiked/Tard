"""Fair per-user request pacing with bounded cross-user concurrency."""

import asyncio
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

USER_REQUEST_INTERVAL_SECONDS = 30.0


@dataclass
class _Request:
    callback: object
    queued_at: float
    interval: float
    on_cancel: object = None
    on_wait: object = None


@dataclass
class _UserQueue:
    pending: deque = field(default_factory=deque)
    last_started: float | None = None
    worker: asyncio.Task | None = None


class UserRequestQueue:
    def __init__(
        self,
        interval_seconds=USER_REQUEST_INTERVAL_SECONDS,
        max_concurrent=16,
        max_pending_per_user=3,
        max_pending_global=128,
        max_queue_wait_seconds=None,
    ):
        if interval_seconds < 0:
            raise ValueError("interval_seconds cannot be negative.")
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least one.")
        if max_pending_per_user < 1:
            raise ValueError("max_pending_per_user must be at least one.")
        if max_pending_global < 1:
            raise ValueError("max_pending_global must be at least one.")
        if max_queue_wait_seconds is not None and max_queue_wait_seconds <= 0:
            raise ValueError("max_queue_wait_seconds must be positive.")
        self.interval_seconds = interval_seconds
        self.max_pending_per_user = max_pending_per_user
        self.max_pending_global = max_pending_global
        self.max_queue_wait_seconds = max_queue_wait_seconds
        self._active = asyncio.Semaphore(max_concurrent)
        self._users = {}
        self._last_started = OrderedDict()
        self._pending_count = 0
        self._closed = False

    def pending_count(self):
        return self._pending_count

    def pending_count_for_user(self, user_id):
        state = self._users.get(user_id)
        if state is None:
            return 0
        return len(state.pending)

    async def submit(self, user_id, callback, *, on_cancel=None, on_wait=None, interval_seconds=None):
        """Queue one request and return without occupying an update worker."""
        if self._closed:
            return False
        now = time.monotonic()
        self._prune_last_started(now)
        state = self._users.get(user_id)
        pending_for_user = len(state.pending) if state is not None else 0
        if pending_for_user >= self.max_pending_per_user:
            return False
        if self._pending_count >= self.max_pending_global:
            return False
        if state is None:
            state = _UserQueue(last_started=self._last_started.get(user_id))
            self._users[user_id] = state
        interval = self.interval_seconds if interval_seconds is None else interval_seconds
        state.pending.append(_Request(callback, now, interval, on_cancel, on_wait))
        self._pending_count += 1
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

    def _is_expired(self, request):
        return (self.max_queue_wait_seconds is not None
                and time.monotonic() - request.queued_at >= self.max_queue_wait_seconds)

    def _dequeue(self, state):
        request = state.pending.popleft()
        self._pending_count = max(0, self._pending_count - 1)
        return request

    def _discard(self, request):
        callback = request.callback
        on_cancel = request.on_cancel
        request.callback = None
        request.on_cancel = None
        request.on_wait = None
        return callback, on_cancel

    async def _run_on_cancel(self, request):
        _, on_cancel = self._discard(request)
        if on_cancel is None:
            return
        try:
            result = on_cancel()
            if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                await result
        except Exception as error:
            logger.warning(
                "Queued request cleanup failed (%s).",
                type(error).__name__,
            )

    async def _run_user(self, user_id, state):
        request = None
        try:
            while state.pending and not self._closed:
                # Count the head against the limits until it actually starts.
                # Only the head may display a draft, after the previous reply.
                request = state.pending[0]
                ready_at = state.last_started + request.interval if state.last_started is not None else 0
                if request.on_wait and (ready_at > time.monotonic() or self._active.locked()):
                    try:
                        request.on_wait()
                    except Exception as error:
                        logger.warning("Queue indicator unavailable (%s).", type(error).__name__)
                wake_at = ready_at
                if self.max_queue_wait_seconds is not None:
                    wake_at = min(wake_at, request.queued_at + self.max_queue_wait_seconds)
                while (delay := wake_at - time.monotonic()) > 0:
                    await asyncio.sleep(delay)
                if self._is_expired(request):
                    await self._run_on_cancel(self._dequeue(state))
                    request = None
                    continue

                async with self._active:
                    self._dequeue(state)
                    if self._is_expired(request):
                        await self._run_on_cancel(request)
                        request = None
                        continue
                    started = time.monotonic()
                    state.last_started = started
                    if self.interval_seconds > 0:
                        self._last_started[user_id] = started
                        self._last_started.move_to_end(user_id)
                    logger.info(
                        "Request queue start (wait_ms=%.1f, pending=%s).",
                        (started - request.queued_at) * 1000,
                        len(state.pending),
                    )
                    callback, _ = self._discard(request)
                    try:
                        if callback is not None:
                            await callback()
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:
                        logger.error(
                            "Queued request failed (%s).",
                            type(error).__name__,
                        )
                request = None
        finally:
            # close() takes ownership of all pending callbacks on shutdown.
            if request is not None and state.pending and state.pending[0] is request:
                await self._run_on_cancel(self._dequeue(state))
            if self._users.get(user_id) is state:
                if self._closed or not state.pending:
                    self._users.pop(user_id, None)
                elif state.worker is asyncio.current_task():
                    state.worker = asyncio.create_task(self._run_user(user_id, state))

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
        self._pending_count = 0
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await asyncio.gather(*(
            self._run_on_cancel(request)
            for request in pending
        ))
        self._users.clear()
        self._last_started.clear()
