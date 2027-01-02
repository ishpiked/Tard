"""Batch and deduplicate social events before they reach the model queue."""

import asyncio
import inspect
import logging
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field


logger = logging.getLogger(__name__)


def is_member(member):
    status = getattr(member, "status", None)
    if status == "restricted":
        return bool(getattr(member, "is_member", False))
    return status in {"member", "administrator", "creator"}


@dataclass
class _QueuedEvent:
    key: tuple
    kind: str
    payload: dict
    callback: object
    dedup_key: tuple | None = None


@dataclass
class _GroupState:
    pending: deque = field(default_factory=deque)
    worker: asyncio.Task | None = None


class GroupEventQueue:
    """Collect short join bursts and pace generated messages per group."""

    def __init__(
        self,
        request_queue,
        *,
        debounce_seconds=0.8,
        max_batch_size=12,
        duplicate_window_seconds=3.0,
        max_seen_events=8192,
        max_pending_per_scope=32,
    ):
        if debounce_seconds < 0:
            raise ValueError("debounce_seconds cannot be negative.")
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be at least one.")
        if max_pending_per_scope < 1:
            raise ValueError("max_pending_per_scope must be at least one.")
        self.request_queue = request_queue
        self.debounce_seconds = debounce_seconds
        self.max_batch_size = max_batch_size
        self.duplicate_window_seconds = duplicate_window_seconds
        self.max_seen_events = max_seen_events
        self.max_pending_per_scope = max_pending_per_scope
        self._groups = {}
        self._delayed = set()
        self._seen_events = OrderedDict()
        self._recent_joins = {}
        self._closed = False

    def defer(self, callback, *, delay_seconds):
        if self._closed:
            return False
        if delay_seconds < 0:
            raise ValueError("delay_seconds cannot be negative.")
        task = asyncio.create_task(self._run_delayed(callback, delay_seconds))
        self._delayed.add(task)
        return True

    async def _run_delayed(self, callback, delay_seconds):
        try:
            await asyncio.sleep(delay_seconds)
            result = callback()
            if inspect.isawaitable(result):
                await result
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error("Delayed group event failed (%s).", type(error).__name__)
        finally:
            self._delayed.discard(asyncio.current_task())

    async def submit(
        self,
        chat_id,
        event_key,
        kind,
        payload,
        callback,
        *,
        dedup_key=None,
        scope_id=None,
    ):
        if self._closed:
            return False

        now = time.monotonic()
        self._prune(now)
        stable_key = (chat_id, *event_key)
        if stable_key in self._seen_events:
            self._seen_events[stable_key] = now
            self._seen_events.move_to_end(stable_key)
            return False
        if dedup_key is not None:
            semantic_key = (chat_id, *dedup_key)
            last_seen = self._recent_joins.get(semantic_key)
            if (last_seen is not None
                    and now - last_seen < self.duplicate_window_seconds):
                return False
            self._recent_joins[semantic_key] = now
            while len(self._recent_joins) > self.max_seen_events:
                self._recent_joins.pop(next(iter(self._recent_joins)))

        self._seen_events[stable_key] = now
        while len(self._seen_events) > self.max_seen_events:
            self._seen_events.popitem(last=False)

        scope_key = (chat_id, scope_id or 0)
        state = self._groups.setdefault(scope_key, _GroupState())
        if len(state.pending) >= self.max_pending_per_scope:
            return False
        state.pending.append(_QueuedEvent(
            stable_key,
            kind,
            payload,
            callback,
            (chat_id, *dedup_key) if dedup_key is not None else None,
        ))
        if state.worker is None or state.worker.done():
            state.worker = asyncio.create_task(self._run_group(scope_key, state))
        return True

    def _prune(self, now):
        cutoff = now - 86400
        while self._seen_events:
            _, seen_at = next(iter(self._seen_events.items()))
            if seen_at > cutoff:
                break
            self._seen_events.popitem(last=False)
        for key, seen_at in tuple(self._recent_joins.items()):
            if now - seen_at >= self.duplicate_window_seconds:
                self._recent_joins.pop(key, None)

    async def _run_group(self, scope_key, state):
        try:
            while state.pending and not self._closed:
                await asyncio.sleep(self.debounce_seconds)
                if not state.pending:
                    continue

                kind = state.pending[0].kind
                batch = []
                while (state.pending and len(batch) < self.max_batch_size
                       and state.pending[0].kind == kind):
                    batch.append(state.pending.popleft())

                callback = batch[0].callback
                payloads = [event.payload for event in batch]

                async def deliver(callback=callback, payloads=payloads):
                    await callback(payloads)

                accepted = await self.request_queue.submit(
                    ("group-event", scope_key[0]),
                    deliver,
                    # Automatic greetings have their own group pacing.
                    interval_seconds=min(1.0, self.request_queue.interval_seconds),
                )
                if not accepted:
                    logger.warning("Group event skipped because the request queue was unavailable or saturated.")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.error("Group event queue failed (%s).", type(error).__name__)
        finally:
            if self._groups.get(scope_key) is state:
                if self._closed or not state.pending:
                    self._groups.pop(scope_key, None)
                elif state.worker is asyncio.current_task():
                    state.worker = asyncio.create_task(self._run_group(scope_key, state))

    async def wait_idle(self):
        while self._groups or self._delayed:
            workers = [state.worker for state in self._groups.values() if state.worker]
            workers.extend(self._delayed)
            if not workers:
                await asyncio.sleep(0)
                continue
            await asyncio.gather(*workers, return_exceptions=True)

    async def close(self):
        if self._closed:
            return
        self._closed = True
        workers = [state.worker for state in self._groups.values() if state.worker]
        workers.extend(self._delayed)
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        self._groups.clear()
        self._seen_events.clear()
        self._recent_joins.clear()
