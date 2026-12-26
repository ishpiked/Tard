"""Bounded process-local deduplication for Telegram update side effects."""

import time
from collections import OrderedDict


class UpdateDedupe:
    def __init__(self, *, ttl_seconds=300.0, max_entries=4096):
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive.")
        if max_entries < 1:
            raise ValueError("max_entries must be at least one.")
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._entries = OrderedDict()

    def _prune(self, now):
        while self._entries:
            key, entry = next(iter(self._entries.items()))
            if not entry["done"]:
                # In-progress entries are kept; only prune completed/expired ones.
                # If the head is in-progress but stale beyond TTL, drop it to
                # bound memory (it is treated as abandoned).
                if now - entry["seen_at"] <= self.ttl_seconds:
                    break
                self._entries.popitem(last=False)
                continue
            if now - entry["seen_at"] <= self.ttl_seconds:
                break
            self._entries.popitem(last=False)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def claim(self, key, *, now=None):
        if key is None:
            return _NoopClaim()
        if now is None:
            now = time.monotonic()
        self._prune(now)
        entry = self._entries.get(key)
        if entry is not None:
            if (now - entry["seen_at"]) <= self.ttl_seconds:
                # Duplicate while in progress or already completed.
                self._entries.move_to_end(key)
                return None
            # Expired stale entry; allow reclaim.
            self._entries.pop(key, None)
        entry = {"seen_at": now, "done": False}
        self._entries[key] = entry
        self._entries.move_to_end(key)
        self._prune(now)
        return _Claim(self, key, entry)

    def _commit(self, key, entry):
        current = self._entries.get(key)
        if current is entry:
            entry["done"] = True
            self._entries.move_to_end(key)

    def _release(self, key, entry):
        current = self._entries.get(key)
        if current is entry and not entry["done"]:
            self._entries.pop(key, None)

    def size(self):
        return len(self._entries)


class _Claim:
    def __init__(self, dedupe, key, entry):
        self._dedupe = dedupe
        self._key = key
        self._entry = entry
        self.completed = False

    def commit(self):
        if self.completed:
            return
        self.completed = True
        self._dedupe._commit(self._key, self._entry)

    def release(self):
        if self.completed:
            return
        self.completed = True
        self._dedupe._release(self._key, self._entry)


class _NoopClaim:
    completed = False

    def commit(self):
        self.completed = True

    def release(self):
        self.completed = True


class claim_scope:
    """Commit on normal exit, release on exception/cancellation."""

    def __init__(self, claim):
        self.claim = claim

    def __enter__(self):
        return self.claim

    def __exit__(self, exc_type, exc, tb):
        if self.claim is None:
            return False
        if exc_type is None:
            self.claim.commit()
        else:
            self.claim.release()
        return False

    async def __aenter__(self):
        return self.claim

    async def __aexit__(self, exc_type, exc, tb):
        if self.claim is None:
            return False
        if exc_type is None:
            self.claim.commit()
        else:
            self.claim.release()
        return False