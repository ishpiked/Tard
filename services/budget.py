"""Lightweight rolling request budgets and conservative token guards."""

import math
import os
import time
from collections import OrderedDict, deque


def _int_env(name, default, minimum):
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return parsed


def _float_env(name, default, minimum):
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(f"{name} must be a number.") from error
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return parsed


USER_REQUEST_BUDGET = _int_env("USER_REQUEST_BUDGET", 12, 1)
CHAT_REQUEST_BUDGET = _int_env("CHAT_REQUEST_BUDGET", 30, 1)
GLOBAL_REQUEST_BUDGET = _int_env("GLOBAL_REQUEST_BUDGET", 120, 1)
REQUEST_BUDGET_WINDOW_SECONDS = _float_env("REQUEST_BUDGET_WINDOW_SECONDS", 60.0, 1.0)

MAX_INPUT_CHARS = _int_env("MAX_INPUT_CHARS", 32000, 256)
# Conservative approximation: ~4 chars/token plus fixed image overhead.
# Exact provider tokenization/billing is unavailable during streaming; this is a
# guard against oversized prompts, not billing-grade accounting.
ESTIMATED_CHARS_PER_TOKEN = 4
IMAGE_TOKEN_ESTIMATE = 1600
MAX_ESTIMATED_INPUT_TOKENS = _int_env("MAX_ESTIMATED_INPUT_TOKENS", 12000, 256)

BUDGET_EXCEEDED_MESSAGE = "I'm getting too many requests right now. Please try again in a minute."
INPUT_TOO_LARGE_MESSAGE = "That request is too large for me to process safely. Please shorten it and try again."


class InputBudgetExceeded(ValueError):
    """Raised when assembled model input exceeds configured safety limits."""


class RollingWindowBudget:
    def __init__(self, limit, window_seconds):
        if limit < 1:
            raise ValueError("limit must be at least 1.")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive.")
        self.limit = limit
        self.window_seconds = window_seconds
        self._events = OrderedDict()

    def _prune_key(self, key, now):
        events = self._events.get(key)
        if events is None:
            return None
        cutoff = now - self.window_seconds
        while events and events[0] <= cutoff:
            events.popleft()
        if not events:
            self._events.pop(key, None)
            return None
        return events

    def _prune_stale(self, now):
        # Bounded O(1) maintenance: drop a few empty/expired oldest keys.
        for _ in range(2):
            if not self._events:
                return
            key = next(iter(self._events))
            if self._prune_key(key, now) is not None:
                # Oldest key is still active; stop.
                return

    def check(self, key, now):
        """Return (allowed, events_deque_or_None) without mutating counts."""
        if key is None:
            return True, None
        events = self._prune_key(key, now)
        if events is not None and len(events) >= self.limit:
            return False, events
        return True, events

    def commit(self, key, now, events):
        """Record one accepted event. Call only after all checks pass."""
        if key is None:
            return
        if events is None:
            events = self._events.get(key)
        if events is None:
            events = deque()
            self._events[key] = events
        events.append(now)
        self._events.move_to_end(key)
        self._prune_stale(now)

    def allow(self, key, now=None):
        if key is None:
            return True
        if now is None:
            now = time.monotonic()
        allowed, events = self.check(key, now)
        if not allowed:
            return False
        self.commit(key, now, events)
        return True


class RequestBudgets:
    def __init__(
        self,
        *,
        user_limit=USER_REQUEST_BUDGET,
        chat_limit=CHAT_REQUEST_BUDGET,
        global_limit=GLOBAL_REQUEST_BUDGET,
        window_seconds=REQUEST_BUDGET_WINDOW_SECONDS,
    ):
        self.window_seconds = window_seconds
        self._user = RollingWindowBudget(user_limit, window_seconds)
        self._chat = RollingWindowBudget(chat_limit, window_seconds)
        self._global = RollingWindowBudget(global_limit, window_seconds)

    @property
    def limits(self):
        return {"user": self._user.limit, "chat": self._chat.limit, "global": self._global.limit}

    def set_limit(self, scope, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("Invalid request limit.")
        {"user": self._user, "chat": self._chat, "global": self._global}[scope].limit = limit

    def allow(self, *, user_id=None, chat_id=None, now=None):
        if now is None:
            now = time.monotonic()
        # Check-only pass first so rejected requests do not consume budget.
        # All checks are O(1) amortized (bounded deque pops / bounded stale pruning).
        ok_user, user_events = self._user.check(user_id, now)
        if not ok_user:
            return False
        ok_chat, chat_events = self._chat.check(chat_id, now)
        if not ok_chat:
            return False
        ok_global, global_events = self._global.check("__global__", now)
        if not ok_global:
            return False
        self._user.commit(user_id, now, user_events)
        self._chat.commit(chat_id, now, chat_events)
        self._global.commit("__global__", now, global_events)
        return True


def estimate_message_tokens(messages):
    """Conservative char-based estimate; not provider billing truth."""
    total_chars = 0
    images = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    total_chars += len(str(part.get("text") or ""))
                elif part.get("type") == "image_url":
                    images += 1
                elif part.get("type") == "video_url":
                    images += 4
                else:
                    total_chars += len(str(part))
        elif content is not None:
            total_chars += len(str(content))
        # small overhead for role/structure
        total_chars += 16
    return math.ceil(total_chars / ESTIMATED_CHARS_PER_TOKEN) + (images * IMAGE_TOKEN_ESTIMATE)


def _input_chars(messages):
    total_chars = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    total_chars += len(str(part.get("text") or ""))
                elif isinstance(part, dict) and part.get("type") in {"image_url", "video_url"}:
                    # image bytes are already capped at download time
                    total_chars += 0
                else:
                    total_chars += len(str(part))
        elif content is not None:
            total_chars += len(str(content))
    return total_chars


def remaining_input_chars(messages):
    """Space for extra text, accounting for images and message overhead."""
    tokens = MAX_ESTIMATED_INPUT_TOKENS - estimate_message_tokens(messages)
    return max(0, min(MAX_INPUT_CHARS - _input_chars(messages), tokens * ESTIMATED_CHARS_PER_TOKEN))


def check_input_budget(messages):
    if _input_chars(messages) > MAX_INPUT_CHARS:
        return False, "chars"
    if estimate_message_tokens(messages) > MAX_ESTIMATED_INPUT_TOKENS:
        return False, "tokens"
    return True, None


def input_too_large(text):
    if not text:
        return False
    return len(text) > MAX_INPUT_CHARS
