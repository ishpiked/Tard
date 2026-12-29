import asyncio
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import av
import httpx
import openai
from openai import AsyncOpenAI

from config.settings import (
    ENABLE_THINKING,
    GROQ_API_BASE_URL,
    MAX_TOKENS,
    MODEL_COOLDOWN_SECONDS,
    MODEL,
    MUNITO_API_BASE_URL,
    MUNITO_IMAGE_MODELS,
    MUNITO_MODELS,
    MUNITO_TOOL_MODELS,
    NVIDIA_API_BASE_URL,
    NVIDIA_MODEL,
    NVIDIA_RESERVE_SECONDS,
    OPENROUTER_API_BASE_URL,
    OPENROUTER_VIDEO_MODELS,
    NEMOTRON_MODEL,
    REQUEST_DEADLINE_SECONDS,
    STEP5_MODEL,
    SYSTEM_PROMPT,
    VOICE_PROMPT,
    TEMPERATURE,
    TOP_P,
    VIDEO_MODEL,
    VISION_MODELS,
    MAX_PROVIDER_ATTEMPTS_PER_REQUEST,
    MAX_OUTPUT_TOKENS_PER_REQUEST,
)
from services.budget import InputBudgetExceeded, check_input_budget
from services.images import ImageUnavailable
from services.footage import public_part, sampled_messages
from services.profile import PROFILE_PHOTO_TOOL
from services.search import has_leaked_search_tool_call, strip_leaked_tool_calls

logger = logging.getLogger(__name__)
_MODEL_COOLDOWN_UNTIL = {}
_IMAGE_REJECTIONS = {400, 413, 415, 422}


# Check verbatim prompt echoes before forwarding any matching span to Telegram.
_ECHO_SIZE = 48
_PROMPT_LOWER = (SYSTEM_PROMPT + "\n" + VOICE_PROMPT).lower()
_PROMPT_SPANS = frozenset(
    _PROMPT_LOWER[i:i + _ECHO_SIZE]
    for i in range(len(_PROMPT_LOWER) - _ECHO_SIZE + 1)
)

BUDGET_LIMIT_MESSAGE = "I ran out of room to finish that answer. Which part should I tackle first?"


_TOOL_TAGS = (
    "<tg-search", "</tg-search", "&lt;tg-search", "&lt;/tg-search",
    "<tool_call", "<function_call", "<tool_use", "<function=",
    "<|tool_call", "<think>", "<thinking>", "<analysis>", "<reasoning>",
    "&lt;think&gt;", "&lt;thinking&gt;", "&lt;analysis&gt;", "&lt;reasoning&gt;", "<|channel|>analysis",
)
_TOOL_SHARD_PREFIXES = _TOOL_TAGS + ("search_web", "retrieve_group_memory", "get_profile_photo")
_INTERNAL = (
    "current speaker identity for context only:", "possible conversational intent:",
    "current date and time at the bot host", "stable participant reference ",
    "reply author participant_ref:", "addressed_to_participant_ref", "participant_ref=",
    "search evidence follows.", "presentation intent (", "research coverage: {",
    "telegram rich (private chat,", "telegram rich (group chat,", "telegram rich (guest chat,",
    "web result layout:",
    "my system prompt says", "my system instructions say", "my system prompt tells me",
    "according to my system prompt", "according to my system instructions",
    "developer instructions:", "system prompt:", "system message:", "<|im_start|>system",
)
_INTERNAL_PREFIXES = frozenset(marker[:i] for marker in _INTERNAL for i in range(1, len(marker)))


def _safe_tool_prefix(text):
    """Hold back any suffix or span that starts a pseudo tool-call shard during streaming."""
    if not text:
        return 0
    lowered = text.lower()
    # If a tool-call opening tag or bare tool name already started, stop streaming from there.
    first_tag = min((lowered.index(tag) for tag in _TOOL_TAGS if tag in lowered), default=len(text))
    if first_tag < len(text):
        return first_tag
    for line_start in (0, lowered.rfind("\n") + 1):
        line = lowered[line_start:].lstrip()
        for name in ("search_web", "retrieve_group_memory", "get_profile_photo"):
            if line.startswith(name):
                return line_start
    # Hold back a trailing partial prefix matching any tool shard marker.
    max_hold = max(len(p) for p in _TOOL_SHARD_PREFIXES)
    tail = lowered[-max_hold:]
    for size in range(min(len(tail), max_hold - 1), 0, -1):
        suffix = tail[-size:]
        if any(p.startswith(suffix) for p in _TOOL_SHARD_PREFIXES):
            return len(text) - size
    return len(text)


def _safe_prefix(text):
    # Only hold a suffix that could still become a verbatim match.
    tail = text[-(_ECHO_SIZE - 1):].lower()
    low, high = 0, len(tail)
    while low < high:
        size = (low + high + 1) // 2
        if tail[-size:] in _PROMPT_LOWER:
            low = size
        else:
            high = size - 1
    for size in range(len(tail), low, -1):
        if tail[-size:] in _INTERNAL_PREFIXES:
            low = size
            break
    return max(0, len(text) - low)


def _echoes_prompt(text):
    lowered = text.lower()
    return (any(marker in lowered for marker in _INTERNAL)
            or any(lowered[i:i + _ECHO_SIZE] in _PROMPT_SPANS
                   for i in range(len(lowered) - _ECHO_SIZE + 1)))


class EmptyStreamError(Exception):
    pass


class GenerationBudgetExceeded(Exception):
    """Raised when per-request provider/output budget is exhausted."""


class GenerationBudget:
    """Request-local cap for provider attempts and aggregate output tokens.

    Output accounting is conservative: we estimate from streamed chars during the
    request and reconcile with provider usage metadata when available. Provider
    billing may still differ; this is a safety guard, not billing truth.
    """

    def __init__(self, max_attempts=None, max_output_tokens=None):
        if max_attempts is None:
            max_attempts = MAX_PROVIDER_ATTEMPTS_PER_REQUEST
        if max_output_tokens is None:
            max_output_tokens = MAX_OUTPUT_TOKENS_PER_REQUEST
        self.max_attempts = max(1, int(max_attempts))
        self.max_output_tokens = max(1, int(max_output_tokens))
        self.attempts_used = 0
        self.output_tokens_used = 0

    def remaining_output_tokens(self):
        return max(0, self.max_output_tokens - self.output_tokens_used)

    def can_attempt(self):
        return self.attempts_used < self.max_attempts and self.remaining_output_tokens() > 0

    def begin_attempt(self):
        if not self.can_attempt():
            raise GenerationBudgetExceeded("Generation budget exhausted.")
        self.attempts_used += 1

    def reserve_max_tokens(self, requested):
        return min(max(1, int(requested)), self.remaining_output_tokens() or 1)

    def charge_output_text(self, text):
        if not text:
            return 0
        tokens = max(1, math.ceil(len(text) / 4))
        self.output_tokens_used += tokens
        return tokens

    def charge_output_tokens(self, tokens):
        tokens = max(0, int(tokens))
        self.output_tokens_used += tokens
        return tokens

    def would_exceed_output(self, additional_tokens):
        return (self.output_tokens_used + max(0, int(additional_tokens))) > self.max_output_tokens


class _StreamOutputTracker:
    def __init__(self, budget):
        self.budget = budget
        self.estimated_tokens = 0
        self.reported_completion_tokens = None

    def _estimate_text(self, text):
        if not text:
            return 0
        return max(1, math.ceil(len(text) / 4))

    def note_text(self, text):
        tokens = self._estimate_text(text)
        if tokens <= 0:
            return
        if self.budget.would_exceed_output(self.estimated_tokens + tokens):
            raise GenerationBudgetExceeded("Aggregate output budget exceeded.")
        self.estimated_tokens += tokens

    def note_usage(self, usage):
        if usage is None:
            return
        value = getattr(usage, "completion_tokens", None)
        if value is None and isinstance(usage, dict):
            value = usage.get("completion_tokens")
        if value is None:
            return
        try:
            value = int(value)
        except (TypeError, ValueError):
            return
        if value >= 0:
            self.reported_completion_tokens = value

    def finalize(self):
        final_tokens = self.estimated_tokens
        if self.reported_completion_tokens is not None:
            final_tokens = max(final_tokens, self.reported_completion_tokens)
        self.budget.charge_output_tokens(final_tokens)
        return final_tokens


class ModelClients:
    def __init__(self, munito=None, nvidia=None, groq=None, *, backups=None, openrouter=None):
        self.munito = munito
        self.nvidia = nvidia
        self.groq = groq
        self.openrouter = openrouter
        self._catalog_lock = asyncio.Lock()
        self._video_catalog = ()
        self._catalog_until = 0
        self.backups = backups or {}
        self.cooldowns = {}
        self.usage = None

    async def native_video_models(self):
        if self.openrouter is None:
            return ()
        async with self._catalog_lock:
            if self._catalog_until > time.monotonic():
                return self._video_catalog
            self._video_catalog = ()
            try:
                response = await asyncio.wait_for(
                    self.openrouter.get("/models", cast_to=httpx.Response), 4,
                )
                models = {entry["id"]: entry for entry in response.json()["data"]
                          if isinstance(entry, dict) and isinstance(entry.get("id"), str)}
                self._video_catalog = tuple(
                    name for name in OPENROUTER_VIDEO_MODELS
                    if name in models and isinstance(models[name].get("architecture"), dict)
                    and isinstance(models[name]["architecture"].get("input_modalities"), list)
                    and {"text", "video"}.issubset(models[name]["architecture"]["input_modalities"])
                    and isinstance(models[name].get("context_length"), int)
                    and models[name]["context_length"] >= 32768
                )
            except (openai.APIError, asyncio.TimeoutError, KeyError, ValueError, TypeError):
                logger.warning("OpenRouter video capability check unavailable.")
            self._catalog_until = time.monotonic() + (900 if self._video_catalog else 45)
            return self._video_catalog

    async def request(self, provider, model, operation, timeout, reset=None):
        primary = getattr(self, provider)
        if primary is None:
            raise ValueError("Provider unavailable.")
        slots = [primary]
        if provider in self.backups:
            slots.append(self.backups[provider])
        # Keep model-specific limits separate from credential-wide failures.
        now = time.monotonic()
        deadline = now + timeout
        ready = [
            (index, slot) for index, slot in enumerate(slots)
            if self.cooldowns.get((provider, index, None), 0) <= now
            and self.cooldowns.get((provider, index, model), 0) <= now
        ]
        if not ready:
            raise ProviderUnavailable("All credentials cooling down.")
        for position, (index, slot) in enumerate(ready):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError()
            try:
                return await asyncio.wait_for(
                    operation(slot), timeout=remaining / (len(ready) - position),
                )
            except (openai.APIError, asyncio.TimeoutError) as error:
                status = getattr(error, "status_code", None)
                if status in (401, 402, 403, 429):
                    scope = model if status == 429 else None
                    delay = min(_retry_after(error) or MODEL_COOLDOWN_SECONDS, 86400)
                    self.cooldowns[provider, index, scope] = time.monotonic() + delay
                elif not (isinstance(error, (openai.APIConnectionError, asyncio.TimeoutError))
                          or status in (408, 409, 425) or (status or 0) >= 500):
                    raise
                if position + 1 >= len(ready):
                    raise
                if reset is not None:
                    await reset()
                logger.info("Trying alternate credential (provider=%s, status=%s).", provider, status)

    @property
    def base_url(self):
        return self.munito.base_url if self.munito else self.nvidia.base_url

    @property
    def api_key(self):
        return self.munito.api_key if self.munito else self.nvidia.api_key

    @property
    def max_retries(self):
        return self.munito.max_retries if self.munito else self.nvidia.max_retries

    async def close(self):
        clients = [self.munito, self.nvidia, self.groq, self.openrouter, *self.backups.values()]
        await asyncio.gather(*[
            client.close()
            for client in clients
            if client is not None
        ])


class ProviderUnavailable(Exception):
    pass


def _create_provider_client(base_url, api_key):
    http_client = httpx.AsyncClient(
        limits=httpx.Limits(keepalive_expiry=60),
    )
    return AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=httpx.Timeout(120, connect=10),
        max_retries=0,
        http_client=http_client,
    )


def create_client():
    primary, backups = {}, {}
    if not any(os.environ.get(f"{name}_API_KEY{suffix}", "").strip()
               for name in ("MUNITO", "NVIDIA") for suffix in ("", "_2")):
        raise ValueError("Required environment variable MUNITO_API_KEY is not set.")
    for name, url in (("munito", MUNITO_API_BASE_URL), ("nvidia", NVIDIA_API_BASE_URL),
                      ("groq", GROQ_API_BASE_URL)):
        keys = [os.environ.get(f"{name.upper()}_API_KEY{suffix}", "").strip()
                for suffix in ("", "_2")]
        for key in dict.fromkeys(filter(None, keys)):
            pool = backups if name in primary else primary
            pool[name] = _create_provider_client(url, key)
    router_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if router_key:
        primary["openrouter"] = _create_provider_client(OPENROUTER_API_BASE_URL, router_key)
    return ModelClients(**primary, backups=backups)


def _request_settings(model, provider, *, max_tokens=None):
    settings = {
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS if max_tokens is None else max_tokens,
    }
    if provider != "nvidia":
        return settings
    extra_body = {}
    if model == STEP5_MODEL:
        extra_body["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        extra_body["chat_template_kwargs"] = {
            "enable_thinking": ENABLE_THINKING,
        }
    settings["extra_body"] = extra_body
    return settings


def _complete_tool_call(call):
    function = call["function"]
    if not call["id"].strip() or not function["name"].strip():
        return False
    try:
        return isinstance(json.loads(function["arguments"]), dict)
    except (ValueError, RecursionError):
        return False


async def _stream_completion(
    messages,
    client,
    model,
    provider,
    tools=None,
    on_text_delta=None,
    budget=None,
    usage=None,
    mode="chat",
    on_text_reset=None,
):
    if budget is None:
        budget = GenerationBudget()
    last_error = None
    for attempt in range(2):
        if not budget.can_attempt():
            break
        try:
            result = await _stream_once(
                messages,
                client,
                model,
                provider,
                tools,
                on_text_delta,
                budget,
                usage,
                mode,
            )
        except EmptyStreamError as error:
            last_error = error
            continue
        answer, tool_calls, _ = result
        if tool_calls and not all(_complete_tool_call(call) for call in tool_calls):
            # No tool has run yet. Discard any draft before requesting a complete turn.
            if answer and on_text_reset is not None:
                await on_text_reset()
            last_error = EmptyStreamError("Incomplete tool response.")
            continue
        # A lookup already ran. Retry synthesis only, under the same time and token budgets.
        if (attempt == 0 and not tool_calls and budget.can_attempt()
                and not any(t["function"]["name"] == "search_web" for t in tools or ())
                and has_leaked_search_tool_call(answer) and not strip_leaked_tool_calls(answer)
                and any("Search evidence follows." in str(m.get("content", ""))
                        for m in messages[-2:] if m.get("role") in {"user", "tool"})):
            messages = [*messages, {
                "role": "user",
                "content": "Use the search evidence already supplied to answer the original question directly. "
                           "Do not request another lookup or output tool markup.",
            }]
            if check_input_budget(messages)[0]:
                tools = None
                continue
        # Preserve pseudo search tags for the screened recovery path. Hidden
        # reasoning alone is an empty response, even if the raw stream was long.
        if tool_calls or strip_leaked_tool_calls(answer) or has_leaked_search_tool_call(answer):
            return result
        last_error = EmptyStreamError("Chat API stream completed without content.")
    if isinstance(last_error, Exception):
        raise last_error
    raise GenerationBudgetExceeded("Generation budget exhausted.")


async def _stream_once(
    messages,
    client,
    model,
    provider,
    tools=None,
    on_text_delta=None,
    budget=None,
    usage=None,
    mode="chat",
):
    if budget is None:
        budget = GenerationBudget()
    budget.begin_attempt()
    max_tokens = budget.reserve_max_tokens(MAX_TOKENS)

    request = {
        "model": model,
        "messages": messages,
        **_request_settings(model, provider, max_tokens=max_tokens),
        "stream": True,
    }
    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"
        if provider == "nvidia" and model == NEMOTRON_MODEL:
            request.setdefault("extra_body", {}).setdefault(
                "chat_template_kwargs", {}
            )["force_nonempty_content"] = True

    started_at = time.perf_counter()
    first_visible_text_at = None
    answer_parts = []
    tool_calls = {}
    reasoning_events = 0
    finish_reasons = set()

    # Chat and Guest Mode append per-request presentation guidance.
    guard = any(
        m.get("role") == "system" and isinstance(m.get("content"), str)
        and m["content"].startswith((SYSTEM_PROMPT, VOICE_PROMPT))
        for m in messages
    )
    pending = ""
    output = _StreamOutputTracker(budget)
    stream = None
    reported = None
    try:
        if usage:
            request["stream_options"] = {"include_usage": True}
        try:
            stream = await client.chat.completions.create(**request)
        except openai.APIStatusError as error:
            if "stream_options" not in request or error.status_code not in (400, 422):
                raise
            del request["stream_options"]
            stream = await client.chat.completions.create(**request)
        async for chunk in stream:
            reported = getattr(chunk, "usage", None) or reported
            output.note_usage(getattr(chunk, "usage", None))
            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason:
                finish_reasons.add(finish_reason)

            delta = choice.delta
            reasoning = getattr(delta, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                reasoning_events += 1
                output.note_text(reasoning)

            content = getattr(delta, "content", None)
            streamed_calls = getattr(delta, "tool_calls", None)
            if isinstance(content, str) and content:
                output.note_text(content)
                if first_visible_text_at is None:
                    first_visible_text_at = time.perf_counter()
                answer_parts.append(content)
                pending += content
                if guard and _echoes_prompt(pending):
                    return "I keep my internal instructions private.", [], first_visible_text_at
                ready = _safe_tool_prefix(pending)
                if guard:
                    ready = min(ready, _safe_prefix(pending))
                if on_text_delta is not None and ready:
                    await on_text_delta(pending[:ready])
                pending = pending[ready:]

            if not streamed_calls:
                continue
            for streamed_call in streamed_calls:
                reported = getattr(streamed_call, "usage", None) or reported
                output.note_usage(getattr(streamed_call, "usage", None))
                index = getattr(streamed_call, "index", None)
                if not isinstance(index, int):
                    continue
                call = tool_calls.setdefault(
                    index,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                call_id = getattr(streamed_call, "id", None)
                if isinstance(call_id, str):
                    call["id"] += call_id
                    output.note_text(call_id)
                function = getattr(streamed_call, "function", None)
                if function is None:
                    continue
                for field in ("name", "arguments"):
                    value = getattr(function, field, None)
                    if isinstance(value, str) and value:
                        call["function"][field] += value
                        output.note_text(value)
    finally:
        if usage and stream is not None:
            usage.api(provider, model, mode, reported)
        output.finalize()
        if stream is not None and hasattr(stream, "close"):
            try:
                await stream.close()
            except Exception:
                pass

    finished_at = time.perf_counter()
    if first_visible_text_at is not None:
        first_visible_text_ms = (first_visible_text_at - started_at) * 1000
        logger.info(
            "Model first answer text "
            "(provider=%s, model=%s, duration_ms=%.1f).",
            provider,
            model,
            first_visible_text_ms,
        )
    else:
        first_visible_text_ms = None
    logger.info(
        "Model completion "
        "(provider=%s, model=%s, duration_ms=%.1f, "
        "finish_reasons=%s, reasoning_events=%s).",
        provider,
        model,
        (finished_at - started_at) * 1000,
        ",".join(sorted(finish_reasons)) or "none",
        reasoning_events,
    )

    if pending and on_text_delta is not None:
        cleaned_tail = strip_leaked_tool_calls(pending)
        if cleaned_tail:
            await on_text_delta(cleaned_tail)
    answer = "".join(answer_parts)
    return (
        answer,
        [tool_calls[index] for index in sorted(tool_calls)],
        first_visible_text_at,
    )


def _retry_after(error):
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return 0.0
    value = headers.get("retry-after")
    if value is None:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(
                0.0,
                (retry_at - datetime.now(timezone.utc)).total_seconds(),
            )
        except (TypeError, ValueError, OverflowError):
            return 0.0


def _error_kind(error, capability=None):
    if isinstance(error, GenerationBudgetExceeded):
        return "budget", 0.0
    if isinstance(error, EmptyStreamError):
        return "model", 0.0
    if isinstance(error, openai.APIStatusError):
        status = error.status_code
        if capability in {"image", "frames"} and status in _IMAGE_REJECTIONS:
            return "model", 0.0
        if status in {401, 403, 400, 422}:
            return "surface", 0.0
        if status == 429:
            return "cap", _retry_after(error)
        if status in {404, 408, 409, 424, 425, 529, 503}:
            return "model", 0.0
        if status >= 500:
            return "provider", 0.0
        return "surface", 0.0
    if isinstance(error, (
        ProviderUnavailable,
        openai.APIConnectionError,
        openai.APITimeoutError,
        asyncio.TimeoutError,
    )):
        return "provider", 0.0
    return "surface", 0.0


def _deduplicate(models):
    return list(dict.fromkeys(models))


def _legacy_attempt(client):
    provider = "nvidia" if MODEL in {
        STEP5_MODEL,
        NEMOTRON_MODEL,
    } else "munito"
    return [(provider, MODEL, client)]


def _attempts(client, capability=None):
    if not isinstance(client, ModelClients):
        return _legacy_attempt(client)

    if capability == "video":
        return [("munito", VIDEO_MODEL, client.munito)] if client.munito else []
    if capability == "frames":
        munito_models = [name for name in MUNITO_IMAGE_MODELS if name in VISION_MODELS]
    elif capability == "tool":
        munito_models = MUNITO_TOOL_MODELS
    elif capability == "image":
        munito_models = MUNITO_IMAGE_MODELS
    else:
        munito_models = MUNITO_MODELS

    now = time.perf_counter()
    attempts = [
        ("munito", model, client.munito)
        for model in _deduplicate(munito_models)
        if client.munito is not None
        and _MODEL_COOLDOWN_UNTIL.get(
            ("munito", model),
            0.0,
        ) <= now
    ]
    if client.nvidia is not None and capability != "frames":
        attempts.append(("nvidia", NVIDIA_MODEL, client.nvidia))
    return attempts


async def _run_attempts(
    messages,
    client,
    capability,
    tools,
    on_text_delta,
    on_text_reset,
    pipeline_started,
    budget=None,
):
    if budget is None:
        budget = GenerationBudget()
    attempts = _attempts(client, capability)
    if not attempts:
        if capability == "frames":
            raise ImageUnavailable("There is no compatible video or image model available right now.")
        raise ValueError("No inference provider is configured.")

    overall_deadline = (
        pipeline_started + REQUEST_DEADLINE_SECONDS
    )
    munito_deadline = (
        overall_deadline - NVIDIA_RESERVE_SECONDS
    )
    last_error = None
    fallback_reason = "primary"
    munito_provider_wide = False
    munito_budget_exhausted = False
    attempted_nvidia = False

    for index, (provider, model, provider_client) in enumerate(attempts):
        if not budget.can_attempt():
            last_error = GenerationBudgetExceeded("Generation budget exhausted.")
            break
        if provider == "nvidia":
            attempted_nvidia = True
            deadline = overall_deadline
        else:
            if munito_provider_wide or munito_budget_exhausted:
                continue
            if (index > 0 and isinstance(client, ModelClients) and client.nvidia is not None
                    and capability not in {"video", "frames"} and budget.attempts_used >= budget.max_attempts - 1):
                # Keep at least one attempt for NVIDIA after repeated caps.
                continue
            deadline = overall_deadline if capability == "frames" else munito_deadline

        now = time.perf_counter()
        remaining = deadline - now
        if remaining <= 0:
            if provider == "nvidia":
                break
            fallback_reason = "Munito attempt budget exhausted"
            munito_budget_exhausted = True
            continue

        try:
            async def complete(slot):
                mode = capability or "chat"
                if mode in {"chat", "tool"} and any(
                    isinstance(m.get("content"), str) and "Search evidence follows." in m["content"]
                    for m in messages[-2:]
                ):
                    mode = "research"
                return await _stream_completion(
                    messages,
                    slot,
                    model,
                    provider,
                    tools,
                    on_text_delta,
                    budget,
                    usage=client.usage if isinstance(client, ModelClients) else None,
                    mode=mode,
                    on_text_reset=on_text_reset,
                )

            if isinstance(client, ModelClients):
                result = await client.request(provider, model, complete, remaining, on_text_reset)
            else:
                result = await asyncio.wait_for(complete(provider_client), timeout=remaining)
        except Exception as error:
            last_error = error
            kind, retry_after = _error_kind(error, capability)
            if (getattr(error, "status_code", None) in (401, 402, 403)
                    and provider == "munito" and getattr(client, "nvidia", None) is not None):
                kind = "provider"
            if kind == "surface":
                raise
            if kind == "budget":
                break

            next_attempt = index + 1 < len(attempts)
            if (
                capability in {"image", "frames"}
                and isinstance(error, openai.APIStatusError)
                and error.status_code in _IMAGE_REJECTIONS
            ):
                if not next_attempt:
                    raise ImageUnavailable(
                        "The vision service couldn't process that picture. Try sending a smaller JPEG or PNG."
                    ) from None
                logger.warning(
                    "Image model rejected the image request "
                    "(provider=%s, model=%s, status=%s); trying fallback.",
                    provider,
                    model,
                    error.status_code,
                )

            if provider == "nvidia":
                if not budget.can_attempt():
                    last_error = GenerationBudgetExceeded("Generation budget exhausted.")
                    break
                raise

            if kind == "provider":
                munito_provider_wide = True
                fallback_reason = "Munito provider unavailable"
            elif kind == "cap":
                fallback_reason = "Munito model capped"
                cooldown = min(retry_after or MODEL_COOLDOWN_SECONDS, 86400)
                _MODEL_COOLDOWN_UNTIL[
                    ("munito", model)
                ] = time.perf_counter() + cooldown
            else:
                fallback_reason = "Munito model unavailable"

            if not next_attempt:
                if attempted_nvidia:
                    raise
                continue

            if not budget.can_attempt():
                last_error = GenerationBudgetExceeded("Generation budget exhausted.")
                break
            if on_text_reset is not None:
                await on_text_reset()
            continue

        logger.info(
            "Model selected "
            "(provider=%s, model=%s, fallback_reason=%s).",
            provider,
            model,
            fallback_reason,
        )
        return result

    if last_error is not None:
        if isinstance(last_error, GenerationBudgetExceeded):
            return (BUDGET_LIMIT_MESSAGE, [], None)
        raise last_error
    if not budget.can_attempt():
        return (BUDGET_LIMIT_MESSAGE, [], None)
    raise ValueError("No inference attempt completed.")


async def _public_video(client, part, question, budget, deadline):
    # Free NVIDIA endpoints prohibit personal data. Never send Telegram
    # identities, transcripts, chat history, previous turns or audio tracks.
    models = await client.native_video_models()
    if not models:
        return None
    try:
        visual = await asyncio.wait_for(asyncio.to_thread(public_part, part), 6)
    except (av.error.FFmpegError, ValueError, OSError, RuntimeError, asyncio.TimeoutError):
        return None
    if not visual:
        return None
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": question}, visual]}]
    if not check_input_budget(messages)[0]:
        return None
    for index, model in enumerate(models):
        remaining = deadline - time.perf_counter()
        reserve = int(budget.max_attempts > 1)
        if remaining < 1 or not budget.can_attempt() or budget.attempts_used >= budget.max_attempts - reserve:
            break
        async def complete(slot):
            return await _stream_completion(messages, slot, model, "openrouter", budget=budget,
                                            usage=client.usage, mode="video")
        try:
            result = await client.request(
                "openrouter", model, complete, min(22, remaining / (len(models) - index)),
            )
            answer = strip_leaked_tool_calls(result[0])
            if answer and not result[1] and answer != BUDGET_LIMIT_MESSAGE:
                return answer
        except (openai.APIError, asyncio.TimeoutError, EmptyStreamError, ProviderUnavailable, GenerationBudgetExceeded):
            logger.info("Public video model unavailable (model=%s).", model)
    return None


async def generate_answer(
    messages,
    client,
    tool_handler=None,
    tool_schemas=None,
    timings=None,
    on_text_delta=None,
    on_text_reset=None,
    public_video_question=None,
    frames_only=False,
):
    allowed, _ = check_input_budget(messages)
    if not allowed:
        raise InputBudgetExceeded("Input budget exceeded.")
    pipeline_started = time.perf_counter()
    budget = GenerationBudget()
    has_video = any(
        isinstance(message.get("content"), list)
        and any(part.get("type") == "video_url" for part in message["content"])
        for message in messages if message.get("role") == "user"
    )
    sampled = False
    if has_video:
        if public_video_question and not frames_only and isinstance(client, ModelClients):
            part = next(p for p in messages[-1]["content"] if p["type"] == "video_url")
            answer = await _public_video(client, part, public_video_question, budget,
                                         pipeline_started + REQUEST_DEADLINE_SECONDS * 0.45)
            if answer:
                return answer
        # Munito replaces this ID with an image-only alias on 29 December.
        if (not frames_only and isinstance(client, ModelClients) and client.munito is not None
                and VIDEO_MODEL in MUNITO_MODELS
                and datetime.now(timezone.utc) < datetime(2026, 12, 29, tzinfo=timezone.utc)):
            try:
                result = await asyncio.wait_for(_run_attempts(
                    messages, client, "video", None, on_text_delta, on_text_reset,
                    pipeline_started, budget,
                ), timeout=REQUEST_DEADLINE_SECONDS * 0.45)
                answer = strip_leaked_tool_calls(result[0])
                if answer:
                    return answer
            except (openai.APIError, asyncio.TimeoutError, EmptyStreamError, ProviderUnavailable):
                logger.info("Native video unavailable, trying sampled frames.")
            if on_text_reset is not None:
                await on_text_reset()
        messages = await asyncio.wait_for(asyncio.to_thread(sampled_messages, messages), 10)
        if not check_input_budget(messages)[0]:
            raise InputBudgetExceeded("Video exceeds the input budget.")
        sampled = True
        tool_handler = tool_schemas = None
    has_image = any(
        isinstance(message.get("content"), list)
        and any(part.get("type") == "image_url" for part in message["content"])
        for message in messages if message.get("role") == "user"
    )
    if has_image and tool_schemas is None:
        tool_handler = None
    tools = (
        list(tool_schemas)
        if tool_schemas is not None
        else ([PROFILE_PHOTO_TOOL] if tool_handler is not None else None)
    )
    if not tools:
        tool_handler = None
    result = await _run_attempts(
        messages,
        client,
        "frames" if sampled else ("image" if has_image else ("tool" if tool_handler is not None else None)),
        tools,
        on_text_delta,
        on_text_reset,
        pipeline_started,
        budget,
    )
    answer, tool_calls, first_visible_text_at = result
    raw_answer = answer
    if (
        not tool_calls
        and tool_handler is not None
        and tools
        and has_leaked_search_tool_call(answer)
        and any((t.get("function") or {}).get("name") == "search_web" for t in tools)
        and not strip_leaked_tool_calls(answer)
    ):
        logger.info("Recovered pseudo XML search_web tool call from model output.")
        tool_calls = [{
            "id": "call_recovered_search_web",
            "type": "function",
            "function": {"name": "search_web", "arguments": "{}"},
        }]
        answer = ""
    if not tool_calls or tool_handler is None:
        finished_at = time.perf_counter()
        if timings is not None:
            timings.update({
                "first_visible_text_ms": (
                    (first_visible_text_at - pipeline_started) * 1000
                    if first_visible_text_at is not None
                    else None
                ),
                "completion_ms": (
                    finished_at - pipeline_started
                ) * 1000,
            })
            logger.info(
                "Model pipeline completion "
                "(duration_ms=%.1f, first_answer_text_ms=%s).",
                timings["completion_ms"],
                (
                    "%.1f" % timings["first_visible_text_ms"]
                    if timings["first_visible_text_ms"] is not None
                    else "unavailable"
                ),
            )
        cleaned = strip_leaked_tool_calls(answer)
        if not cleaned and has_leaked_search_tool_call(raw_answer):
            logger.warning("Model emitted only a pseudo search_web tag without an active tool.")
            return (
                "I couldn't run a live web lookup for that turn. "
                "Try naming the specific topic, league, or team and I'll check it directly."
            )
        if sampled and cleaned and cleaned != BUDGET_LIMIT_MESSAGE:
            return "I could only check still frames from the video.\n\n" + cleaned
        return cleaned

    if not budget.can_attempt():
        logger.info("Generation budget exhausted before tool follow-up.")
        return BUDGET_LIMIT_MESSAGE

    if on_text_reset is not None:
        await on_text_reset()

    tool_messages = [
        {
            "id": call["id"],
            "type": "function",
            "function": call["function"],
        }
        for call in tool_calls
    ]
    followup_messages = [
        *messages,
        {
            "role": "assistant",
            "content": answer or None,
            "tool_calls": tool_messages,
        },
    ]
    image_messages = []
    for call in tool_calls:
        result = await tool_handler({
            "name": call["function"]["name"],
            "arguments": call["function"]["arguments"],
        })
        followup_messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": result["content"],
        })
        if result.get("image") is not None:
            image_messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": result["image_context"]},
                    result["image"],
                ],
            })

    followup_messages.extend(image_messages)
    allowed, _ = check_input_budget(followup_messages)
    if not allowed:
        raise InputBudgetExceeded("Input budget exceeded.")
    if not budget.can_attempt():
        logger.info("Generation budget exhausted before follow-up provider call.")
        return BUDGET_LIMIT_MESSAGE
    result = await _run_attempts(
        followup_messages,
        client,
        "image" if image_messages or has_image else "tool",
        None,
        on_text_delta,
        on_text_reset,
        pipeline_started,
        budget,
    )
    answer, _, first_visible_text_at = result
    finished_at = time.perf_counter()
    if timings is not None:
        timings.update({
            "first_visible_text_ms": (
                (first_visible_text_at - pipeline_started) * 1000
                if first_visible_text_at is not None
                else None
            ),
            "completion_ms": (finished_at - pipeline_started) * 1000,
        })
        logger.info(
            "Model pipeline completion "
            "(duration_ms=%.1f, first_answer_text_ms=%s).",
            timings["completion_ms"],
            (
                "%.1f" % timings["first_visible_text_ms"]
                if timings["first_visible_text_ms"] is not None
                else "unavailable"
            ),
        )
    cleaned_followup = strip_leaked_tool_calls(answer)
    if not cleaned_followup and has_leaked_search_tool_call(answer):
        logger.warning("Follow-up model call emitted only a pseudo search_web tag.")
        return "I couldn't finish pulling a readable answer from the lookup. Try asking more specifically."
    return cleaned_followup


def generation_failure(error=None):
    """Return a safe recovery step without exposing provider errors or the prompt."""
    if isinstance(error, (asyncio.TimeoutError, openai.APITimeoutError)):
        return "I ran out of time before I could finish. Try sending the question again."
    if isinstance(error, ProviderUnavailable) or getattr(error, "status_code", None) == 429:
        return "I'm at capacity right now. Give me a minute and try again."
    if error is None or isinstance(error, EmptyStreamError):
        return "I didn’t get a complete answer. Can you send that once more?"
    if isinstance(error, openai.APIConnectionError):
        return "I lost the connection while answering. Try again in a moment."
    return "I couldn’t finish that reply. Please send the question again."


def log_generation_error(error):
    if isinstance(error, openai.APIStatusError):
        logger.error(
            "Chat API returned HTTP status %s.",
            error.status_code,
        )
    elif isinstance(error, openai.APITimeoutError):
        logger.error("Chat API request timed out.")
    else:
        logger.error("AI request failed (%s).", type(error).__name__)
