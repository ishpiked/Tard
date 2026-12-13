import logging
import time

import httpx
import openai
from openai import AsyncOpenAI

from config.settings import (
    API_BASE_URL,
    ENABLE_THINKING,
    MAX_TOKENS,
    MODEL,
    NEMOTRON_MODEL,
    STEP5_MODEL,
    TEMPERATURE,
    TOP_P,
    required_env,
)
from services.profile import PROFILE_PHOTO_TOOL

logger = logging.getLogger(__name__)


def _api_messages(messages):
    api_messages = []
    evidence_index = 0
    for message in messages:
        if message.get("role") != "evidence":
            api_messages.append(message)
            continue

        evidence_index += 1
        call_id = f"retrieved_evidence_{evidence_index}"
        api_messages.extend((
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "read_retrieved_evidence",
                        "arguments": "{}",
                    },
                }],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": message["content"],
            },
        ))
    return api_messages


def create_client():
    api_key = required_env("NVIDIA_API_KEY")
    http_client = httpx.AsyncClient(
        limits=httpx.Limits(keepalive_expiry=60),
    )
    return AsyncOpenAI(
        base_url=API_BASE_URL,
        api_key=api_key,
        timeout=httpx.Timeout(120, connect=10),
        max_retries=0,
        http_client=http_client,
    )


def _request_settings(model):
    if model == STEP5_MODEL:
        return {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": True},
            },
        }

    settings = {
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": ENABLE_THINKING,
            },
        },
    }
    return settings


async def _stream_completion(
    messages,
    client,
    tools=None,
    on_text_delta=None,
    request_id=None,
):
    request = {
        "model": MODEL,
        "messages": _api_messages(messages),
        **_request_settings(MODEL),
        "stream": True,
    }
    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"
        if MODEL == NEMOTRON_MODEL:
            request["extra_body"]["chat_template_kwargs"][
                "force_nonempty_content"
            ] = True

    started_at = time.perf_counter()
    first_visible_text_at = None
    answer_parts = []
    pending_text_deltas = []
    tool_calls = {}
    reasoning_events = 0
    finish_reasons = set()

    stream = await client.chat.completions.create(**request)
    async for chunk in stream:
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

        content = getattr(delta, "content", None)
        streamed_calls = getattr(delta, "tool_calls", None)
        if isinstance(content, str) and content:
            answer_parts.append(content)
            if tools:
                pending_text_deltas.append(content)
            else:
                if first_visible_text_at is None:
                    first_visible_text_at = time.perf_counter()
                if on_text_delta is not None:
                    await on_text_delta(content)

        if not streamed_calls:
            continue
        for streamed_call in streamed_calls:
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
            function = getattr(streamed_call, "function", None)
            if function is None:
                continue
            for field in ("name", "arguments"):
                value = getattr(function, field, None)
                if isinstance(value, str):
                    call["function"][field] += value

    answer = "".join(answer_parts)
    if tools and not tool_calls and answer.strip():
        first_visible_text_at = time.perf_counter()
        if on_text_delta is not None:
            for content in pending_text_deltas:
                await on_text_delta(content)

    finished_at = time.perf_counter()
    if first_visible_text_at is not None:
        first_visible_text_ms = (first_visible_text_at - started_at) * 1000
        logger.info(
            "Model first answer text "
            "(request_id=%s, duration_ms=%.1f).",
            request_id or "untracked",
            first_visible_text_ms,
        )
    else:
        first_visible_text_ms = None
    logger.info(
        "Model completion (request_id=%s, duration_ms=%.1f, "
        "finish_reasons=%s, reasoning_events=%s).",
        request_id or "untracked",
        (finished_at - started_at) * 1000,
        ",".join(sorted(finish_reasons)) or "none",
        reasoning_events,
    )

    if not answer.strip() and not tool_calls:
        logger.warning(
            "Chat API stream completed without text content "
            "(request_id=%s).",
            request_id or "untracked",
        )
    return (
        answer,
        [tool_calls[index] for index in sorted(tool_calls)],
        first_visible_text_at,
    )


async def generate_answer(
    messages,
    client,
    tool_handler=None,
    timings=None,
    on_text_delta=None,
    request_id=None,
):
    pipeline_started_at = time.perf_counter()
    evidence_chars = sum(
        len(str(message.get("content", "")))
        for message in messages
        if message.get("role") == "evidence"
    )
    evidence_sources = sum(
        message.get("role") == "evidence"
        for message in messages
    )
    if timings is not None:
        timings["evidence_chars"] = evidence_chars
        timings["evidence_tokens_estimate"] = (evidence_chars + 3) // 4
        timings["evidence_messages"] = evidence_sources
    logger.info(
        "Model input evidence (request_id=%s, evidence_chars=%s, "
        "estimated_tokens=%s, evidence_messages=%s).",
        request_id or "untracked",
        evidence_chars,
        (evidence_chars + 3) // 4,
        evidence_sources,
    )
    tools = [PROFILE_PHOTO_TOOL] if tool_handler is not None else None
    answer, tool_calls, first_visible_text_at = await _stream_completion(
        messages,
        client,
        tools,
        on_text_delta,
        request_id,
    )
    if not tool_calls or tool_handler is None:
        finished_at = time.perf_counter()
        if timings is not None:
            timings.update({
                "first_visible_text_ms": (
                    (first_visible_text_at - pipeline_started_at) * 1000
                    if first_visible_text_at is not None
                    else None
                ),
                "completion_ms": (
                    finished_at - pipeline_started_at
                ) * 1000,
            })
            logger.info(
                "Model pipeline completion (request_id=%s, "
                "duration_ms=%.1f, first_answer_text_ms=%s).",
                request_id or "untracked",
                timings["completion_ms"],
                (
                    "%.1f" % timings["first_visible_text_ms"]
                    if timings["first_visible_text_ms"] is not None
                    else "unavailable"
                ),
            )
        return answer

    for call in tool_calls:
        function = call["function"]
        if not call["id"] or not function["name"] or not function["arguments"]:
            raise ValueError("Model returned an incomplete function call.")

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
    answer, _, first_visible_text_at = await _stream_completion(
        followup_messages,
        client,
        on_text_delta=on_text_delta,
        request_id=request_id,
    )
    finished_at = time.perf_counter()
    if timings is not None:
        timings.update({
            "first_visible_text_ms": (
                (first_visible_text_at - pipeline_started_at) * 1000
                if first_visible_text_at is not None
                else None
            ),
            "completion_ms": (finished_at - pipeline_started_at) * 1000,
        })
        logger.info(
            "Model pipeline completion (request_id=%s, "
            "duration_ms=%.1f, first_answer_text_ms=%s).",
            request_id or "untracked",
            timings["completion_ms"],
            (
                "%.1f" % timings["first_visible_text_ms"]
                if timings["first_visible_text_ms"] is not None
                else "unavailable"
            ),
        )
    return answer


def log_generation_error(error, request_id=None):
    request_id = request_id or "untracked"
    if isinstance(error, openai.APIStatusError):
        logger.error(
            "Chat API returned HTTP status "
            "(request_id=%s, status=%s).",
            request_id,
            error.status_code,
        )
    elif isinstance(error, openai.APITimeoutError):
        logger.error(
            "Chat API request timed out (request_id=%s).",
            request_id,
        )
    else:
        logger.error(
            "AI request failed (request_id=%s, reason=%s).",
            request_id,
            type(error).__name__,
        )
