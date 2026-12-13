import logging
import time

import httpx
import openai
from openai import AsyncOpenAI

from config.settings import API_BASE_URL, MODEL, required_env
from services.profile import PROFILE_PHOTO_TOOL

logger = logging.getLogger(__name__)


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


async def _stream_completion(messages, client, tools=None):
    request = {
        "model": MODEL,
        "messages": messages,
        "temperature": 1,
        "top_p": 0.95,
        "max_tokens": 16384,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": True},
        },
        "stream": True,
    }
    if tools:
        request["tools"] = tools
        request["tool_choice"] = "auto"

    started_at = time.perf_counter()
    first_token_at = None
    answer_parts = []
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
            if first_token_at is None:
                first_token_at = time.perf_counter()
            answer_parts.append(content)
        elif streamed_calls:
            if first_token_at is None:
                first_token_at = time.perf_counter()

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

    finished_at = time.perf_counter()
    if first_token_at is not None:
        logger.info(
            "Model first token (duration_ms=%.1f).",
            (first_token_at - started_at) * 1000,
        )
    logger.info(
        "Model completion (duration_ms=%.1f, finish_reasons=%s, "
        "reasoning_events=%s).",
        (finished_at - started_at) * 1000,
        ",".join(sorted(finish_reasons)) or "none",
        reasoning_events,
    )

    answer = "".join(answer_parts)
    if not answer.strip() and not tool_calls:
        logger.warning("Chat API stream completed without text content.")
    return answer, [tool_calls[index] for index in sorted(tool_calls)]


async def generate_answer(messages, client, tool_handler=None):
    tools = [PROFILE_PHOTO_TOOL] if tool_handler is not None else None
    answer, tool_calls = await _stream_completion(messages, client, tools)
    if not tool_calls or tool_handler is None:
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
    answer, _ = await _stream_completion(followup_messages, client)
    return answer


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
