import json
import logging

import httpx

from config.settings import API_URL, HEADERS, MODEL, required_env

logger = logging.getLogger(__name__)


def create_client():
    return httpx.AsyncClient(
        timeout=120,
        limits=httpx.Limits(keepalive_expiry=60),
    )


async def generate_answer(messages, client: httpx.AsyncClient):
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.5,
        "top_p": 1,
        "max_tokens": 4096,
        "stream": True,
        "frequency_penalty": 0,
        "presence_penalty": 0,
    }

    async with client.stream(
        "POST",
        API_URL,
        headers={
            **HEADERS,
            "Authorization": f"Bearer {required_env('NVIDIA_API_KEY')}",
        },
        json=payload,
    ) as response:
        response.raise_for_status()
        answer = ""
        event_count = 0
        choice_count = 0
        delta_count = 0
        reasoning_events = 0
        finish_reasons = set()
        malformed_events = 0
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                malformed_events += 1
                continue

            event_count += 1
            choices = (
                chunk.get("choices")
                if isinstance(chunk, dict)
                else None
            )
            if isinstance(choices, list):
                choice_count += len(choices)
            choice = (
                choices[0]
                if isinstance(choices, list) and choices
                else None
            )
            finish_reason = (
                choice.get("finish_reason")
                if isinstance(choice, dict)
                else None
            )
            if finish_reason in {
                "stop",
                "length",
                "tool_calls",
                "content_filter",
            }:
                finish_reasons.add(finish_reason)
            delta = (
                choice.get("delta")
                if isinstance(choice, dict)
                else None
            )
            if isinstance(delta, dict):
                delta_count += 1
                if (
                    isinstance(delta.get("reasoning_content"), str)
                    and delta["reasoning_content"]
                ):
                    reasoning_events += 1
            content = (
                delta.get("content")
                if isinstance(delta, dict)
                else None
            )
            if isinstance(content, str):
                answer += content

        if malformed_events:
            logger.warning(
                "Skipped %s malformed chat API stream event(s).",
                malformed_events,
            )

    if not answer.strip():
        logger.warning(
            "Chat API stream had no text content "
            "(events=%s, choices=%s, deltas=%s, reasoning_events=%s, "
            "finish_reasons=%s).",
            event_count,
            choice_count,
            delta_count,
            reasoning_events,
            ",".join(sorted(finish_reasons)) or "none",
        )
    return answer


def log_generation_error(error):
    if isinstance(error, httpx.HTTPStatusError):
        logger.error(
            "Chat API returned HTTP status %s.",
            error.response.status_code,
        )
    elif isinstance(error, httpx.TimeoutException):
        logger.error("Chat API request timed out.")
    else:
        logger.error("AI request failed (%s).", type(error).__name__)
