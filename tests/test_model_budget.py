import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai

from services.model import (
    BUDGET_LIMIT_MESSAGE,
    GenerationBudget,
    ModelClients,
    generate_answer,
)


def objectify(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: objectify(v) for k, v in value.items()})
    if isinstance(value, list):
        return [objectify(v) for v in value]
    return value


class StreamResponse:
    def __init__(self, events, error=None):
        self.events = events
        self.error = error
        self.closed = False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for event in self.events:
            yield objectify(event)
        if self.error is not None:
            raise self.error

    async def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.payloads = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **payload):
        self.payloads.append(payload)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, StreamResponse):
            return outcome
        return StreamResponse(outcome)


def status_error(status, retry_after=None):
    headers = {}
    if retry_after is not None:
        headers["retry-after"] = str(retry_after)
    response = httpx.Response(
        status,
        headers=headers,
        request=httpx.Request("POST", "https://example.test"),
    )
    return openai.APIStatusError(
        "provider failure",
        response=response,
        body={},
    )


def text_events(text):
    return [
        {"choices": [{"delta": {"content": text}}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
    ]


def tool_call_events(name="get_profile_photo", arguments='{"target":"requester"}'):
    return [{
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }],
            },
            "finish_reason": "tool_calls",
        }],
    }]


class GenerationBudgetTests(unittest.TestCase):
    def test_budget_tracks_attempts_and_output(self):
        budget = GenerationBudget(max_attempts=2, max_output_tokens=10)
        self.assertTrue(budget.can_attempt())
        budget.begin_attempt()
        budget.charge_output_text("hello world")  # 3 tokens est
        self.assertTrue(budget.can_attempt())
        budget.begin_attempt()
        self.assertFalse(budget.can_attempt())  # attempts exhausted

    def test_budget_output_exhaustion(self):
        budget = GenerationBudget(max_attempts=5, max_output_tokens=2)
        budget.charge_output_text("123456789")  # 3 tokens
        self.assertFalse(budget.can_attempt())


class ModelBudgetHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_length_finish_rewrites_once_within_budget_without_replaying_tools(self):
        partial = [{"choices": [{"delta": {"content": "A partial answer that stops mid"}, "finish_reason": "length"}]}]
        response = "A complete, shorter answer."
        munito = FakeClient([tool_call_events(), partial, text_events(response)])
        tool = AsyncMock(return_value={"content": "Tool evidence."})
        reset = AsyncMock()
        messages = [{"role": "system", "content": "Answer directly."}, {"role": "user", "content": "Why?"}]
        with patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 250):
            answer = await generate_answer(messages, ModelClients(munito=munito),
                                           tool_handler=tool, on_text_reset=reset)
        self.assertEqual(answer, response)
        tool.assert_awaited_once()
        self.assertEqual(reset.await_count, 2)
        self.assertEqual(len(munito.payloads), 3)
        retry = munito.payloads[-1]
        self.assertLess(retry["max_tokens"], munito.payloads[-2]["max_tokens"])
        self.assertIn("substantially less space", retry["messages"][0]["content"])
        self.assertIn("Tool evidence.", str(retry))
        self.assertNotIn("partial answer", str(retry))
        self.assertNotIn("tools", retry)
        self.assertEqual(messages[0]["content"], "Answer directly.")

    async def test_repeated_length_finishes_never_return_fragments_or_start_another_round(self):
        partial = [{"choices": [{"delta": {"content": "Cut off mid"}, "finish_reason": "length"}]}]
        munito = FakeClient([partial, partial])
        result = await generate_answer([{"role": "user", "content": "Tell me a story."}], ModelClients(munito=munito))
        self.assertEqual(result, BUDGET_LIMIT_MESSAGE)
        self.assertEqual(len(munito.payloads), 2)

    async def test_provider_attempt_ceiling_caps_fallback_storm(self):
        # 5 failing models would mean 10 stream attempts (2 per model) without a cap.
        munito = FakeClient([
            status_error(503),
            status_error(503),
            status_error(503),
            status_error(503),
            status_error(503),
        ])
        nvidia = FakeClient([status_error(503)])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch("services.model.MUNITO_MODELS", ["m1", "m2", "m3", "m4", "m5"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 3),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 1000),
        ):
            answer = await generate_answer([{"role": "user", "content": "hi"}], clients)

        self.assertEqual(answer, BUDGET_LIMIT_MESSAGE)
        total_calls = len(munito.payloads) + len(nvidia.payloads)
        self.assertLessEqual(total_calls, 3)

    async def test_empty_streams_consume_attempt_budget(self):
        munito = FakeClient([
            [],  # empty
            [],  # empty retry
            [],  # next model empty
            [],  # retry
        ])
        nvidia = FakeClient([text_events("late answer")])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch("services.model.MUNITO_MODELS", ["m1", "m2"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 2),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 1000),
        ):
            answer = await generate_answer([{"role": "user", "content": "hi"}], clients)

        self.assertEqual(answer, BUDGET_LIMIT_MESSAGE)
        self.assertEqual(len(munito.payloads), 2)
        self.assertEqual(len(nvidia.payloads), 0)

    async def test_partial_output_then_failure_counts_toward_aggregate_budget(self):
        partial = StreamResponse(
            [{"choices": [{"delta": {"content": "x" * 400}}]}],  # ~100 tokens est
            error=status_error(503),
        )
        # second attempt should have little/no budget left
        munito = FakeClient([partial, text_events("should not be used")])
        nvidia = FakeClient([text_events("also should not be used")])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch("services.model.MUNITO_MODELS", ["m1"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 5),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 50),
        ):
            answer = await generate_answer([{"role": "user", "content": "hi"}], clients)

        self.assertEqual(answer, BUDGET_LIMIT_MESSAGE)
        # only first attempt was made; second could not start due to output budget
        self.assertEqual(len(munito.payloads), 1)
        self.assertEqual(len(nvidia.payloads), 0)

    async def test_fallback_still_works_when_budget_remains(self):
        munito = FakeClient([status_error(503), text_events("ok from second")])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch("services.model.MUNITO_MODELS", ["m1", "m2"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 6),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 1000),
        ):
            answer = await generate_answer([{"role": "user", "content": "hi"}], clients)

        self.assertEqual(answer, "ok from second")
        self.assertEqual(len(munito.payloads), 2)

    async def test_tool_followup_shares_budget_and_is_blocked_when_exhausted(self):
        # First call returns tool call; follow-up should be blocked by attempt budget.
        munito = FakeClient([tool_call_events(), text_events("should not run")])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        tool_handler = AsyncMock(return_value={"content": "photo"})

        with (
            patch("services.model.MUNITO_TOOL_MODELS", ["m1"]),
            patch("services.model.MUNITO_IMAGE_MODELS", ["m1"]),
            patch("services.model.MUNITO_MODELS", ["m1"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 1),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 1000),
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "what is in my photo?"}],
                clients,
                tool_handler=tool_handler,
            )

        self.assertEqual(answer, BUDGET_LIMIT_MESSAGE)
        self.assertEqual(len(munito.payloads), 1)  # only initial call
        tool_handler.assert_not_awaited()  # no local tool work or follow-up provider call

    async def test_streaming_overrun_stops_callbacks_and_returns_safe_message(self):
        # Stream emits many chunks; budget should cut it off.
        events = [{"choices": [{"delta": {"content": "word " * 20}}]} for _ in range(20)]
        events.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        munito = FakeClient([events])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        seen = []

        async def on_text(text):
            seen.append(text)

        with (
            patch("services.model.MUNITO_MODELS", ["m1"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 3),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 30),
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "hi"}],
                clients,
                on_text_delta=on_text,
            )

        self.assertEqual(answer, BUDGET_LIMIT_MESSAGE)
        # Some output may have been emitted before overrun detection, but it must be bounded.
        total_emitted = "".join(seen)
        self.assertLess(len(total_emitted), 400)
        self.assertEqual(len(nvidia.payloads), 0)

    async def test_cancellation_is_not_swallowed(self):
        async def slow_create(**payload):
            await asyncio.sleep(10)

        munito = FakeClient([])
        munito.create = slow_create
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch("services.model.MUNITO_MODELS", ["m1"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 3),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 1000),
        ):
            task = asyncio.create_task(
                generate_answer([{"role": "user", "content": "hi"}], clients)
            )
            await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

    async def test_max_tokens_passed_to_provider_is_capped_by_remaining_budget(self):
        munito = FakeClient([text_events("ok")])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch("services.model.MUNITO_MODELS", ["m1"]),
            patch("services.model.NVIDIA_MODEL", "nv"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
            patch("services.model.MAX_TOKENS", 4096),
            patch("services.model.MAX_PROVIDER_ATTEMPTS_PER_REQUEST", 3),
            patch("services.model.MAX_OUTPUT_TOKENS_PER_REQUEST", 200),
        ):
            answer = await generate_answer([{"role": "user", "content": "hi"}], clients)

        self.assertEqual(answer, "ok")
        self.assertEqual(munito.payloads[0]["max_tokens"], 200)


if __name__ == "__main__":
    unittest.main()
