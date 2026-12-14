import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai

from services.model import (
    ModelClients,
    create_client,
    generate_answer,
)


def objectify(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{
            key: objectify(item)
            for key, item in value.items()
        })
    if isinstance(value, list):
        return [objectify(item) for item in value]
    return value


class StreamResponse:
    def __init__(self, events, error=None):
        self.events = events
        self.error = error

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for event in self.events:
            yield objectify(event)
        if self.error is not None:
            raise self.error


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


class ModelFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_munito_success_makes_zero_nvidia_calls(self):
        munito = FakeClient([text_events("Munito answer.")])
        nvidia = FakeClient([AssertionError("NVIDIA was called")])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with patch(
            "services.model.MUNITO_MODELS",
            ["munito-primary"],
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "hello"}],
                clients,
            )

        self.assertEqual(answer, "Munito answer.")
        self.assertEqual(munito.payloads[0]["model"], "munito-primary")
        self.assertEqual(nvidia.payloads, [])

    async def test_munito_model_cap_tries_next_munito_model(self):
        munito = FakeClient([
            status_error(429, retry_after=0),
            text_events("Second model answer."),
        ])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with patch(
            "services.model.MUNITO_MODELS",
            ["munito-first", "munito-second"],
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "hello"}],
                clients,
            )

        self.assertEqual(answer, "Second model answer.")
        self.assertEqual(
            [payload["model"] for payload in munito.payloads],
            ["munito-first", "munito-second"],
        )
        self.assertEqual(nvidia.payloads, [])

    async def test_munito_wide_outage_uses_nvidia(self):
        munito = FakeClient([status_error(503)])
        nvidia = FakeClient([text_events("NVIDIA answer.")])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with patch(
            "services.model.MUNITO_MODELS",
            ["munito-first", "munito-second"],
        ), patch("services.model.NVIDIA_MODEL", "nvidia-model"):
            answer = await generate_answer(
                [{"role": "user", "content": "hello"}],
                clients,
            )

        self.assertEqual(answer, "NVIDIA answer.")
        self.assertEqual(len(munito.payloads), 1)
        self.assertEqual(nvidia.payloads[0]["model"], "nvidia-model")

    async def test_both_providers_unavailable_raise_one_error(self):
        munito = FakeClient([status_error(503)])
        nvidia = FakeClient([status_error(503)])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with patch(
            "services.model.MUNITO_MODELS",
            ["munito-first"],
        ):
            with self.assertRaises(openai.APIStatusError):
                await generate_answer(
                    [{"role": "user", "content": "hello"}],
                    clients,
                )

        self.assertEqual(len(munito.payloads), 1)
        self.assertEqual(len(nvidia.payloads), 1)

    async def test_mid_stream_provider_switch_resets_draft(self):
        mid_stream = StreamResponse(
            [{"choices": [{"delta": {"content": "Partial "}}]}],
            openai.APIConnectionError(
                request=httpx.Request("POST", "https://example.test"),
            ),
        )
        munito = FakeClient([])
        munito.create = AsyncMock(return_value=mid_stream)
        nvidia = FakeClient([text_events("NVIDIA answer.")])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        deltas = []
        resets = []

        async def capture(text):
            deltas.append(text)

        async def reset():
            resets.append(True)

        with patch(
            "services.model.MUNITO_MODELS",
            ["munito-first"],
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "hello"}],
                clients,
                on_text_delta=capture,
                on_text_reset=reset,
            )

        self.assertEqual(answer, "NVIDIA answer.")
        self.assertEqual(deltas, ["Partial ", "NVIDIA answer."])
        self.assertEqual(resets, [True])

    async def test_missing_nvidia_credentials_disables_backup(self):
        with patch.dict(
            os.environ,
            {"MUNITO_API_KEY": "munito-test-key"},
            clear=True,
        ):
            clients = create_client()
        try:
            self.assertIsNotNone(clients.munito)
            self.assertIsNone(clients.nvidia)
            self.assertEqual(
                str(clients.base_url).rstrip("/"),
                "https://api.munito.ai/inference/v1",
            )
            self.assertEqual(clients.api_key, "munito-test-key")
        finally:
            await clients.close()

    async def test_model_client_bundle_closes_both_providers(self):
        munito = SimpleNamespace(close=AsyncMock())
        nvidia = SimpleNamespace(close=AsyncMock())
        clients = ModelClients(munito=munito, nvidia=nvidia)

        await clients.close()

        munito.close.assert_awaited_once()
        nvidia.close.assert_awaited_once()

    async def test_profile_tool_lookup_runs_once_across_provider_switch(self):
        tool_call_events = [{
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": "call-photo",
                        "type": "function",
                        "function": {
                            "name": "get_profile_photo",
                            "arguments": '{"target":"requester"}',
                        },
                    }],
                },
                "finish_reason": "tool_calls",
            }],
        }]
        munito = FakeClient([
            tool_call_events,
            status_error(503),
        ])
        nvidia = FakeClient([text_events("Photo answer.")])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        tool_handler = AsyncMock(return_value={
            "content": "Photo attached.",
            "image": {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,test"},
            },
            "image_context": "Requester photo.",
        })

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-primary"],
            ),
            patch(
                "services.model.MUNITO_TOOL_MODELS",
                ["munito-primary"],
            ),
            patch(
                "services.model.MUNITO_IMAGE_MODELS",
                ["munito-primary"],
            ),
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "What is in my photo?"}],
                clients,
                tool_handler=tool_handler,
            )

        self.assertEqual(answer, "Photo answer.")
        tool_handler.assert_awaited_once()
        self.assertEqual(len(munito.payloads), 2)
        self.assertEqual(len(nvidia.payloads), 1)
        self.assertIn(
            "tool",
            [message["role"] for message in munito.payloads[1]["messages"]],
        )


if __name__ == "__main__":
    unittest.main()
