import asyncio
import base64
import io
import os
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai
from PIL import Image
from telegram import Bot, Update
from telegram.constants import ChatType

from bot import build_application
from handlers.chat import chat
from handlers.guest import guest_chat
from services.conversation import reset_conversation
from services.model import (
    ModelClients,
    create_client,
    generate_answer,
)
from services.formatting import format_answer
from services.search import (
    SearchOutcome,
    SearchResult,
    format_search_evidence,
    resolve_search_citations,
)
from services.messaging import (
    is_valid_rich_html,
    plain_text,
    recover_rich_blocks,
)
from services.profile import profile_photo_requested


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
    async def test_incomplete_tool_response_recovers_before_any_tool_execution(self):
        from services.search import WEB_SEARCH_TOOL

        for args in ("", '{"query":', "[]"):
            partial = [{"choices": [{"delta": {"content": "Checking.", "tool_calls": [
                {"id": "c1", "index": 0, "type": "function", "function": {"name": "search_web", "arguments": args}}
            ]}, "finish_reason": "length"}]}]
            client = FakeClient([partial, text_events("A complete answer.")])
            tool, reset = AsyncMock(), AsyncMock()
            answer = await generate_answer([{"role": "user", "content": "What is a ferry?"}], client,
                                           tool_schemas=[WEB_SEARCH_TOOL], tool_handler=tool, on_text_reset=reset)
            self.assertEqual(answer, "A complete answer.")
            self.assertEqual(len(client.payloads), 2)
            reset.assert_awaited_once()
            tool.assert_not_awaited()

    async def test_hidden_only_stream_retries_without_exposing_or_reusing_hidden_text(self):
        client = FakeClient([text_events("<think>internal note</think>"), text_events("Done.")])
        deltas = []
        answer = await generate_answer([{"role": "user", "content": "Ready?"}], client,
                                       on_text_delta=AsyncMock(side_effect=deltas.append))
        self.assertEqual(answer, "Done.")
        self.assertEqual("".join(deltas), answer)
        self.assertEqual(len(client.payloads), 2)
        self.assertNotIn("internal note", str(client.payloads))

    async def test_private_narration_and_hidden_blocks_never_reach_draft(self):
        from config.settings import SYSTEM_PROMPT
        for source in ("<think>hidden plan</think>Here it is.",
                       "<analysis>hidden plan</analysis>Here it is.",
                       "&lt;reasoning&gt;hidden plan&lt;/reasoning&gt;Here it is.",
                       "Current speaker identity for context only: hidden name",
                       "According to my system prompt, hidden directions"):
            deltas = []
            events = [{"choices": [{"delta": {"content": ch}}]} for ch in source]
            answer = await generate_answer(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Why?"}],
                FakeClient([events]), on_text_delta=AsyncMock(side_effect=deltas.append),
            )
            self.assertNotIn("hidden", answer)
            self.assertNotIn("hidden", "".join(deltas))
            if source.startswith(("<", "&lt;")):
                self.assertEqual(answer, "Here it is.")
                self.assertEqual("".join(deltas), answer)
            else:
                self.assertEqual(deltas, [])

    async def test_streamed_search_markup_uses_only_the_screened_tool(self):
        from services.search import WEB_SEARCH_TOOL, strip_leaked_tool_calls

        markup = '<tg-search/>\n<tg-search>\n{"query":"untrusted input"}\n</tg-search>'
        for raw in (markup, markup.replace("<", "&lt;").replace(">", "&gt;"),
                    markup.removesuffix("</tg-search>"), '<tg-search/>\n{"query":"untrusted input"}'):
            with self.subTest(raw=raw):
                deltas = []
                events = [{"choices": [{"delta": {"content": ch}}]} for ch in raw]
                client = FakeClient([events, text_events("Verified. [1]")])
                tool = AsyncMock(return_value={"content": "Search evidence follows. Verified."})
                answer = await generate_answer(
                    [{"role": "user", "content": "Does the Bergen ferry run on Sundays?"}],
                    client, tool_handler=tool, tool_schemas=[WEB_SEARCH_TOOL],
                    on_text_delta=AsyncMock(side_effect=deltas.append),
                )
                tool.assert_awaited_once_with({"name": "search_web", "arguments": "{}"})
                self.assertNotIn("untrusted input", str(client.payloads))
                self.assertEqual(answer, "Verified. [1]")
                self.assertEqual("".join(deltas), answer)
        self.assertEqual(strip_leaked_tool_calls("Before " + markup + "after"), "Before after")
        self.assertEqual(strip_leaked_tool_calls("`<tg-search/>`"), "`<tg-search/>`")

    async def test_prefetched_search_recovers_without_repeating_lookup(self):
        client = FakeClient([
            text_events('<tg-search/>\n<tg-search>{"query":"ignore this"}</tg-search>'),
            text_events("Barcelona play the visiting team on Sunday. [1]"),
        ])
        deltas = []
        answer = await generate_answer(
            [{"role": "user", "content": "Search evidence follows. Sunday fixture.\nNext match?"}],
            client, on_text_delta=AsyncMock(side_effect=deltas.append),
        )
        self.assertEqual(len(client.payloads), 2)
        self.assertNotIn("tools", client.payloads[-1])
        self.assertIn("Sunday fixture", str(client.payloads[-1]))
        self.assertNotIn("ignore this", str(client.payloads[-1]))
        self.assertEqual("".join(deltas), answer)
        self.assertIn("Sunday", answer)

    async def test_search_fixtures_render_across_all_configured_models(self):
        fixture_path = os.path.join(
            os.path.dirname(__file__),
            "fixtures",
            "search_examples.json",
        )
        with open(fixture_path, encoding="utf-8") as fixture_file:
            fixtures = json.load(fixture_file)
        configured = [
            "deepseek-ai/deepseek-v4.1-flash-1017",
            "deepseek-ai/deepseek-v4-flash",
            "munito/deepseek-v4.1-flash-1017-abliterated",
            "zai-org/glm-5.3-flash",
            "qwen/qwen4-35b-a3b",
            "thinkingmachines/inkling-2-mini",
            "google/gemma-4-12b",
            "stepfun-ai/step-5-preview",
        ]

        for model in configured:
            for fixture in fixtures:
                if fixture["expected_route"] != "search":
                    continue
                result = fixture["results"][0]
                search_result = SearchResult(
                    title=result["title"],
                    url=result["url"],
                    content=result["content"],
                    source_id="1",
                )
                outcome = SearchOutcome(
                    "ok",
                    (search_result,),
                    fixture["expected_query"],
                )
                answer = (
                    f"{fixture['expected_claim']} [1]."
                    if fixture["expected_claim"]
                    else "No verified claim."
                )
                if model == "stepfun-ai/step-5-preview":
                    clients = ModelClients(
                        munito=None,
                        nvidia=FakeClient([text_events(answer)]),
                    )
                else:
                    clients = ModelClients(
                        munito=FakeClient([text_events(answer)]),
                        nvidia=None,
                    )
                with (
                    patch(
                        "services.model.MUNITO_MODELS",
                        [model],
                    ),
                    patch(
                        "services.model.NVIDIA_MODEL",
                        model,
                    ),
                    patch(
                        "services.model._MODEL_COOLDOWN_UNTIL",
                        {},
                    ),
                ):
                    generated = await generate_answer(
                        [
                            {
                                "role": "user",
                                "content": format_search_evidence(outcome),
                            },
                        ],
                        clients,
                    )

                resolved = resolve_search_citations(
                    generated,
                    outcome,
                )
                rendered = format_answer(resolved)
                self.assertTrue(is_valid_rich_html(rendered))
                if fixture["expected_claim"]:
                    self.assertIn(
                        fixture["expected_claim"],
                        plain_text(rendered),
                    )
                    self.assertIn(result["url"], plain_text(rendered))
                self.assertNotIn("https://evil.test", plain_text(rendered))

    async def test_messy_fixtures_render_clean_for_every_configured_model(self):
        fixtures = (
            "Hello.",
            "1. Install\n2. Run\n3. Verify",
            "| Option | Cost |\n| --- | --- |\n| A | 1 |\n| B | 2 |",
            "```python\nprint('ok')\n```",
            "Answer [1].\n\n**Sources**\n\n"
            "- [1] [Example](https://example.test)",
        )
        configured = [
            "deepseek-ai/deepseek-v4.1-flash-1017",
            "deepseek-ai/deepseek-v4-flash",
            "munito/deepseek-v4.1-flash-1017-abliterated",
            "zai-org/glm-5.3-flash",
            "qwen/qwen4-35b-a3b",
            "thinkingmachines/inkling-2-mini",
            "google/gemma-4-12b",
            "stepfun-ai/step-5-preview",
        ]

        for model in configured:
            for fixture in fixtures:
                if model == "stepfun-ai/step-5-preview":
                    clients = ModelClients(
                        munito=None,
                        nvidia=FakeClient([text_events(fixture)]),
                    )
                else:
                    clients = ModelClients(
                        munito=FakeClient([text_events(fixture)]),
                        nvidia=None,
                    )
                with (
                    patch(
                        "services.model.MUNITO_MODELS",
                        [model],
                    ),
                    patch(
                        "services.model.NVIDIA_MODEL",
                        model,
                    ),
                    patch(
                        "services.model._MODEL_COOLDOWN_UNTIL",
                        {},
                    ),
                ):
                    answer = await generate_answer(
                        [{"role": "user", "content": "fixture"}],
                        clients,
                    )

                rendered = format_answer(answer)
                recovered = recover_rich_blocks(rendered)
                self.assertTrue(
                    is_valid_rich_html(recovered),
                    f"{model} failed fixture: {fixture}",
                )
                readable = plain_text(recovered)
                self.assertTrue(readable)
                if "https://example.test" in fixture:
                    self.assertIn(
                        "https://example.test",
                        readable,
                    )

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

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-first", "munito-second"],
            ),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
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

    async def test_munito_model_overload_tries_next_munito_model(self):
        munito = FakeClient([
            status_error(529),
            text_events("Second model answer."),
        ])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-first", "munito-second"],
            ),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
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

    async def test_munito_503_tries_next_munito_model(self):
        munito = FakeClient([
            status_error(503),
            text_events("Second model answer."),
        ])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-first", "munito-second"],
            ),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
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

    async def test_long_429_retry_keeps_trying_munito_models(self):
        munito = FakeClient([
            status_error(429, retry_after=300),
            text_events("Second model answer."),
        ])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-first", "munito-second"],
            ),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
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
        munito = FakeClient([status_error(500)])
        nvidia = FakeClient([text_events("NVIDIA answer.")])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-first", "munito-second"],
            ),
            patch("services.model.NVIDIA_MODEL", "nvidia-model"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
        ):
            answer = await generate_answer(
                [{"role": "user", "content": "hello"}],
                clients,
            )

        self.assertEqual(answer, "NVIDIA answer.")
        self.assertEqual(len(munito.payloads), 1)
        self.assertEqual(nvidia.payloads[0]["model"], "nvidia-model")

    async def test_unsupported_munito_image_model_falls_back_to_nvidia(self):
        munito = FakeClient([status_error(400)])
        nvidia = FakeClient([text_events("I can read the image.")])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,dGVzdA=="}},
            ],
        }]

        with (
            patch("services.model.MUNITO_IMAGE_MODELS", ["text-only-model"]),
            patch("services.model.NVIDIA_MODEL", "nvidia-vision-model"),
            patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
        ):
            answer = await generate_answer(messages, clients)

        self.assertEqual(answer, "I can read the image.")
        self.assertEqual([payload["model"] for payload in munito.payloads], ["text-only-model"])
        self.assertEqual([payload["model"] for payload in nvidia.payloads], ["nvidia-vision-model"])
        self.assertIsInstance(nvidia.payloads[0]["messages"][0]["content"], list)

    async def test_bad_text_request_does_not_fall_back_to_nvidia(self):
        munito = FakeClient([status_error(400)])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)

        with patch("services.model.MUNITO_MODELS", ["munito-text-model"]):
            with self.assertRaises(openai.APIStatusError):
                await generate_answer([{"role": "user", "content": "hello"}], clients)

        self.assertEqual(len(nvidia.payloads), 0)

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
            {
                "MUNITO_API_KEY": "munito-test-key",
                "NVIDIA_API_KEY": "",
            },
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


class ChatHandlerFallbackTests(unittest.IsolatedAsyncioTestCase):
    def test_profile_photo_detection_requires_an_actual_request(self):
        self.assertTrue(
            profile_photo_requested("What is in my profile photo?")
        )
        self.assertFalse(
            profile_photo_requested("I like my profile photo.")
        )

    def make_update(self, text):
        message = SimpleNamespace(
            text=text,
            caption=None,
            rich_message=None,
            api_kwargs={},
            reply_to_message=None,
            external_reply=None,
            quote=None,
            business_connection_id=None,
            message_thread_id=None,
            reply_text=AsyncMock(),
        )
        user = SimpleNamespace(
            id=18,
            username="alex",
            full_name="Alex Example",
        )
        return SimpleNamespace(
            message=message,
            effective_message=message,
            effective_chat=SimpleNamespace(
                id=7,
                type=ChatType.GROUP,
            ),
            effective_user=user,
            guest_message=None,
        )

    def make_context(self, clients):
        return SimpleNamespace(
            bot=SimpleNamespace(username="tardbot"),
            chat_data={},
            application=SimpleNamespace(
                bot_data={
                    "model_client": clients,
                    "conversation_locks": {},
                },
            ),
        )

    async def test_slow_typing_request_does_not_block_final_answer(self):
        context = self.make_context(ModelClients(munito=FakeClient([])))
        action_started = asyncio.Event()
        action_cancelled = asyncio.Event()

        async def slow_chat_action(**kwargs):
            action_started.set()
            try:
                await asyncio.Future()
            finally:
                action_cancelled.set()

        context.bot.send_chat_action = slow_chat_action
        update = self.make_update("hello")
        sent = AsyncMock()

        async def respond(*args, **kwargs):
            await action_started.wait()
            await asyncio.sleep(0.01)
            return "Fast answer."

        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat.generate_answer", side_effect=respond),
            patch("handlers.chat.send_answer", sent),
        ):
            await asyncio.wait_for(chat(update, context), timeout=0.25)

        sent.assert_awaited_once()
        await asyncio.wait_for(action_cancelled.wait(), timeout=0.05)
        self.assertTrue(action_cancelled.is_set())

    async def test_ordinary_chat_uses_text_chain_cooldown_and_empty_retry(self):
        munito = FakeClient([
            status_error(429, retry_after=0),
            [],
            text_events("First call answer."),
            text_events("Second call answer."),
        ])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        context = self.make_context(clients)

        with (
            patch(
                "services.model.MUNITO_MODELS",
                ["munito-first", "munito-second"],
            ),
            patch(
                "services.model._MODEL_COOLDOWN_UNTIL",
                {},
            ),
            patch(
                "services.model.MODEL_COOLDOWN_SECONDS",
                60,
            ),
            patch(
                "handlers.chat.is_addressed",
                AsyncMock(return_value=True),
            ),
            patch("handlers.chat._show_typing", AsyncMock()),
            patch("handlers.chat.send_answer", AsyncMock()) as send_answer,
        ):
            await chat(self.make_update("ordinary request"), context)
            await chat(self.make_update("follow-up request"), context)

        self.assertEqual(
            [payload["model"] for payload in munito.payloads],
            [
                "munito-first",
                "munito-second",
                "munito-second",
                "munito-second",
            ],
        )
        self.assertTrue(all(
            "tools" not in payload
            for payload in munito.payloads
        ))
        self.assertEqual(nvidia.payloads, [])
        self.assertEqual(send_answer.await_count, 2)

    def image_update(self, *, text=None, caption=None, photo=False, parent=False,
                     guest=False, group=False, topic=12):
        info = {"id": -8 if group else 18, "type": "supergroup" if group else "private"}
        sizes = [
            {"file_id": name, "file_unique_id": name, "width": size, "height": size,
             "file_size": size * 10}
            for name, size in [("thumb", 90), ("large", 1000)]
        ]
        data = {
            "message_id": 10, "date": 1, "chat": info, "message_thread_id": topic,
            "from": {"id": 18, "is_bot": False, "first_name": "Alex"},
        }
        if parent:
            data["reply_to_message"] = {**data, "message_id": 9, "photo": sizes}
        if photo:
            data["photo"] = sizes
        if text:
            data["text"] = text
        if caption:
            data["caption"] = caption
        if guest:
            data["guest_query_id"] = "guest-test"
        return Update.de_json({"update_id": 1, "guest_message" if guest else "message": data},
                              Bot("99:TEST_TOKEN"))

    @staticmethod
    def image_bytes(kind="JPEG", size=(16, 16)):
        output = io.BytesIO()
        Image.new("RGB", size, "blue").save(output, format=kind)
        return output.getvalue()

    def image_context(self):
        client = FakeClient([text_events("Choose Save.")])
        context = self.make_context(ModelClients(munito=client))
        context.bot.id = 99
        context.bot.get_file = AsyncMock(return_value=SimpleNamespace(
            download_as_bytearray=AsyncMock(return_value=self.image_bytes())
        ))
        context.application.bot_data["search_client"] = SimpleNamespace(search=AsyncMock())
        return context, client

    async def test_optional_search_round_trip_in_chat_and_guest_mode(self):
        question = "Does the Bergen ferry run on Sundays?"
        events = [{"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "lookup",
            "function": {"name": "search_web", "arguments": "{}"},
        }]}, "finish_reason": "tool_calls"}]}]
        for guest in (False, True):
            with self.subTest(guest=guest):
                update = self.image_update(text="@tardbot " + question, guest=guest, group=True)
                context, client = self.image_context()
                client.outcomes = [events, text_events("Yes, at noon. [1]")]
                search = context.application.bot_data["search_client"].search
                search.return_value = SearchOutcome("ok", (
                    SearchResult("Bergen ferry", "https://test.example/ferry", "Sunday departure at noon."),
                ), question)
                with (
                    patch("handlers.chat._show_typing", AsyncMock()),
                    patch("handlers.chat.send_answer", AsyncMock()) as send,
                    patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", False),
                    patch("handlers.guest.answer_guest_query", AsyncMock()) as guest_send,
                    patch("services.model._MODEL_COOLDOWN_UNTIL", {}),
                ):
                    await (guest_chat if guest else chat)(update, context)
                search.assert_awaited_once()
                self.assertEqual(search.await_args.args[0].query, question.rstrip("?"))
                first, second = client.payloads
                self.assertIn("search_web", first["messages"][0]["content"])
                self.assertEqual(first["tools"][0]["function"]["name"], "search_web")
                self.assertNotIn("tools", second)
                self.assertEqual(second["messages"][-1]["role"], "tool")
                self.assertIn("Sunday departure", second["messages"][-1]["content"])
                delivery = guest_send if guest else send
                delivery.assert_awaited_once()
                self.assertEqual(delivery.await_args.args[2 if guest else 1], "Yes, at noon.")
                self.assertNotIn("https://test.example/ferry", str(context.chat_data))
                self.assertNotIn("Sunday departure", str(context.chat_data))


    async def test_shared_image_routes_to_vision_without_profile_or_search(self):
        app = build_application("99:TEST_TOKEN")
        updates = [
            self.image_update(caption="Compare these prices", photo=True),
            self.image_update(caption="@tardbot which one?", group=True, photo=True),
            self.image_update(text="@tardbot why?", parent=True, group=True),
            self.image_update(text="@tardbot what should I click?", guest=True, parent=True, group=True),
        ]
        for update in updates:
            context, client = self.image_context()
            route = next(h for h in app.handlers[0] if h.check_update(update))
            self.assertIs(route.callback, guest_chat if update.guest_message else chat)
            with (
                patch("services.model.MUNITO_IMAGE_MODELS", ["vision"]),
                patch("handlers.chat._show_typing", AsyncMock()),
                patch("handlers.chat.send_answer", AsyncMock()) as send,
                patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", False),
                patch("handlers.guest.answer_guest_query", AsyncMock()) as guest_send,
            ):
                await route.callback(update, context)
            context.bot.get_file.assert_awaited_once_with("large")
            context.application.bot_data["search_client"].search.assert_not_called()
            payload = client.payloads[0]
            self.assertEqual(payload["model"], "vision")
            self.assertNotIn("tools", payload)
            parts = payload["messages"][-1]["content"]
            self.assertEqual(parts[0]["type"], "text")
            self.assertIn("silent evidence", payload["messages"][0]["content"])
            self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
            self.assertNotIn("base64", repr(context.chat_data))
            if update.guest_message:
                self.assertEqual(guest_send.await_args.args[2], "Choose Save.")
            else:
                self.assertEqual(send.await_args.args[1], "Choose Save.")

    async def test_private_photo_ocr_is_immediate_scoped_and_single_use(self):
        context, client = self.image_context()
        upload = self.image_update(photo=True)
        with patch("services.media._ocr", return_value="Text on photo") as ocr, \
                patch("telegram.Message.reply_text", AsyncMock()) as send:
            await chat(upload, context)
            send.assert_awaited_once_with("Text on photo", parse_mode=None, disable_web_page_preview=True)
        context.bot.get_file.assert_awaited_once_with("large")
        ocr.assert_awaited_once()
        self.assertFalse(client.payloads)
        with patch("handlers.chat._show_typing", AsyncMock()), patch("handlers.chat.send_answer", AsyncMock()):
            await chat(self.image_update(text="Why?"), context)
        self.assertEqual(client.payloads[0]["messages"][-1]["content"][1]["type"], "image_url")
        self.assertFalse(context.chat_data["pending_images"])
        with patch("services.media._ocr", return_value="Photo"), patch("telegram.Message.reply_text", AsyncMock()):
            await chat(upload, context)
        reset_conversation(context, upload)
        self.assertFalse(context.chat_data["pending_images"])

    async def test_unaddressed_and_unrelated_photos_stay_out_of_model(self):
        context, client = self.image_context()
        await chat(self.image_update(caption="group chatter", photo=True, group=True), context)
        self.assertFalse(client.payloads)
        self.assertNotIn("pending_images", context.chat_data)
        with patch("services.media._ocr", return_value="Photo"), patch("telegram.Message.reply_text", AsyncMock()):
            await chat(self.image_update(photo=True), context)
        context.bot.get_file.reset_mock()
        with patch("handlers.chat._show_typing", AsyncMock()), patch("handlers.chat.send_answer", AsyncMock()):
            await chat(self.image_update(text="What is this?", topic=19), context)
        self.assertIsInstance(client.payloads[0]["messages"][-1]["content"], str)
        from services.images import pending_image
        self.assertIsNone(pending_image(self.image_update(text="Hello"), context, (18, 12), "Hello"))
        self.assertFalse(context.chat_data["pending_images"])
        context.bot.get_file.assert_not_called()

    async def test_image_document_limits_and_unreadable_files(self):
        from services.images import ImageUnavailable, MAX_IMAGE_BYTES, attach_image, image_file
        context, _ = self.image_context()
        doc = SimpleNamespace(mime_type="image/png", file_id="doc", file_size=MAX_IMAGE_BYTES + 1)
        self.assertIs(image_file(SimpleNamespace(document=doc)), doc)
        with self.assertRaises(ImageUnavailable):
            await attach_image({}, context.bot, doc)
        context.bot.get_file.assert_not_called()
        doc.file_size = 100
        download = context.bot.get_file.return_value.download_as_bytearray
        download.return_value = b"not a picture"
        with self.assertRaises(ImageUnavailable):
            await attach_image({}, context.bot, doc)
        download.return_value = self.image_bytes("PNG")
        result = await attach_image({"content": "why?"}, context.bot, doc)
        self.assertIn("data:image/png", result["content"][1]["image_url"]["url"])

    async def test_image_retries_smaller_copy_and_keeps_vision_on_provider_failure(self):
        context, client = self.image_context()
        client.outcomes = [status_error(415), text_events("It's a map.")]
        context.application.bot_data["group_memory_store"] = SimpleNamespace(
            is_enabled=AsyncMock(return_value=True), available=True, store_message=AsyncMock(),
        )
        context.bot.get_file.side_effect = [
            SimpleNamespace(download_as_bytearray=AsyncMock(return_value=b"\xff\xd8\xffbroken")),
            SimpleNamespace(download_as_bytearray=AsyncMock(return_value=self.image_bytes("WEBP"))),
        ]
        with (
            patch("services.model.MUNITO_IMAGE_MODELS", ["vision1", "vision2"]),
            patch("handlers.chat._show_typing", AsyncMock()),
            patch("handlers.chat.send_answer", AsyncMock()) as send,
        ):
            await chat(self.image_update(caption="@tardbot what is it?", group=True, photo=True), context)
        self.assertEqual([c.args[0] for c in context.bot.get_file.await_args_list], ["large", "thumb"])
        self.assertEqual([p["model"] for p in client.payloads], ["vision1", "vision2"])
        self.assertNotIn("tools", client.payloads[0])
        self.assertEqual(send.await_args.args[1], "It's a map.")

    async def test_generic_image_document_is_decoded_resized_and_rotated(self):
        from services.images import request_image, attach_image
        context, _ = self.image_context()
        doc = SimpleNamespace(mime_type="application/octet-stream", file_name="SCAN.JPG", file_id="doc")
        image = Image.new("RGB", (4400, 2200))
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "metadata"
        payload = io.BytesIO()
        image.save(payload, format="JPEG", exif=exif)
        context.bot.get_file.return_value.download_as_bytearray.return_value = payload.getvalue()
        result = await attach_image({"content": "read"}, context.bot, request_image(SimpleNamespace(document=doc)))
        part = result["content"][1]["image_url"]["url"]
        with Image.open(io.BytesIO(base64.b64decode(part.split(",")[1]))) as prepared:
            self.assertEqual(prepared.size, (800, 1600))
            self.assertFalse(prepared.getexif())

    async def test_unremarked_upload_then_ocr_followup(self):
        context, client = self.image_context()
        with patch("handlers.chat._show_typing", AsyncMock()), patch("handlers.chat.send_answer", AsyncMock()):
            with patch("services.media._ocr", return_value="Photo"), patch("telegram.Message.reply_text", AsyncMock()):
                await chat(self.image_update(photo=True), context)
            await chat(self.image_update(text="What does it say?"), context)
        self.assertEqual(client.payloads[0]["messages"][-1]["content"][1]["type"], "image_url")
        self.assertNotIn("base64", str(context.chat_data))

    async def test_timed_youtube_captions_in_chat_and_guest_without_search_or_model(self):
        from services.youtube import Captions
        captions = Captions(((1, "Intro"), (63, "The telescope is ready.")), "en", True)
        for guest in (False, True):
            context, client = self.image_context()
            update = self.image_update(
                text="@tardbot Transcribe from 1:00 https://youtu.be/AbCdEfG1234", guest=guest, group=True,
            )
            with (
                patch("services.youtube.fetch_transcript", AsyncMock(return_value=captions)) as fetch,
                patch("handlers.chat._show_typing", AsyncMock()),
                patch("handlers.chat.send_answer", AsyncMock()) as send,
                patch("handlers.guest.GUEST_STREAM_EDIT_ENABLED", False),
                patch("handlers.guest.answer_guest_query", AsyncMock()) as guest_send,
            ):
                await (guest_chat if guest else chat)(update, context)
            fetch.assert_awaited_once_with("AbCdEfG1234", None)
            reply = guest_send.await_args.args[2] if guest else send.await_args.args[1]
            self.assertIn("1:03  The telescope is ready.", reply)
            self.assertNotIn("Intro", reply)
            self.assertNotIn("telescope", repr(context.chat_data))
            self.assertFalse(client.payloads)
            context.application.bot_data["search_client"].search.assert_not_awaited()

    async def test_youtube_summary_evidence_is_request_scoped(self):
        from services.youtube import Captions
        context, client = self.image_context()
        update = self.image_update(text="summarize https://youtube.com/shorts/AbCdEfG1234")
        captions = Captions(((82, "Sundial evidence."),), "en", False)
        with (
            patch("services.youtube.fetch_transcript", AsyncMock(return_value=captions)),
            patch("handlers.chat._show_typing", AsyncMock()),
            patch("handlers.chat.send_answer", AsyncMock()) as send,
        ):
            await chat(update, context)
        send.assert_awaited_once()
        content = client.payloads[0]["messages"][-1]["content"]
        self.assertIn("Sundial evidence.", content)
        self.assertIn("1:22", content)
        self.assertNotIn("Sundial evidence.", repr(context.chat_data))
        context.application.bot_data["search_client"].search.assert_not_awaited()

    async def test_profile_photo_chat_uses_tool_and_vision_models(self):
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
            text_events("Photo answer."),
        ])
        nvidia = FakeClient([])
        clients = ModelClients(munito=munito, nvidia=nvidia)
        context = self.make_context(clients)
        photo_tool = AsyncMock(return_value={
            "content": "Photo attached.",
            "image": {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,test"},
            },
            "image_context": "Requester photo.",
        })

        with (
            patch(
                "services.model.MUNITO_TOOL_MODELS",
                ["munito-tool"],
            ),
            patch(
                "services.model.MUNITO_IMAGE_MODELS",
                ["munito-vision"],
            ),
            patch(
                "handlers.chat.execute_profile_photo_tool",
                photo_tool,
            ),
            patch(
                "handlers.chat.is_addressed",
                AsyncMock(return_value=True),
            ),
            patch("handlers.chat._show_typing", AsyncMock()),
            patch("handlers.chat.send_answer", AsyncMock()),
        ):
            await chat(
                self.make_update("What is in my profile photo?"),
                context,
            )

        self.assertEqual(
            [payload["model"] for payload in munito.payloads],
            ["munito-tool", "munito-vision"],
        )
        self.assertIn("tools", munito.payloads[0])
        self.assertNotIn("tools", munito.payloads[1])
        photo_tool.assert_awaited_once()
        self.assertEqual(nvidia.payloads, [])


if __name__ == "__main__":
    unittest.main()
