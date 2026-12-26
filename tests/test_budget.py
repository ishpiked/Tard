import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from handlers.chat import chat
from handlers.group import generate_group_event_response
from handlers.guest import _generate_guest
from handlers.start import start
from services.budget import (
    BUDGET_EXCEEDED_MESSAGE,
    INPUT_TOO_LARGE_MESSAGE,
    InputBudgetExceeded,
    RequestBudgets,
    check_input_budget,
    estimate_message_tokens,
    input_too_large,
)
from services.model import generate_answer


class RollingBudgetTests(unittest.TestCase):
    def test_per_user_budget_recovers_after_window(self):
        budgets = RequestBudgets(user_limit=2, chat_limit=10, global_limit=10, window_seconds=10)
        now = 100.0
        self.assertTrue(budgets.allow(user_id=1, chat_id=100, now=now))
        self.assertTrue(budgets.allow(user_id=1, chat_id=100, now=now + 1))
        self.assertFalse(budgets.allow(user_id=1, chat_id=100, now=now + 2))
        # Different user still allowed.
        self.assertTrue(budgets.allow(user_id=2, chat_id=100, now=now + 2))
        # Original user recovers after window.
        self.assertTrue(budgets.allow(user_id=1, chat_id=100, now=now + 11))

    def test_per_chat_and_global_limits_are_enforced(self):
        budgets = RequestBudgets(user_limit=10, chat_limit=2, global_limit=3, window_seconds=60)
        now = 100.0
        self.assertTrue(budgets.allow(user_id=1, chat_id=200, now=now))
        self.assertTrue(budgets.allow(user_id=2, chat_id=200, now=now))
        self.assertFalse(budgets.allow(user_id=3, chat_id=200, now=now))  # chat limit
        self.assertTrue(budgets.allow(user_id=3, chat_id=201, now=now))  # different chat, global still has room
        self.assertFalse(budgets.allow(user_id=4, chat_id=202, now=now))  # global limit

    def test_rejected_request_does_not_consume_other_budgets(self):
        budgets = RequestBudgets(user_limit=1, chat_limit=10, global_limit=10, window_seconds=60)
        now = 100.0
        self.assertTrue(budgets.allow(user_id=1, chat_id=200, now=now))
        self.assertFalse(budgets.allow(user_id=1, chat_id=200, now=now + 1))
        # Rejected user request must not consume chat/global budget.
        self.assertTrue(budgets.allow(user_id=2, chat_id=200, now=now + 1))
        self.assertTrue(budgets.allow(user_id=3, chat_id=200, now=now + 1))

    def test_sustained_flooding_and_recovery(self):
        budgets = RequestBudgets(user_limit=3, chat_limit=100, global_limit=100, window_seconds=10)
        now = 50.0
        for i in range(3):
            self.assertTrue(budgets.allow(user_id=7, chat_id=1, now=now + i))
        # sustained flood rejected
        for i in range(10):
            self.assertFalse(budgets.allow(user_id=7, chat_id=1, now=now + 3 + i * 0.1))
        # still blocked before window passes
        self.assertFalse(budgets.allow(user_id=7, chat_id=1, now=now + 9.9))
        # recovers after window
        self.assertTrue(budgets.allow(user_id=7, chat_id=1, now=now + 10.1))

    def test_coordinated_users_across_multiple_chats_hit_global(self):
        budgets = RequestBudgets(user_limit=5, chat_limit=5, global_limit=4, window_seconds=60)
        now = 10.0
        # four different users in four different chats consume global
        for i in range(4):
            self.assertTrue(budgets.allow(user_id=100 + i, chat_id=200 + i, now=now))
        # fifth distinct user/chat is blocked by global
        self.assertFalse(budgets.allow(user_id=999, chat_id=999, now=now))
        # after window, global recovers
        self.assertTrue(budgets.allow(user_id=999, chat_id=999, now=now + 61))

    def test_input_budget_rejects_large_text_and_estimates_images(self):
        ok, _ = check_input_budget([{"role": "user", "content": "hello"}])
        self.assertTrue(ok)

        huge = [{"role": "user", "content": "x" * 40000}]
        ok, reason = check_input_budget(huge)
        self.assertFalse(ok)
        self.assertIn(reason, {"chars", "tokens"})

        image_message = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}},
            ],
        }]
        self.assertGreater(
            estimate_message_tokens(image_message),
            estimate_message_tokens([{"role": "user", "content": "look"}]),
        )

    def test_token_limit_boundary(self):
        # Token estimate guard catches image-heavy payloads that are small in text chars.
        from services.budget import IMAGE_TOKEN_ESTIMATE, MAX_ESTIMATED_INPUT_TOKENS, check_input_budget

        # Build messages with many images so token estimate exceeds limit but text chars do not.
        parts = [{"type": "text", "text": "hi"}]
        # add enough images to exceed token budget
        image_count = (MAX_ESTIMATED_INPUT_TOKENS // IMAGE_TOKEN_ESTIMATE) + 2
        for _ in range(image_count):
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}})
        msg = [{"role": "user", "content": parts}]
        ok, reason = check_input_budget(msg)
        self.assertFalse(ok)
        self.assertEqual(reason, "tokens")

        # A small text message passes.
        ok, _ = check_input_budget([{"role": "user", "content": "hello"}])
        self.assertTrue(ok)

    def test_input_too_large_helper(self):
        self.assertFalse(input_too_large("ok"))
        self.assertTrue(input_too_large("x" * 40000))


class HandlerBudgetTests(unittest.IsolatedAsyncioTestCase):
    def make_chat_update(self, text="hello"):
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
        return SimpleNamespace(
            message=message,
            effective_message=message,
            effective_chat=SimpleNamespace(id=7, type="private"),
            effective_user=SimpleNamespace(id=18, username="alex", full_name="Alex"),
            guest_message=None,
        )

    def make_context(self, budgets):
        return SimpleNamespace(
            bot=SimpleNamespace(username="tardbot", send_chat_action=AsyncMock()),
            chat_data={},
            application=SimpleNamespace(bot_data={
                "model_client": object(),
                "search_client": SimpleNamespace(search=AsyncMock()),
                "request_budgets": budgets,
            }),
        )

    async def test_chat_budget_rejection_does_not_call_model_or_search(self):
        budgets = RequestBudgets(user_limit=1, chat_limit=10, global_limit=10, window_seconds=60)
        budgets.allow(user_id=18, chat_id=7, now=time.monotonic())  # consume
        context = self.make_context(budgets)
        update = self.make_chat_update()
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat.generate_answer", AsyncMock()) as generate,
        ):
            await chat(update, context)
        generate.assert_not_awaited()
        context.application.bot_data["search_client"].search.assert_not_awaited()
        update.effective_message.reply_text.assert_awaited_once_with(BUDGET_EXCEEDED_MESSAGE)

    async def test_chat_oversized_input_rejected_before_budget_and_model(self):
        budgets = RequestBudgets(user_limit=10, chat_limit=10, global_limit=10, window_seconds=60)
        context = self.make_context(budgets)
        update = self.make_chat_update(text="x" * 40000)
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat.generate_answer", AsyncMock()) as generate,
        ):
            await chat(update, context)
        generate.assert_not_awaited()
        # budget should not be consumed by invalid oversized input
        self.assertTrue(budgets.allow(user_id=18, chat_id=7, now=time.monotonic()))
        update.effective_message.reply_text.assert_awaited_once_with(INPUT_TOO_LARGE_MESSAGE)

    async def test_start_budget_rejection_does_not_call_model(self):
        budgets = RequestBudgets(user_limit=1, chat_limit=10, global_limit=10, window_seconds=60)
        budgets.allow(user_id=41, chat_id=7, now=time.monotonic())
        message = SimpleNamespace(reply_text=AsyncMock())
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=41),
            effective_chat=SimpleNamespace(id=7),
            message=message,
        )
        context = SimpleNamespace(
            bot=SimpleNamespace(send_chat_action=AsyncMock()),
            application=SimpleNamespace(bot_data={
                "model_client": object(),
                "request_budgets": budgets,
            }),
        )
        with (
            patch("handlers.start.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.start.generate_answer", AsyncMock()) as generate,
            patch("handlers.start.user_message", AsyncMock()) as build_message,
        ):
            await start(update, context)
        generate.assert_not_awaited()
        build_message.assert_not_awaited()
        message.reply_text.assert_awaited_once_with(BUDGET_EXCEEDED_MESSAGE)

    async def test_guest_budget_rejection_does_not_call_model_or_search(self):
        budgets = RequestBudgets(user_limit=1, chat_limit=10, global_limit=10, window_seconds=60)
        budgets.allow(user_id=18, chat_id=7, now=time.monotonic())
        update = SimpleNamespace(
            update_id=1,
            guest_message=SimpleNamespace(guest_query_id="q1", text="hello", caption=None),
            effective_user=SimpleNamespace(id=18),
            effective_chat=SimpleNamespace(id=7),
        )
        context = SimpleNamespace(
            bot=SimpleNamespace(username="tardbot"),
            application=SimpleNamespace(bot_data={
                "model_client": object(),
                "search_client": SimpleNamespace(search=AsyncMock()),
                "request_budgets": budgets,
            }),
        )
        with (
            patch("handlers.guest.generate_answer", AsyncMock()) as generate,
            patch("handlers.guest.answer_guest_query", AsyncMock()) as answer_query,
        ):
            await _generate_guest(update, context, "hello", None, None)
        generate.assert_not_awaited()
        context.application.bot_data["search_client"].search.assert_not_awaited()
        answer_query.assert_awaited_once()

    async def test_guest_oversized_input_rejected_before_budget(self):
        budgets = RequestBudgets(user_limit=10, chat_limit=10, global_limit=10, window_seconds=60)
        update = SimpleNamespace(
            update_id=1,
            guest_message=SimpleNamespace(guest_query_id="q1", text="hello", caption=None),
            effective_user=SimpleNamespace(id=18),
            effective_chat=SimpleNamespace(id=7),
        )
        context = SimpleNamespace(
            bot=SimpleNamespace(username="tardbot"),
            application=SimpleNamespace(bot_data={
                "model_client": object(),
                "search_client": SimpleNamespace(search=AsyncMock()),
                "request_budgets": budgets,
            }),
        )
        with (
            patch("handlers.guest.generate_answer", AsyncMock()) as generate,
            patch("handlers.guest.answer_guest_query", AsyncMock()) as answer_query,
        ):
            await _generate_guest(update, context, "x" * 40000, None, None)
        generate.assert_not_awaited()
        context.application.bot_data["search_client"].search.assert_not_awaited()
        answer_query.assert_awaited_once()
        # not consumed
        self.assertTrue(budgets.allow(user_id=18, chat_id=7, now=time.monotonic()))

    async def test_input_budget_exceeded_returns_static_message(self):
        budgets = RequestBudgets(user_limit=10, chat_limit=10, global_limit=10, window_seconds=60)
        context = self.make_context(budgets)
        update = self.make_chat_update()
        with (
            patch("handlers.chat.is_addressed", AsyncMock(return_value=True)),
            patch("handlers.chat.user_message", AsyncMock(return_value={"role": "user", "content": "hi"})),
            patch("handlers.chat.generate_answer", AsyncMock(side_effect=InputBudgetExceeded("too big"))) as generate,
            patch("handlers.chat._show_typing", AsyncMock()),
        ):
            await chat(update, context)
        generate.assert_awaited_once()
        update.effective_message.reply_text.assert_awaited_once_with(INPUT_TOO_LARGE_MESSAGE)

    async def test_group_event_budget_rejection_skips_model(self):
        budgets = RequestBudgets(user_limit=10, chat_limit=1, global_limit=10, window_seconds=60)
        budgets.allow(chat_id=500, now=time.monotonic())  # consume chat budget
        context = SimpleNamespace(
            bot=SimpleNamespace(),
            chat_data={},
            application=SimpleNamespace(bot_data={
                "model_client": object(),
                "request_budgets": budgets,
            }),
        )
        event = {
            "intent": "group_arrival",
            "chat_id": 500,
            "group_name": "Test",
            "thread_id": None,
            "added_by": None,
            "members": [],
            "discussion": [],
            "source_message": None,
        }
        with patch("handlers.group.generate_answer", AsyncMock()) as generate:
            await generate_group_event_response([event], context)
        generate.assert_not_awaited()


class GenerateAnswerBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_answer_rejects_over_budget_input_without_calling_provider(self):
        client = SimpleNamespace()  # should never be used
        huge = [{"role": "user", "content": "x" * 40000}]
        with self.assertRaises(InputBudgetExceeded):
            await generate_answer(huge, client)

    async def test_generate_answer_allows_normal_input_and_calls_provider_once(self):
        # This confirms budget check is pre-invocation only and does not double-charge request budgets.
        # generate_answer has no request-budget side effects; it only enforces input size.
        calls = []

        async def fake_run_attempts(*args, **kwargs):
            calls.append(args)
            return ("ok", [], None)

        with patch("services.model._run_attempts", side_effect=fake_run_attempts):
            answer = await generate_answer([{"role": "user", "content": "hello"}], SimpleNamespace())
        self.assertEqual(answer, "ok")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()