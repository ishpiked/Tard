import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from handlers.chat import chat
from services.conversation import latest_request_text
from services.media import prepare
from services.planner import plan_request
from services.profile import profile_photo_requested, relevant_bio
from services.rich import presentation_guidance
from services.routing import Decision
from services.speech import reading_request, voice_request
from services.youtube import video_lookup


class IntentTests(unittest.IsolatedAsyncioTestCase):
    def test_fallback_separates_composition_from_current_information(self):
        for question in (
            "Put that news in a table", "Give me those prices as bullet points",
            "Write a Python function to compare prices", "Build a bot that checks the weather",
            "What should I reply to 'look up the current score'?", "That didn't work",
            "More details?", "Rewrite this: https://example.org/article",
            "Translate this: search for tickets", "Try a different approach",
        ):
            with self.subTest(question=question):
                self.assertIsNone(plan_request(None, question, allow_optional=True,
                                               decision=Decision("lookup")).search_request)
        request = plan_request(None, "Give me the latest news in a table").search_request
        self.assertEqual(request.intent, "news")
        self.assertNotIn("table", request.query)
        self.assertEqual(plan_request(None, "Give me the weather in Paris in a table").search_request.entity, "Paris")

    def test_personal_context_and_quoted_requests_do_not_become_actions(self):
        for text in ("How do I send a voice note?", "Rewrite this: send me a voice note",
                     "What does 'send me a voice note' mean?", "Correct this sentence: reply in voice"):
            self.assertIsNone(reading_request(text, Decision("read", "voice")))
            self.assertFalse(voice_request(text, decision=Decision("chat", "voice"))[1])
        self.assertEqual(reading_request('Read "Welcome" aloud'), "Welcome")
        self.assertTrue(voice_request("Answer in voice, what is a neutron?")[1])
        for text in ("How do I upload my profile picture?", "What does 'rate my pfp' mean?",
                     "Don't check my avatar", "Describe that without using my profile picture"):
            self.assertFalse(profile_photo_requested(text))
        self.assertTrue(profile_photo_requested("Can you rate my pfp?"))

    async def test_bio_and_video_mentions_in_examples_are_local(self):
        bot = SimpleNamespace(get_chat=AsyncMock())
        update = SimpleNamespace(effective_user=SimpleNamespace(id=2), guest_message=None,
                                 effective_chat=SimpleNamespace(type="private", id=2))
        await relevant_bio(update, SimpleNamespace(bot=bot), "What does 'see my bio' mean?")
        bot.get_chat.assert_not_awaited()
        for url in ("https://youtu.be/AbCdEfG1234", "https://example.org/movie.mp4"):
            text = "Write a script to parse " + url
            message = SimpleNamespace(text=text)
            self.assertIsNone(video_lookup(message, text))
            self.assertIsNone(await prepare(message, text, bot, None))

    def test_reply_and_selection_never_default_to_unrelated_citations(self):
        link = "https://example.org/one"
        parent = SimpleNamespace(text=link, from_user=SimpleNamespace(is_bot=False))
        reply = SimpleNamespace(reply_to_message=parent)
        self.assertEqual(plan_request(reply, "Summarize this", decision=Decision("chat")).urls, (link,))
        reply.quote = SimpleNamespace(text="Unrelated part of the parent")
        self.assertIsNone(plan_request(reply, "Summarize this").search_request)
        reply.quote = None
        parent.from_user.is_bot = True
        self.assertIsNone(plan_request(reply, "Summarize this").search_request)
        self.assertEqual(plan_request(reply, "Summarize the article").urls, (link,))
        self.assertIsNone(plan_request(reply, "Gimme more details on this").search_request)
        request = plan_request(reply, "Any updates on Artemis?").search_request
        self.assertFalse(request.urls)
        self.assertIn("Artemis", request.query)
        parent.has_protected_content = True
        self.assertIsNone(plan_request(reply, "Summarize the article").search_request)

    def test_only_a_clear_new_lookup_can_reverse_a_decline(self):
        prefix = "Don't search https://example.org/private. "
        self.assertTrue(plan_request(None, prefix + "And search for Paris weather").offline)
        request = plan_request(None, prefix + "Actually, search for Paris weather").search_request
        self.assertEqual((request.query, request.urls), ("Paris weather", ()))
        self.assertTrue(plan_request(None, "Stay offline. Actually, search for news").offline)
        self.assertTrue(plan_request(None, "Don't search. Actually, search for news",
                                     decision=Decision("recall")).offline)

    def test_followup_preserves_the_scoped_public_subject(self):
        history = [{"role": "user", "content": "Weather in London today", "previous_search": True}]
        for decision in (Decision(), Decision("followup")):
            request = plan_request(None, "What about tomorrow evening?", prior_messages=history,
                                   decision=decision).search_request
            self.assertEqual((request.intent, request.entity), ("weather", "London"))
            self.assertIn("tomorrow evening", request.query)
        self.assertIsNone(plan_request(None, "What about tomorrow evening?", allow_optional=True).search_request)
        self.assertEqual(plan_request(None, "Sources?", prior_messages=history).search_request.query,
                         "Weather in London today")
        current = plan_request(None, "Is it raining in Paris today?", prior_messages=history).search_request
        self.assertEqual((current.intent, current.entity), ("weather", "Paris"))

    def test_presentation_respects_explicit_format_and_guest_limits(self):
        self.assertNotIn("Markdown table", presentation_guidance("Compare A vs B in one sentence"))
        self.assertIn("only the requested artifact", presentation_guidance("Compare both, JSON only"))
        self.assertIn("one reply", presentation_guidance("Hi", "guest"))
        self.assertNotIn("For code", presentation_guidance("Explain this\n\nPaste code here"))

    async def test_group_code_reaches_model_and_history_with_exact_indentation(self):
        fence = chr(96) * 3
        inline = chr(96) + "a  @tard  b" + chr(96)
        self.assertEqual(latest_request_text("@tard explain " + inline), "explain " + inline)
        code = f'{fence}python\nif ready:\n    print("@tard  news")\n\n    send()\n{fence}'
        text = "@tard fix this\n" + code
        self.assertEqual(latest_request_text(text), "fix this\n" + code)
        message = SimpleNamespace(text=text, message_id=8, reply_to_message=None, reply_text=AsyncMock())
        update = SimpleNamespace(message=message, effective_message=message, guest_message=None,
                                 effective_user=SimpleNamespace(id=2, full_name="Alex"),
                                 effective_chat=SimpleNamespace(type="group", id=-5))
        search = AsyncMock()
        context = SimpleNamespace(bot=SimpleNamespace(id=99, username="TheTardBot"), chat_data={},
                                  application=SimpleNamespace(bot_data={"model_client": object(), "search_client": search}))
        with (patch("handlers.chat._show_typing", AsyncMock()),
              patch("handlers.chat.generate_answer", return_value="Fixed.") as model,
              patch("handlers.chat.send_answer", return_value=[9]) as send):
            await chat(update, context)
        send.assert_awaited_once()
        search.search.assert_not_called()
        self.assertIn(code, model.await_args.args[0][-1]["content"])
        history = context.chat_data["conversation_histories"][(-5, 0)]
        self.assertIn(code, history[-1]["user"]["content"])

    def test_intent_and_private_false_positive_regressions(self):
        from services.routing import _parse
        # Null focus from model JSON should parse cleanly as empty string.
        parsed = _parse('{"intent":"lookup","delivery":"text","focus":null}', "latest news")
        self.assertEqual((parsed.intent, parsed.focus), ("lookup", ""))
        # Common public queries must not be blocked as private or local editing.
        for query in (
            "What is the World War I timeline?",
            "Solana token price",
            "JWT token expiry best practices",
            "What is the best password manager 2026?",
            "summarize today news",
            "translate the latest BBC headline into Hindi",
        ):
            with self.subTest(query=query):
                plan = plan_request(None, query, allow_optional=True)
                self.assertFalse(plan.offline, query)
                self.assertIsNotNone(plan.search_request, query)
        # Describing lack of sources/internet must not trigger offline opt-out.
        for query in (
            "I have no sources for this claim, can you verify it?",
            "why does this app have no internet?",
        ):
            with self.subTest(query=query):
                self.assertFalse(plan_request(None, query, allow_optional=True).offline, query)
        # Real secrets and personal opt-outs stay blocked.
        for private in (
            "find my api key",
            "check my password",
            "show my token",
            "don't use the internet, explain gravity",
        ):
            with self.subTest(private=private):
                self.assertIsNone(plan_request(None, private, allow_optional=True).search_request)
