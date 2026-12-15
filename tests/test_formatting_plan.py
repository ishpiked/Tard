import time
import unittest
from types import SimpleNamespace

from telegram.error import BadRequest

from handlers.guest import GuestEditStream, answer_guest_query
from services.formatting import (
    ReferenceAnswer,
    choose_format,
    render_answer,
)
from services.messaging import RichMessageDraft, send_answer


TABLE = (
    "| Criterion | MongoDB | Supabase |\n"
    "| --- | --- | --- |\n"
    "| Data model | Document database | PostgreSQL and APIs |\n"
    "| Hosting | Self-managed or hosted | Managed service |"
)

STACKED = (
    "**TCP**\n"
    "Reliability: High\n"
    "Speed: Slower\n\n"
    "**UDP**\n"
    "Reliability: Low\n"
    "Speed: Faster"
)


class FakeMessage:
    def __init__(self, text="question"):
        self.text = text
        self.chat_id = 7
        self.message_id = 4
        self.message_thread_id = None
        self.business_connection_id = None
        self.chat = SimpleNamespace(type="private")
        self.replies = []
        self.reply_options = []

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)
        self.reply_options.append(kwargs)


class CapturingBot:
    def __init__(self, reject_rich=False):
        self.calls = []
        self.reject_rich = reject_rich

    async def do_api_request(self, endpoint, parameters):
        self.calls.append({
            "endpoint": endpoint,
            "parameters": parameters,
        })
        if self.reject_rich and endpoint == "sendRichMessage":
            raise BadRequest(
                "Can't parse entities: unsupported rich tag"
            )
        return True


class GuestBot:
    def __init__(self):
        self.calls = []

    async def answer_guest_query(
        self,
        guest_query_id,
        result,
        api_kwargs=None,
        **kwargs,
    ):
        self.calls.append({
            "query_id": guest_query_id,
            "result": result,
            "api_kwargs": api_kwargs,
        })
        return True


class FormatIntentTests(unittest.TestCase):
    def test_request_phrases_resolve_one_plan(self):
        table = choose_format("tcp vs udp make a table of it")
        self.assertEqual(table.intent, "comparison")
        self.assertEqual(table.requested, "table")
        self.assertIn("Answer shape: table", table.model_hint)
        self.assertIn("do not invent", table.model_hint)

        no_table = choose_format("mongodb vs supabase no table pls")
        self.assertEqual(no_table.intent, "comparison")
        self.assertIsNone(no_table.requested)
        self.assertFalse(no_table.allow_table)
        self.assertIn("no table", no_table.model_hint)

        known_table = choose_format("no table pls", known_intent="table")
        self.assertIsNone(known_table.requested)
        self.assertFalse(known_table.allow_table)

        plain = choose_format("just text")
        self.assertEqual(plain.requested, "plain")
        self.assertFalse(plain.allow_table)
        self.assertEqual(plain.reason, "explicit_plain_request")

        shorter = choose_format("make it shorter")
        self.assertTrue(shorter.revision)
        self.assertEqual(shorter.length, "shorter")
        self.assertIsNone(shorter.requested)
        self.assertIn("shorter", shorter.model_hint)

        softer = choose_format("make it a bit shorter")
        self.assertTrue(softer.revision)
        self.assertEqual(softer.length, "shorter")

        comparison_question = choose_format(
            "which is shorter, tcp or udp"
        )
        self.assertFalse(comparison_question.revision)
        self.assertEqual(comparison_question.length, "default")
        self.assertIsNone(comparison_question.reference)

        combined = choose_format("make it shorter in a table")
        self.assertEqual(combined.requested, "table")
        self.assertTrue(combined.revision)
        self.assertIn("Answer shape: table", combined.model_hint)
        self.assertIn("shorter", combined.model_hint)

        previous_bullets = (
            "- Install Python\n"
            "- Create the environment\n"
            "- Activate it"
        )
        revision_plan = choose_format(
            "make it shorter",
            reference=ReferenceAnswer(previous_bullets),
        )
        shortened = render_answer(
            "- Install Python\n- Create the environment",
            plan=revision_plan,
        )
        self.assertIn("<ul>", shortened.rich)
        self.assertNotIn("<ol>", shortened.rich)
        self.assertNotIn("<table>", shortened.rich)

        instructions = choose_format("how do i set up a venv")
        self.assertEqual(instructions.intent, "instructions")
        self.assertIsNone(instructions.requested)

        code = choose_format("python read csv")
        self.assertEqual(code.intent, "code")

        greeting = choose_format("yo")
        self.assertEqual(greeting.intent, "general")
        self.assertEqual(greeting.model_hint, "")

    def test_reference_resolution_prefers_quote_then_reply_then_history(self):
        from services.formatting import resolve_revision_target

        quote_message = SimpleNamespace(
            quote=SimpleNamespace(text="Quoted answer"),
            reply_to_message=SimpleNamespace(text="Replied answer"),
        )
        quote = resolve_revision_target(quote_message, None, "shorter")
        self.assertEqual(quote.text, "Quoted answer")
        self.assertEqual(quote.source, "quote")

        reply_message = SimpleNamespace(
            quote=None,
            reply_to_message=SimpleNamespace(text="Replied answer"),
        )
        reply = resolve_revision_target(reply_message, None, "shorter")
        self.assertEqual(reply.text, "Replied answer")
        self.assertEqual(reply.source, "reply")

        history = [{
            "user": {"role": "user", "content": "question"},
            "assistant": {"role": "assistant", "content": "Earlier answer"},
        }]
        from_history = resolve_revision_target(None, history, "shorter")
        self.assertEqual(from_history.text, "Earlier answer")
        self.assertEqual(from_history.source, "history")

        unrelated = resolve_revision_target(None, history, "hello")
        self.assertIsNone(unrelated)


class BlockNormalizationTests(unittest.TestCase):
    def test_stacked_labels_recover_a_table_only_with_repeated_criteria(self):
        plan = choose_format("tcp vs udp make a table of it")
        rendered = render_answer(STACKED, plan=plan)
        self.assertEqual(rendered.layout, "table")
        self.assertIn("<table>", rendered.rich)
        self.assertIn("<th>TCP</th>", rendered.rich)
        self.assertIn("<th>UDP</th>", rendered.rich)
        self.assertIn("Reliability", rendered.plain)
        self.assertNotIn("**", rendered.rich)

    def test_shorter_revision_keeps_the_reference_table(self):
        reference_table = (
            "| Criterion | A | B | C |\n"
            "| --- | --- | --- | --- |\n"
            "| Cost | 10 | 20 | 30 |"
        )
        plan = choose_format(
            "make it shorter",
            reference=ReferenceAnswer(reference_table),
        )
        rendered = render_answer(reference_table, plan=plan)
        self.assertTrue(plan.revision)
        self.assertEqual(rendered.layout, "table")
        self.assertEqual(
            rendered.layout_reason,
            "revision_preserved_structure",
        )
        self.assertIn("<table>", rendered.rich)

    def test_stacked_labels_with_different_criteria_stay_prose(self):
        plan = choose_format("tcp vs udp")
        rendered = render_answer(
            "**TCP**\n"
            "Reliability: High\n"
            "Speed: Slower\n\n"
            "**UDP**\n"
            "Reliability: Low\n"
            "Loss: Common",
            plan=plan,
        )
        self.assertNotIn("<table>", rendered.rich)
        self.assertIn("Reliability: High", rendered.plain)
        self.assertIn("Loss: Common", rendered.plain)

    def test_prose_without_extractable_rows_stays_prose(self):
        plan = choose_format("put that in a table")
        rendered = render_answer(
            "TCP is reliable and ordered. UDP is faster but unreliable.",
            plan=plan,
        )
        self.assertNotIn("<table>", rendered.rich)
        self.assertEqual(rendered.layout, "plain")
        self.assertIn("TCP is reliable", rendered.plain)

    def test_comparison_request_keeps_a_compact_shared_table(self):
        plan = choose_format("mongodb vs supabase")
        rendered = render_answer(TABLE, plan=plan)
        self.assertEqual(rendered.layout, "table")
        self.assertIn("<table>", rendered.rich)
        self.assertIn("<th>MongoDB</th>", rendered.rich)
        self.assertIn("<th>Supabase</th>", rendered.rich)

    def test_setup_request_normalizes_sentences_to_numbered_steps(self):
        plan = choose_format("how do i set up a venv")
        rendered = render_answer(
            "First, create the environment. Then, activate it. "
            "Finally, install the package.",
            plan=plan,
        )
        self.assertEqual(rendered.layout, "steps")
        self.assertIn("<ol>", rendered.rich)
        self.assertIn("1. First, create the environment.", rendered.plain)
        self.assertIn("3. Finally, install the package.", rendered.plain)

    def test_greeting_stays_conversational(self):
        plan = choose_format("yo")
        rendered = render_answer("Yo. What are we doing?", plan=plan)
        self.assertEqual(rendered.layout, "plain")
        self.assertNotIn("<ul>", rendered.rich)
        self.assertNotIn("<table>", rendered.rich)
        self.assertNotIn("<pre>", rendered.rich)

    def test_long_cell_does_not_flatten_an_explicit_table_request(self):
        plan = choose_format("put that in a table")
        answer = (
            "| Criterion | Option A | Option B |\n"
            "| --- | --- | --- |\n"
            "| Detail | "
            + ("shared detail " * 5).strip()
            + " | short detail |"
        )
        rendered = render_answer(answer, plan=plan)
        self.assertEqual(rendered.layout, "table")
        self.assertIn("<table>", rendered.rich)
        self.assertIn("shared detail", rendered.plain)

    def test_empty_header_table_degrades_only_that_block(self):
        plan = choose_format("put that in a table")
        answer = (
            "Intro paragraph stays.\n\n"
            "| | List | Tuple |\n"
            "| --- | --- | --- |\n"
            "| Hashability | Never hashable | Conditional |"
        )
        with self.assertLogs("services.formatting", level="INFO") as logs:
            rendered = render_answer(answer, plan=plan)

        self.assertIn("Intro paragraph stays.", rendered.rich)
        self.assertNotIn("<table>", rendered.rich)
        self.assertEqual(rendered.layout, "labeled_rows")
        self.assertEqual(
            rendered.layout_reason,
            "explicit_table_empty_header",
        )
        self.assertIn("<b>Hashability</b>", rendered.rich)
        self.assertIn("<b>List:</b>", rendered.rich)
        self.assertIn("Conditional", rendered.plain)
        self.assertTrue(any(
            "explicit_table_empty_header" in line
            for line in logs.output
        ))

    def test_no_table_override_degrades_table_without_losing_facts(self):
        plan = choose_format("no table pls")
        rendered = render_answer(TABLE, plan=plan)
        self.assertEqual(rendered.layout, "labeled_rows")
        self.assertEqual(rendered.layout_reason, "explicit_no_table")
        self.assertNotIn("<table>", rendered.rich)
        self.assertIn("<b>Data model</b>", rendered.rich)
        self.assertIn("PostgreSQL and APIs", rendered.plain)

    def test_pivot_table_renders_each_criterion_once(self):
        plan = choose_format("no table pls")
        answer = (
            "| Alternative | Speed | Cost |\n"
            "| --- | --- | --- |\n"
            "| A | Fast | 10 |\n"
            "| B | Slow | 20 |"
        )
        rendered = render_answer(answer, plan=plan)
        self.assertEqual(
            rendered.rich.count("<b>Speed</b>"),
            1,
        )
        self.assertEqual(
            rendered.rich.count("<b>Cost</b>"),
            1,
        )
        self.assertIn("<b>A:</b> Fast", rendered.rich)
        self.assertIn("<b>B:</b> Slow", rendered.rich)
        self.assertIn("<b>A:</b> 10", rendered.rich)
        self.assertIn("<b>B:</b> 20", rendered.rich)

    def test_code_and_explanation_survive_normalization(self):
        plan = choose_format("python read csv")
        answer = (
            "Use the csv module.\n\n"
            "```python\n"
            "import csv\n"
            "with open('data.csv') as file:\n"
            "    print(list(csv.reader(file)))\n"
            "```"
        )
        rendered = render_answer(answer, plan=plan)
        self.assertEqual(rendered.layout, "code_first")
        self.assertIn("Use the csv module.", rendered.rich)
        self.assertIn('<pre><code class="language-python">', rendered.rich)
        self.assertIn("import csv", rendered.plain)
        self.assertLess(
            rendered.rich.index("Use the csv module."),
            rendered.rich.index("<pre><code"),
        )

    def test_inline_citation_replaces_duplicate_sources_section(self):
        plan = choose_format("what happened")
        answer = (
            "The release is current [1].\n\n"
            "Sources:\n"
            "[1] https://docs.example.test/releases"
        )
        rendered = render_answer(
            answer,
            plan=plan,
            sources={
                "1": {
                    "url": "https://docs.example.test/releases",
                    "title": "Official release notes",
                },
            },
        )
        self.assertEqual(
            rendered.rich.count(
                'href="https://docs.example.test/releases"'
            ),
            1,
        )
        self.assertNotIn("Sources:", rendered.plain)
        self.assertIn("[1]", rendered.plain)


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_table_request_delivers_one_native_rich_payload(self):
        bot = CapturingBot()
        message = FakeMessage("tcp vs udp make a table of it")
        plan = choose_format(message.text)

        await send_answer(message, STACKED, bot, plan=plan)

        self.assertEqual(
            [call["endpoint"] for call in bot.calls],
            ["sendRichMessage"],
        )
        html = bot.calls[0]["parameters"]["rich_message"]["html"]
        self.assertIn("<table>", html)
        self.assertIn("<th>TCP</th>", html)
        self.assertEqual(message.replies, [])

    async def test_no_table_fallback_keeps_labeled_sections(self):
        bot = CapturingBot(reject_rich=True)
        message = FakeMessage("no table pls")
        plan = choose_format(message.text)

        await send_answer(message, TABLE, bot, plan=plan)

        self.assertEqual(len(message.replies), 1)
        delivered = message.replies[0]
        self.assertEqual(message.reply_options[0]["parse_mode"], "HTML")
        self.assertNotIn("<table>", delivered)
        self.assertIn("<b>Data model</b>", delivered)
        self.assertIn("PostgreSQL and APIs", delivered)

    async def test_final_draft_and_final_delivery_use_the_same_plan(self):
        bot = CapturingBot()
        message = FakeMessage("tcp vs udp make a table of it")
        plan = choose_format(message.text)
        draft = RichMessageDraft(
            message,
            bot,
            time.perf_counter(),
            request=message.text,
            plan=plan,
        )

        await draft.add_text(TABLE)
        await draft.finish()
        await draft.run()
        await send_answer(message, TABLE, bot, plan=plan)

        draft_calls = [
            call for call in bot.calls
            if call["endpoint"] == "sendRichMessageDraft"
        ]
        self.assertEqual(len(draft_calls), 1)
        self.assertIn(
            "<table>",
            draft_calls[0]["parameters"]["rich_message"]["html"],
        )
        final_calls = [
            call for call in bot.calls
            if call["endpoint"] == "sendRichMessage"
        ]
        self.assertEqual(len(final_calls), 1)
        self.assertIn(
            "<table>",
            final_calls[0]["parameters"]["rich_message"]["html"],
        )

    async def test_guest_table_request_delivers_native_rich_payload(self):
        bot = GuestBot()
        update = SimpleNamespace(
            guest_message=SimpleNamespace(guest_query_id="query-id"),
            update_id=9,
        )
        context = SimpleNamespace(bot=bot)
        plan = choose_format("tcp vs udp make a table of it")

        await answer_guest_query(
            update,
            context,
            STACKED,
            request="tcp vs udp make a table of it",
            plan=plan,
        )

        rich = bot.calls[0]["api_kwargs"]["result"][
            "input_message_content"
        ]["rich_message"]["html"]
        self.assertIn("<table>", rich)
        self.assertIn("<th>TCP</th>", rich)

    async def test_guest_stream_final_edit_keeps_table_plan(self):
        transport = GuestStreamTransport()
        plan = choose_format("tcp vs udp make a table of it")
        stream = GuestEditStream(
            transport,
            "guest-inline-id",
            request="tcp vs udp make a table of it",
            plan=plan,
        )

        await stream.finish(STACKED, plan=plan)
        self.assertTrue(await stream._edit_final())

        self.assertEqual(len(transport.calls), 1)
        rich = transport.calls[-1]["rich"]
        self.assertIn("<table>", rich)
        self.assertIn("<th>TCP</th>", rich)


class GuestStreamTransport:
    def __init__(self):
        self.calls = []

    async def edit_message_text(
        self,
        text,
        inline_message_id,
        api_kwargs=None,
        **kwargs,
    ):
        self.calls.append({
            "text": text,
            "inline_message_id": inline_message_id,
            "rich": (api_kwargs or {}).get("rich_message", {}).get("html"),
        })
        return True


if __name__ == "__main__":
    unittest.main()
