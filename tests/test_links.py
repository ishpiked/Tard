"""Comprehensive deterministic tests for link reading, Reddit OAuth, adaptive research,
evidence budgeting, verifiable citations, and draft handoff.
"""

from __future__ import annotations

import asyncio
import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from telegram import Bot, MessageEntity, Update

from services.search import (
    SearchClient,
    SearchOutcome,
    SearchResult,
    _canonical_url,
    build_search_request,
    format_search_evidence,
    resolve_search_citations,
)

REPORTED_REDDIT_URL = (
    "https://www.reddit.com/r/nosleep/comments/1azs02y/"
    "let_me_tell_you_what_i_saw_in_the_appalachian/"
)

# Deterministic synthetic fixture mirroring a long multi-part story with distinct
# opening, middle, and ending details (verified outside model prompts).
_STORY_OPENING = (
    "We hiked three miles past the old ridge marker before dusk settled over the "
    "Appalachian trail. Everyone joked about the wind humming through the pines "
    "until we realized the birds had gone completely quiet."
)
_STORY_MIDDLE = (
    " ".join(
        f"Paragraph {i}: We kept watch beside the creek and heard heavy footsteps circling "
        "just beyond the treeline while the lantern flickered against the fog."
        for i in range(1, 22)
    )
    + "\n\nThe next morning we discovered the tent was torn straight down the side "
    "like a giant damaged tent flap peeled open from the outside, with muddy prints "
    "stopping right at our boots."
)
_STORY_ENDING = (
    "We packed up in silence and never stopped moving until we hit the ranger station "
    "road. Looking back at the way it echoed our own voices from the ridge, the only "
    "name I can give it is the Goatman."
)
STORY_FULL_TEXT = f"{_STORY_OPENING}\n\n{_STORY_MIDDLE}\n\n{_STORY_ENDING}"


class Stage1PlannerAndURLExtractionTests(unittest.TestCase):
    def test_planner_module_exists_and_handles_balanced_parens_tracking_and_hn_ids(self):
        from services.planner import canonicalize_url, extract_public_urls, plan_request

        # Balanced parentheses preserved, trailing sentence punctuation stripped.
        urls, skipped = extract_public_urls(
            "Check https://en.wikipedia.org/wiki/Python_(programming_language). "
            "Also https://news.ycombinator.com/item?id=111 and "
            "https://news.ycombinator.com/item?id=222 and "
            "https://example.com/post?a=1&utm_source=twitter&fbclid=abc123 "
            "and https://example.com/post?a=1&utm_medium=email",
            max_urls=5,
        )
        self.assertIn("https://en.wikipedia.org/wiki/Python_(programming_language)", urls)
        self.assertIn("https://news.ycombinator.com/item?id=111", urls)
        self.assertIn("https://news.ycombinator.com/item?id=222", urls)
        # Tracking variants collapse to one canonical target while distinct HN IDs stay separate.
        self.assertEqual(len([u for u in urls if "example.com/post" in u]), 1)
        self.assertNotEqual(
            canonicalize_url("https://news.ycombinator.com/item?id=111"),
            canonicalize_url("https://news.ycombinator.com/item?id=222"),
        )
        self.assertEqual(skipped, ())

    def test_planner_offline_before_url_and_multi_url_cap(self):
        from services.planner import plan_request

        # Offline instruction must block URL fetching BEFORE routing.
        offline = plan_request(None, f"Stay offline, do not open {REPORTED_REDDIT_URL}")
        self.assertTrue(offline.offline)
        self.assertEqual(offline.urls, ())
        self.assertIsNone(offline.search_request)

        code_only = plan_request(None, "Write code only: fetch https://example.com/api")
        self.assertTrue(code_only.offline)
        self.assertIsNone(code_only.search_request)

        # At least 3 safe links preserved concurrently; extras reported as skipped.
        text = " ".join(f"https://example.org/p{i}" for i in range(1, 7))
        plan = plan_request(None, text, max_urls=4)
        self.assertEqual(len(plan.urls), 4)
        self.assertEqual(len(plan.skipped_urls), 2)
        self.assertEqual(plan.operation, "compare_links")

    def test_planner_extracts_utf16_text_link_entities_and_reply_links(self):
        from services.planner import plan_request

        bot = Bot("99:TEST_TOKEN")
        # Emoji is 2 UTF-16 code units before "read this"
        msg_text = "😀 read this"
        offset = len("😀 ".encode("utf-16-le")) // 2
        length = len("read this".encode("utf-16-le")) // 2
        update = Update.de_json({
            "update_id": 1,
            "message": {
                "message_id": 10,
                "date": 100,
                "chat": {"id": 5, "type": "private"},
                "from": {"id": 1, "is_bot": False, "first_name": "Sam"},
                "text": msg_text,
                "entities": [{
                    "type": "text_link",
                    "offset": offset,
                    "length": length,
                    "url": "https://example.org/hidden-article",
                }],
            },
        }, bot)
        plan = plan_request(update.effective_message, msg_text)
        self.assertEqual(plan.urls, ("https://example.org/hidden-article",))
        self.assertEqual(plan.operation, "answer_document")

        # Reply "@tard summarize this" to a parent message containing a link.
        reply_update = Update.de_json({
            "update_id": 2,
            "message": {
                "message_id": 12,
                "date": 110,
                "chat": {"id": -100, "type": "supergroup"},
                "from": {"id": 2, "is_bot": False, "first_name": "Ben"},
                "text": "@tard summarize this",
                "reply_to_message": {
                    "message_id": 11,
                    "date": 105,
                    "chat": {"id": -100, "type": "supergroup"},
                    "from": {"id": 1, "is_bot": False, "first_name": "Sam"},
                    "text": REPORTED_REDDIT_URL,
                },
            },
        }, bot)
        reply_plan = plan_request(reply_update.effective_message, "summarize this", bot_username="TheTardBot")
        self.assertEqual(reply_plan.urls, (REPORTED_REDDIT_URL,))
        self.assertTrue(reply_plan.is_reply_target)
        self.assertEqual(reply_plan.operation, "read_urls")


class Stage2DirectRetrievalAndRedditTests(unittest.IsolatedAsyncioTestCase):
    async def test_reddit_preserves_full_post_verifies_id_and_separates_comments(self):
        from services.reddit import RedditClient, parse_reddit_target

        # Short link, canonical, and comment permalink parsing.
        self.assertEqual(parse_reddit_target(REPORTED_REDDIT_URL)[0], "1azs02y")
        self.assertEqual(parse_reddit_target("https://redd.it/1azs02y")[0], "1azs02y")
        self.assertEqual(parse_reddit_target("https://www.reddit.com/comments/1azs02y")[0], "1azs02y")
        self.assertEqual(
            parse_reddit_target("https://old.reddit.com/r/nosleep/comments/1azs02y/slug/cmt99/")[0],
            "1azs02y",
        )

        comment_calls = []

        async def handler(request):
            if request.url.path == "/api/v1/access_token":
                return httpx.Response(200, json={"access_token": "tok1", "expires_in": 3600})
            if request.url.path.startswith("/r/nosleep/comments/1azs02y"):
                comment_calls.append(dict(request.url.params))
                return httpx.Response(200, json=[
                    {"data": {"children": [{"kind": "t3", "data": {
                        "id": "1azs02y",
                        "title": "Let me tell you what I saw in the Appalachian",
                        "subreddit_name_prefixed": "r/nosleep",
                        "permalink": "/r/nosleep/comments/1azs02y/let_me_tell_you_what_i_saw_in_the_appalachian/",
                        "selftext": STORY_FULL_TEXT,
                        "author": "hiker_op",
                        "score": 412,
                        "num_comments": 45,
                        "created_utc": 1709000000,
                        "over_18": False,
                    }}]}},
                    {"data": {"children": [{"kind": "t1", "data": {
                        "author": "skeptic",
                        "body": "It was obviously just a bear, not a Goatman.",
                        "score": 99,
                    }}]}},
                ])
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = RedditClient("cid", "csec", http_client=http)
        try:
            deadline = asyncio.get_running_loop().time() + 5.0
            doc = await client.fetch_document(REPORTED_REDDIT_URL, deadline, include_comments=False)
            self.assertEqual(doc.status, "full")
            self.assertEqual(doc.coverage, "full")
            self.assertIn("damaged tent", doc.body)
            self.assertIn("Goatman", doc.body)
            self.assertEqual(doc.comments, ())
            self.assertEqual(doc.author, "hiker_op")
            self.assertNotIn("obviously just a bear", doc.body)
            self.assertEqual(comment_calls[-1].get("limit"), "0")

            # Mismatched post ID must be rejected.
            async def wrong_id_handler(request):
                if request.url.path == "/api/v1/access_token":
                    return httpx.Response(200, json={"access_token": "tok1", "expires_in": 3600})
                return httpx.Response(200, json=[
                    {"data": {"children": [{"kind": "t3", "data": {
                        "id": "zzzzzz",
                        "title": "Different post",
                        "selftext": "Wrong story body.",
                    }}]}},
                ])
            wrong_http = httpx.AsyncClient(transport=httpx.MockTransport(wrong_id_handler))
            wrong_client = RedditClient("cid", "csec", http_client=wrong_http)
            try:
                bad_doc = await wrong_client.fetch_document(REPORTED_REDDIT_URL, deadline)
                self.assertEqual(bad_doc.status, "inaccessible")
                self.assertEqual(bad_doc.failure_reason, "id_mismatch")
            finally:
                await wrong_http.aclose()
        finally:
            await http.aclose()

    async def test_reddit_expired_token_retries_once_and_distinct_error_statuses(self):
        from services.reddit import RedditClient

        token_count = 0
        post_count = 0

        async def retry_handler(request):
            nonlocal token_count, post_count
            if request.url.path == "/api/v1/access_token":
                token_count += 1
                return httpx.Response(200, json={"access_token": f"tok{token_count}", "expires_in": 3600})
            post_count += 1
            if post_count == 1:
                return httpx.Response(401)
            return httpx.Response(200, json=[
                {"data": {"children": [{"kind": "t3", "data": {
                    "id": "1azs02y",
                    "title": "Recovered after refresh",
                    "selftext": "Full body after OAuth refresh.",
                    "over_18": False,
                }}]}},
            ])

        http = httpx.AsyncClient(transport=httpx.MockTransport(retry_handler))
        client = RedditClient("cid", "csec", http_client=http)
        try:
            doc = await client.fetch_document(REPORTED_REDDIT_URL, asyncio.get_running_loop().time() + 5.0)
            self.assertEqual(doc.status, "full")
            self.assertEqual(token_count, 2)
            self.assertEqual(post_count, 2)
        finally:
            await http.aclose()

        # Distinct statuses for 403, 429, 404, removed, deleted, timeout, unconfigured.
        for label, resp, expected_status in (
            ("forbidden", httpx.Response(403), "restricted"),
            ("rate_limit", httpx.Response(429, headers={"Retry-After": "99"}), "rate_limited"),
            ("not_found", httpx.Response(404), "not_found"),
            ("removed", httpx.Response(200, json=[{"data": {"children": [{"kind": "t3", "data": {"id": "1azs02y", "title": "Story", "selftext": "[removed]", "removed_by_category": "moderator"}}]}}]), "removed"),
            ("deleted", httpx.Response(200, json=[{"data": {"children": [{"kind": "t3", "data": {"id": "1azs02y", "title": "Story", "selftext": "[deleted]", "author": "[deleted]"}}]}}]), "deleted"),
        ):
            with self.subTest(case=label):
                async def err_handler(request, _resp=resp):
                    if request.url.path == "/api/v1/access_token":
                        return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
                    return _resp
                eh = httpx.AsyncClient(transport=httpx.MockTransport(err_handler))
                ec = RedditClient("cid", "csec", http_client=eh)
                try:
                    d = await ec.fetch_document(REPORTED_REDDIT_URL, asyncio.get_running_loop().time() + 5.0)
                    self.assertEqual(d.status, expected_status)
                finally:
                    await eh.aclose()

    def test_pdf_extraction_distinguishes_text_encrypted_and_scanned(self):
        from services.crawler import extract_pdf_document

        # Minimal uncompressed text PDF fixture.
        simple_pdf = (
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog >>\nendobj\n"
            b"2 0 obj\n<< /Length 48 >>\nstream\nBT (Hello from page one report) Tj ET\nendstream\nendobj\n"
            b"%%EOF\n"
        )
        doc = extract_pdf_document(simple_pdf, "https://example.org/report.pdf")
        self.assertEqual(doc.status, "full")
        self.assertIn("Hello from page one report", doc.body)
        self.assertIn("[Page 1]", doc.body)

        encrypted_pdf = b"%PDF-1.7\n1 0 obj\n<< /Encrypt 2 0 R >>\nendobj\n%%EOF\n"
        enc_doc = extract_pdf_document(encrypted_pdf, "https://example.org/secret.pdf")
        self.assertEqual(enc_doc.status, "encrypted")

        scanned_pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Page /Subtype /Image >>\nendobj\n%%EOF\n"
        scan_doc = extract_pdf_document(scanned_pdf, "https://example.org/scan.pdf")
        self.assertEqual(scan_doc.status, "scanned")

    def test_reddit_unconfigured_failure_uses_exact_user_message(self):
        from services.search import reddit_failure_message

        msg = reddit_failure_message("unconfigured")
        self.assertEqual(
            msg,
            "I couldn’t read the Reddit post. Paste the story here and I’ll summarize it.",
        )


class Stage3To6EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_exact_reddit_story_end_to_end_preserves_opening_middle_ending(self):
        from handlers.chat import chat
        from services.reddit import RedditClient

        async def reddit_handler(request):
            if request.url.path == "/api/v1/access_token":
                return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
            if request.url.path.startswith("/r/nosleep/comments/1azs02y"):
                return httpx.Response(200, json=[
                    {"data": {"children": [{"kind": "t3", "data": {
                        "id": "1azs02y",
                        "title": "Let me tell you what I saw in the Appalachian",
                        "subreddit_name_prefixed": "r/nosleep",
                        "permalink": "/r/nosleep/comments/1azs02y/let_me_tell_you_what_i_saw_in_the_appalachian/",
                        "selftext": STORY_FULL_TEXT,
                        "author": "hiker_op",
                        "score": 500,
                        "num_comments": 20,
                        "created_utc": 1709000000,
                        "over_18": False,
                    }}]}},
                    {"data": {"children": [{"kind": "t1", "data": {
                        "author": "contrarian",
                        "body": "No Goatman here, totally fake bear story.",
                        "score": 50,
                    }}]}},
                ])
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(reddit_handler))
        reddit = RedditClient("cid", "csec", http_client=http)
        search_client = SearchClient(
            api_key="k",
            base_url="https://rasp.example",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(503))),
            enable_direct_crawl=False,
            enable_fallbacks=False,
            reddit_client=reddit,
        )
        bot = Bot("99:TEST_TOKEN")
        captured = []

        async def fake_generate(messages, *args, **kwargs):
            captured.append(messages)
            return "Summary of the post [1]."

        try:
            # 1. Bare Reddit URL in DM reads full story (opening + damaged tent + Goatman).
            dm_update = Update.de_json({
                "update_id": 100,
                "message": {
                    "message_id": 100,
                    "date": 1000,
                    "chat": {"id": 42, "type": "private"},
                    "from": {"id": 1, "is_bot": False, "first_name": "Spike"},
                    "text": REPORTED_REDDIT_URL,
                },
            }, bot)
            app = SimpleNamespace(bot_data={"model_client": object(), "search_client": search_client})
            ctx = SimpleNamespace(bot=SimpleNamespace(id=99, username="TheTardBot"), chat_data={}, application=app)
            sent = AsyncMock(return_value=())
            with (
                patch("handlers.chat._show_typing", AsyncMock()),
                patch("handlers.chat.generate_answer", fake_generate),
                patch("handlers.chat.send_answer", sent),
            ):
                await chat(dm_update, ctx)
            evidence = captured[0][-1]["content"]
            self.assertIn("old ridge marker", evidence)
            self.assertIn("damaged tent", evidence)
            self.assertIn("Goatman", evidence)
            self.assertNotIn("totally fake bear story", evidence)

            # 2. Passive link in group makes zero requests.
            passive_update = Update.de_json({
                "update_id": 101,
                "message": {
                    "message_id": 101,
                    "date": 1001,
                    "chat": {"id": -500, "type": "supergroup"},
                    "from": {"id": 1, "is_bot": False, "first_name": "Spike"},
                    "text": REPORTED_REDDIT_URL,
                },
            }, bot)
            with patch("handlers.chat.generate_answer", AsyncMock()) as gen_passive:
                await chat(passive_update, ctx)
            gen_passive.assert_not_awaited()

            # 3. Addressed reply "@tard summarize this" reads parent post once.
            reply_update = Update.de_json({
                "update_id": 102,
                "message": {
                    "message_id": 102,
                    "date": 1002,
                    "chat": {"id": -500, "type": "supergroup"},
                    "from": {"id": 2, "is_bot": False, "first_name": "Ben"},
                    "text": "@tard summarize this",
                    "reply_to_message": {
                        "message_id": 101,
                        "date": 1001,
                        "chat": {"id": -500, "type": "supergroup"},
                        "from": {"id": 1, "is_bot": False, "first_name": "Spike"},
                        "text": REPORTED_REDDIT_URL,
                    },
                },
            }, bot)
            captured.clear()
            with (
                patch("handlers.chat._show_typing", AsyncMock()),
                patch("handlers.chat.generate_answer", fake_generate),
                patch("handlers.chat.send_answer", sent),
            ):
                await chat(reply_update, ctx)
            self.assertEqual(len(captured), 1)
            reply_ev = captured[0][-1]["content"]
            self.assertIn("damaged tent", reply_ev)
            self.assertIn("Goatman", reply_ev)
        finally:
            await search_client.close()
            await http.aclose()

    async def test_three_urls_one_blocked_keeps_readable_pages_and_validates_rasp_link(self):
        from services.crawler import WebCrawler

        async def handler(request):
            if request.url.path == "/ok1":
                return httpx.Response(200, headers={"content-type": "text/html"}, text="<article><h1>One</h1><p>" + "Alpha article details. " * 10 + "</p></article>")
            if request.url.path == "/ok2":
                return httpx.Response(200, headers={"content-type": "text/html"}, text="<article><h1>Two</h1><p>" + "Beta article details. " * 10 + "</p></article>")
            if request.url.path == "/blocked":
                return httpx.Response(403)
            # Rasp HTTP 200 with error dict must be rejected cleanly.
            if request.url.host == "rasp.example" and "blocked" in str(request.url):
                return httpx.Response(200, json={"error": "Access denied"})
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        crawler = WebCrawler(http_client=http, verify_dns=False)
        client = SearchClient(
            api_key="k",
            base_url="https://rasp.example",
            http_client=http,
            enable_direct_crawl=True,
            enable_fallbacks=False,
            crawler=crawler,
        )
        try:
            req = build_search_request("Compare https://site.example/ok1 https://site.example/blocked https://site.example/ok2")
            outcome = await client.search(req)
            self.assertEqual(outcome.status, "ok")
            self.assertEqual(len(outcome.results), 2)
            self.assertTrue(outcome.partial)
            self.assertEqual(len(outcome.url_outcomes), 3)
            self.assertEqual([r.url for r in outcome.results], ["https://site.example/ok1", "https://site.example/ok2"])
        finally:
            await client.close()

    async def test_eight_long_sources_fit_within_model_budget(self):
        from services.budget import check_input_budget
        from services.search import WebLookup

        long_results = tuple(
            SearchResult(
                title=f"Long Source {i}",
                url=f"https://example{i}.test/article",
                content=("Detailed verified evidence paragraph about the topic. " * 80),
                source_id=str(i),
            )
            for i in range(1, 9)
        )
        outcome = SearchOutcome("ok", long_results, "research topic")
        fake_client = SimpleNamespace(search=AsyncMock(return_value=outcome))
        req = build_search_request("research topic")
        lookup = WebLookup(fake_client, req, None)
        messages = [
            {"role": "system", "content": "S" * 13116},
            {"role": "user", "content": "Summarize all eight sources."},
        ]
        err = await lookup.prefetch(messages)
        self.assertIsNone(err)
        ok, reason = check_input_budget(messages)
        self.assertTrue(ok, f"Exceeded budget: {reason}")

    def test_citations_resolve_valid_ids_reject_fabricated_and_keep_code(self):
        from services.formatting import format_answer
        from services.messaging import is_valid_rich_html

        outcome = SearchOutcome(
            "ok",
            (
                SearchResult("Official Docs", "https://docs.example.test/spec", "Verified spec.", source_id="1"),
                SearchResult("Unused Page", "https://unused.example.test/p", "Not used.", source_id="2"),
            ),
            "spec check",
        )
        raw = "Confirmed in [1] during [2026]. Ignore [99] and https://evil.test. Code: `items[1]`"
        resolved = resolve_search_citations(raw, outcome)
        self.assertIn("[1](https://docs.example.test/spec)", resolved)
        self.assertIn("[2026]", resolved)
        self.assertIn("`items[1]`", resolved)
        self.assertNotIn("[99]", resolved)
        self.assertNotIn("evil.test", resolved)
        self.assertNotIn("unused.example.test", resolved)
        html = format_answer(resolved)
        self.assertTrue(is_valid_rich_html(html))
        self.assertIn('<a href="https://docs.example.test/spec">1</a>', html.replace(">1<", ">1<"))

    def test_adaptive_research_keeps_simple_facts_focused(self):
        from services.research import should_swarm_research

        self.assertFalse(should_swarm_research(build_search_request("what's the price of TON")))
        self.assertFalse(should_swarm_research(build_search_request("who is the ceo of google")))
        self.assertTrue(should_swarm_research(build_search_request("Compare FastAPI vs Litestar")))
        self.assertTrue(should_swarm_research(build_search_request("What are today's headlines?")))
        self.assertTrue(should_swarm_research(build_search_request("Do deep research on battery recycling")))


if __name__ == "__main__":
    unittest.main()
