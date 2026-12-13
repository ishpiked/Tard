import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from services.fetch import FetchError, FetchResponse
from services.reddit import DataAPI
from services.routing import route_message
from services.web import MAX_DOCUMENT_CHARS, WebService

POST = "https://www.reddit.com/r/example/comments/abc123/hello/"
COMMENT = POST + "c1/"


class RedditTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.fetcher = SimpleNamespace(fetch=AsyncMock(), close=AsyncMock())
        self.web = WebService(Path(folder.name) / "test.db", (), self.fetcher)
        self.addAsyncCleanup(self.web.close)
        self.update = SimpleNamespace(effective_message=object())
        self.post = {"id": "abc123", "title": "A title", "selftext": "The post body.",
                     "author": "writer", "permalink": POST}
        self.comments = [{"kind": "t1", "data": {
            "id": f"c{i}", "body": f"Comment number {i}", "author": "visitor",
            "permalink": POST + f"c{i}/",
        }} for i in range(1, 11)]

    def payload(self):
        return [{"data": {"children": [{"data": self.post}]}},
                {"data": {"children": self.comments}}]

    async def get(self, text=POST, previous=None):
        route = route_message(self.update, text, previous_thread=previous)
        return await self.web.retrieve(route)

    async def test_oauth_post_followup_and_target(self):
        requests = []
        self.fetcher.fetch.side_effect = FetchError("robots_denied")

        def respond(request):
            requests.append(request)
            self.assertEqual(request.url.host, "oauth.reddit.com")
            self.assertEqual(request.url.path, "/comments/abc123")
            self.assertEqual(request.headers["authorization"], "Bearer test")
            self.assertNotIn("secret", str(request.url))
            return httpx.Response(200, json=self.payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            self.web.reddit_api = DataAPI(client, "test", "test-agent")
            post = await self.get(POST + "?tracking=secret")
            self.assertEqual(len(post.documents), 1)
            self.assertEqual(post.thread_url, POST)
            self.assertEqual(post.documents[0].body, "The post body.")
            self.assertNotIn("visitor", post.evidence_message())

            self.web.reddit_api.next_call = 0
            discussion = await self.get("What do the comments say?", post.thread_url)
            self.assertEqual(len(discussion.documents), 6)
            self.assertEqual(discussion.documents[1].url, COMMENT)
            self.assertIn("Partial thread", discussion.note)
            self.assertIn("reddit_comment", discussion.evidence_message())

            self.web.reddit_api.next_call = 0
            comment = await self.get(COMMENT)
            self.assertEqual(len(comment.documents), 2)
            self.assertEqual(comment.documents[1].citation_url, COMMENT)
            self.assertEqual(requests[-1].url.params["comment"], "c1")
            self.assertEqual(self.fetcher.fetch.await_count, 3)

    async def test_public_html(self):
        html = b"""
        <shreddit-post post-title="Hello" author="writer">
        <div slot="text-body"><p>The actual post.</p></div>
        </shreddit-post><div>Page navigation</div>
        <shreddit-comment thingid="t1_c1" author="commenter"
          permalink="/r/example/comments/abc123/hello/c1/">
        <div slot="comment"><p>Another view</p></div></shreddit-comment>
        """
        self.fetcher.fetch.return_value = FetchResponse(POST, 200, {}, html)
        result = await self.get("Read the discussion " + POST)
        self.assertEqual([d.body for d in result.documents], ["The actual post.", "Another view"])
        self.assertEqual(result.documents[1].url, COMMENT)

    async def test_removed_title_only_and_wrong_post(self):
        for body, phrase in [("[removed]", "removed"), ("[deleted]", "deleted"), ("", "body")]:
            self.post["selftext"] = body
            self.fetcher.fetch.return_value = FetchResponse(
                POST, 200, {}, json.dumps(self.payload()).encode(),
            )
            result = await self.get()
            self.assertFalse(result.documents)
            self.assertIn(phrase, result.note)
        self.post.update(id="different", selftext="Wrong post")
        self.fetcher.fetch.return_value = FetchResponse(
            POST, 200, {}, json.dumps(self.payload()).encode(),
        )
        self.assertFalse((await self.get()).documents)

    async def test_truncated_original_post_is_reported_as_partial(self):
        self.post["selftext"] = "x" * (MAX_DOCUMENT_CHARS + 1)
        self.fetcher.fetch.side_effect = FetchError("robots_denied")

        async def respond(request):
            return httpx.Response(200, json=self.payload())

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            self.web.reddit_api = DataAPI(client, "test", "test-agent")
            result = await self.get("Summarize this " + POST)

        self.assertLess(len(result.documents[0].body), MAX_DOCUMENT_CHARS)
        self.assertEqual(result.documents[0].read_status, "partial_text")
        self.assertIn("Partial original post", result.note)

    async def test_oauth_rate_limit_is_not_reported_as_access_block(self):
        async def respond(request):
            return httpx.Response(429)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            api = DataAPI(client, "test", "test-agent")
            with self.assertRaises(FetchError) as error:
                await api.load("abc123", None, False)

        self.assertEqual(error.exception.reason, "reddit_rate_limit")

    async def test_blocked_never_calls_reader(self):
        self.web.reader = SimpleNamespace(read=AsyncMock())
        self.fetcher.fetch.side_effect = FetchError("robots_denied")
        result = await self.get()
        self.assertFalse(result.documents)
        self.assertIn("robots policy disallows", result.note)
        followup = await self.get("And the discussion?", result.thread_url)
        self.assertFalse(followup.documents)
        self.assertIn("robots policy disallows", followup.note)
        self.web.reader.read.assert_not_awaited()
