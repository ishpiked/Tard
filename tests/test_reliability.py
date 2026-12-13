import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from telegram.error import BadRequest, TimedOut

from config.sources import CURATED_FEEDS
from handlers.guest import answer_guest_query
from services.messaging import render_answer
from services.request import current, Request, NO_NEWS
from services.routing import RouteKind, Route, route_message
from services.web import WebService, LocalIndex, Document


class Reliability(unittest.IsolatedAsyncioTestCase):
    def test_routes(self):
        update = SimpleNamespace(effective_message=object())
        for text, kind in [
            ("https://bbc.com/news", RouteKind.READ_URL),
            ("https://reddit.com/r/rewrite", RouteKind.READ_URL),
            ("rewrite the news today https://example.org", RouteKind.CHAT),
            ("what\u2019s the news today?", RouteKind.HEADLINES),
            ("latest headlines", RouteKind.HEADLINES),
            ("latest weather in Delhi", RouteKind.SEARCH),
        ]:
            self.assertEqual(route_message(update, text).kind, kind)

    def test_legacy_audit(self):
        with tempfile.TemporaryDirectory() as folder:
            index = LocalIndex(Path(folder) / "test.db")
            index.initialize()
            feed = CURATED_FEEDS[0]
            for title, source, quality in [
                ("Approved", feed.title, feed.quality), ("Confidential", "example.org", 0.8)
            ]:
                index.upsert(Document(title, title, "https://example.org/" + title,
                                      source, quality, "", "", "article"))
            index.enqueue_discoveries([("https://example.org/Confidential", "user-shared", 0)])
            with sqlite3.connect(index.path) as db:
                db.execute("DELETE FROM migrations")
            db.close()
            index.initialize()
            self.assertEqual(index.pages_indexed_count(), 1)
            self.assertTrue(index.search("Approved"))
            self.assertFalse(index.search("Confidential"))
            self.assertIsNone(index.claim_next_discovery())

    async def test_headline_refresh(self):
        with tempfile.TemporaryDirectory() as folder:
            service = WebService(Path(folder) / "test.db", CURATED_FEEDS[:1])
            service.index.initialize()

            async def refresh(*args):
                now = datetime.now(timezone.utc)
                for i, delta in enumerate((0, 0, -2, 2)):
                    stamp = (now + timedelta(days=delta)).isoformat()
                    service.index.upsert(Document(
                        "Same" if not delta else str(delta), "Story", f"https://example.org/{i}",
                        "News", 1, stamp, now.isoformat(), "article",
                    ))

            service._crawl_feed = AsyncMock(side_effect=refresh)
            result = await service.retrieve(Route(RouteKind.HEADLINES))
            self.assertEqual([d.title for d in result.documents], ["Same"])
            await service.close()
            generator = AsyncMock()
            self.assertEqual(await Request("test").generate(
                generator, None, [], Route(RouteKind.HEADLINES), None,
            ), NO_NEWS)
            generator.assert_not_called()

    def test_sources_are_request_scoped(self):
        token = current.set(Request("test", sources={"S1": "https://example.org/real"}))
        try:
            for draft in (True, False):
                html = render_answer("News [S1](https://fake.org) [S99] [bad](https://bad.org) ",
                                     streaming=draft)
                self.assertIn("https://example.org/real", html)
                self.assertNotIn("fake.org", html)
                self.assertNotIn("bad.org", html)
                self.assertNotIn("S99", html)
        finally:
            current.reset(token)

    async def test_guest_no_retry(self):
        update = SimpleNamespace(update_id=1, guest_message=SimpleNamespace(guest_query_id="q"))
        for error in (BadRequest("query is too old"), TimedOut()):
            bot = SimpleNamespace(answer_guest_query=AsyncMock(side_effect=error))
            with self.assertRaises(type(error)):
                await answer_guest_query(update, SimpleNamespace(bot=bot), "Hi")
            self.assertEqual(bot.answer_guest_query.await_count, 1)
