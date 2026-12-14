import asyncio
import unittest
from datetime import timezone
from pathlib import Path
from unittest.mock import patch

from services.reader import (
    FetchFailure,
    MAX_EXTRACTED_CHARS,
    Page,
    PageKind,
    ReaderClient,
    create_reader_client,
    validate_public_url,
)


FIXTURES = Path(__file__).parent / "fixtures"


class FixtureFetcher:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def __call__(self, url, *, deadline):
        self.calls.append((url, deadline))
        if isinstance(self.response, Exception):
            raise self.response
        if callable(self.response):
            return await self.response(url, deadline=deadline)
        return self.response


class ReaderTests(unittest.IsolatedAsyncioTestCase):
    def test_public_url_validation_rejects_credentials_and_private_hosts(self):
        self.assertIsNone(
            validate_public_url(
                "https://user:password@example.com/page"
            )
        )
        self.assertIsNone(validate_public_url("http://127.0.0.1/page"))
        self.assertIsNone(validate_public_url("http://localhost/page"))
        self.assertIsNone(validate_public_url("file:///tmp/page"))
        self.assertEqual(
            validate_public_url("https://example.com/page").hostname,
            "example.com",
        )

    async def test_reader_extracts_article_metadata_and_late_paragraph(self):
        page = Page(
            "https://example.test/article",
            (FIXTURES / "reader_article.html").read_bytes(),
        )
        fetcher = FixtureFetcher(page)
        reader = ReaderClient(fetcher)
        events = []

        async def on_event(event):
            events.append(event)

        outcome = await reader.read(
            "https://example.test/article",
            on_event=on_event,
        )

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.result.title, "Example Article")
        self.assertEqual(outcome.result.kind, PageKind.ARTICLE)
        self.assertIn("verified conclusion near the end", outcome.result.content)
        self.assertNotIn("navigation only", outcome.result.content)
        self.assertEqual(outcome.result.url, page.final_url)
        self.assertEqual(
            fetcher.calls[0][0],
            "https://example.test/article",
        )
        self.assertEqual(
            [event.state for event in events],
            ["opening", "read"],
        )

    async def test_reader_preserves_documentation_code(self):
        page = Page(
            "https://docs.example.test/reference/api",
            (FIXTURES / "reader_docs.html").read_bytes(),
        )
        outcome = await ReaderClient(FixtureFetcher(page)).read(
            page.final_url
        )

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.result.kind, PageKind.DOCUMENTATION)
        self.assertIn("client.request", outcome.result.content)
        self.assertIn("timeout=10", outcome.result.content)

    async def test_thread_homepage_and_truncated_body_are_partial(self):
        body = (FIXTURES / "reader_article.html").read_bytes()
        thread = Page("https://example.test/thread/12", body)
        thread_result = await ReaderClient(
            FixtureFetcher(thread)
        ).read(thread.final_url)
        self.assertEqual(thread_result.result.kind, PageKind.THREAD)
        self.assertEqual(thread_result.result.evidence_kind, "partial")

        homepage = Page(
            "https://example.test/",
            b"<html><head><title>Home</title></head>"
            b"<body><main><p>Navigation and a short welcome.</p>"
            b"</main></body></html>",
        )
        homepage_result = await ReaderClient(
            FixtureFetcher(homepage)
        ).read(homepage.final_url)
        self.assertEqual(homepage_result.result.kind, PageKind.HOMEPAGE)
        self.assertEqual(homepage_result.result.evidence_kind, "partial")

        long_text = "Section text. " * (MAX_EXTRACTED_CHARS // 10)
        long_page = Page("https://example.test/article", body)
        truncated = await ReaderClient(
            FixtureFetcher(long_page),
            extractor=lambda page: long_text,
        ).read(long_page.final_url)
        self.assertTrue(truncated.result.partial)
        self.assertEqual(truncated.result.evidence_kind, "partial")
        self.assertLessEqual(
            len(truncated.result.content),
            MAX_EXTRACTED_CHARS,
        )

    async def test_blocked_fetch_and_interstitial_are_not_evidence(self):
        blocked = ReaderClient(FixtureFetcher(FetchFailure("blocked")))
        blocked_outcome = await blocked.read(
            "https://example.test/private"
        )
        self.assertEqual(blocked_outcome.status, "blocked")
        self.assertIsNone(blocked_outcome.result)

        interstitial = Page(
            "https://example.test/challenge",
            (FIXTURES / "reader_interstitial.html").read_bytes(),
        )
        outcome = await ReaderClient(FixtureFetcher(interstitial)).read(
            interstitial.final_url
        )

        self.assertEqual(outcome.status, "unreadable")
        self.assertIsNone(outcome.result)

    async def test_reader_rejects_unreviewed_redirect_target_and_large_body(self):
        private_page = Page(
            "http://127.0.0.1/private",
            b"<html><body>Private response</body></html>",
        )
        blocked = await ReaderClient(FixtureFetcher(private_page)).read(
            "https://example.test/start"
        )
        self.assertEqual(blocked.status, "blocked")

        large_page = Page(
            "https://example.test/large",
            b"x" * (2 * 1024 * 1024 + 1),
        )
        too_large = await ReaderClient(
            FixtureFetcher(large_page)
        ).read("https://example.test/large")
        self.assertEqual(too_large.status, "too_large")

    async def test_fetch_deadline_and_default_off_flag(self):
        async def slow(url, *, deadline):
            self.assertIsInstance(deadline, float)
            await asyncio.sleep(0.05)
            return Page(url, b"<html><body>late</body></html>")

        reader = ReaderClient(
            FixtureFetcher(slow),
            deadline_seconds=0.01,
        )
        timeout = await reader.read("https://example.test/slow")
        self.assertEqual(timeout.status, "timeout")

        fetcher = FixtureFetcher(
            Page(
                "https://example.test/slow-status",
                b"<html><body>too late</body></html>",
            )
        )

        async def slow_status(event):
            if event.state == "opening":
                await asyncio.sleep(0.03)

        reader = ReaderClient(fetcher, deadline_seconds=0.01)
        timeout = await reader.read(
            "https://example.test/slow-status",
            on_event=slow_status,
        )
        self.assertEqual(timeout.status, "timeout")
        self.assertEqual(fetcher.calls, [])

        with patch("services.reader.READER_ENABLED", False):
            self.assertIsNone(create_reader_client())
        with (
            patch("services.reader.READER_ENABLED", True),
            self.assertRaises(RuntimeError),
        ):
            create_reader_client()
        with patch("services.reader.READER_ENABLED", True):
            configured = create_reader_client(fetcher)
        self.assertIsInstance(configured, ReaderClient)
        self.assertIs(configured.fetcher, fetcher)

    async def test_retrieval_timestamp_is_timezone_aware(self):
        page = Page(
            "https://example.test/article",
            (FIXTURES / "reader_article.html").read_bytes(),
        )
        outcome = await ReaderClient(FixtureFetcher(page)).read(
            page.final_url
        )

        self.assertEqual(outcome.status, "ok")
        self.assertIsNotNone(outcome.result.retrieved_at.utcoffset())
        self.assertEqual(
            outcome.result.retrieved_at.tzinfo,
            timezone.utc,
        )


if __name__ == "__main__":
    unittest.main()
