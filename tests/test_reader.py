import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from services.reader import (
    ReaderClient,
    ReaderProgress,
    extract_body,
    validate_public_url,
)


class ReaderTests(unittest.IsolatedAsyncioTestCase):
    def test_public_url_validation_rejects_credentials_and_private_hosts(self):
        self.assertIsNone(
            validate_public_url(
                "https://user:password@example.com/page"
            )
        )
        self.assertIsNone(
            validate_public_url("http://127.0.0.1/page")
        )
        self.assertIsNone(
            validate_public_url("file:///tmp/page")
        )

    def test_extract_body_ignores_non_content_elements(self):
        content = extract_body(
            "<html><head><title>Example</title>"
            "<style>hidden</style></head><body>"
            "<main><h1>Readable</h1><p>Page text.</p></main>"
            "<script>ignored()</script></body></html>"
        )

        self.assertIn("Readable", content)
        self.assertIn("Page text.", content)
        self.assertNotIn("Example", content)
        self.assertNotIn("hidden", content)
        self.assertNotIn("ignored", content)

    async def test_reader_returns_extracted_content_and_progress(self):
        async def handler(request):
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html><body>Example</body></html>",
            )

        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )
        client = ReaderClient(http_client=http_client)
        events = []

        async def on_event(event):
            events.append(event)

        with (
            patch(
                "services.reader.validate_public_url",
                return_value=SimpleNamespace(
                    hostname="example.com",
                ),
            ),
            patch(
                "services.reader.extract_body",
                return_value="# Example\n\nReadable body.",
            ),
            patch(
                "services.reader._resolve_public_host",
                return_value=True,
            ),
        ):
            outcome = await client.read(
                "https://example.com/page",
                on_event=on_event,
            )

        await client.close()

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.result.url, "https://example.com/page")
        self.assertIn("Readable body.", outcome.result.content)
        self.assertEqual(
            [event.state for event in events],
            ["opening", "read"],
        )
        self.assertEqual(
            events,
            [
                ReaderProgress("opening", "example.com"),
                ReaderProgress("read", "example.com"),
            ],
        )

    async def test_reader_follows_redirects_without_auth(self):
        calls = []

        async def handler(request):
            calls.append(request)
            if str(request.url).endswith("/start"):
                return httpx.Response(
                    302,
                    headers={"location": "/final"},
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html><body>Final</body></html>",
            )

        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            follow_redirects=False,
        )
        client = ReaderClient(http_client=http_client)
        with (
            patch(
                "services.reader.validate_public_url",
                return_value=SimpleNamespace(
                    hostname="example.com",
                ),
            ),
            patch(
                "services.reader.extract_body",
                return_value="Final body.",
            ),
            patch(
                "services.reader._resolve_public_host",
                return_value=True,
            ),
        ):
            outcome = await client.read(
                "https://example.com/start"
            )

        await client.close()

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.result.url, "https://example.com/final")
        self.assertEqual(len(calls), 2)

    async def test_reader_timeout_and_empty_are_distinct(self):
        async def slow_handler(request):
            await asyncio.sleep(0.05)
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html></html>",
            )

        slow_http = httpx.AsyncClient(
            transport=httpx.MockTransport(slow_handler),
            follow_redirects=False,
        )
        slow_client = ReaderClient(
            http_client=slow_http,
            deadline_seconds=0.01,
        )
        with patch(
            "services.reader.validate_public_url",
            return_value=SimpleNamespace(hostname="example.com"),
        ), patch(
            "services.reader._resolve_public_host",
            return_value=True,
        ):
            timeout = await slow_client.read(
                "https://example.com/slow"
            )
        await slow_client.close()

        async def empty_handler(request):
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html></html>",
            )

        empty_http = httpx.AsyncClient(
            transport=httpx.MockTransport(empty_handler),
            follow_redirects=False,
        )
        empty_client = ReaderClient(http_client=empty_http)
        with (
            patch(
                "services.reader.validate_public_url",
                return_value=SimpleNamespace(hostname="example.com"),
            ),
            patch(
                "services.reader.extract_body",
                return_value=None,
            ),
            patch(
                "services.reader._resolve_public_host",
                return_value=True,
            ),
        ):
            empty = await empty_client.read(
                "https://example.com/empty"
            )
        await empty_client.close()

        self.assertEqual(timeout.status, "timeout")
        self.assertEqual(empty.status, "empty")


if __name__ == "__main__":
    unittest.main()
