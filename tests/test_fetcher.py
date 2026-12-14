import asyncio
import unittest
from types import SimpleNamespace

from services.fetcher import HTTPReviewedFetcher, PublicResolver
from services.reader import FetchFailure


class FakeContent:
    def __init__(self, chunks):
        self.chunks = chunks

    async def iter_chunked(self, size):
        for chunk in self.chunks:
            yield chunk


class FakeResponse:
    def __init__(self, status, headers=None, chunks=(), url="https://example.test/"):
        self.status = status
        self.headers = headers or {}
        self.content = FakeContent(chunks)
        self.url = url

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append(url)
        return self.responses.pop(0)


class FakeResolver:
    def __init__(self, results):
        self.results = results

    async def resolve(self, host, port, family=0):
        return self.results

    async def close(self):
        return None


class FetcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolver_rejects_mixed_public_and_private_answers(self):
        resolver = PublicResolver(FakeResolver([
            {"host": "93.184.216.34"},
            {"host": "127.0.0.1"},
        ]))
        with self.assertRaises(OSError):
            await resolver.resolve("example.test", 443)

    async def test_redirect_to_private_address_is_blocked_before_following(self):
        session = FakeSession([
            FakeResponse(
                302,
                {"Location": "http://127.0.0.1/internal"},
            ),
        ])
        fetcher = HTTPReviewedFetcher(5, session=session)

        with self.assertRaises(FetchFailure) as raised:
            await fetcher._request(
                "https://example.test/start",
                1e9,
                100,
            )

        self.assertEqual(raised.exception.status, "blocked")
        self.assertEqual(session.urls, ["https://example.test/start"])

    async def test_decoded_response_body_is_size_limited(self):
        session = FakeSession([
            FakeResponse(
                200,
                {"Content-Type": "text/html"},
                [b"1234", b"5678"],
            ),
        ])
        fetcher = HTTPReviewedFetcher(5, session=session)

        with self.assertRaises(FetchFailure) as raised:
            await fetcher._request(
                "https://example.test/page",
                1e9,
                5,
            )

        self.assertEqual(raised.exception.status, "too_large")

    async def test_robots_disallow_prevents_page_request(self):
        fetcher = HTTPReviewedFetcher(5, session=SimpleNamespace())
        calls = []

        async def fake_request(url, deadline, byte_limit):
            calls.append(url)
            return SimpleNamespace(
                status=200,
                final_url=url,
                body=b"User-agent: *\nDisallow: /private",
            )

        fetcher._request = fake_request
        with self.assertRaises(FetchFailure) as raised:
            await fetcher(
                "https://example.test/private",
                deadline=1e9,
            )

        self.assertEqual(raised.exception.status, "blocked")
        self.assertEqual(calls, ["https://example.test/robots.txt"])

    async def test_redirect_target_robots_are_checked_before_fetch(self):
        target = "https://other.example.test/article"
        session = FakeSession([
            FakeResponse(
                200,
                url="https://example.test/robots.txt",
            ),
            FakeResponse(
                302,
                {"Location": target},
                url="https://example.test/start",
            ),
            FakeResponse(
                200,
                url="https://other.example.test/robots.txt",
                chunks=[b"User-agent: *\nDisallow: /article"],
            ),
        ])
        fetcher = HTTPReviewedFetcher(5, session=session)
        deadline = asyncio.get_running_loop().time() + 5

        with self.assertRaises(FetchFailure) as raised:
            await fetcher(
                "https://example.test/start",
                deadline=deadline,
            )

        self.assertEqual(raised.exception.status, "blocked")
        self.assertEqual(
            session.urls,
            [
                "https://example.test/robots.txt",
                "https://example.test/start",
                "https://other.example.test/robots.txt",
            ],
        )


if __name__ == "__main__":
    unittest.main()
