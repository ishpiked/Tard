import asyncio
import logging
from unittest import IsolatedAsyncioTestCase

import httpx

from services.crawler import WebCrawler, fetch_searxng_fallback
from services.search import SearchClient, SearchRequest


DUMMY_KEY = "test-searxng-key-123"


class SearxngFallbackTests(IsolatedAsyncioTestCase):
    async def test_sends_bearer_auth_only_to_searxng_endpoint(self):
        seen = {}

        async def handler(request):
            seen["url"] = str(request.url)
            seen["auth"] = request.headers.get("Authorization")
            seen["host"] = request.url.host
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "title": "Example result",
                            "url": "https://example.com/article",
                            "content": "Snippet",
                            "engine": "brave",
                        }
                    ],
                    "unresponsive_engines": [],
                },
                headers={"content-type": "application/json"},
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            hits, meta = await fetch_searxng_fallback(
                client,
                "https://trawler.onrender.com",
                "test query",
                asyncio.get_running_loop().time() + 5,
                api_key=DUMMY_KEY,
            )
        finally:
            await client.aclose()

        self.assertTrue(meta["ok"])
        self.assertEqual(meta["status_code"], 200)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].url, "https://example.com/article")
        self.assertEqual(seen["auth"], f"Bearer {DUMMY_KEY}")
        self.assertEqual(seen["host"], "trawler.onrender.com")
        self.assertNotIn("api_key", seen["url"].lower())
        self.assertNotIn(DUMMY_KEY, seen["url"])

    async def test_no_auth_header_without_api_key(self):
        seen = {}

        async def handler(request):
            seen["auth"] = request.headers.get("Authorization")
            return httpx.Response(200, json={"results": []}, headers={"content-type": "application/json"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await fetch_searxng_fallback(
                client,
                "https://trawler.onrender.com",
                "test query",
                asyncio.get_running_loop().time() + 5,
            )
        finally:
            await client.aclose()

        self.assertIsNone(seen["auth"])

    async def test_auth_failure_is_handled(self):
        async def handler(request):
            return httpx.Response(401, json={"error": "unauthorized"}, headers={"content-type": "application/json"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            with self.assertLogs("services.crawler", level="WARNING") as logs:
                hits, meta = await fetch_searxng_fallback(
                    client, "https://trawler.onrender.com", "q", asyncio.get_running_loop().time() + 5, api_key=DUMMY_KEY,
                )
        finally:
            await client.aclose()
        self.assertEqual(hits, [])
        self.assertEqual(meta["status_code"], 401)
        self.assertEqual(meta["error"], "auth")
        self.assertTrue(any("401" in line for line in logs.output))
        self.assertFalse(any(DUMMY_KEY in line for line in logs.output))

    async def test_rate_limit_is_handled(self):
        async def handler(request):
            return httpx.Response(429, text="rate limited")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            hits, meta = await fetch_searxng_fallback(
                client, "https://trawler.onrender.com", "q", asyncio.get_running_loop().time() + 5, api_key=DUMMY_KEY,
            )
        finally:
            await client.aclose()
        self.assertEqual(hits, [])
        self.assertEqual(meta["status_code"], 429)
        self.assertEqual(meta["error"], "rate_limited")

    async def test_upstream_5xx_is_handled(self):
        async def handler(request):
            return httpx.Response(503, text="starting")

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            hits, meta = await fetch_searxng_fallback(
                client, "https://trawler.onrender.com", "q", asyncio.get_running_loop().time() + 5, api_key=DUMMY_KEY,
            )
        finally:
            await client.aclose()
        self.assertEqual(hits, [])
        self.assertEqual(meta["status_code"], 503)
        self.assertEqual(meta["error"], "upstream")

    async def test_malformed_json_is_handled(self):
        async def handler(request):
            return httpx.Response(200, text="not json", headers={"content-type": "application/json"})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            hits, meta = await fetch_searxng_fallback(
                client, "https://trawler.onrender.com", "q", asyncio.get_running_loop().time() + 5, api_key=DUMMY_KEY,
            )
        finally:
            await client.aclose()
        self.assertEqual(hits, [])
        self.assertEqual(meta["status_code"], 200)

    async def test_timeout_is_handled(self):
        async def handler(request):
            raise httpx.ReadTimeout("slow", request=request)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            hits, meta = await fetch_searxng_fallback(
                client, "https://trawler.onrender.com", "q", asyncio.get_running_loop().time() + 5, api_key=DUMMY_KEY,
            )
        finally:
            await client.aclose()
        self.assertEqual(hits, [])
        self.assertEqual(meta["error"], "ReadTimeout")


class SearxngPipelineTests(IsolatedAsyncioTestCase):
    async def test_run_searxng_uses_configured_auth_and_does_not_leak_to_articles(self):
        seen = {"searx_auth": None, "article_auth": [], "article_urls": []}

        async def handler(request):
            url = str(request.url)
            host = request.url.host
            if host == "trawler.onrender.com":
                seen["searx_auth"] = request.headers.get("Authorization")
                return httpx.Response(200, json={"results": [
                    {"title": "Nvidia earnings report", "url": "https://example.com/nvidia-earnings", "content": "Nvidia earnings beat expectations in the latest quarter."},
                    {"title": "Nvidia stock update", "url": "https://example.com/nvidia-stock", "content": "Nvidia stock moved after earnings."},
                ]}, headers={"content-type": "application/json"})
            if host == "example.com":
                seen["article_auth"].append(request.headers.get("Authorization"))
                seen["article_urls"].append(url)
                name = url.rsplit("/", 1)[-1]
                return httpx.Response(200, text=f"<html><head><title>{name}</title></head><body><article><p>{name} content about Nvidia earnings.</p></article></body></html>", headers={"content-type": "text/html"})
            return httpx.Response(404)

        crawler = WebCrawler(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True), timeout_seconds=2.0)
        search = SearchClient(
            api_key="",
            base_url="",
            deadline_seconds=5.0,
            enable_direct_crawl=False,
            enable_fallbacks=True,
            enable_research=False,
            searxng_base_url="https://trawler.onrender.com",
            searxng_api_key=DUMMY_KEY,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
            crawler=crawler,
        )
        request = SearchRequest(query="Nvidia earnings", intent="news", entity="Nvidia", categories="news", time_range=None)
        try:
            results = await search._run_fallbacks(request, asyncio.get_running_loop().time() + 5, None)
        finally:
            await search.close()
            await crawler.close()

        self.assertEqual(seen["searx_auth"], f"Bearer {DUMMY_KEY}")
        self.assertTrue(results)
        self.assertTrue(any(r.url == "https://example.com/nvidia-earnings" for r in results))
        # No SearXNG auth was ever sent to article hosts.
        self.assertTrue(all(auth is None for auth in seen["article_auth"]))
        self.assertFalse(any(DUMMY_KEY in u for u in seen["article_urls"]))

    async def test_swarm_uses_searxng_for_multi_query_discovery(self):
        seen_queries = []

        async def handler(request):
            host = request.url.host
            if host == "trawler.onrender.com":
                seen_queries.append(request.url.params.get("q"))
                q = request.url.params.get("q", "")
                return httpx.Response(200, json={"results": [
                    {"title": f"Result for {q}", "url": f"https://news.example.com/{len(seen_queries)}", "content": f"Content about {q}"},
                ]}, headers={"content-type": "application/json"})
            if host == "news.example.com":
                return httpx.Response(200, text="<html><head><title>Story</title></head><body><article><p>Story body with details.</p></article></body></html>", headers={"content-type": "text/html"})
            return httpx.Response(404)

        crawler = WebCrawler(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True), timeout_seconds=2.0)
        search = SearchClient(
            api_key="",
            base_url="",
            deadline_seconds=8.0,
            enable_direct_crawl=True,
            enable_fallbacks=True,
            enable_research=True,
            max_research_angles=4,
            searxng_base_url="https://trawler.onrender.com",
            searxng_api_key=DUMMY_KEY,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
            crawler=crawler,
        )
        request = SearchRequest(query="Nvidia earnings latest news", intent="news", entity="Nvidia", categories="news", time_range="week")
        try:
            outcome = await search._run_swarm_research(request, asyncio.get_running_loop().time() + 8, None, 0.0)
        finally:
            await search.close()
            await crawler.close()

        self.assertIsNotNone(outcome)
        # Primary searxng query was used (and may include follow-ups depending on plan).
        self.assertGreaterEqual(len(seen_queries), 1)
        self.assertTrue(any("Nvidia" in (q or "") for q in seen_queries))
        # Auth header was sent (checked implicitly by no auth error; explicit check in other test).
        self.assertTrue(outcome.results)
