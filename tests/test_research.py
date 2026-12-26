import asyncio
import unittest

import httpx

from services.crawler import FallbackHit, WebCrawler
from services.messaging import format_search_progress
from services.reddit import RedditClient
from services.research import (
    ResearchAngle,
    plan_gap_angles,
    plan_research_angles,
    run_swarm_wave,
    should_swarm_research,
)
from services.search import (
    SearchClient,
    SearchProgress,
    SearchRequest,
    build_search_request,
    format_search_evidence,
)


class RedditClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_unconfigured_reddit_client_is_noop(self):
        client = RedditClient()
        self.assertFalse(client.enabled)
        hits = await client.search("python", asyncio.get_running_loop().time() + 5.0)
        self.assertEqual(hits, [])
        await client.close()

    async def test_reddit_oauth_caches_token_and_extracts_comments(self):
        calls = []

        async def handler(request):
            calls.append((request.method, str(request.url)))
            if request.url.path == "/api/v1/access_token":
                return httpx.Response(200, json={"access_token": "tok123", "expires_in": 3600})
            if request.url.path == "/search":
                self.assertEqual(request.headers.get("authorization"), "bearer tok123")
                return httpx.Response(200, json={
                    "data": {
                        "children": [
                            {
                                "kind": "t3",
                                "data": {
                                    "title": "FastAPI vs Litestar in production",
                                    "subreddit_name_prefixed": "r/Python",
                                    "permalink": "/r/Python/comments/abc123/fastapi_vs_litestar/",
                                    "selftext": "Sharing real benchmarks after migrating two services.",
                                    "score": 145,
                                    "num_comments": 12,
                                    "created_utc": 1798200000,
                                    "author": "dev_user",
                                    "over_18": False,
                                },
                            },
                            {
                                "kind": "t3",
                                "data": {
                                    "title": "NSFW ignored post",
                                    "permalink": "/r/test/comments/nsfw/",
                                    "over_18": True,
                                },
                            },
                        ]
                    }
                })
            if request.url.path.startswith("/r/Python/comments/abc123/"):
                return httpx.Response(200, json=[
                    {},
                    {
                        "data": {
                            "children": [
                                {"kind": "t1", "data": {"author": "AutoModerator", "body": "Read the rules before posting.", "score": 1}},
                                {"kind": "t1", "data": {"author": "bob", "body": "Litestar validation overhead was noticeably lower in our latency tests.", "score": 38}},
                            ]
                        }
                    },
                ])
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        reddit = RedditClient("cid", "csecret", http_client=http)
        try:
            deadline = asyncio.get_running_loop().time() + 5.0
            hits1 = await reddit.search("FastAPI vs Litestar", deadline)
            hits2 = await reddit.search("FastAPI", deadline, fetch_comments=False)
            self.assertEqual(len(hits1), 1)
            self.assertEqual(hits1[0].source, "reddit_oauth")
            self.assertIn("[r/Python]", hits1[0].title)
            self.assertIn("38 pts", hits1[0].content)
            self.assertNotIn("AutoModerator", hits1[0].content)
            self.assertEqual(len(hits2), 1)
            # Token endpoint called exactly once (cached!).
            self.assertEqual(sum(1 for _, u in calls if "access_token" in u), 1)
        finally:
            await http.aclose()


class ResearchSwarmTests(unittest.IsolatedAsyncioTestCase):
    def test_swarm_trigger_and_angle_planning(self):
        weather = build_search_request("Cairo weather today")
        self.assertFalse(should_swarm_research(weather))

        comp = build_search_request("Compare FastAPI vs Litestar")
        self.assertTrue(should_swarm_research(comp))
        angles = plan_research_angles(comp, max_angles=5, include_rasp=True, include_reddit=True)
        kinds = {a.kind for a in angles}
        self.assertIn("rasp", kinds)
        self.assertIn("wiki", kinds)
        self.assertIn("hn", kinds)
        self.assertIn("reddit", kinds)

        news = build_search_request("What are today's headlines?")
        self.assertTrue(should_swarm_research(news))
        news_angles = plan_research_angles(news, max_angles=4, include_rasp=True)
        self.assertIn("bbc", {a.kind for a in news_angles})

        gap = plan_gap_angles(comp, [FallbackHit("FastAPI overview", "https://a.test/1", "Body", "wikipedia")], include_reddit=True)
        self.assertTrue(any("gap_side_b" == a.name for a in gap))

    async def test_swarm_wave_isolates_failing_workers(self):
        async def broken_rasp(query, deadline):
            raise RuntimeError("boom")

        async def handler(request):
            if request.url.host == "en.wikipedia.org":
                return httpx.Response(200, json={"query": {"pages": {"1": {
                    "index": 1, "title": "Python", "extract": "Python language.",
                    "fullurl": "https://en.wikipedia.org/wiki/Python",
                }}}})
            return httpx.Response(503)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            angles = (
                ResearchAngle("rasp_fail", "Python", "rasp"),
                ResearchAngle("wiki_ok", "Python", "wiki"),
                ResearchAngle("hn_503", "Python", "hn"),
            )
            hits, ok, count = await run_swarm_wave(
                angles,
                http_client=http,
                rasp_runner=broken_rasp,
                reddit_client=None,
                deadline=asyncio.get_running_loop().time() + 5.0,
            )
            self.assertEqual(count, 3)
            self.assertEqual(ok, ["wiki_ok"])
            self.assertEqual(len(hits), 1)
        finally:
            await http.aclose()

    async def test_search_client_executes_swarm_with_reddit_and_crawl(self):
        events = []

        async def on_event(ev):
            events.append(ev.state)

        async def rasp_handler(request):
            raise httpx.ReadTimeout("rasp down", request=request)

        async def crawl_handler(request):
            host = request.url.host
            if host == "en.wikipedia.org":
                return httpx.Response(200, json={"query": {"pages": {"1": {
                    "index": 1,
                    "title": "FastAPI",
                    "extract": "FastAPI is a modern Python web framework.",
                    "fullurl": "https://example.org/fastapi",
                }}}})
            if host == "hn.algolia.com":
                return httpx.Response(200, json={"hits": [{
                    "title": "FastAPI vs Litestar benchmark",
                    "url": "https://example.org/bench",
                    "points": 210,
                    "num_comments": 65,
                    "created_at": "2026-12-20T00:00:00Z",
                }]})
            if host == "www.reddit.com":
                return httpx.Response(200, json={"access_token": "rtok", "expires_in": 3600})
            if host == "oauth.reddit.com" and request.url.path == "/search":
                return httpx.Response(200, json={"data": {"children": [{
                    "kind": "t3",
                    "data": {
                        "title": "FastAPI vs Litestar production lessons",
                        "subreddit_name_prefixed": "r/Python",
                        "permalink": "/r/Python/comments/xyz/fastapi_vs_litestar/",
                        "selftext": "Both frameworks perform great; Litestar shines on strict DI.",
                        "score": 90,
                        "num_comments": 4,
                        "created_utc": 1798200000,
                        "over_18": False,
                    },
                }]}})
            if host == "oauth.reddit.com":
                return httpx.Response(200, json=[{}, {"data": {"children": []}}])
            if host == "example.org":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    text=(
                        "<html><head><title>Framework Benchmark</title></head><body><main>"
                        "<h1>FastAPI vs Litestar</h1>"
                        "<p>In sustained load tests FastAPI and Litestar both stayed well below 15 ms median latency across realistic JSON endpoints.</p>"
                        "<table><tr><th>Framework</th><th>RPS</th></tr><tr><td>FastAPI</td><td>12000</td></tr><tr><td>Litestar</td><td>15000</td></tr></table>"
                        "</main></body></html>"
                    ),
                )
            return httpx.Response(404)

        crawl_http = httpx.AsyncClient(transport=httpx.MockTransport(crawl_handler))
        crawler = WebCrawler(http_client=crawl_http, verify_dns=False)
        reddit = RedditClient("cid", "csec", http_client=crawl_http)
        client = SearchClient(
            api_key="k",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(rasp_handler)),
            base_url="https://rasp.example",
            enable_direct_crawl=True,
            enable_fallbacks=True,
            enable_research=True,
            max_research_angles=5,
            crawler=crawler,
            reddit_client=reddit,
            rasp_timeout_seconds=1.5,
            deadline_seconds=8.0,
        )
        try:
            req = build_search_request("Compare FastAPI vs Litestar reviews")
            outcome = await client.search(req, on_event=on_event)
            self.assertEqual(outcome.status, "ok")
            self.assertIn("researching", events)
            self.assertIsNotNone(outcome.research_summary)
            self.assertTrue(outcome.research_summary.has_community)
            self.assertGreaterEqual(outcome.research_summary.distinct_domains, 2)
            self.assertTrue(any(r.source == "reddit_oauth" for r in outcome.results))

            evidence = format_search_evidence(outcome, request=req)
            self.assertIn("Research coverage:", evidence)
            self.assertNotIn("https://", evidence)
            self.assertIn("Researching multiple angles", format_search_progress(SearchProgress("researching", query_label="5 angles")))
        finally:
            await client.close()
            await crawl_http.aclose()


if __name__ == "__main__":
    unittest.main()
