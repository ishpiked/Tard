import asyncio
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import httpx

from services.crawler import CrawledPage, FallbackHit, WebCrawler, detect_sports_league
from services.messaging import format_search_progress
from services.planner import plan_request
from services.reddit import RedditClient
from services.research import (
    ResearchAngle,
    _comparison_subjects,
    extract_related_terms,
    fuse_ranked_results,
    plan_gap_angles,
    plan_linked_angles,
    plan_related_queries,
    plan_research_angles,
    run_swarm_wave,
    run_swarm_wave_detailed,
    select_linked_pages,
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
    async def test_discovery_updates_before_slow_provider_and_counts_only_public_sites(self):
        events = []
        release = asyncio.Event()

        async def receive(event):
            events.append(event)
            release.set()

        async def search(query, until):
            if query == "slow":
                await release.wait()
                return []
            return [FallbackHit("Private title", url, "Untrusted content", "rasp") for url in (
                "https://news.paper.org/a", "https://paper.org/b", "https://journal.org/story",
                "http://127.0.0.1/private",
            )]

        async with httpx.AsyncClient() as http:
            client = SearchClient(http_client=http)
            angles = tuple(ResearchAngle(q, q, "rasp") for q in ("quick", "slow"))
            await run_swarm_wave_detailed(
                angles, http_client=http, rasp_runner=search, reddit_client=None,
                deadline=asyncio.get_running_loop().time() + 2, on_progress=client._discovery_progress(receive),
            )
        self.assertEqual([(e.completed, e.total, e.result_count) for e in events], [(1, 2, 2), (2, 2, 2)])
        self.assertEqual(
            format_search_progress(events[0]),
            "Searching 1 of 2 sources · Web\nFound leads on 2 sites (paper.org, journal.org)",
        )
        self.assertEqual(
            format_search_progress(SearchProgress("discovery", result_count=2, completed=1, total=2)),
            "Finished 1 of 2 searches\nFound leads on 2 sites",
        )
        self.assertEqual(
            format_search_progress(SearchProgress(
                "discovery", result_count=4, completed=2, total=5,
                source_label="OpenAlex, Mwmbl", domains=("arxiv.org", "nature.com"), wave=2,
            )),
            "Expanding 2 of 5 angles · OpenAlex, Mwmbl\nFound leads on 4 sites (arxiv.org, nature.com)",
        )

    async def test_discovery_stops_on_coverage_and_preserves_completed_sources(self):
        cancelled = asyncio.Event()

        async def search(query, until):
            if query == "slow":
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()
            return [FallbackHit(query, f"https://{query}.org/", "Details", "rasp")]

        hits, ok, count = await asyncio.wait_for(run_swarm_wave_detailed(
            tuple(ResearchAngle(q, q, "rasp") for q in ("first", "slow", "third")),
            http_client=None, rasp_runner=search, reddit_client=None, deadline=asyncio.get_running_loop().time() + 5,
            coverage_ready=lambda hits: len(hits) >= 2,
        ), 2)
        self.assertEqual((list(hits), ok, count), (["first", "third"], ["first", "third"], 3))
        self.assertTrue(cancelled.is_set())

    def test_expandable_radius_and_domain_coverage(self):
        for query, expected_kind in (
            ("Compare FastAPI vs Litestar Python frameworks", "stackexchange"),
            ("latest FDA treatment guidelines for migraine", "openalex"),
            ("CVE-2025-12345 docker exploit patch", "github"),
            ("Tesla Q4 earnings report revenue", "publisher_rss"),
            ("Dune 3 movie release date reviews", "gnews"),
        ):
            with self.subTest(query=query):
                req = build_search_request(query, allow_optional=True)
                self.assertIsNotNone(req)
                angles = plan_research_angles(req, max_angles=16, include_rasp=False)
                self.assertGreaterEqual(len(angles), 6)
                self.assertIn(expected_kind, {a.kind for a in angles})
        # BTC vs ETH routes to comparison instead of single-asset market.
        self.assertEqual(build_search_request("BTC vs ETH").intent, "comparison")
        self.assertEqual(build_search_request("USD to INR").intent, "market")
        # Research clause streaming releases safe long clauses while hiding links.
        from services.messaging import research_preview
        long_clause = (
            "The multi-region benchmark showed a very clear and sustained jump in throughput across all three "
            "cloud deployment zones; median tail latency also dropped sharply during peak traffic"
        )
        self.assertTrue(research_preview(long_clause).endswith(";"))
        self.assertEqual(research_preview("Checking source https://example.org/pending"), "")

    def test_comparison_broadens_to_separate_indexes_without_repeating_a_query(self):
        request = build_search_request("Compare FastAPI vs Litestar")
        angles = plan_research_angles(request)
        pairs = {(a.kind, a.query.casefold()) for a in angles}
        self.assertEqual(len(angles), len(pairs))
        self.assertGreater(len(angles), 8)
        self.assertTrue({("mwmbl", "fastapi"), ("mwmbl", "litestar")} <= pairs)
        self.assertLessEqual(len(plan_research_angles(request, max_angles=3)), 3)

    async def test_one_headline_stops_discovery_once_independent_publisher_leads_arrive(self):
        waiting, cancelled = asyncio.Event(), asyncio.Event()

        async def slow(*args, **kwargs):
            waiting.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        now = datetime.now(timezone.utc)
        leads = [FallbackHit(f"City {i} announces new transport project", f"https://paper{i}.org/news",
                             f"Planning commission report {i}", "publisher_rss", now) for i in range(3)]

        async def feeds(*args, **kwargs):
            await waiting.wait()
            return leads

        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(404))) as http:
            crawler = WebCrawler(http_client=http, verify_dns=False)
            client = SearchClient(http_client=http, crawler=crawler, enable_research=True, enable_fallbacks=True,
                                  enable_direct_crawl=True, max_research_angles=2, deadline_seconds=20)
            pages = {hit.url: CrawledPage(hit.url, title=hit.title, text=hit.content, published_at=now)
                     for hit in leads}
            with (patch("services.research.fetch_bbc_rss_fallback", slow),
                  patch("services.research.fetch_publisher_rss_fallback", feeds),
                  patch.object(crawler, "crawl_many", return_value=pages) as crawl):
                result = await asyncio.wait_for(client.search(build_search_request("today's top headline")), 2)
        self.assertTrue(cancelled.is_set())
        crawl.assert_awaited_once()
        self.assertEqual(result.status, "ok")
        self.assertEqual(len(result.results), 3)

    async def test_plain_standings_cancel_slow_sources_after_validation(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def slow(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def standings(*args):
            await started.wait()
            table = "| Pos | Team | GP | Pts |\n| --- | --- | --- | --- |\n| 1 | A | 2 | 6 |\n| 2 | B | 2 | 3 |"
            return [FallbackHit("La Liga", detect_sports_league("La Liga")[3], table,
                                "espn_standings", extra_tables=(table,))]

        client = SearchClient(http_client=httpx.AsyncClient(), enable_research=True, enable_fallbacks=True,
                              enable_direct_crawl=False, deadline_seconds=20)
        self.addAsyncCleanup(client.close)
        angles = (ResearchAngle("table", "La Liga", "standings"), ResearchAngle("news", "La Liga", "bing_news"))
        with (patch("services.search.plan_research_angles", return_value=angles),
              patch("services.research.fetch_sports_standings_fallback", standings),
              patch("services.research.fetch_bing_news_rss_fallback", slow)):
            result = await asyncio.wait_for(client.search(build_search_request("La Liga standings")), 2)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(result.results[0].source, "espn_standings")

    async def test_daily_briefing_only_skips_expansion_with_diverse_dated_articles(self):
        now = datetime.now(timezone.utc)
        for domains, dated, expand in ((3, 8, False), (2, 8, True), (3, 7, True)):
            with self.subTest(domains=domains, dated=dated):
                hits = [FallbackHit(f"World news story {i}", f"https://paper{i % domains}.org/news/{i}",
                                    f"Daily report number {i}", "publisher_rss", now if i < dated else None)
                        for i in range(8)]
                client = SearchClient(http_client=httpx.AsyncClient(), enable_research=True, enable_fallbacks=True,
                                      enable_direct_crawl=True, max_crawl_pages=8, deadline_seconds=20)
                self.addAsyncCleanup(client.close)
                pages = {h.url: CrawledPage(h.url, title=h.title, text=h.content, published_at=h.published_at)
                         for h in hits}
                with (patch("services.search.run_swarm_wave_detailed", return_value=({"feed": hits}, ["feed"], 1)),
                      patch("services.search.plan_linked_angles", return_value=((), ())) as linked,
                      patch.object(client.crawler, "crawl_many", return_value=pages) as crawl):
                    result = await client.search(build_search_request("world news today"))
                self.assertEqual(linked.called, expand)
                self.assertEqual(len(result.results), 8)
                self.assertTrue(all(r.crawled for r in result.results))
                self.assertEqual(crawl.await_count, 2)
                self.assertLess(crawl.await_args.kwargs["deadline"], asyncio.get_running_loop().time() + 2)

    async def test_slow_discovery_keeps_completed_hits_and_cancels_pending_work(self):
        cancelled = asyncio.Event()

        async def stalled(query, deadline):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def ready(query, deadline):
            return [FallbackHit("Orion", "https://site.example/topic", "Orion docs", "rasp")]

        hits, succeeded, count = await asyncio.wait_for(run_swarm_wave_detailed(
            (ResearchAngle("stalled", "Orion", "searxng"), ResearchAngle("ready", "Orion", "rasp")),
            http_client=None, rasp_runner=ready, searxng_runner=stalled, reddit_client=None,
            deadline=asyncio.get_running_loop().time() + 0.65,
        ), timeout=2)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(succeeded, ["ready"])
        self.assertEqual(count, 2)
        self.assertEqual(hits["ready"][0].title, "Orion")

    async def test_next_fixture_prefers_team_schedule_over_form_and_scopes_competition(self):
        calls = []

        async def handler(request):
            calls.append(request.url.path)
            if request.url.host == "rasp.example":
                return httpx.Response(200, json={"items": [{
                    "title": "Barcelona's form", "url": "https://news.example/form",
                    "snippet": "Barcelona are projected to earn 108 points in La Liga.",
                }, {
                    "title": "Barcelona vs PriorClub", "url": "https://news.example/result",
                    "snippet": "A past La Liga fixture. Sidebar: LeagueOpponent and CupOpponent.",
                }]})
            if request.url.path.endswith("/schedule"):
                def game(name, date, slug="esp.1", status="pre"):
                    return {
                        "date": date, "name": name, "league": {"slug": slug},
                        "competitions": [{"status": {"type": {"state": status}}}],
                    }
                return httpx.Response(200, json={"events": [
                    game("Barcelona vs Old", "2001-02-01T12:00Z"),
                    game("Barcelona vs Cancelled", "2099-01-01T12:00Z", status="cancelled"),
                    game("Barcelona vs Played", "2099-01-01T13:00Z", status="post"),
                    game("Barcelona vs Later", "2099-02-20T20:00Z"),
                    game("Barcelona vs LeagueOpponent", "2099-01-12T20:00Z"),
                    game("Barcelona vs CupOpponent", "2099-01-08T20:00Z", "esp.copa_del_rey"),
                    game("Other vs Unrelated", "2099-01-03T12:00Z"),
                ]})
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http.aclose)
        client = SearchClient(
            "k", http_client=http, base_url="https://rasp.example",
            enable_direct_crawl=True, enable_fallbacks=True, enable_research=True,
            crawler=WebCrawler(http_client=http, verify_dns=False),
        )
        first = plan_request(None, "@mira what's the upcoming fixture of fc barcelona").search_request
        self.assertTrue(should_swarm_research(first))
        self.assertNotIn("@", first.query)
        second = build_search_request("who they gonna play against in their next la liga",
                                      [{"role": "user", "content": first.query}])
        with patch("services.crawler._resolve_espn_team", return_value=("83", "Barcelona")):
            for req, expected in ((first, "CupOpponent"), (second, "LeagueOpponent")):
                outcome = await client.search(req)
                self.assertEqual(outcome.status, "ok")
                self.assertEqual(outcome.results[0].source, "espn_schedule")
                self.assertIn(expected, outcome.results[0].content.splitlines()[1])
                evidence = format_search_evidence(outcome, request=req)
                for bad in ("108 points", "Cancelled", "Unrelated", "Played", "vs Old", "PriorClub"):
                    self.assertNotIn(bad, evidence)
        self.assertNotIn("CupOpponent", evidence)
        self.assertTrue(any("/all/teams/83/schedule" in path for path in calls))
        self.assertTrue(any("/esp.1/teams/83/schedule" in path for path in calls))

    async def test_thin_success_expands_and_follows_relevant_links_with_full_page_queue(self):
        opened = []
        discovery = []

        async def handler(request):
            host = request.url.host
            if host == "rasp.example":
                return httpx.Response(200, json={"items": [{
                    "title": "Orion overview", "url": "https://one.example/orion",
                    "snippet": "Orion is a popular product.",
                }]})
            if host == "api.mwmbl.org":
                discovery.append(request.url.params["s"])
                return httpx.Response(200, json=[
                    {"title": [{"value": "Orion features"}], "url": "https://two.example/orion",
                     "extract": [{"value": "Orion technical information."}]},
                    {"title": "Orion reviews", "url": "https://three.example/orion",
                     "extract": "Orion reviews by consumers."},
                    {"title": "Orion unsafe", "url": "http://127.0.0.1/local"},
                    {"title": "Orion malformed", "url": "https://bad.example:bad/path"},
                ])
            if host.endswith(".example"):
                if request.url.path == "/robots.txt":
                    return httpx.Response(404)
                opened.append(host)
                link = '<a href="https://docs.example/docs/orion">Orion official documentation</a>'
                body = "Orion certified specification" if host == "docs.example" else f"Orion reports from {host}"
                return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                    f"<html><title>{body}</title><main><p>{body}. "
                    "This document contains product data and full information for anyone hoping to learn about this product.</p>"
                    f"<p>{link}</p></main></html>"
                ))
            return httpx.Response(503)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.addAsyncCleanup(http.aclose)
        client = SearchClient(
            "k", http_client=http, base_url="https://rasp.example",
            enable_direct_crawl=True, enable_fallbacks=True, enable_research=True,
            crawler=WebCrawler(http_client=http, verify_dns=False), max_crawl_pages=3,
        )
        request = build_search_request("search for Orion")
        outcome, same = await asyncio.gather(client.search(request), client.search(request))
        self.assertEqual(discovery, ["Orion"])
        self.assertEqual(outcome, same)
        self.assertEqual(len(opened), 3)
        self.assertIn("docs.example", opened)
        self.assertIn("Orion certified specification", format_search_evidence(outcome, request=request))
        self.assertTrue(all(r.source != "mwmbl" or r.crawled for r in outcome.results))
        self.assertEqual([r.source_id for r in outcome.results], [str(i + 1) for i in range(len(outcome.results))])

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
        self.assertIn("gnews", {a.kind for a in news_angles})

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
            self.assertEqual("Searching across sources", format_search_progress(SearchProgress("researching")))
            self.assertIn("Exploring related queries", format_search_progress(SearchProgress("expanding", query_label="3 related")))
            self.assertIn("Following 2 linked pages", format_search_progress(SearchProgress("following", result_count=2, domains=("a.test", "b.test"))))
        finally:
            await client.close()
            await crawl_http.aclose()

    def test_related_queries_linked_expansion_rrf_and_hop2_selection(self):
        # Normal substantive queries now trigger multi-angle research too.
        simple = build_search_request("Python 3.15 latest features")
        self.assertTrue(should_swarm_research(simple))
        self.assertFalse(should_swarm_research(SearchRequest("https://example.org/doc", intent="url", urls=("https://example.org/doc",))))

        rel_qs = plan_related_queries(build_search_request("Compare FastAPI vs Litestar"))
        self.assertGreaterEqual(len(rel_qs), 2)
        self.assertTrue(any("benchmark" in q.lower() or "pros" in q.lower() for q in rel_qs))

        hits = [
            FallbackHit("Python 3.15 Free-Threaded Benchmarks", "https://a.test/1", "Free-Threaded mode and JIT Compiler improved throughput.", "rasp"),
            FallbackHit("JIT Compiler arrives in Python 3.15", "https://b.test/2", "The new JIT Compiler and Free-Threaded build ship in 2026.", "hn_algolia"),
        ]
        terms = extract_related_terms(hits, query="Python 3.15 features", entity="Python")
        self.assertTrue(any("JIT" in t or "Free-Threaded" in t for t in terms))

        linked_angles, rel_topics = plan_linked_angles(
            simple, hits, include_rasp=True, max_angles=4,
        )
        self.assertTrue(any(a.name.startswith("linked_") for a in linked_angles))
        self.assertTrue(rel_topics)

        # RRF rewards URLs corroborated across multiple independent angles.
        rrf = fuse_ranked_results({
            "angle_a": [FallbackHit("Shared", "https://shared.test/x", "s", "rasp"), FallbackHit("Only A", "https://a.test/1", "a", "rasp")],
            "angle_b": [FallbackHit("Only B", "https://b.test/2", "b", "hn_algolia"), FallbackHit("Shared", "https://shared.test/x/", "s", "hn_algolia")],
        })
        self.assertGreater(rrf["https://shared.test/x"][0], rrf["https://a.test/1"][0])
        self.assertEqual(rrf["https://shared.test/x"][1], 2)

        # Hop-2 selection prefers relevant cross-domain docs over homepages/social links.
        crawled = {
            "https://overview.test/python": CrawledPage(
                url="https://overview.test/python",
                links=(
                    ("https://x.com/python", "Python"),
                    ("https://docs.python.org/", "Python Home"),
                    ("https://docs.python.org/3/whatsnew/3.15.html", "Python 3.15 JIT Compiler release notes"),
                    ("https://overview.test/python", "Self link"),
                ),
            ),
        }
        hop2 = select_linked_pages(crawled, {"https://overview.test/python"}, "Python 3.15 features", "Python", terms, limit=2)
        self.assertEqual(hop2, ["https://docs.python.org/3/whatsnew/3.15.html"])

    async def test_swarm_runs_linked_wave2_and_follows_hop2_linked_pages(self):
        rasp_queries = []
        crawled_urls = []

        async def rasp_handler(request):
            url = str(request.url)
            rasp_queries.append(url)
            if "Free-Threaded" in url or "JIT" in url:
                return httpx.Response(200, json={"items": [{
                    "title": "Python 3.15 JIT Deep Dive",
                    "url": "https://jit.example.org/deep",
                    "snippet": "Python 3.15 JIT Compiler boosts microbenchmarks by 12%.",
                    "source": "jit.example.org",
                }]})
            return httpx.Response(200, json={"items": [{
                "title": "Python 3.15 Overview Free-Threaded JIT",
                "url": "https://overview.example.org/py315",
                "snippet": "Python 3.15 introduces Free-Threaded mode and JIT Compiler updates.",
                "source": "overview.example.org",
            }]})

        async def crawl_handler(request):
            crawled_urls.append(str(request.url))
            if request.url.host == "overview.example.org":
                return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                    "<html><head><title>Python 3.15 Overview</title></head><body><main>"
                    "<h1>Python 3.15 Features</h1>"
                    "<p>Python 3.15 expands Free-Threaded support and ships an improved JIT Compiler across Linux, macOS, and Windows builds.</p>"
                    '<p>Read the full <a href="https://specs.example.org/docs/pep-jit">Python 3.15 JIT Compiler specification</a>.</p>'
                    "</main></body></html>"
                ))
            if request.url.host == "specs.example.org":
                return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                    "<html><head><title>PEP JIT Specification</title></head><body><main>"
                    "<h1>JIT Compiler Design</h1>"
                    "<p>The copy-and-patch JIT Compiler lowers bytecode into native machine stencils with minimal startup overhead and 10% memory headroom.</p>"
                    "</main></body></html>"
                ))
            if request.url.host == "jit.example.org":
                return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                    "<html><head><title>Python 3.15 JIT Deep Dive</title></head><body><main>"
                    "<p>Real-world benchmarks show steady Python 3.15 throughput gains for CPU-bound workloads.</p>"
                    "</main></body></html>"
                ))
            if request.url.host == "hn.algolia.com":
                return httpx.Response(200, json={"hits": [{
                    "title": "Python 3.15 JIT Compiler discussion",
                    "url": "https://overview.example.org/py315",
                    "points": 220, "num_comments": 50,
                    "created_at": "2026-12-20T00:00:00Z",
                }]})
            return httpx.Response(200, json={"query": {"pages": {}}})

        crawl_http = httpx.AsyncClient(transport=httpx.MockTransport(crawl_handler))
        crawler = WebCrawler(http_client=crawl_http, verify_dns=False)
        client = SearchClient(
            api_key="k",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(rasp_handler)),
            base_url="https://rasp.example",
            enable_direct_crawl=True,
            enable_fallbacks=True,
            enable_research=True,
            max_research_angles=5,
            crawler=crawler,
            rasp_timeout_seconds=3.0,
            deadline_seconds=10.0,
        )
        try:
            req = build_search_request("Compare Python 3.15 Free-Threaded vs JIT Compiler")
            outcome = await client.search(req)
            self.assertEqual(outcome.status, "ok")
            # Multiple Rasp queries ran (Wave 1 multi-query + linked Wave 2).
            self.assertGreaterEqual(len(rasp_queries), 2)
            # Hop-2 linked page was discovered and crawled!
            self.assertIn("https://specs.example.org/docs/pep-jit", crawled_urls)
            self.assertGreaterEqual(outcome.research_summary.linked_pages_crawled, 1)
            evidence = format_search_evidence(outcome, request=req)
            self.assertIn("linked_pages_crawled", evidence)
            self.assertIn("copy-and-patch", evidence)
        finally:
            await client.close()
            await crawl_http.aclose()

    def test_smart_query_rewriting_and_conversational_routing(self):
        from services.crawler import condense_search_query

        r_news = build_search_request("what's the most latest news today, gimme a summary")
        self.assertIsNotNone(r_news)
        self.assertEqual((r_news.categories, r_news.entity, r_news.time_range), ("news", "", "day"))
        self.assertEqual(
            condense_search_query(r_news.query, r_news.entity, intent=r_news.intent, categories=r_news.categories),
            "top world news today",
        )

        r_tech = build_search_request("any big tech news today?")
        self.assertEqual((r_tech.categories, r_tech.entity), ("news", ""))
        self.assertEqual(
            condense_search_query(r_tech.query, r_tech.entity, intent=r_tech.intent, categories=r_tech.categories),
            "latest technology news today",
        )

        r_ai = build_search_request("can you tell me the latest AI news today please, give me a quick summary")
        self.assertIsNotNone(r_ai)
        self.assertEqual((r_ai.categories, r_ai.entity), ("news", "AI"))
        self.assertEqual(
            condense_search_query(r_ai.query, r_ai.entity, intent=r_ai.intent, categories=r_ai.categories),
            "latest AI news today",
        )

        r_ceo = build_search_request("who is the current CEO of Nvidia right now, just tell me")
        self.assertIsNotNone(r_ceo)
        self.assertEqual(r_ceo.entity, "Nvidia")

        r_cmp = build_search_request("compare FastAPI vs Litestar and tell me which one I should pick")
        self.assertIsNotNone(r_cmp)
        self.assertEqual(_comparison_subjects(r_cmp.query), ("FastAPI", "Litestar"))

        r_rust = build_search_request("do a deep research on why Rust async cancellation is hard, explain nicely")
        self.assertEqual(r_rust.entity, "Rust")
        self.assertEqual(
            condense_search_query(r_rust.query, r_rust.entity, intent=r_rust.intent, categories=r_rust.categories),
            "why Rust async cancellation is hard",
        )

        r_reddit = build_search_request("check reddit for what people are saying about M4 Mac Mini")
        self.assertEqual(r_reddit.entity, "M4 Mac Mini")
        self.assertEqual(
            condense_search_query(r_reddit.query, r_reddit.entity, intent=r_reddit.intent, categories=r_reddit.categories),
            "M4 Mac Mini",
        )
        angles = plan_research_angles(r_reddit, max_angles=6, include_rasp=True)
        self.assertFalse(any(a.name == "reddit_indexed" for a in angles))
        self.assertTrue(any("M4 Mac Mini" in a.query for a in angles))

        # Hop-2 selector skips Reddit JS-shell links.
        crawled = {
            "https://overview.test/post": CrawledPage(
                url="https://overview.test/post",
                links=(("https://www.reddit.com/r/Python/comments/abc/python_315/", "Python 3.15 thread"),),
            ),
        }
        self.assertEqual(select_linked_pages(crawled, set(), "Python 3.15", "Python"), [])

    async def test_reddit_direct_url_uses_oauth_when_configured(self):
        html_crawls = []

        async def handler(request):
            if request.url.host == "www.reddit.com" and request.url.path == "/api/v1/access_token":
                return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
            if request.url.host == "oauth.reddit.com":
                return httpx.Response(200, json=[
                    {"data": {"children": [{"kind": "t3", "data": {
                        "title": "Async Tips",
                        "subreddit_name_prefixed": "r/Python",
                        "selftext": "Use TaskGroup for cancellation safety.",
                        "score": 88,
                        "num_comments": 5,
                        "created_utc": 1798200000,
                        "over_18": False,
                    }}]}},
                    {"data": {"children": [{"kind": "t1", "data": {
                        "author": "alice",
                        "body": "Always avoid bare except inside async cancellation paths.",
                        "score": 31,
                    }}]}},
                ])
            html_crawls.append(str(request.url))
            return httpx.Response(200, text="<html><body>shell</body></html>")

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        crawler = WebCrawler(http_client=http, verify_dns=False)
        reddit = RedditClient("cid", "csec", http_client=http)
        client = SearchClient(
            api_key="k",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            base_url="https://rasp.example",
            enable_direct_crawl=True,
            enable_fallbacks=True,
            crawler=crawler,
            reddit_client=reddit,
        )
        try:
            req = build_search_request("https://www.reddit.com/r/Python/comments/abc123/async_tips/")
            outcome = await client.search(req)
            self.assertEqual(outcome.status, "ok")
            self.assertEqual(outcome.results[0].source, "reddit_oauth")
            self.assertIn("TaskGroup", outcome.results[0].content)
            # Bare Reddit URL keeps author text separate and skips comments unless requested.
            self.assertEqual(outcome.results[0].comments, ())
            self.assertEqual(html_crawls, [])
        finally:
            await client.close()
            await http.aclose()


class SearchAndFormattingRegressionTests(unittest.IsolatedAsyncioTestCase):
    def test_sports_and_market_routing_and_mismatch_filters(self):
        la_liga = build_search_request("what's the la liga standing")
        self.assertEqual(la_liga.intent, "sports")
        self.assertEqual(la_liga.entity, "La Liga")
        la_angles = plan_research_angles(la_liga, max_angles=8, include_rasp=True)
        self.assertIn("standings", {a.kind for a in la_angles})
        self.assertIn("bing_news", {a.kind for a in la_angles})
        self.assertIn("publisher_rss", {a.kind for a in la_angles})

        barca = build_search_request("any news related to barcelona's fixture")
        self.assertEqual(barca.intent, "sports")
        self.assertEqual(barca.entity, "Barcelona")
        barca_angles = plan_research_angles(barca, max_angles=8, include_rasp=True)
        self.assertIn("sports_team", {a.kind for a in barca_angles})
        self.assertIn("football", {a.section for a in barca_angles})
        self.assertNotIn("related", barca.entity.lower())

        ton = build_search_request("what's the price of TON in today's market")
        self.assertEqual(ton.intent, "market")
        self.assertEqual(ton.entity, "Toncoin (TON)")
        ton_angles = plan_research_angles(ton, max_angles=8, include_rasp=True)
        self.assertIn("market", {a.kind for a in ton_angles})
        self.assertIn("crypto", {a.section for a in ton_angles})
        self.assertTrue(all("(" not in a.query for a in ton_angles if a.kind in {"bing_news", "gnews", "yahoo_news"}))

        from services.search import rank_search_results
        # Handball match must be rejected for Barcelona football fixture query.
        barca_ranked = rank_search_results({
            "results": [
                {
                    "title": "Industria Kielce vs FC Barcelona",
                    "url": "https://handball.example/kielce-barca",
                    "content": "Handball Champions League preview for FC Barcelona on December 26.",
                },
                {
                    "title": "FC Barcelona next La Liga fixture confirmed",
                    "url": "https://football.example/barca-fixture",
                    "content": "Barcelona face Real Sociedad in their next La Liga match on Sunday.",
                },
            ]
        }, barca)
        self.assertEqual([r.url for r in barca_ranked], ["https://football.example/barca-fixture"])

        # Commodity boom must be rejected for TON crypto market query.
        ton_ranked = rank_search_results({
            "results": [
                {
                    "title": "2000s commodities boom",
                    "url": "https://wiki.example/boom",
                    "content": "Oil tankers and LME zinc surged per metric ton during the commodities boom.",
                },
                {
                    "title": "Toncoin (TON) climbs 4% today",
                    "url": "https://crypto.example/ton-price",
                    "content": "TON is trading at $5.42 USD with strong 24h volume.",
                },
            ]
        }, ton)
        self.assertEqual([r.url for r in ton_ranked], ["https://crypto.example/ton-price"])

    async def test_espn_json_standings_team_schedule_and_crypto_apis(self):
        from services.crawler import (
            fetch_bing_news_rss_fallback,
            fetch_crypto_market_fallback,
            fetch_sports_standings_fallback,
            fetch_sports_team_fallback,
        )

        async def handler(request):
            host = request.url.host
            path = request.url.path
            if host == "site.api.espn.com" and path.endswith("/esp.1/standings"):
                return httpx.Response(200, json={"children": [{"standings": {
                    "seasonDisplayName": "2026-27",
                    "entries": [
                        {"team": {"displayName": "Barcelona"}, "stats": [
                            {"name": "rank", "displayValue": "1"},
                            {"name": "gamesPlayed", "displayValue": "18"},
                            {"name": "wins", "displayValue": "14"},
                            {"name": "ties", "displayValue": "2"},
                            {"name": "losses", "displayValue": "2"},
                            {"name": "pointDifferential", "displayValue": "+31"},
                            {"name": "points", "displayValue": "44"},
                        ]},
                        {"team": {"displayName": "Real Madrid"}, "stats": [
                            {"name": "rank", "displayValue": "2"},
                            {"name": "gamesPlayed", "displayValue": "18"},
                            {"name": "wins", "displayValue": "13"},
                            {"name": "ties", "displayValue": "2"},
                            {"name": "losses", "displayValue": "3"},
                            {"name": "pointDifferential", "displayValue": "+25"},
                            {"name": "points", "displayValue": "41"},
                        ]},
                    ],
                }}]})
            if host == "site.api.espn.com" and path.endswith("/esp.1/teams"):
                return httpx.Response(200, json={"sports": [{"leagues": [{"teams": [
                    {"team": {"id": "83", "displayName": "Barcelona", "shortDisplayName": "Barcelona", "location": "Barcelona"}},
                ]}]}]})
            if host == "site.api.espn.com" and path.endswith("/teams/83/schedule"):
                return httpx.Response(200, json={"events": [
                    {
                        "name": "Barcelona vs Atletico Madrid",
                        "date": "2027-01-04T20:00Z",
                        "league": {"name": "La Liga"},
                        "competitions": [{"status": {"type": {"completed": False}}, "venue": {"fullName": "Camp Nou"}}],
                    },
                ]})
            if host == "site.api.espn.com" and path.endswith("/esp.1/news"):
                return httpx.Response(200, json={"articles": [{
                    "headline": "Barcelona prepare squad for Atletico clash",
                    "description": "Training update ahead of the weekend fixture.",
                    "published": "2026-12-27T04:00:00Z",
                    "links": {"web": {"href": "https://www.espn.com/soccer/story/_/id/999"}},
                }]})
            if host == "api.coingecko.com" and path == "/api/v3/coins/markets":
                return httpx.Response(200, json=[{
                    "id": "the-open-network",
                    "symbol": "ton",
                    "name": "Toncoin",
                    "current_price": 5.42,
                    "price_change_percentage_24h": 3.15,
                    "price_change_percentage_7d_in_currency": 7.4,
                    "market_cap": 13500000000,
                    "total_volume": 420000000,
                    "high_24h": 5.55,
                    "low_24h": 5.18,
                    "market_cap_rank": 10,
                    "last_updated": "2026-12-27T05:00:00Z",
                }])
            if host == "www.bing.com" and path == "/news/search":
                xml = (
                    '<?xml version="1.0"?><rss version="2.0"><channel>'
                    '<item><title>TON rallies on Telegram growth</title>'
                    '<link>https://www.bing.com/news/apiclick.aspx?url=https%3A%2F%2Fwww.coindesk.com%2Fton-rally</link>'
                    '<description>Toncoin rose 3% today.</description>'
                    '<pubDate>Sun, 27 Dec 2026 04:00:00 GMT</pubDate></item>'
                    '</channel></rss>'
                )
                return httpx.Response(200, text=xml, headers={"content-type": "application/rss+xml"})
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            deadline = asyncio.get_running_loop().time() + 5.0
            standings = await fetch_sports_standings_fallback(http, "La Liga standings", deadline)
            self.assertEqual(len(standings), 1)
            self.assertEqual(standings[0].source, "espn_standings")
            self.assertIn("| 1 | Barcelona | 18 | 14 | 2 | 2 | +31 | 44 |", standings[0].extra_tables[0])
            self.assertIn("| 2 | Real Madrid | 18 | 13 | 2 | 3 | +25 | 41 |", standings[0].extra_tables[0])

            team_hits = await fetch_sports_team_fallback(http, "barcelona fixture news", deadline)
            sources = {h.source for h in team_hits}
            self.assertIn("espn_schedule", sources)
            self.assertIn("espn_news", sources)
            self.assertTrue(any("Atletico Madrid" in h.content for h in team_hits))

            ton_hits = await fetch_crypto_market_fallback(http, "what's the price of TON in today's market", deadline)
            self.assertTrue(any(h.source == "coingecko_api" for h in ton_hits))
            cg = next(h for h in ton_hits if h.source == "coingecko_api")
            self.assertIn("$5.4200", cg.content)
            self.assertIn("+3.15%", cg.content)

            bing_hits = await fetch_bing_news_rss_fallback(http, "Toncoin price", deadline)
            self.assertEqual(len(bing_hits), 1)
            self.assertEqual(bing_hits[0].url, "https://www.coindesk.com/ton-rally")
        finally:
            await http.aclose()

    def test_rich_formatting_containers_prices_tables_and_recovery(self):
        from services.formatting import format_answer
        from services.messaging import is_valid_rich_html, recover_rich_blocks

        # Currency/price prose must NEVER turn into <tg-math>.
        price_text = "TON is ==$5.42== (+3.15%), range $5.18 to $5.55, market cap $13.5B."
        price_html = format_answer(price_text)
        self.assertNotIn("<tg-math>", price_html)
        self.assertIn("<mark>$5.42</mark>", price_html)
        self.assertTrue(is_valid_rich_html(price_html))

        # Spaced container + nested container + unclosed trailing container + bullets in callout.
        nested = (
            "::: details More info\n"
            "Summary line.\n\n"
            "::: note Heads up\n"
            "- Point one\n"
            "- Point two\n"
            ":::\n"
            ":::"
        )
        nested_html = format_answer(nested)
        self.assertIn("<details><summary>More info</summary>", nested_html)
        self.assertIn("<blockquote><b>Heads up</b><br/>• Point one<br/>• Point two</blockquote>", nested_html)
        self.assertTrue(is_valid_rich_html(nested_html))

        # Unclosed container at EOF still renders natively.
        unclosed = "::: footer\nLive data snapshot as of Dec 27."
        unclosed_html = format_answer(unclosed)
        self.assertEqual(unclosed_html, "<footer>Live data snapshot as of Dec 27.</footer>")
        self.assertTrue(is_valid_rich_html(unclosed_html))

        # Table with 2-dash separator, escaped pipe, and omitted trailing cell stays a real table.
        table_md = (
            "::: table striped compact Standings\n"
            "Table: Top 2\n"
            "| Team | Note | Pts |\n"
            "| -- | -- | -- |\n"
            "| Barca | A \\| B | 44 |\n"
            "| Madrid | Trailing omitted |\n"
            ":::"
        )
        table_html = format_answer(table_md)
        self.assertIn("<table striped compact>", table_html)
        self.assertIn("<caption>Standings</caption>", table_html)
        self.assertIn("<td>A | B</td>", table_html)
        self.assertIn("<td></td>", table_html)
        self.assertTrue(is_valid_rich_html(table_html))

        # recover_rich_blocks auto-closes unclosed inline tags without stripping formatting.
        recovered = recover_rich_blocks("<p><b>Price: $5.42</p>")
        self.assertIn("<b>Price: $5.42</b>", recovered)
        self.assertTrue(is_valid_rich_html(recovered))

    def test_rich_formatting_urls_escapes_callouts_loose_lists_and_orphan_figures(self):
        from services.formatting import format_answer
        from services.messaging import (
            MAX_RICH_MESSAGE_LENGTH,
            _split_large_block,
            _split_rich_answer,
            is_valid_rich_html,
            sanitize_generated_rich_html,
        )

        # Bare URLs keep underscores, tildes and symbols untouched; Wikipedia parens stay intact.
        wiki = format_answer(
            "See [Python](https://en.wikipedia.org/wiki/Python_(programming_language)) "
            "and https://example.org/_raw_path/~user."
        )
        self.assertIn('href="https://en.wikipedia.org/wiki/Python_(programming_language)"', wiki)
        self.assertIn("https://example.org/_raw_path/~user.", wiki)
        self.assertNotIn("<i>raw</i>", wiki)
        self.assertTrue(is_valid_rich_html(wiki))

        # Backslash escapes render literally; currency ranges never turn into <tg-math>.
        escaped = format_answer(r"\*not italic\* and \$500-\$800, A, — B")
        self.assertNotIn("<i>", escaped)
        self.assertNotIn("<tg-math>", escaped)
        self.assertNotIn(",,", escaped)
        self.assertTrue(is_valid_rich_html(escaped))

        # Loose list items separated by a blank line stay in one <ul>.
        loose = format_answer("- First item\n\n- Second item\n\n- Third item")
        self.assertEqual(loose.count("<ul>"), 1)
        self.assertEqual(loose.count("<li>"), 3)
        self.assertTrue(is_valid_rich_html(loose))

        # GitHub-style blockquote callout renders like native :::note.
        callout = format_answer("> [!WARNING]\n> Backup first\n> - Verify checksum")
        self.assertIn("<blockquote><b>Warning</b><br/>Backup first<br/>• Verify checksum</blockquote>", callout)
        self.assertTrue(is_valid_rich_html(callout))

        # Orphaned <figure>/<figcaption> wrapper is removed when unapproved media is stripped.
        cleaned_fig = sanitize_generated_rich_html(
            '<figure><img src="https://evil.example/x.jpg"/><figcaption>Fake caption</figcaption></figure>'
        )
        self.assertNotIn("<figure", cleaned_fig)
        self.assertNotIn("<figcaption", cleaned_fig)
        self.assertEqual(cleaned_fig, "Fake caption")

        # Streaming guards skip stray operators like `2 * 3` and `a || b`.
        self.assertNotIn("<i>", format_answer("2 * 3", streaming=True))
        self.assertNotIn("<tg-spoiler>", format_answer("a || b", streaming=True))
        self.assertEqual(format_answer(":::details Title", streaming=True), "")

        # Large blockquote splits cleanly without losing rich formatting.
        long_quote = "<blockquote>" + ("word " * 8000) + "</blockquote>"
        self.assertGreater(len(long_quote), MAX_RICH_MESSAGE_LENGTH)
        pieces = _split_large_block(long_quote)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(p.startswith("<blockquote>") and is_valid_rich_html(p) for p in pieces))

        # Cross-chunk footnote links degrade only the dangling anchor instead of flattening rich HTML.
        long_doc = (
            '<p>Intro<a href="#footnote-s1">[1]</a> ' + ("a" * 32000) + "</p>"
            '<a name="footnote-s1"></a><p><b>[1]</b> Source details ' + ("b" * 2000) + "</p>"
        )
        split_chunks = _split_rich_answer(long_doc)
        self.assertIsNotNone(split_chunks)
        self.assertEqual(len(split_chunks), 2)
        self.assertTrue(all(is_valid_rich_html(c) for c in split_chunks))
        self.assertIn("Intro[1]", split_chunks[0])

    def test_casual_slang_vocatives_do_not_hijack_news_roundup(self):
        from services.crawler import condense_search_query
        for text, expected_section in (
            ("what's the news today gng", "world"),
            ("what's the news today fam", "world"),
            ("any tech news today bruh", "technology"),
            ("today's headlines ngl", "world"),
        ):
            with self.subTest(text=text):
                req = build_search_request(text)
                self.assertIsNotNone(req)
                self.assertEqual(req.categories, "news")
                self.assertEqual(req.entity, "")
                self.assertTrue(req.requires_multiple)
                condensed = condense_search_query(
                    req.query, req.entity, intent=req.intent, categories=req.categories,
                )
                self.assertNotIn("gng", condensed.lower())
                self.assertNotIn("fam", condensed.lower())
                self.assertNotIn("bruh", condensed.lower())
                self.assertNotIn("ngl", condensed.lower())
                angles = plan_research_angles(req, max_angles=8, include_rasp=True)
                self.assertIn("bbc", {a.kind for a in angles})
                self.assertIn("gnews", {a.kind for a in angles})
                self.assertIn("bing_news", {a.kind for a in angles})
                self.assertIn("publisher_rss", {a.kind for a in angles})
                self.assertIn(expected_section, {a.section for a in angles})

    def test_league_standing_followup_and_leaked_xml_tool_call_stripping(self):
        from services.search import has_leaked_search_tool_call, strip_leaked_tool_calls

        prior = [
            {"role": "user", "content": "Latest message from spike. (@spike):\nany news related to barcelona's fixture"},
            {"role": "assistant", "content": "Next up is the Catalan derby away at Espanyol on 2 Jan 2027."},
        ]
        req = build_search_request("what's the league standing?", prior, allow_optional=True)
        self.assertIsNotNone(req)
        self.assertEqual(req.intent, "sports")
        self.assertEqual(req.entity, "La Liga")
        self.assertFalse(req.optional)

        self.assertTrue(has_leaked_search_tool_call("<tool_call>search_web</tool_call>"))
        self.assertEqual(strip_leaked_tool_calls("<tool_call>search_web</tool_call>"), "")
        self.assertEqual(
            strip_leaked_tool_calls("Hello\n<tool_call>\n{\"name\":\"search_web\"}\n</tool_call>\nWorld"),
            "Hello\n\nWorld",
        )
        # Preserve literal tags inside code blocks.
        self.assertIn(
            "<tool_call>search_web</tool_call>",
            strip_leaked_tool_calls("`<tool_call>search_web</tool_call>`"),
        )

    def test_casual_you_got_sports_and_public_lookups(self):
        for text, expected_intent, expected_entity in (
            ("yo, you got the schedule of barcelona's matches?", "sports", "Barcelona"),
            ("do you have barcelona's schedule?", "sports", "Barcelona"),
            ("you got the la liga standings?", "sports", "La Liga"),
            ("barcelona schedule", "sports", "Barcelona"),
            ("you got the price of TON?", "market", "Toncoin (TON)"),
            ("you got any news on barcelona?", "news", "Barcelona"),
        ):
            with self.subTest(text=text):
                req = build_search_request(text, allow_optional=True)
                self.assertIsNotNone(req, f"Expected search request for: {text}")
                self.assertEqual(req.intent, expected_intent)
                self.assertEqual(req.entity, expected_entity)
                self.assertFalse(req.optional)

        # Ensure personal "you" questions stay offline.
        self.assertIsNone(build_search_request("do you remember me?", allow_optional=True))
        self.assertIsNone(build_search_request("what do you think about me?", allow_optional=True))

    def test_sports_stats_and_this_season_routing(self):
        for text, expected_entity in (
            ("what's the stats of la liga this season by now", "La Liga"),
            ("premier league top scorers this season", "Premier League"),
            ("who is leading the premier league", "Premier League"),
            ("barcelona stats this season", "Barcelona"),
        ):
            with self.subTest(text=text):
                req = build_search_request(text, allow_optional=True)
                self.assertIsNotNone(req)
                self.assertEqual(req.intent, "sports")
                self.assertEqual(req.entity, expected_entity)
                self.assertFalse(req.optional)

    def test_broad_query_routing_and_tool_shard_streaming_guard(self):
        from services.crawler import condense_search_query
        from services.model import _safe_tool_prefix
        from services.search import has_leaked_search_tool_call, strip_leaked_tool_calls

        for text in (
            "s&p 500 today",
            "nextjs 16 features",
            "yo you got info on deepseek v4",
            "movies releasing this weekend",
            "when is the next iphone coming out",
            "man united next match",
            "who won the arsenal game yesterday",
            "bitcoin price rn",
            "usd to inr rate",
        ):
            with self.subTest(text=text):
                req = build_search_request(text, allow_optional=True)
                self.assertIsNotNone(req, f"Expected search request for: {text}")

        # "man" inside "man united" must not be stripped as a casual vocative.
        self.assertIn("man", condense_search_query("man united next match", "Manchester United").lower())
        self.assertEqual(
            condense_search_query("yo you got info on deepseek v4", "deepseek v4").lower(),
            "deepseek v4",
        )

        # Streaming prefix holdback must stop tool-call shards before they reach Telegram.
        self.assertEqual(_safe_tool_prefix("<tool_call>search_web</tool_call>"), 0)
        self.assertEqual(_safe_tool_prefix("Answer: <tool_ca"), len("Answer: "))
        self.assertEqual(_safe_tool_prefix("Hello\n<function=search_web>"), len("Hello\n"))
        self.assertEqual(_safe_tool_prefix("Hello\nsearch_web {}"), len("Hello\n"))
        self.assertEqual(_safe_tool_prefix("Normal prose."), len("Normal prose."))

        # Unclosed and alternate tool-call shard formats must be stripped.
        self.assertTrue(has_leaked_search_tool_call("<tool_call>search_web"))
        self.assertEqual(strip_leaked_tool_calls("<tool_call>search_web"), "")
        self.assertEqual(
            strip_leaked_tool_calls("Hi\n<function=search_web>{}</function>\nDone"),
            "Hi\n\nDone",
        )

    def test_headlines_sports_fixtures_markets_and_query_preservation(self):
        # Conversational lead-ins must route headlines/news instead of dropping to None.
        for text, expected_entity in (
            ("get me some top headlines of the day", ""),
            ("grab me today's top headlines", ""),
            ("pull up the latest news", ""),
            ("fetch me world news", ""),
            ("bring me breaking news", ""),
            ("give me some top stories today", ""),
            ("get me latest AI news", "AI"),
        ):
            with self.subTest(text=text):
                req = build_search_request(text, allow_optional=True)
                self.assertIsNotNone(req, f"Expected search request for: {text}")
                self.assertEqual(req.categories, "news")
                self.assertEqual(req.time_range, "day")
                self.assertEqual(req.entity, expected_entity)
                self.assertFalse(req.optional)

        # Team fixture mentioning a league must route to sports_team + scoreboard, NEVER standings('Barcelona').
        barca = build_search_request("when's barcelona's next la liga match?", allow_optional=True)
        self.assertEqual((barca.intent, barca.entity, barca.optional), ("sports", "Barcelona", False))
        barca_angles = plan_research_angles(barca, max_angles=8, include_rasp=False)
        self.assertIn("sports_team", {a.kind for a in barca_angles})
        self.assertIn("scoreboard", {a.kind for a in barca_angles})
        self.assertNotIn("standings", {a.kind for a in barca_angles})

        # "vs" with sports score intent stays sports, not Wikipedia comparison.
        clasico = build_search_request("barcelona vs real madrid score", allow_optional=True)
        self.assertEqual(clasico.intent, "sports")
        clasico_angles = plan_research_angles(clasico, max_angles=8, include_rasp=False)
        self.assertIn("sports_team", {a.kind for a in clasico_angles})
        self.assertNotIn("wiki", {a.kind for a in clasico_angles if a.name in {"side_a", "side_b"}})

        # Live scores / upcoming league matches route to scoreboard.
        for text in ("nba scores today", "upcoming la liga matches", "live football scores right now", "when is the next f1 race?"):
            with self.subTest(text=text):
                req = build_search_request(text, allow_optional=True)
                self.assertEqual(req.intent, "sports")
                self.assertIn("scoreboard", {a.kind for a in plan_research_angles(req, max_angles=8, include_rasp=False)})
        f1 = build_search_request("when is the next f1 race?", allow_optional=True)
        self.assertEqual(f1.entity, "Formula 1")

        # Market stats for specific assets vs broad market overview.
        btc_stats = build_search_request("get me market stats for bitcoin", allow_optional=True)
        self.assertEqual((btc_stats.intent, btc_stats.entity), ("market", "Bitcoin (BTC)"))
        self.assertIn("market", {a.kind for a in plan_research_angles(btc_stats, max_angles=6, include_rasp=False)})

        nvda = build_search_request("how is nvidia stock doing today?", allow_optional=True)
        self.assertEqual((nvda.intent, nvda.entity), ("market", "NVIDIA (NVDA)"))

        crypto_ov = build_search_request("crypto market stats today", allow_optional=True)
        self.assertEqual(crypto_ov.intent, "market")
        self.assertIn("market_overview", {a.kind for a in plan_research_angles(crypto_ov, max_angles=6, include_rasp=False)})

        stock_ov = build_search_request("how's the stock market today?", allow_optional=True)
        self.assertEqual(stock_ov.intent, "market")
        self.assertIn("market_overview", {a.kind for a in plan_research_angles(stock_ov, max_angles=6, include_rasp=False)})

        # Release notes route to technical with clean entity, not generic news.
        fastapi = build_search_request("latest release notes for fastapi", allow_optional=True)
        self.assertEqual((fastapi.intent, fastapi.entity), ("technical", "fastapi"))

        # Personal questions stay offline.
        self.assertIsNone(build_search_request("do you remember me?", allow_optional=True))
        self.assertIsNone(build_search_request("what do you think about me?", allow_optional=True))

    async def test_scoreboard_market_overview_and_searxng_status_logging(self):
        from services.crawler import (
            fetch_market_overview_fallback,
            fetch_searxng_fallback,
            fetch_sports_scoreboard_fallback,
        )

        async def handler(request):
            host = request.url.host
            path = request.url.path
            if host == "site.api.espn.com" and path.endswith("/basketball/nba/scoreboard"):
                return httpx.Response(200, json={"events": [{
                    "name": "Boston Celtics at Los Angeles Lakers",
                    "date": "2026-12-27T20:00Z",
                    "competitions": [{
                        "status": {"type": {"state": "in", "shortDetail": "Q3 5:12"}},
                        "competitors": [
                            {"team": {"shortDisplayName": "Lakers"}, "score": "88"},
                            {"team": {"shortDisplayName": "Celtics"}, "score": "84"},
                        ],
                    }],
                }]})
            if host == "api.coingecko.com" and path == "/api/v3/global":
                return httpx.Response(200, json={"data": {
                    "total_market_cap": {"usd": 3_420_000_000_000},
                    "total_volume": {"usd": 115_000_000_000},
                    "market_cap_change_percentage_24h_usd": 2.15,
                    "market_cap_percentage": {"btc": 54.2, "eth": 14.8},
                    "active_cryptocurrencies": 15200,
                }})
            if host == "api.coingecko.com" and path == "/api/v3/search/trending":
                return httpx.Response(200, json={"coins": [{
                    "item": {"name": "Solana", "symbol": "sol", "market_cap_rank": 5, "data": {"price": 182.5}},
                }]})
            if host == "searx.example":
                return httpx.Response(429, text="Too Many Requests", headers={"content-type": "text/html"})
            return httpx.Response(404)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            deadline = asyncio.get_running_loop().time() + 5.0
            sb = await fetch_sports_scoreboard_fallback(http, "nba scores today", deadline)
            self.assertEqual(len(sb), 1)
            self.assertEqual(sb[0].source, "espn_scoreboard")
            self.assertIn("Lakers 88 vs Celtics 84", sb[0].content)
            self.assertIn("Q3 5:12", sb[0].content)

            ov = await fetch_market_overview_fallback(http, "crypto market stats today", deadline)
            sources = {h.source for h in ov}
            self.assertIn("coingecko_global", sources)
            self.assertIn("coingecko_trending", sources)
            glob = next(h for h in ov if h.source == "coingecko_global")
            self.assertIn("$3.42T", glob.content)
            self.assertIn("54.2%", glob.content)

            with self.assertLogs("services.crawler", level="WARNING") as logs:
                sx_hits, sx_meta = await fetch_searxng_fallback(http, "https://searx.example", "barcelona", deadline)
            self.assertEqual(sx_hits, [])
            self.assertEqual(sx_meta["status_code"], 429)
            self.assertTrue(any("429" in line for line in logs.output))
        finally:
            await http.aclose()

    def test_tight_budget_preserves_specialist_angles_and_unicode_linked_pages(self):
        from services.research import recovery_angles

        cases = (
            ("Compare FastAPI vs Litestar Python frameworks", 8, {"wiki", "stackexchange", "github"}),
            ("latest FDA treatment guidelines for migraine", 6, {"openalex"}),
            ("Tesla Q4 earnings report revenue", 7, {"publisher_rss"}),
            ("What is the quantum error correction threshold?", 6, {"arxiv", "openalex"}),
            ("Dune 3 movie release date reviews", 7, {"gnews"}),
        )
        for query, budget, expected in cases:
            with self.subTest(query=query, budget=budget):
                req = build_search_request(query, allow_optional=True)
                self.assertIsNotNone(req)
                angles = plan_research_angles(req, max_angles=budget, include_rasp=False)
                kinds = {a.kind for a in angles}
                self.assertTrue(expected <= kinds, f"{expected} not subset of {kinds} for {query}")

        # Related query coverage across cooking, DIY, travel, and history.
        for query, token in (
            ("sourdough bread recipe baking", "ingredients"),
            ("diy how to fix leaking faucet", "tools"),
            ("Kyoto travel itinerary visa", "opening hours"),
            ("Roman Empire history timeline", "key events"),
        ):
            with self.subTest(related_for=query):
                req = SearchRequest(query, entity=query.split()[0])
                rel = plan_related_queries(req)
                self.assertTrue(any(token in q.lower() for q in rel), f"{token} missing from {rel}")

        # plan_linked_angles does not duplicate topic when related term already contains it.
        req = build_search_request("Python 3.15 features", allow_optional=True)
        hits = [
            FallbackHit("Python 3.15 JIT Compiler", "https://a.test/1", "Python 3.15 JIT Compiler speed.", "rasp"),
            FallbackHit("Python 3.15 JIT Compiler benchmark", "https://b.test/2", "Python 3.15 JIT Compiler results.", "hn_algolia"),
        ]
        linked_angles, _ = plan_linked_angles(req, hits, include_rasp=True, max_angles=6)
        self.assertTrue(all("python python" not in a.query.lower() for a in linked_angles))

        # recovery_angles includes openalex for health queries.
        health_req = build_search_request("what are migraine treatment guidelines?", allow_optional=True)
        self.assertIsNotNone(health_req)
        self.assertIn("openalex", {a.kind for a in recovery_angles(health_req, set())})

        # select_linked_pages handles Unicode/non-English, PDFs, institutional hosts, and malformed URLs.
        crawled = {
            "https://example.org/overview": CrawledPage(
                url="https://example.org/overview",
                links=(
                    ("https://bad.example:invalid/path", "Broken URL"),
                    ("https://ja.wikipedia.org/wiki/東京タワー", "東京タワー ガイド"),
                    ("https://www.who.int/publications/report.pdf", "WHO migraine treatment report"),
                    ("https://www.gov.in/documents/policy-guide", "Policy guide India"),
                ),
            ),
        }
        uni_links = select_linked_pages(crawled, set(), "東京タワー 観光", "東京タワー", limit=2)
        self.assertEqual(uni_links, ["https://ja.wikipedia.org/wiki/東京タワー"])
        pdf_links = select_linked_pages(crawled, set(), "migraine treatment report", "migraine", limit=2)
        self.assertIn("https://www.who.int/publications/report.pdf", pdf_links)

        # Spoofed hosts like evil-github.com must not get the authoritative domain boost.
        from services.research import _is_authoritative_host
        self.assertTrue(_is_authoritative_host("github.com"))
        self.assertTrue(_is_authoritative_host("raw.github.com"))
        self.assertFalse(_is_authoritative_host("evil-github.com"))
        self.assertFalse(_is_authoritative_host("fake-nature.com"))


if __name__ == "__main__":
    unittest.main()
