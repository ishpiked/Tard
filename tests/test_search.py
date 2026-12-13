import asyncio
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from services.fetch import FetchError, FetchResponse
from services.messaging import render_answer
from services.providers import Jina, Mwmbl, ProviderError, Reader, Usage
from services.request import Request, current
from services.routing import Route, RouteKind, route_message
from services.search import discover, rank_documents, topic
from services.web import Document, WebResult, WebService


def page(url, body, status=200):
    return FetchResponse(url, status, {"content-type": "text/html"}, body.encode())


class SearchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "index.db"
        self.fetcher = SimpleNamespace(fetch=AsyncMock(), close=AsyncMock())
        self.provider = SimpleNamespace(name="test", search=AsyncMock(return_value=[]))
        self.web = WebService(self.path, (), self.fetcher, self.provider)
        self.web.index.initialize()
        self.addAsyncCleanup(self.web.close)
        self.update = SimpleNamespace(effective_message=object())

    async def test_leads_need_extraction_and_never_enter_cache(self):
        self.provider.search.return_value = [
            "https://blocked.example/", "https://docs.example/guide", "http://127.0.0.1/",
        ]
        visited = []
        gate = asyncio.Event()

        async def fetch(url):
            visited.append(url)
            if len(visited) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), 0.5)
            if "blocked" in url:
                raise FetchError("robots_denied")
            return page(url, "<article><p>" + "SQLite FTS5 ranking and scoring. " * 6 + "</p></article>")

        self.fetcher.fetch.side_effect = fetch
        events = []

        async def progress(state, label):
            events.append((state, label))

        result = await self.web.retrieve(
            route_message(self.update, "Search the web for SQLite FTS5 ranking"), on_event=progress,
        )
        self.assertEqual(self.provider.search.await_args_list[0].args, ("SQLite FTS5 ranking",))
        self.assertEqual(len(visited), 2)
        self.assertIn(("query", "SQLite FTS5 ranking"), events)
        self.assertNotIn(("read", "blocked.example"), events)
        self.assertIn(("read", "docs.example"), events)
        self.assertNotIn("blocked.example", result.evidence_message())
        self.assertEqual(len(result.documents), 1)
        self.assertEqual(result.candidates_found, 2)
        self.assertEqual(result.pages_read, 1)
        self.assertEqual(self.web.index.pages_indexed_count(), 0)
        self.assertFalse(self.web._cache)
        self.assertIsNone(self.web.index.claim_next_discovery())

    async def test_deep_research_reads_up_to_eight_independent_publishers(self):
        batches = {
            "orbital debris policy": [
                f"https://publisher{i}.example/story" for i in range(4)
            ],
            "orbital debris policy official": [
                f"https://publisher{i}.example/story" for i in range(4, 8)
            ],
        }
        self.provider.search.side_effect = lambda query: batches[query]

        async def fetch(url):
            return page(
                url,
                "<article><h1>Orbital debris policy</h1><p>"
                "Orbital debris policy research and evidence.</p></article>",
            )

        self.fetcher.fetch.side_effect = fetch
        result = await self.web.retrieve(
            route_message(self.update, "Research orbital debris policy"),
        )

        self.assertEqual(self.provider.search.await_count, 1)
        self.assertEqual(result.pages_read, 4)
        self.assertEqual(result.independent_publishers, 4)
        self.assertEqual(result.candidates_found, 4)

    async def test_deep_research_uses_remaining_budget_after_weak_first_pass(self):
        batches = {
            "orbital debris policy": [
                f"https://publisher{i}.example/story" for i in range(4)
            ],
            "orbital debris policy clean": [
                f"https://publisher{i}.example/story" for i in range(4, 8)
            ],
        }

        class FakeProvider:
            name = "mwmbl"

            async def search(self, query):
                return batches[query]

        async def read(url):
            publisher = int(url.split("publisher", 1)[1].split(".", 1)[0])
            body = (
                "Orbital debris policy research offers evidence."
                if publisher in {0, 1} or publisher >= 4
                else "An unrelated city festival schedule and venue list."
            )
            return Document(
                "Orbital debris policy" if publisher in {0, 1} or publisher >= 4
                else "City festival schedule",
                body,
                url,
                "Research",
                0.9,
                "",
                datetime.now(timezone.utc).isoformat(),
                "article",
            )

        usage = Usage()
        documents = await discover(
            FakeProvider(),
            "orbital debris policy",
            ("orbital debris policy clean",),
            read,
            usage,
            deep_research=True,
        )

        self.assertEqual(usage.pages, 8)
        self.assertEqual(len(documents), 6)
        self.assertEqual(
            len({doc.url.split("/")[2] for doc in documents}),
            6,
        )

    async def test_retry_and_empty_evidence(self):
        result = await self.web.retrieve(Route(RouteKind.SEARCH, "latest volcano activity"))
        self.assertEqual(result.documents, ())
        self.assertEqual(self.provider.search.await_count, 2)
        a, b = self.provider.search.await_args_list
        self.assertNotEqual(a.args, b.args)
        self.web.provider = None
        result = await self.web.retrieve(Route(RouteKind.SEARCH, "no matching evidence"))
        self.assertEqual(result.provider_status, "disabled")
        self.assertEqual(result.provider_calls, 0)
        answer = await Request("x").generate(None, None, [], Route(RouteKind.SEARCH), result)
        self.assertIn("for this request", answer)

    async def test_strong_local_results_and_explicit_override(self):
        now = datetime.now(timezone.utc).isoformat()
        for i in range(3):
            self.web.index.upsert(Document(
                f"Orbital science {i}", f"Orbital science study {i}", f"https://{i}.example/",
                "Research", 1, now, now, "article",
            ))
        await self.web.retrieve(Route(RouteKind.SEARCH, "orbital science"))
        self.provider.search.assert_not_awaited()
        second = SimpleNamespace(
            name="second",
            search=AsyncMock(return_value=[]),
        )
        self.web.additional_providers = (second,)
        await self.web.retrieve(Route(RouteKind.SEARCH, "search for orbital science"))
        self.provider.search.assert_awaited()
        second.search.assert_awaited()

    async def test_private_and_casual(self):
        for message in ("hi", "how are you today?", "rewrite today's bulletin"):
            self.assertIsNone(await self.web.retrieve(route_message(self.update, message)))
        for message in ("search @alice", "search https://example.org/?key=1",
                        "search api_key=private", "search abc\nquoted history"):
            self.assertEqual(topic(message), "")
        await self.web.retrieve(Route(RouteKind.SEARCH, "verify this", local_only=True))
        self.provider.search.assert_not_awaited()

    async def test_numbered_qa_label_is_not_treated_as_private_input(self):
        self.assertEqual(topic("QA 2: Search SQLite BM25"), "SQLite BM25")
        self.assertEqual(topic("Search SQLite BM25"), "SQLite BM25")
        for message in (
            "QA 2: search https://example.org/?key=1",
            "QA 2: search @alice",
            "QA 2: search api_key=private",
        ):
            self.assertEqual(topic(message), "")

    async def test_standalone_sqlite_bm25_retrieves_official_index_result(self):
        now = datetime.now(timezone.utc).isoformat()
        official = Document(
            "SQLite FTS5 Extension",
            "The SQLite FTS5 extension provides the BM25 ranking function.",
            "https://sqlite.org/fts5.html",
            "SQLite",
            1.0,
            now,
            now,
            "article",
        )
        self.web.index.upsert(official)

        for message in (
            "Search SQLite BM25",
            "QA 2: Search SQLite BM25",
        ):
            previous_calls = len(self.provider.search.await_args_list)
            result = await self.web.retrieve(
                route_message(self.update, message),
            )
            self.assertEqual(
                [doc.url for doc in result.documents],
                [official.url],
            )
            self.assertEqual(result.provider_status, "no_match")
            self.assertEqual(
                self.provider.search.await_args_list[previous_calls].args[0],
                "SQLite BM25",
            )

    async def test_two_discovery_providers_run_in_parallel_and_are_attributed(self):
        started = set()
        both_started = asyncio.Event()

        class FakeProvider:
            def __init__(self, name, url):
                self.name = name
                self.url = url
                self.calls = 0

            async def search(self, query):
                self.calls += 1
                started.add(self.name)
                if len(started) == 2:
                    both_started.set()
                await asyncio.wait_for(both_started.wait(), 0.5)
                return [self.url]

        first = FakeProvider("mwmbl", "https://first.example/story")
        second = FakeProvider("jina", "https://second.example/story")
        ignored = FakeProvider("third", "https://third.example/story")

        async def read(url):
            return Document(
                "Wildfire risk study",
                "Wildfire risk study reports relevant evidence.",
                url,
                "Research",
                0.9,
                "",
                datetime.now(timezone.utc).isoformat(),
                "article",
            )

        usage = Usage()
        documents = await discover(
            (first, second, ignored),
            "wildfire risk study",
            (),
            read,
            usage,
        )

        self.assertEqual(started, {"mwmbl", "jina"})
        self.assertEqual(ignored.calls, 0)
        self.assertEqual(len(documents), 2)
        self.assertEqual(usage.pages, 2)
        self.assertEqual(
            {name: stat["status"] for name, stat in usage.provider_stats.items()},
            {"mwmbl": "ok", "jina": "ok"},
        )

    async def test_stale_pages_are_read_but_rejected_for_current_questions(self):
        provider = SimpleNamespace(
            name="mwmbl",
            search=AsyncMock(return_value=["https://news.example/old-result"]),
        )

        async def read(url):
            return Document(
                "Liverpool score",
                "Liverpool score result was reported.",
                url,
                "News",
                0.8,
                "2020-01-01T00:00:00+00:00",
                datetime.now(timezone.utc).isoformat(),
                "article",
            )

        usage = Usage()
        documents = await discover(
            provider,
            "current Liverpool score",
            (),
            read,
            usage,
            fresh_query="current Liverpool score",
        )

        self.assertEqual(documents, [])
        self.assertEqual(usage.status, "stale")
        self.assertEqual(usage.provider_stats["mwmbl"]["stale_pages"], 1)

    async def test_evidence_rank_prefers_topic_specific_official_document(self):
        official = Document(
            "SQLite FTS5 BM25 ranking",
            "SQLite documents its BM25 ranking function for FTS5.",
            "https://sqlite.org/fts5.html",
            "SQLite",
            1.0,
            "",
            datetime.now(timezone.utc).isoformat(),
            "article",
        )
        news = Document(
            "Technology news roundup",
            "SQLite FTS5 BM25 was mentioned in a broad technology news roundup.",
            "https://news.example/roundup",
            "News",
            0.8,
            "",
            datetime.now(timezone.utc).isoformat(),
            "article",
        )

        ranked = rank_documents("SQLite FTS5 BM25", [news, official])

        self.assertEqual(ranked[0].url, official.url)

    async def test_explicit_search_does_not_fetch_rss_feed_live(self):
        feed_source = SimpleNamespace(
            key="sports",
            title="Sports RSS",
            url="https://feeds.example/sports.xml",
            quality=0.9,
            topics=("sports", "football", "match", "score"),
        )
        service = WebService(
            self.path,
            (feed_source,),
            self.fetcher,
            self.provider,
        )
        await asyncio.to_thread(service.index.initialize)
        self.addAsyncCleanup(service.close)

        result = await service.retrieve(
            route_message(
                self.update,
                "Search the web for the current sports result Liverpool",
            )
        )

        self.provider.search.assert_awaited()
        self.fetcher.fetch.assert_not_awaited()
        self.assertEqual(result.documents, ())
        self.assertEqual(result.provider_status, "no_match")

    async def test_disabled_discovery_returns_request_specific_failure_without_network(self):
        query = "Search the web for how SQLite FTS5 ranks BM25 results"
        message = SimpleNamespace(
            text=query,
            reply_to_message=None,
            external_reply=None,
            quote=None,
        )
        update = SimpleNamespace(
            effective_message=message,
            guest_message=None,
        )
        route = route_message(
            update,
            query,
            request_id="disabled-search",
        )
        with (
            patch("config.settings.SEARCH_PROVIDERS", ()),
            patch("config.settings.RSS_DISCOVERY_ENABLED", False),
            patch("config.settings.WEB_CRAWLER_ENABLED", False),
        ):
            self.web.provider = None
            self.web.additional_providers = ()
            self.web.rss_enabled = False
            await self.web.start()
            self.assertIsNone(self.web._crawler_task)
            self.assertEqual(await self.web.crawl_once(), 0)
            with self.assertLogs("services.web", level="INFO") as captured:
                result = await self.web.retrieve(route)
            answer = await Request("disabled-search").generate(
                None,
                None,
                [],
                route,
                result,
            )
            headlines_route = route_message(
                update,
                "What's the news today?",
                request_id="disabled-headlines",
            )
            self.assertEqual(headlines_route.kind, RouteKind.HEADLINES)
            with self.assertLogs("services.web", level="INFO") as headline_logs:
                headlines = await self.web.retrieve(headlines_route)
            headlines_answer = await Request("disabled-headlines").generate(
                None,
                None,
                [],
                headlines_route,
                headlines,
            )

        self.assertEqual(result.provider_status, "disabled")
        self.assertEqual(result.provider_calls, 0)
        self.assertEqual(result.pages_read, 0)
        self.assertIn("provider=disabled status=disabled", "\n".join(captured.output))
        self.assertIn("for this request", answer)
        self.assertNotIn("internet", answer.lower())
        self.assertIn(
            "provider=local_index rss_enabled=False pages_read=0 result_count=0",
            "\n".join(headline_logs.output),
        )
        self.assertIn("headlines", headlines_answer.lower())
        self.assertIn("verify", headlines_answer.lower())
        self.fetcher.fetch.assert_not_awaited()

    async def test_irrelevant_index_hits_are_not_evidence_or_read_events(self):
        irrelevant = Document(
            "SQLite and BM25",
            "Documentation about unrelated query engines.",
            "https://crawler.example/irrelevant",
            "Crawler",
            0.5,
            "",
            datetime.now(timezone.utc).isoformat(),
            "article",
        )
        relevant = Document(
            "SQLite docs BM25 query ranking",
            "SQLite documentation explains BM25 query ranking.",
            "https://sqlite.org/fts5.html",
            "SQLite",
            1.0,
            "",
            datetime.now(timezone.utc).isoformat(),
            "article",
        )
        self.web.index.search = lambda *args: [irrelevant, relevant]
        events = []

        async def progress(state, label):
            events.append((state, label))

        result = await self.web.retrieve(
            Route(
                RouteKind.SEARCH,
                "SQLite docs BM25 query ranking",
                local_only=True,
            ),
            on_event=progress,
        )

        self.assertEqual([doc.url for doc in result.documents], [relevant.url])
        self.assertNotIn(("read", "Crawler"), events)
        self.assertNotIn(("read", "SQLite"), events)

    async def test_mwmbl_contract(self):
        def handle(request):
            self.assertEqual(request.url.host, "api.mwmbl.org")
            self.assertEqual(dict(request.url.params), {"q": "volcano"})
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, json={"results": [
                {"url": "https://example.org/", "content": "invented proof"}, None, {},
            ]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            self.assertEqual(await Mwmbl(client).search("volcano"), ["https://example.org/"])

    async def test_configured_mwmbl_and_jina_are_both_opt_in(self):
        with (
            patch("config.settings.SEARCH_PROVIDERS", ("mwmbl", "jina")),
            patch("config.settings.JINA_SEARCH_MONTHLY_CALLS", 1),
            patch("config.settings.JINA_SEARCH_MONTHLY_TOKENS", 10000),
            patch.dict(os.environ, {"JINA_API_KEY": "test-key"}),
        ):
            service = WebService.configured(self.path.with_name("configured.db"))

        self.addAsyncCleanup(service.close)
        self.assertEqual(service.provider.name, "mwmbl")
        self.assertEqual(
            [provider.name for provider in service.additional_providers],
            ["jina"],
        )

    async def test_jina_atomic_budget_survives_restart(self):
        calls = []

        def send(request):
            calls.append(request)
            self.assertEqual(request.url.host, "s.jina.ai")
            self.assertEqual(request.url.path, "/")
            self.assertEqual(json.loads(request.content), {"q": "science", "num": 5})
            self.assertEqual(request.headers["X-Respond-With"], "no-content")
            self.assertEqual(request.headers["X-Token-Budget"], "10000")
            self.assertEqual(request.headers["accept"], "application/json")
            return httpx.Response(200, json={"data": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            with self.assertRaises(ProviderError):
                await Jina(client, self.path, "test", 0, 0).search("science")
            results = await asyncio.gather(*(
                Jina(client, self.path, "test", 10, 10000).search("science") for _ in range(3)
            ), return_exceptions=True)
            self.assertEqual(len(calls), 1)
            self.assertEqual(sum(str(e) == "quota_exhausted" for e in results), 2)
            with self.assertRaises(ProviderError):
                await Jina(client, self.path, "test", 1, 20000).search("science")

    async def test_reader_only_for_public_boilerplate_leads(self):
        calls = []
        url = "https://allowed.example/story"

        def read(request):
            calls.append(request)
            self.assertEqual(json.loads(request.content), {"url": url})
            self.assertNotIn("authorization", request.headers)
            return httpx.Response(200, json={"data": {"url": url, "content": "Real article. " * 20}})

        async with httpx.AsyncClient(transport=httpx.MockTransport(read)) as client:
            self.web.reader = Reader(client, {"allowed.example"})
            for target, body in [
                (url + "?sig=x", "menu"), (url, "sign in to continue"),
                (url, "subscription required"), (url, "captcha"),
            ]:
                self.fetcher.fetch.return_value = page(target, f"<p>{body}</p>")
                with self.assertRaises(FetchError):
                    await self.web._read_url(target, lead=True)
            self.fetcher.fetch.return_value = page(url, "<p>menu</p>")
            await self.web.retrieve(Route(RouteKind.READ_URL, url, url))
            self.assertFalse(calls)
            doc = await self.web._read_url(url, lead=True)
            self.assertEqual(doc.kind, "reader_excerpt")
            self.assertEqual(len(calls), 1)

    async def test_headline_timeout_uses_verified_links(self):
        doc = Document("Daily report", "Evidence", "https://example.org/report",
                       "Example News", 1, "", "", "feed_excerpt")
        req = Request("x", sources={"S1": doc.url})
        context = SimpleNamespace(application=SimpleNamespace(bot_data={"model_client": None}))
        result = await req.generate(AsyncMock(side_effect=asyncio.TimeoutError),
                                    context, [], Route(RouteKind.HEADLINES), WebResult((doc,)))
        token = current.set(req)
        try:
            self.assertIn('href="https://example.org/report"', render_answer(result))
            self.assertIn("feed excerpt", result)
            self.assertIn("Example News, date unavailable", result)
        finally:
            current.reset(token)
