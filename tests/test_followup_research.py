import time
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

import httpx

from services.crawler import WebCrawler
from services.planner import plan_request
from services.research_memory import (
    ResearchMemoryStore,
    build_followup_queries,
    select_sources_for_quote,
    split_followup_topics,
)
from services.search import SearchClient, SearchRequest


def _msg(text="", *, reply_to=None, quote_text=None):
    quote = None
    if quote_text is not None:
        quote = SimpleNamespace(text=quote_text, api_kwargs={})
    return SimpleNamespace(
        text=text,
        caption=None,
        quote=quote,
        reply_to_message=reply_to,
        external_reply=None,
        entities=[],
        caption_entities=[],
        api_kwargs={},
        rich_message=None,
        rich_texts=None,
    )


def _bbc_homepage_html():
    articles = [f"https://www.bbc.com/news/2026/12/27/story-{i}" for i in range(1, 9)]
    links = []
    for i, url in enumerate(articles, 1):
        links.append(f'<a href="{url}">Story {i}: Test headline {i}</a>')
    links.append(f'<a href="{articles[0]}">Story 1 duplicate link</a>')
    links.append('<a href="/news">News</a>')
    links.append('<a href="/">Home</a>')
    links.append('<a href="/about">About</a>')
    return f"""<!doctype html><html><head><title>BBC News</title></head><body>
<header><nav><a href="/news">News</a><a href="/sport">Sport</a></nav></header>
<main><h1>BBC News</h1><p>The BBC homepage with breaking news, analysis and sport coverage.</p>
<ul>{"".join(f"<li>{link}</li>" for link in links)}</ul>
</main></body></html>"""


def _article_html(index: int) -> str:
    return f"""<!doctype html><html><head>
<title>Story {index}: Test headline {index}</title>
<meta property="article:published_time" content="2026-12-27T0{index}:00:00Z" />
</head><body><article>
<h1>Story {index}: Test headline {index}</h1>
<p>Story {index} reports details about the event. Officials gave context and next steps.</p>
<p>Unique conclusion for story {index}.</p>
</article></body></html>"""


def _bbc_handler(calls, request):
    url = str(request.url)
    calls.append(url)
    if url == "https://www.bbc.com/":
        return httpx.Response(200, text=_bbc_homepage_html(), headers={"content-type": "text/html"})
    if url.startswith("https://www.bbc.com/news/2026/12/27/story-"):
        index = int(url.rsplit("-", 1)[-1])
        return httpx.Response(200, text=_article_html(index), headers={"content-type": "text/html"})
    if url.startswith("https://trawler.onrender.com/search"):
        # Discovery follow-up search
        q = request.url.params.get("q", "")
        return httpx.Response(200, json={"results": [
            {"title": f"Extra source for {q[:40]}", "url": "https://example.com/extra-1", "content": "Independent report confirms additional details."},
            {"title": f"Another source for {q[:40]}", "url": "https://reuters.com/extra-2", "content": "Reuters confirms separate details."},
        ]}, headers={"content-type": "application/json"})
    if url == "https://example.com/extra-1":
        return httpx.Response(200, text="<html><head><title>Extra 1</title></head><body><article><h1>Extra 1</h1><p>Independent report says the commander was identified by officials and the strike hit near Beirut.</p></article></body></html>", headers={"content-type": "text/html"})
    if url == "https://reuters.com/extra-2":
        return httpx.Response(200, text="<html><head><title>Extra 2</title></head><body><article><h1>Extra 2</h1><p>Reuters reports protests blocked the Ayalon Highway and police used water cannons.</p></article></body></html>", headers={"content-type": "text/html"})
    return httpx.Response(404)


class ResearchMemoryTests(IsolatedAsyncioTestCase):
    async def test_select_sources_for_quote_picks_matching_article(self):
        store = ResearchMemoryStore()
        results = [
            SimpleNamespace(url="https://www.bbc.com/", title="BBC News", content="homepage", parent_url="", topic="", source_id="1", published_at=None, coverage="full"),
            SimpleNamespace(url="https://www.bbc.com/news/2026/12/27/story-1", title="Story 1: Hezbollah commander killed", content="Hezbollah commander killed in Israeli air strike near Beirut.", parent_url="https://www.bbc.com/", topic="news", source_id="2", published_at=None, coverage="full"),
            SimpleNamespace(url="https://www.bbc.com/news/2026/12/27/story-2", title="Story 2: Tel Aviv protests", content="Pro Netanyahu protesters broke through barricades onto a Tel Aviv highway.", parent_url="https://www.bbc.com/", topic="news", source_id="3", published_at=None, coverage="full"),
        ]
        store.remember(chat_id=1, thread_id=0, message_ids=[100], query="bbc", subject="bbc", results=results)
        ctx = store.get(chat_id=1, thread_id=0, message_id=100)
        picked = select_sources_for_quote(ctx, "Pro-Netanyahu protesters broke through barricades onto a Tel Aviv highway")
        self.assertTrue(picked)
        self.assertEqual(picked[0].url, "https://www.bbc.com/news/2026/12/27/story-2")

    async def test_expired_context_is_not_returned(self):
        store = ResearchMemoryStore(ttl_seconds=60)
        store.remember(chat_id=1, thread_id=0, message_ids=[10], query="q", subject="s", results=[SimpleNamespace(url="https://example.com/a", title="A", content="A", parent_url="", topic="", source_id="1", published_at=None, coverage="full")])
        ctx = store.get(chat_id=1, thread_id=0, message_id=10)
        self.assertIsNotNone(ctx)
        # Force expiry by manipulating entry.
        key = (1, 0, 10)
        old = store._entries[key]
        store._entries[key] = old.__class__(**{**old.__dict__, "created_at": time.monotonic() - 9999})
        self.assertIsNone(store.get(chat_id=1, thread_id=0, message_id=10))

    async def test_clear_scope_removes_entries(self):
        store = ResearchMemoryStore()
        store.remember(chat_id=1, thread_id=0, message_ids=[10], query="q", subject="s", results=[SimpleNamespace(url="https://example.com/a", title="A", content="A", parent_url="", topic="", source_id="1", published_at=None, coverage="full")])
        store.clear_scope(chat_id=1, thread_id=0)
        self.assertIsNone(store.get(chat_id=1, thread_id=0, message_id=10))


class FollowupPlannerTests(IsolatedAsyncioTestCase):
    async def test_quote_followup_builds_research_plan_without_urls(self):
        store = ResearchMemoryStore()
        results = [
            SimpleNamespace(url="https://www.bbc.com/news/2026/12/27/story-1", title="Story 1: Hezbollah commander killed", content="Hezbollah commander killed in Israeli air strike near Beirut.", parent_url="https://www.bbc.com/", topic="news", source_id="2", published_at=None, coverage="full"),
            SimpleNamespace(url="https://www.bbc.com/news/2026/12/27/story-2", title="Story 2: Tel Aviv protests", content="Pro Netanyahu protesters broke through barricades onto a Tel Aviv highway.", parent_url="https://www.bbc.com/", topic="news", source_id="3", published_at=None, coverage="full"),
        ]
        store.remember(chat_id=1, thread_id=0, message_ids=[100], query="bbc", subject="bbc", results=results)
        ctx = store.get(chat_id=1, thread_id=0, message_id=100)
        bot_msg = _msg("briefing")
        msg = _msg("gimme more details on this", reply_to=bot_msg, quote_text="Middle East: Hezbollah's top military commander killed in an Israeli air strike. Separately, pro-Netanyahu protesters broke through barricades onto a Tel Aviv highway.")
        plan = plan_request(msg, "gimme more details on this", bot_username="TheTardBot", research_context=ctx)
        self.assertEqual(plan.operation, "research")
        self.assertIsNotNone(plan.search_request)
        self.assertEqual(plan.search_request.intent, "research_followup")
        self.assertTrue(plan.search_request.followup_queries)
        self.assertTrue(plan.search_request.known_source_urls)
        self.assertIn("https://www.bbc.com/news/2026/12/27/story-1", plan.search_request.known_source_urls)
        self.assertIn("https://www.bbc.com/news/2026/12/27/story-2", plan.search_request.known_source_urls)

    async def test_selected_quote_without_urls_still_triggers_followup(self):
        bot_msg = _msg("old answer")
        msg = _msg("gimme more details on this", reply_to=bot_msg, quote_text="Some event happened in Paris yesterday.")
        plan = plan_request(msg, "gimme more details on this", research_context=None)
        self.assertIsNotNone(plan.search_request)
        self.assertEqual(plan.search_request.intent, "research_followup")
        self.assertIn("Paris", plan.search_request.followup_subject)

    async def test_ordinal_second_one_narrows_to_second_article(self):
        store = ResearchMemoryStore()
        results = [
            SimpleNamespace(url="https://www.bbc.com/news/2026/12/27/story-1", title="Story 1", content="First event details.", parent_url="https://www.bbc.com/", topic="news", source_id="2", published_at=None, coverage="full"),
            SimpleNamespace(url="https://www.bbc.com/news/2026/12/27/story-2", title="Story 2", content="Second event details.", parent_url="https://www.bbc.com/", topic="news", source_id="3", published_at=None, coverage="full"),
        ]
        store.remember(chat_id=1, thread_id=0, message_ids=[100], query="bbc", subject="bbc", results=results)
        ctx = store.get(chat_id=1, thread_id=0, message_id=100)
        bot_msg = _msg("briefing")
        msg = _msg("explain the second one", reply_to=bot_msg)
        plan = plan_request(msg, "explain the second one", research_context=ctx)
        self.assertEqual(plan.search_request.intent, "research_followup")
        self.assertEqual(plan.search_request.known_source_urls, ("https://www.bbc.com/news/2026/12/27/story-2",))

    async def test_offline_request_still_wins(self):
        bot_msg = _msg("briefing")
        msg = _msg("don't open links, just explain this", reply_to=bot_msg, quote_text="Some event")
        plan = plan_request(msg, "don't open links, just explain this", research_context=None)
        self.assertEqual(plan.operation, "conversation")
        self.assertTrue(plan.offline)

    async def test_split_topics_and_queries(self):
        quote = "Middle East: Hezbollah's top military commander killed in an Israeli air strike. Separately, pro-Netanyahu protesters broke through barricades onto a Tel Aviv highway."
        topics = split_followup_topics(quote)
        self.assertGreaterEqual(len(topics), 2)
        queries = build_followup_queries(quote)
        self.assertGreaterEqual(len(queries), 2)
        joined = " ".join(queries).lower()
        self.assertTrue("hezbollah" in joined or "commander" in joined)
        self.assertTrue("tel aviv" in joined or "protest" in joined)


class FollowupSearchTests(IsolatedAsyncioTestCase):
    async def test_public_topic_without_configured_indexes_does_not_forward_the_quote(self):
        requests = []
        target = "https://publisher.example/study"

        def fetch(request):
            if request.url.host == "api.mwmbl.org":
                requests.append(request.url.params["s"])
                return httpx.Response(200, json=[{"title": "Solar cells", "url": target,
                                                  "extract": "Solar cells in the field"}])
            if str(request.url) == target:
                return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                    "<article><h1>Solar cells</h1><p>Solar cells convert sunlight into electricity. "
                    "A laboratory compared the efficiency of many different panels in a controlled test.</p></article>"))
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(fetch)) as http:
            crawler = WebCrawler(http_client=http, verify_dns=False)
            client = SearchClient(http_client=http, base_url="", searxng_base_url="", crawler=crawler,
                                  enable_fallbacks=True, enable_direct_crawl=True)
            ctx = SimpleNamespace(subject="Solar cells", query="Solar cells technology", sources=())
            for quote in ("", "Selected sentence from a reply"):
                msg = _msg("more details", reply_to=_msg("Earlier answer"), quote_text=quote)
                req = plan_request(msg, "more details", research_context=ctx).search_request
                outcome = await client.search(req)
                if not quote:
                    self.assertEqual(outcome.status, "ok")
                    self.assertTrue(outcome.results[0].crawled)
                    self.assertEqual(outcome.results[0].url, target)
                else:
                    self.assertEqual(outcome.status, "empty")
            self.assertEqual(requests, ["Solar cells"])

    async def test_followup_fetches_known_articles_and_runs_discovery(self):
        calls = []

        async def handler(request):
            return _bbc_handler(calls, request)

        crawler = WebCrawler(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True), timeout_seconds=2.0)
        search = SearchClient(
            api_key="",
            base_url="https://searx.example",
            deadline_seconds=8.0,
            enable_direct_crawl=True,
            enable_fallbacks=True,
            enable_research=True,
            searxng_base_url="https://trawler.onrender.com",
            searxng_api_key="dummy",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
            crawler=crawler,
        )
        request = SearchRequest(
            query="gimme more details on this",
            intent="research_followup",
            entity="Hezbollah commander killed",
            categories="news",
            urls=("https://www.bbc.com/news/2026/12/27/story-1", "https://www.bbc.com/news/2026/12/27/story-2"),
            known_source_urls=("https://www.bbc.com/news/2026/12/27/story-1", "https://www.bbc.com/news/2026/12/27/story-2"),
            followup_subject="Hezbollah commander killed in an Israeli air strike. Pro-Netanyahu protesters broke through barricades onto a Tel Aviv highway.",
            followup_queries=(
                "Hezbollah commander killed Israeli air strike details latest",
                "Tel Aviv pro-Netanyahu protesters highway barricades details latest",
            ),
            selected_quote="Middle East: Hezbollah's top military commander killed in an Israeli air strike. Separately, pro-Netanyahu protesters broke through barricades onto a Tel Aviv highway.",
            requires_multiple=True,
        )
        try:
            outcome = await search.search(request)
        finally:
            await search.close()
            await crawler.close()

        self.assertEqual(outcome.status, "ok")
        urls = [r.url for r in outcome.results]
        # Known original articles were fetched.
        self.assertIn("https://www.bbc.com/news/2026/12/27/story-1", urls)
        self.assertIn("https://www.bbc.com/news/2026/12/27/story-2", urls)
        # Discovery search was executed.
        self.assertTrue(any("trawler.onrender.com/search" in u for u in calls))
        # The actual article content was fetched, not just homepage.
        self.assertTrue(any("Unique conclusion for story 1." in (r.content or "") for r in outcome.results))
        self.assertTrue(any("Unique conclusion for story 2." in (r.content or "") for r in outcome.results))
        # Homepage was not used as sole evidence.
        self.assertFalse(all(r.url.rstrip("/") == "https://www.bbc.com" for r in outcome.results))

    async def test_followup_works_when_original_article_inaccessible(self):
        calls = []

        async def handler(request):
            url = str(request.url)
            calls.append(url)
            if url == "https://www.bbc.com/news/2026/12/27/story-1":
                return httpx.Response(404)
            if url.startswith("https://trawler.onrender.com/search"):
                return httpx.Response(200, json={"results": [
                    {"title": "Hezbollah commander killed in Israeli air strike - Reuters", "url": "https://reuters.com/world/story-1", "content": "Reuters reports Hezbollah commander was killed in an Israeli air strike in Beirut and officials confirmed the death."},
                ]}, headers={"content-type": "application/json"})
            if url == "https://reuters.com/world/story-1":
                return httpx.Response(200, text="<html><head><title>Reuters report</title></head><body><article><h1>Hezbollah commander killed in Israeli air strike</h1><p>Reuters reports the commander was killed in a Beirut strike and officials confirmed the death.</p><p>More details emerged after the strike.</p></article></body></html>", headers={"content-type": "text/html"})
            return httpx.Response(404)

        crawler = WebCrawler(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True), timeout_seconds=2.0)
        search = SearchClient(
            api_key="",
            base_url="",
            deadline_seconds=8.0,
            enable_direct_crawl=True,
            enable_fallbacks=True,
            enable_research=False,
            searxng_base_url="https://trawler.onrender.com",
            searxng_api_key="dummy",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
            crawler=crawler,
        )
        request = SearchRequest(
            query="more details",
            intent="research_followup",
            entity="story 1",
            categories="news",
            urls=("https://www.bbc.com/news/2026/12/27/story-1",),
            known_source_urls=("https://www.bbc.com/news/2026/12/27/story-1",),
            followup_subject="Hezbollah commander killed in Israeli air strike",
            followup_queries=("Hezbollah commander killed Israeli air strike Beirut details",),
        )
        try:
            outcome = await search.search(request)
        finally:
            await search.close()
            await crawler.close()

        self.assertEqual(outcome.status, "ok")
        self.assertTrue(any("reuters.com/world/story-1" in r.url for r in outcome.results))
        self.assertTrue(any("trawler.onrender.com/search" in u for u in calls))

    async def test_followup_without_known_urls_uses_discovery_only(self):
        calls = []

        async def handler(request):
            url = str(request.url)
            calls.append(url)
            if url.startswith("https://trawler.onrender.com/search"):
                return httpx.Response(200, json={"results": [
                    {"title": "Paris event details confirmed", "url": "https://apnews.com/article/1", "content": "AP confirms the Paris event happened yesterday and adds new information."},
                ]}, headers={"content-type": "application/json"})
            if url == "https://apnews.com/article/1":
                return httpx.Response(200, text="<html><head><title>Paris event details</title></head><body><article><h1>Paris event details</h1><p>AP confirms the Paris event happened yesterday and adds new information from officials.</p></article></body></html>", headers={"content-type": "text/html"})
            return httpx.Response(404)

        crawler = WebCrawler(http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True), timeout_seconds=2.0)
        search = SearchClient(
            api_key="",
            base_url="",
            deadline_seconds=8.0,
            enable_direct_crawl=True,
            enable_fallbacks=True,
            enable_research=False,
            searxng_base_url="https://trawler.onrender.com",
            searxng_api_key="dummy",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=False),
            crawler=crawler,
        )
        request = SearchRequest(
            query="more details on this",
            intent="research_followup",
            entity="event",
            categories="news",
            urls=(),
            known_source_urls=(),
            followup_subject="Some event happened in Paris yesterday",
            followup_queries=("Some event happened in Paris yesterday details",),
            selected_quote="Some event happened in Paris yesterday",
        )
        try:
            outcome = await search.search(request)
        finally:
            await search.close()
            await crawler.close()

        self.assertEqual(outcome.status, "ok")
        self.assertTrue(any("apnews.com/article/1" in r.url for r in outcome.results))
        self.assertTrue(any("trawler.onrender.com/search" in u for u in calls))
