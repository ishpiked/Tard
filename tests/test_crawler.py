import json
import unittest
from datetime import datetime, timezone

import httpx

from services.crawler import (
    PageSection,
    WebCrawler,
    bm25_select_sections,
    condense_search_query,
    extract_page_content,
    fetch_arxiv_fallback,
    fetch_bbc_rss_fallback,
    fetch_hn_fallback,
    fetch_stackexchange_fallback,
    fetch_weather_fallback,
    fetch_wikipedia_fallback,
    is_safe_public_url,
)
from services.formatting import format_answer
from services.messaging import format_search_progress, is_valid_rich_html, plain_text
from services.rich import presentation_guidance
from services.search import (
    SearchClient,
    SearchProgress,
    SearchRequest,
    build_search_request,
    format_search_evidence,
)


class CrawlerExtractionTests(unittest.TestCase):
    def test_ssrf_url_guard_blocks_private_and_invalid_targets(self):
        for bad in (
            "http://127.0.0.1/secret",
            "http://10.0.0.1/admin",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost:8000/",
            "https://internal.local/data",
            "https://user:pass@example.com/",
            "file:///etc/passwd",
            "https://example.com/file.pdf",
            "https://example.com/image.png",
            "not-a-url",
        ):
            with self.subTest(url=bad):
                self.assertFalse(is_safe_public_url(bad))
        self.assertTrue(is_safe_public_url("https://example.com/article"))
        self.assertTrue(is_safe_public_url("http://docs.python.org/3/library/asyncio.html"))

    def test_structured_html_extracts_tables_faqs_metadata_and_strips_boilerplate(self):
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Widget Comparison</title>
            <meta name="description" content="Complete benchmark of Widget A vs Widget B.">
            <meta property="og:site_name" content="BenchLab">
            <meta property="article:published_time" content="2026-12-20T09:00:00Z">
            <script type="application/ld+json">
            {
                "@context": "https://schema.org",
                "@graph": [
                    {
                        "@type": "Product",
                        "name": "Widget A",
                        "offers": {"price": "49", "priceCurrency": "USD", "availability": "https://schema.org/InStock"},
                        "aggregateRating": {"ratingValue": "4.7", "reviewCount": "120"}
                    },
                    {
                        "@type": "Question",
                        "name": "Does Widget A support fast charging?",
                        "acceptedAnswer": {"text": "Yes, up to 65W via USB-C."}
                    }
                ]
            }
            </script>
            <style>.hidden { display: none; }</style>
        </head>
        <body>
            <nav>Home | About | Login | Pricing</nav>
            <div class="cookie-banner">Accept all cookies to continue browsing.</div>
            <main>
                <h1>Widget A vs Widget B</h1>
                <p>Widget A costs $49 and delivers 92% efficiency under sustained load.</p>
                <h2>Specs</h2>
                <table>
                    <tr><th>Model</th><th>Price</th><th>Power</th></tr>
                    <tr><td>Widget A</td><td>$49</td><td>65W</td></tr>
                    <tr><td>Widget B</td><td>$79</td><td>100W</td></tr>
                </table>
                <ul>
                    <li>Compact aluminum chassis</li>
                    <li>Two year hardware warranty</li>
                </ul>
            </main>
            <footer>Copyright 2026 BenchLab</footer>
        </body>
        </html>
        """
        page = extract_page_content(html, "https://benchlab.example/widgets")
        self.assertFalse(page.blocked)
        self.assertEqual(page.title, "Widget Comparison")
        self.assertEqual(page.site_name, "BenchLab")
        self.assertEqual(page.published_at, datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc))
        self.assertTrue(page.tables)
        self.assertIn("| Widget A | $49 | 65W |", page.tables[0])
        self.assertEqual(len(page.faqs), 1)
        self.assertIn("65W", page.faqs[0][1])
        self.assertTrue(any("49 USD" in fact for fact in page.facts))
        self.assertTrue(any("4.7/5" in fact for fact in page.facts))
        self.assertNotIn("Accept all cookies", page.text)
        self.assertNotIn("Login | Pricing", page.text)
        self.assertNotIn("display: none", page.text)

    def test_block_page_detection(self):
        challenge = "<html><title>Just a moment...</title><body>Checking your browser before accessing example.com</body></html>"
        page = extract_page_content(challenge, "https://example.com/")
        self.assertTrue(page.blocked)

    def test_bm25_prioritizes_relevant_heading_and_table_sections(self):
        sections = (
            PageSection("Introduction", "General overview about the company founded in 2015."),
            PageSection("Pricing Table", "| Plan | Price |\n| --- | --- |\n| Pro | $20 |\n| Max | $50 |", is_table=True),
            PageSection("Careers", "We are hiring engineers in Berlin and London for frontend roles."),
        )
        picked = bm25_select_sections(
            sections,
            "compare pro max pricing",
            entity="Pro",
            intent="comparison",
            max_chunks=2,
        )
        self.assertEqual(picked[0][0], "Pricing Table")
        self.assertIn("$20", picked[0][1])

    def test_condense_search_query_distills_conversational_prefix(self):
        self.assertEqual(
            condense_search_query("Can you tell me what is the latest Python version?", "Python"),
            "the latest Python version",
        )
        long_q = "Please can you find out everything about the new solid state EV battery recycling breakthrough announced this week?"
        condensed = condense_search_query(long_q, "EV battery recycling")
        self.assertLess(len(condensed.split()), len(long_q.split()))


class CrawlerNetworkAndFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_crawler_fetches_caches_and_validates_redirects(self):
        calls = []

        async def handler(request):
            calls.append(str(request.url))
            if request.url.path == "/redirect":
                return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
            if request.url.path == "/login-redir":
                return httpx.Response(302, headers={"location": "https://example.com/login?next=/"})
            if request.url.path == "/slow":
                await __import__("asyncio").sleep(2.5)
                return httpx.Response(200, headers={"content-type": "text/html"}, text="<p>too slow</p>")
            if request.url.path == "/ok":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    text=(
                        "<html><body><article><h1>Report</h1>"
                        "<p>This is a full detailed technical article about asynchronous web crawlers "
                        "that achieve 99% uptime across distributed production clusters while preserving "
                        "structured HTML tables, headings, lists, and accurate publication timestamps.</p>"
                        "</article></body></html>"
                    ),
                )
            return httpx.Response(404)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        crawler = WebCrawler(http_client=client, verify_dns=False)
        try:
            pages = await crawler.crawl_many(
                ["https://example.com/ok", "https://example.com/redirect", "https://example.com/login-redir", "https://example.com/slow"],
                min_ready=1,
                straggler_grace_seconds=0.1,
            )
            self.assertIn("https://example.com/ok", pages)
            self.assertNotIn("https://example.com/redirect", pages)
            self.assertNotIn("https://example.com/login-redir", pages)
            self.assertNotIn("https://example.com/slow", pages)
            # Second fetch must hit cache
            cached = await crawler.fetch_page("https://example.com/ok")
            self.assertIsNotNone(cached)
            self.assertEqual(calls.count("https://example.com/ok"), 1)
        finally:
            await client.aclose()

    async def test_open_fallback_providers_parse_structured_responses(self):
        async def handler(request):
            host = request.url.host
            if host == "geocoding-api.open-meteo.com":
                return httpx.Response(200, json={"results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.68, "longitude": 139.69}]})
            if host == "api.open-meteo.com":
                return httpx.Response(200, json={
                    "current": {"time": "2026-12-27T01:00", "temperature_2m": 8.5, "apparent_temperature": 6.2,
                                "relative_humidity_2m": 55, "precipitation": 0.0, "weather_code": 1, "wind_speed_10m": 12.0},
                    "daily": {"time": ["2026-12-27"], "temperature_2m_min": [4.0], "temperature_2m_max": [11.0],
                              "precipitation_probability_max": [10], "weather_code": [1]},
                })
            if host == "export.arxiv.org":
                return httpx.Response(200, text="""<?xml version="1.0"?>
                    <feed xmlns="http://www.w3.org/2005/Atom">
                        <entry>
                            <id>https://arxiv.org/abs/2612.00001</id>
                            <title>Fast Sparse Attention</title>
                            <summary>A new linear attention method for long contexts.</summary>
                            <published>2026-12-20T00:00:00Z</published>
                            <author><name>Ada Lovelace</name></author>
                        </entry>
                    </feed>""")
            if host == "en.wikipedia.org":
                return httpx.Response(200, json={"query": {"pages": {"1": {
                    "index": 1, "title": "Python (programming language)",
                    "extract": "Python is a high-level programming language.",
                    "fullurl": "https://en.wikipedia.org/wiki/Python_(programming_language)",
                    "touched": "2026-12-20T00:00:00Z",
                }}}})
            if host == "feeds.bbci.co.uk":
                return httpx.Response(200, text="""<rss><channel><item>
                    <title>Global Summit Opens</title>
                    <link>https://www.bbc.com/news/world-1</link>
                    <description>Leaders met in Geneva today.</description>
                    <pubDate>Sun, 27 Dec 2026 00:00:00 GMT</pubDate>
                </item></channel></rss>""")
            if host == "hn.algolia.com":
                return httpx.Response(200, json={"hits": [{
                    "title": "AsyncIO 4.0 Benchmarks",
                    "url": "https://example.org/asyncio",
                    "points": 310,
                    "num_comments": 88,
                    "created_at": "2026-12-26T18:00:00Z",
                    "author": "pg",
                }]})
            if host == "api.stackexchange.com":
                return httpx.Response(200, json={"items": [{
                    "title": "How to cancel asyncio TaskGroup cleanly",
                    "link": "https://stackoverflow.com/questions/123",
                    "tags": ["python", "asyncio"],
                    "score": 42,
                    "is_answered": True,
                    "last_activity_date": 1798300000,
                }]})
            return httpx.Response(404)

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        loop_time = __import__("asyncio").get_running_loop().time() + 10.0
        try:
            weather = await fetch_weather_fallback(client, "Tokyo", loop_time)
            self.assertEqual(len(weather), 1)
            self.assertIn("8.5 C", weather[0].content)
            self.assertTrue(weather[0].extra_tables)

            papers = await fetch_arxiv_fallback(client, "sparse attention", loop_time)
            self.assertEqual(papers[0].title, "Fast Sparse Attention")

            wiki = await fetch_wikipedia_fallback(client, "Python", loop_time)
            self.assertEqual(wiki[0].source, "wikipedia")

            bbc = await fetch_bbc_rss_fallback(client, "", loop_time, section="world")
            self.assertEqual(bbc[0].title, "Global Summit Opens")

            hn = await fetch_hn_fallback(client, "asyncio", loop_time)
            self.assertIn("310 points", hn[0].content)

            se = await fetch_stackexchange_fallback(client, "asyncio taskgroup", loop_time)
            self.assertIn("answered", se[0].content)
        finally:
            await client.aclose()

    async def test_rasp_timeout_rescued_by_fallback_and_direct_crawl(self):
        rasp_calls = 0

        async def rasp_handler(request):
            nonlocal rasp_calls
            rasp_calls += 1
            raise httpx.ReadTimeout("rasp hung", request=request)

        async def crawl_handler(request):
            host = request.url.host
            if host == "en.wikipedia.org":
                return httpx.Response(200, json={"query": {"pages": {"1": {
                    "index": 1,
                    "title": "Python release history",
                    "extract": "Python is a widely used programming language with structured releases.",
                    "fullurl": "https://example.org/python-info",
                    "touched": "2026-12-20T00:00:00Z",
                }}}})
            if host == "example.org":
                return httpx.Response(
                    200,
                    headers={"content-type": "text/html"},
                    text="<html><head><title>Python Info</title></head><body><main><h1>Python Releases</h1><p>Python ships annual releases with performance gains up to 15%.</p><table><tr><th>Version</th><th>Year</th></tr><tr><td>3.14</td><td>2025</td></tr><tr><td>3.15</td><td>2026</td></tr></table></main></body></html>",
                )
            return httpx.Response(200, json={"hits": []})

        crawl_http = httpx.AsyncClient(transport=httpx.MockTransport(crawl_handler))
        crawler = WebCrawler(http_client=crawl_http, verify_dns=False)
        client = SearchClient(
            api_key="key",
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(rasp_handler)),
            base_url="https://rasp.example",
            enable_direct_crawl=True,
            enable_fallbacks=True,
            crawler=crawler,
            rasp_timeout_seconds=2.0,
            deadline_seconds=8.0,
        )
        try:
            req = build_search_request("latest Python release")
            outcome = await client.search(req)
            self.assertEqual(outcome.status, "ok")
            self.assertTrue(outcome.fallback_used)
            # Skips retrying Rasp immediately after timeout!
            self.assertEqual(rasp_calls, 1)
            self.assertTrue(outcome.results[0].crawled)
            self.assertTrue(outcome.results[0].tables)

            evidence = format_search_evidence(outcome, request=req)
            self.assertNotIn("https://", evidence)
            self.assertIn("tables", evidence)
            self.assertIn("Presentation intent", evidence)
            self.assertIn("3.15", evidence)

            # Second identical query hits TTL cache.
            cached = await client.search(req)
            self.assertEqual(cached.status, "ok")
            self.assertEqual(rasp_calls, 1)

            # Another timeout opens the circuit breaker so next unique query skips Rasp.
            req2 = SearchRequest("Rust async runtime", "general", entity="Rust", intent="technical")
            await client.search(req2)
            self.assertEqual(rasp_calls, 2)
            self.assertTrue(client._rasp_circuit_open())
            req3 = SearchRequest("Go garbage collector", "general", entity="Go", intent="technical")
            await client.search(req3)
            self.assertEqual(rasp_calls, 2)
        finally:
            await client.close()
            await crawl_http.aclose()


class ExtendedRichFormattingTests(unittest.TestCase):
    def test_new_inline_syntax_and_safety(self):
        rendered = format_answer(
            "Use ++underline++, H~2~O, x^2^, ==key metric==, C++, and $10 to $20 plus \\(E = mc^2\\)."
        )
        self.assertTrue(is_valid_rich_html(rendered))
        self.assertIn("<u>underline</u>", rendered)
        self.assertIn("<sub>2</sub>", rendered)
        self.assertIn("<sup>2</sup>", rendered)
        self.assertIn("<mark>key metric</mark>", rendered)
        self.assertIn("C++", rendered)
        self.assertIn("$10 to $20", rendered)
        self.assertNotIn("<tg-math>10 to </tg-math>", rendered)
        self.assertIn("<tg-math>E = mc^2</tg-math>", rendered)

        # Streaming C++ must not auto-close into C++++
        streamed = format_answer("Learning C++", streaming=True)
        self.assertNotIn("C++++", plain_text(streamed))
        self.assertTrue(is_valid_rich_html(streamed))

    def test_rich_containers_table_caption_and_definitions(self):
        sample = (
            ":::details open Overview\nMain context.\n:::\n\n"
            ":::expandable\nA long collapsible passage.\n:::\n\n"
            ":::quote Ada Lovelace\nAnalytical engines weave algebra.\n:::\n\n"
            ":::note\nCheck the latest date.\n:::\n\n"
            ":::tip\nKeep tables under 4 columns.\n:::\n\n"
            ":::warning\nBreaking change in v2.\n:::\n\n"
            ":::footer\nBased on reports through December 2026.\n:::\n\n"
            ":::aside Linus Torvalds\nTalk is cheap. Show me the code.\n:::\n\n"
            ":::table bordered striped compact Comparison\n"
            "| Plan | Cost |\n| --- | --- |\n| Free | $0 |\n| Pro | $10 |\n"
            ":::\n\n"
            "Table: Release dates\n"
            "| Ver | Year |\n| --- | --- |\n| 1.0 | 2024 |\n\n"
            "Latency\n: Under 50 ms\nThroughput\n: 1200 req/s"
        )
        html = format_answer(sample)
        self.assertTrue(is_valid_rich_html(html), html)
        self.assertIn("<details open><summary>Overview</summary>", html)
        self.assertIn("<blockquote expandable>", html)
        self.assertIn("<cite>Ada Lovelace</cite>", html)
        self.assertIn("<blockquote><b>Note</b><br/>", html)
        self.assertIn("<blockquote><b>Tip</b><br/>", html)
        self.assertIn("<blockquote><b>Warning</b><br/>", html)
        self.assertIn("<footer>Based on reports through December 2026.</footer>", html)
        self.assertIn("<aside>Talk is cheap. Show me the code.<cite>Linus Torvalds</cite></aside>", html)
        self.assertIn('<table bordered striped compact><caption>Comparison</caption>', html)
        self.assertIn("<table><caption>Release dates</caption>", html)
        self.assertIn("<li><b>Latency:</b> Under 50 ms</li>", html)
        self.assertIn("<li><b>Throughput:</b> 1200 req/s</li>", html)

    def test_search_progress_and_guidance(self):
        crawling = format_search_progress(SearchProgress("crawling", result_count=3, domains=("a.test", "b.test")))
        self.assertIn("Reading 3 pages", crawling)
        self.assertIn("a.test, b.test", crawling)
        fallback = format_search_progress(SearchProgress("fallback"))
        self.assertIn("additional sources", fallback)

        guide = presentation_guidance("What is the latest news?", search_intent="news")
        self.assertIn("Web result layout:", guide)
        self.assertIn(":::warning", guide)
        self.assertIn(":::footer", guide)

        plain = presentation_guidance("yo", "group")
        self.assertNotIn("Web result layout:", plain)

    def test_markdown_json_and_rss_extractors(self):
        md = extract_page_content(
            "# Rich Messages\n\n## Limits\n\nUp to 32768 characters and 500 blocks.",
            "https://core.telegram.org/bots/api/rich-messages.md",
            "text/markdown; charset=utf-8",
        )
        self.assertEqual(md.title, "Rich Messages")
        self.assertGreater(md.word_count, 5)
        self.assertTrue(any(s.heading == "Limits" for s in md.sections))

        js = extract_page_content(
            json.dumps({"slideshow": {"title": "Sample", "author": "Ada"}}),
            "https://httpbin.org/json",
            "application/json",
        )
        self.assertGreater(js.word_count, 0)
        self.assertIn("Sample", js.text)

        rss = extract_page_content(
            "<rss><channel><title>World Feed</title><item><title>Summit Opens</title>"
            "<description>Delegations arrived in Geneva today for trade talks.</description>"
            "<pubDate>Sun, 27 Dec 2026 00:00:00 GMT</pubDate></item></channel></rss>",
            "https://feeds.bbci.co.uk/news/world/rss.xml",
            "text/xml; charset=utf-8",
        )
        self.assertEqual(rss.title, "World Feed")
        self.assertEqual(rss.sections[0].heading, "Summit Opens")
        self.assertIsNotNone(rss.published_at)


if __name__ == "__main__":
    unittest.main()
