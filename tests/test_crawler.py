import asyncio
import json
import unittest
from datetime import datetime, timezone

import httpx

from services.crawler import (
    PageSection,
    WebCrawler,
    _parse_espn_standings_html,
    _safe_get_json,
    _safe_get_text,
    bm25_select_sections,
    condense_search_query,
    detect_news_section,
    detect_sports_league,
    extract_page_content,
    fetch_arxiv_fallback,
    fetch_bbc_rss_fallback,
    fetch_github_fallback,
    fetch_hn_fallback,
    fetch_package_fallback,
    fetch_publisher_rss_fallback,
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
    strip_leaked_tool_calls,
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

    def test_long_sections_are_ranked_by_the_passage_returned(self):
        text = "General information about our study. " * 90
        text += "Orchid battery recycling efficiency reached 97 percent."
        page = extract_page_content(f"<article><p>{text}</p></article>", "https://report.example/study")
        for size in (180, 1000):
            selected = bm25_select_sections(page.sections, "Orchid battery recycling efficiency",
                                            max_chunks=1, max_chars_per_chunk=size)
            self.assertLessEqual(len(selected[0][1]), size)
            self.assertIn("97 percent", selected[0][1])

    def test_long_document_preserves_conclusion_and_distinct_similar_paragraphs(self):
        common = "The latest measurements for each run of this process were independently checked. "
        body = "".join(f"<p>{common}Run {i}.</p>" for i in range(450))
        page = extract_page_content(f"<article>{body}</article>", "https://report.example/article")
        self.assertTrue(page.truncated)
        self.assertLessEqual(len(page.text), 28000)
        for number in (0, 1, 225, 449):
            self.assertIn(f"Run {number}.", page.text)

    def test_huge_paragraph_has_bounded_search_windows_with_the_original_heading(self):
        filler = "Background information for this trial. " * 3000
        text = f"Opening. {filler}Orchid recycling reached 97 percent. {filler}Conclusion."
        page = extract_page_content(f"<article><h2>Trial</h2><p>{text}</p></article>",
                                    "https://report.example/trial")
        self.assertTrue(page.truncated)
        self.assertLessEqual(sum(len(s.text) for s in page.sections), 84000)
        self.assertTrue(page.sections[0].text.startswith("Opening."))
        self.assertTrue(page.sections[-1].text.endswith("Conclusion."))
        selected = bm25_select_sections(page.sections, "Orchid recycling", max_chunks=1)
        self.assertEqual(selected[0][0], "Trial")
        self.assertIn("97 percent", selected[0][1])

    def test_condense_search_query_distills_conversational_prefix(self):
        self.assertEqual(
            condense_search_query("Can you tell me what is the latest Python version?", "Python"),
            "the latest Python version",
        )
        long_q = "Please can you find out everything about the new solid state EV battery recycling breakthrough announced this week?"
        condensed = condense_search_query(long_q, "EV battery recycling")
        self.assertLess(len(condensed.split()), len(long_q.split()))


class CrawlerNetworkAndFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_feed_limit_is_shared_and_atom_uses_the_public_article_link(self):
        def feed(request):
            if request.url.host == "www.theguardian.com":
                items = "".join(f"<item><title>Brief {i}</title><link>https://paper.example/{i}</link></item>"
                                for i in range(10))
                return httpx.Response(200, text=f"<rss><channel>{items}</channel></rss>")
            if request.url.host == "www.aljazeera.com":
                return httpx.Response(200, text=(
                    '<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Breaking update</title>'
                    '<link rel="self" href="https://publisher.example/feed.xml"/>'
                    '<link rel="alternate" href="/news/update"/></entry></feed>'
                ))
            if request.url.host == "feeds.npr.org":
                return httpx.Response(200, text=(
                    '<rss xmlns:dc="http://purl.org/dc/elements/1.1/"><channel><item>'
                    '<title>New report</title><guid>https://regional.example/article</guid>'
                    '<dc:date>2026-12-29T07:30:00Z</dc:date></item></channel></rss>'
                ))
            return httpx.Response(403)

        async with httpx.AsyncClient(transport=httpx.MockTransport(feed)) as http:
            hits = await fetch_publisher_rss_fallback(http, "", asyncio.get_running_loop().time() + 4, limit=3)
        self.assertEqual([hit.url for hit in hits], ["https://paper.example/0",
                         "https://www.aljazeera.com/news/update", "https://regional.example/article"])
        self.assertEqual(hits[-1].published_at, datetime(2026, 12, 29, 7, 30, tzinfo=timezone.utc))

    async def test_provider_fetch_has_one_timeout_and_screens_each_redirect(self):
        paths = []

        async def respond(request):
            paths.append(request.url.path)
            if request.url.path == "/slow":
                await asyncio.sleep(1)
            if request.url.path == "/large":
                return httpx.Response(200, content=b'{"v":1}' + b" " * 1_500_000)
            return httpx.Response(302, headers={"location": "http://127.0.0.1/forbidden"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), follow_redirects=True) as http:
            for reader in (_safe_get_text, _safe_get_json):
                self.assertIsNone(await reader(http, "https://paper.example/feed", None, 1))
                self.assertIsNone(await asyncio.wait_for(
                    reader(http, "https://paper.example/slow", None, 0.05), 0.6,
                ))
            self.assertIsNone(await _safe_get_json(http, "https://paper.example/large", None, 1))
            self.assertEqual(await _safe_get_text(http, "https://paper.example/large", None, 1,
                                                  max_bytes=7), '{"v":1}')
        self.assertNotIn("/forbidden", paths)

    def test_reader_prefers_explicit_article_publication_over_other_times(self):
        page = extract_page_content(
            '<time datetime="2026-12-29"></time><article><h1>River ferry reopens for passengers</h1>'
            '<time itemprop="dateModified" datetime="2026-12-29"></time>'
            '<time itemprop="datePublished" datetime="2025-02-01"></time>'
            '<p>The ferry will resume its normal schedule.</p></article>', "https://paper.example/ferry",
        )
        self.assertEqual(page.title, "River ferry reopens for passengers")
        self.assertEqual(page.published_at, datetime(2025, 2, 1, tzinfo=timezone.utc))
        self.assertEqual(page.modified_at, datetime(2026, 12, 29, tzinfo=timezone.utc))

    async def test_short_reads_are_partial_and_do_not_poison_the_page_cache(self):
        calls = []
        exact = b"Test reports include details. " * 50
        def respond(request):
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            calls.append(request.url.path)
            if request.url.path == "/partial":
                return httpx.Response(206, content=exact[:1000], headers={"content-type": "text/plain"})
            return httpx.Response(200, headers={"content-type": "text/plain"},
                                  content=exact + (b"extra" if calls.count("/report") == 1 else b""))

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            crawler = WebCrawler(http_client=http, verify_dns=False, max_bytes=len(exact))
            for path, status in (("/partial", "partial"), ("/report", "partial"),
                                 ("/report", "full"), ("/report", "full")):
                page, doc = await crawler.read_page("https://reports.example" + path, cache=True)
                self.assertEqual(doc.status, status)
                self.assertEqual(page.truncated, status == "partial")
                self.assertEqual(doc.truncated, page.truncated)
            self.assertEqual(calls, ["/partial", "/report", "/report"])

    async def test_paywall_uses_only_public_preview_and_never_retries_denials(self):
        calls = []
        def respond(request):
            calls.append(request.url.path)
            if request.url.path == "/denied":
                return httpx.Response(402)
            return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                '<title>Story</title><meta property="og:description" content="Public summary.">'
                '<script type="application/ld+json">{"@type":"NewsArticle","isAccessibleForFree":false,'
                '"articleBody":"Hidden story."}</script><p>Hidden story.</p>'))
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            crawler = WebCrawler(http_client=http, verify_dns=False)
            client = SearchClient(http_client=http, crawler=crawler, enable_direct_crawl=True)
            request = SearchRequest("summarize", intent="url", urls=("https://example.org/story",))
            outcome = await client.search(request)
            self.assertTrue(outcome.partial)
            self.assertEqual(outcome.results[0].coverage, "preview")
            evidence = format_search_evidence(outcome, request=request)
            self.assertIn("Public summary.", evidence)
            self.assertNotIn("Hidden story", evidence)
            self.assertIn("public description", evidence)
            page, report = await crawler.read_page("https://example.org/denied")
            self.assertIsNone(page)
            self.assertEqual(report.status, "restricted")
            self.assertEqual(calls, ["/robots.txt", "/story", "/denied"])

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
            progress = []

            async def update(completed, total, readable):
                progress.append((completed, total, readable))

            pages = await crawler.crawl_many(
                ["https://example.com/ok", "https://example.com/redirect", "https://example.com/login-redir", "https://example.com/slow"],
                min_ready=1,
                straggler_grace_seconds=0.1,
                on_progress=update,
            )
            self.assertEqual(progress[-1], (3, 4, 1))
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

    def test_transcript_regressions_routing_standings_urls_and_tool_leak_strip(self):
        # 1. Singular "standing" and "table top" for La Liga route to sports standings.
        r1 = build_search_request("what's the league standing on la liga")
        self.assertEqual((r1.intent, r1.entity), ("sports", "La Liga"))
        r2 = build_search_request("who's table top in la liga")
        self.assertEqual((r2.intent, r2.entity), ("sports", "La Liga"))
        self.assertEqual(detect_sports_league("La Liga")[3], "https://www.espn.com/soccer/standings/_/league/esp.1")

        # 2. Conversational fillers stripped cleanly for news.
        r3 = build_search_request("let it be, gimme some tech news")
        self.assertEqual((r3.categories, r3.entity), ("news", ""))
        self.assertEqual(detect_news_section(r3.query), "technology")
        r4 = build_search_request("gimme some news")
        self.assertEqual((r4.categories, r4.entity), ("news", ""))
        r5 = build_search_request("anything happened in india?")
        self.assertEqual((r5.categories, r5.entity), ("news", "india"))
        self.assertEqual(detect_news_section(r5.query), "india")

        # 3. Direct public URLs (non-YouTube, non-Telegram) route to direct crawler.
        r6 = build_search_request("https://www.bbc.com/news/articles/cqlyyvv34eydo")
        self.assertEqual(r6.intent, "url")
        self.assertEqual(r6.urls, ("https://www.bbc.com/news/articles/cqlyyvv34eydo",))
        self.assertIsNone(build_search_request("http://127.0.0.1/secret"))

        # 4. ESPN side-by-side dual standings tables zip into one Markdown table.
        espn_html = """
        <table><tr><th>2026-2027</th></tr>
        <tr><td>1 BAR Barcelona</td></tr>
        <tr><td>2 RMA Real Madrid</td></tr></table>
        <table><tr><th>GP</th><th>W</th><th>D</th><th>L</th><th>F</th><th>A</th><th>GD</th><th>P</th></tr>
        <tr><td>18</td><td>17</td><td>0</td><td>1</td><td>71</td><td>18</td><td>+53</td><td>51</td></tr>
        <tr><td>18</td><td>14</td><td>1</td><td>3</td><td>47</td><td>14</td><td>+33</td><td>43</td></tr></table>
        """
        hit = _parse_espn_standings_html(espn_html, "La Liga", "https://www.espn.com/soccer/standings/_/league/esp.1")
        self.assertIsNotNone(hit)
        self.assertEqual(hit.source, "espn_standings")
        self.assertIn("| 1 | Barcelona | 18 | 17 | 0 | 1 | +53 | 51 |", hit.extra_tables[0])
        self.assertIn("| 2 | Real Madrid | 18 | 14 | 1 | 3 | +33 | 43 |", hit.extra_tables[0])

        # 5. Leaked raw pseudo-tool-call lines are stripped cleanly.
        leaked = 'I will check.\nsearch_web\n{"query":"La Liga 2026-27 table standings"}\nDone.'
        self.assertEqual(strip_leaked_tool_calls(leaked), "I will check.\n\nDone.")
        self.assertEqual(strip_leaked_tool_calls('search_web\n{"query":"x"}'), "")

    def test_next_data_ssr_and_definition_list_extraction(self):
        html = (
            '<html><head><script id="__NEXT_DATA__" type="application/json">'
            '{"props":{"pageProps":{"article":{"headline":"Next.js SSR Deep Dive",'
            '"publishedAt":"2026-12-26T12:00:00Z","articleBody":"This modern web framework '
            'embeds full server rendered article content inside hydration JSON payloads."}}}}'
            '</script></head><body><div id="__next"></div></body></html>'
        )
        page = extract_page_content(html, "https://modern.example/post")
        self.assertEqual(page.title, "Next.js SSR Deep Dive")
        self.assertIn("server rendered article content", page.text)
        self.assertIsNotNone(page.published_at)

        dl_html = "<html><body><dl><dt>Latency</dt><dd>Under 20 ms across regions.</dd></dl></body></html>"
        dl_page = extract_page_content(dl_html, "https://docs.example/specs")
        self.assertIn("**Latency**: Under 20 ms", dl_page.text)

    def test_github_and_package_fallbacks_parse_cleanly(self):
        async def run():
            async def handler(request):
                if request.url.host == "api.github.com":
                    return httpx.Response(200, json={"items": [{
                        "full_name": "fastapi/fastapi",
                        "html_url": "https://github.com/fastapi/fastapi",
                        "description": "High performance Python API framework.",
                        "stargazers_count": 105000,
                        "language": "Python",
                        "license": {"spdx_id": "MIT"},
                        "topics": ["python", "api"],
                        "pushed_at": "2026-12-26T00:00:00Z",
                    }]})
                if request.url.host == "pypi.org":
                    return httpx.Response(200, json={"info": {
                        "name": "httpx",
                        "version": "0.29.0",
                        "summary": "The next generation HTTP client.",
                        "requires_python": ">=3.10",
                        "license": "BSD-3-Clause",
                    }})
                if request.url.host == "registry.npmjs.org":
                    return httpx.Response(200, json={
                        "name": "vite",
                        "version": "8.4.6",
                        "description": "Next generation frontend tooling.",
                        "license": "MIT",
                    })
                return httpx.Response(404)

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
                dl = __import__("asyncio").get_running_loop().time() + 5.0
                gh = await fetch_github_fallback(c, "fastapi", dl)
                self.assertEqual(gh[0].source, "github_api")
                self.assertIn("105,000", gh[0].content)
                pypi = await fetch_package_fallback(c, "httpx python latest version", dl)
                self.assertEqual(pypi[0].source, "pypi_api")
                self.assertIn("0.29.0", pypi[0].content)
                npm = await fetch_package_fallback(c, "vite npm version", dl)
                self.assertEqual(npm[0].source, "npm_registry")
                self.assertIn("8.4.6", npm[0].content)

        __import__("asyncio").run(run())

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

    def test_skip_stack_mismatch_and_wrapper_classes_preserve_article(self):
        html = """
        <html><head><title>Resilient Parse</title></head>
        <body>
            <div class="cookie-banner"><span>Accept cookies</div>
            <div class="page-wrapper with-sidebar has-banner">
                <article>
                    <h1>Why Resilient Parsing Matters</h1>
                    <p>Read <a href="https://docs.example.org/spec">Specification</a> <b>notes</b> carefully.</p>
                    <p>This article explains how Cloudflare and verify you are human challenges work in modern web architecture,
                    including rate limiting, TLS fingerprinting, browser integrity checks, and legitimate official API access
                    for reliable retrieval across diverse documentation and news websites around the world.</p>
                </article>
            </div>
        </body></html>
        """
        page = extract_page_content(html, "https://blog.example.org/post")
        self.assertFalse(page.blocked)
        self.assertIn("Resilient Parsing Matters", page.text)
        self.assertIn("Specification notes", page.text)
        self.assertIn("official API access", page.text)
        self.assertNotIn("Accept cookies", page.text)
        self.assertTrue(any(u == "https://docs.example.org/spec" for u, _ in page.links))

    def test_relaxed_fallback_and_relaxed_json_ld_parsing(self):
        # Unusual wrapper class (e.g. "banner") wrapping the entire article triggers relaxed fallback.
        html = (
            "<html><head><title>Wrapped Docs</title>"
            '<script type="application/ld+json"><!-- {"@type":"Article","headline":"Wrapped Docs","datePublished":"2026-12-25T10:00:00Z",} --></script>'
            "</head><body>"
            '<div class="banner">'
            "<h1>Wrapped Docs</h1>"
            "<p>" + " ".join(["Important technical release notes covering performance, security, memory efficiency, and compatibility updates."] * 10) + "</p>"
            "</div></body></html>"
        )
        page = extract_page_content(html, "https://legacy.example.org/docs")
        self.assertFalse(page.blocked)
        self.assertIn("Important technical release notes", page.text)
        self.assertIsNotNone(page.published_at)

    def test_official_api_adapters_and_406_retry_and_meta_refresh(self):
        async def run():
            seen_accepts = []

            async def handler(request):
                host = request.url.host
                path = request.url.path
                if path == "/robots.txt":
                    return httpx.Response(404)
                if host == "en.wikipedia.org" and path.startswith("/wiki/"):
                    return httpx.Response(200, text="<main>Loading article</main>")
                if host == "en.wikipedia.org" and path == "/w/api.php":
                    return httpx.Response(200, json={"query": {"pages": {"1": {
                        "title": "Rust (programming language)",
                        "extract": "Rust is a general-purpose programming language emphasizing performance, type safety, and concurrency.",
                        "fullurl": "https://en.wikipedia.org/wiki/Rust_(programming_language)",
                        "touched": "2026-12-20T00:00:00Z",
                        "links": [{"title": "Cargo (software)"}],
                    }}}})
                if host == "stackoverflow.com":
                    return httpx.Response(200, text="<main>Loading question</main>")
                if host == "api.stackexchange.com" and "/answers" in path:
                    return httpx.Response(200, json={"items": [{
                        "score": 55, "is_accepted": True,
                        "body": "<p>Use asyncio.TaskGroup for structured concurrency in Python 3.11+.</p>",
                    }]})
                if host == "api.stackexchange.com":
                    return httpx.Response(200, json={"items": [{
                        "title": "How to manage asyncio tasks?",
                        "body": "<p>I want clean cancellation semantics.</p>",
                        "last_activity_date": 1798300000,
                    }]})
                if host == "strict.example.org":
                    seen_accepts.append(request.headers.get("accept"))
                    if request.headers.get("accept") != "*/*":
                        return httpx.Response(406)
                    return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                        "<html><body><main><p>" + "Detailed benchmark report for modern async clients. " * 10 + "</p></main></body></html>"
                    ))
                if host == "redir.example.org" and path == "/old":
                    return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                        '<html><head><meta http-equiv="refresh" content="0; url=https://redir.example.org/new"></head><body></body></html>'
                    ))
                if host == "redir.example.org" and path == "/new":
                    return httpx.Response(200, headers={"content-type": "text/html"}, text=(
                        "<html><body><main><p>" + "Arrived at canonical destination page with complete article text. " * 8 + "</p></main></body></html>"
                    ))
                if host == "api.openalex.org":
                    return httpx.Response(200, json={"results": [{
                        "title": "Sparse Attention Advances",
                        "publication_date": "2026-11-15",
                        "cited_by_count": 42,
                        "primary_location": {"landing_page_url": "https://arxiv.org/abs/2611.12345"},
                        "authorships": [{"author": {"display_name": "Grace Hopper"}}],
                        "concepts": [{"display_name": "Transformer"}],
                        "abstract_inverted_index": {"Sparse": [0], "attention": [1], "scales": [2], "linearly.": [3]},
                    }]})
                if host == "developer.mozilla.org":
                    return httpx.Response(200, json={"documents": [{
                        "title": "Fetch API",
                        "summary": "The Fetch API provides an interface for fetching resources.",
                        "mdn_url": "/en-US/docs/Web/API/Fetch_API",
                    }]})
                if host == "www.wikidata.org":
                    return httpx.Response(200, json={"search": [{
                        "label": "Python",
                        "description": "general-purpose programming language",
                        "concepturi": "http://www.wikidata.org/entity/Q28865",
                    }]})
                return httpx.Response(404)

            from services.crawler import fetch_mdn_fallback, fetch_openalex_fallback, fetch_wikidata_fallback

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
                crawler = WebCrawler(http_client=c, verify_dns=False)
                wiki_page = await crawler.fetch_page("https://en.wikipedia.org/wiki/Rust_(programming_language)")
                self.assertIsNotNone(wiki_page)
                self.assertEqual(wiki_page.source_adapter, "wikipedia_api")
                self.assertIn("concurrency", wiki_page.text)
                self.assertTrue(wiki_page.links)

                so_page = await crawler.fetch_page("https://stackoverflow.com/questions/999/asyncio")
                self.assertIsNotNone(so_page)
                self.assertEqual(so_page.source_adapter, "stackexchange_api")
                self.assertIn("TaskGroup", so_page.text)

                retry_page = await crawler.fetch_page("https://strict.example.org/data")
                self.assertIsNotNone(retry_page)
                self.assertIn("*/*", seen_accepts)

                mr_page = await crawler.fetch_page("https://redir.example.org/old")
                self.assertIsNotNone(mr_page)
                self.assertIn("canonical destination", mr_page.text)

                dl = __import__("asyncio").get_running_loop().time() + 5.0
                oa = await fetch_openalex_fallback(c, "sparse attention", dl)
                self.assertEqual(oa[0].source, "openalex")
                self.assertIn("Sparse attention scales linearly.", oa[0].content)
                self.assertIn("Grace Hopper", oa[0].author)

                mdn = await fetch_mdn_fallback(c, "fetch api", dl)
                self.assertEqual(mdn[0].source, "mdn_docs")

                wd = await fetch_wikidata_fallback(c, "Python", dl)
                self.assertEqual(wd[0].source, "wikidata")
                self.assertTrue(wd[0].url.startswith("https://"))

        __import__("asyncio").run(run())

    def test_rss_entities_atom_alternate_and_robots_timeout_cache(self):
        import asyncio
        from services.crawler import fetch_tech_rss_fallback

        atom = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <title>Python &amp; Rust &quot;interop&quot;</title>
            <link rel="self" type="application/atom+xml" href="https://example.org/feed.xml"/>
            <link rel="alternate" type="text/html" href="https://example.org/post-1"/>
            <summary>Fast &amp; safe bindings.</summary>
          </entry>
        </feed>"""

        robots_calls = 0

        async def handler(req):
            nonlocal robots_calls
            if req.url.path == "/robots.txt":
                robots_calls += 1
                raise httpx.ReadTimeout("slow robots")
            if "feed" in str(req.url) or req.url.host in {
                "arstechnica.com", "www.theverge.com", "techcrunch.com", "feeds.arstechnica.com",
                "www.wired.com", "hnrss.org", "dev.to", "lobste.rs",
            }:
                return httpx.Response(200, text=atom, headers={"content-type": "application/atom+xml"})
            return httpx.Response(200, text="<html><body>Hello world</body></html>")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
                crawler = WebCrawler(http_client=c, verify_dns=False)
                # Active semaphore must survive cache eviction.
                sem = crawler._host_semaphore("busy.example")
                await sem.acquire()
                for i in range(130):
                    crawler._host_semaphore(f"h{i}.example")
                self.assertIs(crawler._host_semaphore("busy.example"), sem)
                sem.release()
                # Unreachable robots.txt returns False and is negative-cached.
                self.assertFalse(await crawler.permitted("https://deadrobots.example/page", 2))
                self.assertFalse(await crawler.permitted("https://deadrobots.example/other", 2))
                self.assertEqual(robots_calls, 1)
                # Tech RSS picks rel=alternate and unescapes HTML entities.
                hits = await fetch_tech_rss_fallback(c, "Python Rust", asyncio.get_running_loop().time() + 5, limit=4)
                self.assertTrue(hits)
                self.assertEqual(hits[0].url, "https://example.org/post-1")
                self.assertEqual(hits[0].title, 'Python & Rust "interop"')
                self.assertNotIn("&amp;", hits[0].content)

        asyncio.run(run())

    def test_matrix_auditor_crawler_and_market_regressions(self):
        from services.crawler import detect_market_query
        from services.scoring import same_match

        for product in (
            "Apple iPhone 16 price",
            "Meta Quest 3 price",
            "Tesla Model 3 price",
            "NVIDIA RTX 5090 price",
            "Netflix subscription price",
            "price of silver ring",
            "Sony WH-1000XM5 price",
        ):
            with self.subTest(product=product):
                self.assertIsNone(detect_market_query(product))
        self.assertEqual(detect_market_query("BTC to INR")["kind"], "crypto")
        self.assertEqual(detect_market_query("NVIDIA stock price")["symbol"], "NVDA")

        # text/plain prose containing HTML tags must stay plain text.
        plain = extract_page_content("Use <p> and <div> tags for layout.", "https://example.org/note.txt", "text/plain")
        self.assertEqual(plain.source_adapter, "text")
        self.assertIn("<p>", plain.text)

        # application/xhtml+xml starting with <?xml must parse as HTML, not raw XML.
        xhtml = '<?xml version="1.0"?><html><head><title>X</title><style>.a{color:red}</style></head><body><main><p>Real XHTML article body with plenty of readable content.</p></main></body></html>'
        xp = extract_page_content(xhtml, "https://example.org/page.xhtml", "application/xhtml+xml")
        self.assertNotEqual(xp.source_adapter, "xml")
        self.assertNotIn("color:red", xp.text)
        self.assertIn("Real XHTML article body", xp.text)

        # Large JSON array sets truncated=True.
        big_arr = json.dumps([{"id": i, "text": "item"} for i in range(45)])
        jp = extract_page_content(big_arr, "https://example.org/items.json", "application/json")
        self.assertEqual(jp.source_adapter, "json")
        self.assertTrue(jp.truncated)

        # same_match handles club aliases beyond fc/cf.
        self.assertTrue(same_match(
            ("u", "12 December 2026", "Athletic Club", 2, "Barcelona", 1, "La Liga"),
            ("u", "Sat, Dec 12", "Athletic Bilbao", 2, "Barcelona", 1, "La Liga"),
        ))


if __name__ == "__main__":
    unittest.main()
