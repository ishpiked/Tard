"""Run the actual readers against deterministic HTTP fixtures. No provider keys required."""
import asyncio
import json
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx

from services.crawler import DocumentResult, FallbackHit, WebCrawler, condense_search_query, extract_page_content
from services.facts import supporting_passage
from services.formatting import format_answer
from services.messaging import is_valid_rich_html, reply_plain_answer
from services.planner import plan_request
from services.research import plan_research_angles
from services.routing import Decision
from services.speech import voice_request
from services.search import (SearchClient, SearchOutcome, SearchRequest, SearchResult, WebLookup, _final_evidence,
                             _merge_results, _shared_figures, build_search_request, format_search_evidence,
                             resolve_search_citations)
from services.understanding import publisher


def html(body, title="Report"):
    return httpx.Response(200, text=f"<html><title>{title}</title><main>{body}</main></html>",
                          headers={"Content-Type": "text/html"})


def article(fact, title="Report"):
    return html(f"<p>{fact} The full report supplies further details about the measurements, context, and method "
                "used during the study. The rest of the analysis is included here as supporting information.</p>", title)


def table(*rows):
    return "<table>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows) + "</table>"


def history(text):
    return [{"role": "user", "content": text}]


class Retrieval(unittest.IsolatedAsyncioTestCase):
    def test_updates_keep_both_comparison_subjects_without_exporting_chat(self):
        prior = "Latest message from Pat (@personal):\nBut using ui for moving is quite slow in my opinion mcp I Is..."
        for topic, expected in ((prior, ("MCP", "UI automation")), ("Docker vs Podman", ("Docker", "Podman"))):
            req = plan_request(None, "Anything new after these", prior_messages=history(topic),
                               decision=Decision("chat")).search_request
            self.assertEqual(req.understanding.entities, expected)
            self.assertTrue(req.understanding.current)
            self.assertFalse(req.optional)
            angles = plan_research_angles(req)
            self.assertTrue(all(a.recent for a in angles[:2]))
            for side in expected:
                self.assertIn(side, req.query)
            self.assertNotRegex(str(angles), "personal|Pat|slow|opinion")
            saved = [{"role": "user", "content": req.query, "previous_search": True}]
            self.assertEqual(build_search_request("Any new updates?", saved).query, req.query)
        for blocked in ("my secret uses MCP and UI", "don't search MCP vs UI", "Selected quote:\nMCP vs UI",
                        "hello", "MCP vs UI @somebody"):
            self.assertIsNone(plan_request(None, "Anything new after these", prior_messages=history(blocked),
                                           decision=Decision("chat")).search_request)

    async def test_monthly_celebrity_question_and_correction_open_dated_entries(self):
        question = "which celeb died this month"
        month = datetime.now().astimezone().strftime("%B %Y")
        title = "Deaths in " + month
        req = plan_request(None, question, decision=Decision("chat")).search_request
        for local in ("A celebrity died this month", "Keep this private, which celeb died this month?"):
            self.assertIsNone(plan_request(None, local, decision=Decision("chat")).search_request)
        self.assertEqual(req.understanding.variants[-1], title)
        self.assertGreaterEqual(len({a.kind for a in plan_research_angles(req)}), 3)
        for previous in (question, req.query):
            corrected = plan_request(None, "i mean celebrity", prior_messages=history(previous),
                                     decision=Decision("chat")).search_request
            self.assertEqual(corrected.understanding, req.understanding)
            self.assertEqual(build_search_request("Any updates?", history(previous)).query, req.query)
        previous = datetime.now().astimezone().replace(day=1) - timedelta(days=1)
        self.assertIn(previous.strftime("%B %Y"), build_search_request("which celebs died last month?").query)

        def handler(request):
            if request.url.host == "en.wikipedia.org" and request.url.path == "/wiki/" + title.replace(" ", "_"):
                return html("<h2>1</h2><ul><li>Example Singer, 82, English singer.[1]</li>"
                            "<li>Example Diplomat, 92, French diplomat.</li>"
                            "<li>Example Filmmaker, 81, film director (death announced on this date).</li></ul>"
                            "<h2>32</h2><ul><li>Example Actor, 65, Canadian actor.</li></ul>", title)
            return httpx.Response(404)

        lookup, raw, evidence = await self.answer(self.client(handler), req)
        self.assertIsNone(raw)
        self.assertEqual(lookup.outcome.results[0].coverage, "passage")
        self.assertIn(f"1 {month}: Example Singer", evidence)
        self.assertNotRegex(evidence, "Example (?:Diplomat|Filmmaker|Actor)")

    def test_monthly_report_requires_a_supported_death_date(self):
        info = build_search_request("celebrity deaths in March 2024").understanding
        page = extract_page_content(
            "<main><p>Example Name, an actor, died on March 5, 2024. "
            "Earlier Name, a singer, died on March 2, 2010. An actor died on March 3, 2024. "
            "A hoax claimed singer Invented Name died on March 7, 2024. "
            "The singer Other Name's father died on March 5, 2024. "
            "The funeral of singer Unrelated Name was on March 5, 2024.</p></main>", "https://report.example/story")
        self.assertEqual(supporting_passage(info, page), "Example Name, an actor, died on March 5, 2024.")

    def test_search_ranks_dated_leads_and_understands_full_names(self):
        client = self.client(lambda request: httpx.Response(404))
        request = build_search_request("which celebrity died in March 2024?")
        hits = [FallbackHit("Deaths in traffic collisions", "https://example.org/old", "A celeb doctor died in 2010.", "rasp"),
                FallbackHit("March 2024 obituaries", "https://example.org/month", "Artists remembered this month.", "rasp")]
        ranked = client._hits_to_results(hits, request)
        self.assertTrue(ranked[0].url.endswith("/month"))
        self.assertFalse(_final_evidence(ranked, request, 2))
        request = build_search_request("is there anything new since then?", history("MCP vs UI automation"))
        hits = [FallbackHit("Model Context Protocol release", "https://example.org/release", "New features", "rasp"),
                FallbackHit("Browser automation update", "https://site.org/news", "Recent changes", "rasp"),
                FallbackHit("How to sell a computer", "https://site.org/sale", "Used hardware", "rasp")]
        self.assertEqual(len(client._hits_to_results(hits, request)), 2)

    def test_structured_articles_keep_late_details_and_respect_gates(self):
        body = "Background detail. " * 450 + "The final count reached 501."
        for script in ('type="application/ld+json"', 'id="__NEXT_DATA__" type="application/json"'):
            for gate in ("", "<p>Subscribe to continue reading</p>"):
                data = json.dumps({"@type": "NewsArticle", "articleBody": body})
                raw = f"<html><title>Full report</title>{gate}<script {script}>{data}</script></html>"
                page = extract_page_content(raw, "https://report.example/article")
                self.assertEqual(page.text.count("final count reached 501"), 0 if gate else 1)
                self.assertEqual(any("reached 501" in s.text for s in page.sections), not gate)

    async def test_title_only_leads_need_a_read_and_can_recover_on_the_same_publisher(self):
        def handler(req):
            if req.url.path == "/second":
                return article("Example Name, an actor, died on March 5, 2024.", "Celebrity deaths in March")
            return httpx.Response(404)
        client = self.client(handler, max_crawl_pages=2)
        req = build_search_request("which celebrity died in March 2024?")
        title = "Celebrity deaths in March 2024"
        hits = [FallbackHit(title, f"https://report.example/{path}", content, "bing_news_rss")
                for path, content in (("first", ""), ("second", title))]
        leads = client._hits_to_results(hits, req)
        self.assertEqual(len(leads), 2)
        self.assertFalse(_final_evidence(leads, req, 2))
        with patch.object(client, "_recover_candidates", AsyncMock(return_value=leads)):
            opened = await client._read_research_pages(leads[:1], req, asyncio.get_running_loop().time() + 7, None)
        result, = _final_evidence(opened, req, 2)
        self.assertTrue(result.url.endswith("/second"))
        self.assertIn("Example Name", result.content)
        self.assertEqual(self.urls.count("https://report.example/first"), 1)

    def test_public_lookup_intent_and_privacy(self):
        for text in ("I got a news to tell you", "I've got news for you",
                     "what's this now? you said you don't have live feed but now giving me the news"):
            self.assertIsNone(build_search_request(text, allow_optional=True))
        trend = "before leaving tell me what's trending across globe"
        self.assertEqual(build_search_request(trend).query, "world news today")
        self.assertEqual(build_search_request("nah do it already", history(trend)).query, "world news today")
        self.assertIsNone(build_search_request("nah do it already", history("my secret is 12345678")))
        for question in ("don't search, what is trending", "my private notes", "Please rewrite this news",
                         "how is @sam", "token 3728294", "search our chat history"):
            self.assertIsNone(plan_request(None, question, decision=Decision("lookup")).search_request)
        self.assertIsNone(plan_request(None, "A story about news", decision=Decision("chat")).search_request)
        request = plan_request(None, "Has the Bergen ferry resumed sailing?", decision=Decision("lookup")).search_request
        self.assertFalse(request.optional)
        self.assertIsNone(plan_request(None, "Look up the ferry", decision=Decision("chat")).search_request)
        public = plan_request(None, "Context aside, Bergen ferry timetables",
                              decision=Decision("lookup", "text", "Bergen ferry timetables")).search_request
        self.assertEqual(public.query, "Bergen ferry timetables")

    def test_followup_uses_player_and_never_routes_to_finance(self):
        prior = "what's the transfer price of pau cubarsi"
        for decision in (None, Decision("lookup"), Decision("followup")):
            request = plan_request(None, "what's the market value of him tho?", prior_messages=history(prior),
                                   decision=decision).search_request
            self.assertEqual(request.understanding.player, "pau cubarsi")
            self.assertEqual(request.intent, "sports")
            self.assertTrue(all("cubarsi" in a.query for a in plan_research_angles(request)))
            self.assertFalse({"market", "market_overview", "scoreboard"} & {a.kind for a in plan_research_angles(request)})
        self.assertIsNone(build_search_request("what's the market value of him tho?"))
        self.assertEqual(build_search_request("what's the price of TON", history(prior)).intent, "market")

    async def test_public_references_are_read_and_filtered(self):
        def handler(req):
            if req.url.host == "en.wikipedia.org" and req.url.path == "/wiki/Prime_Minister_of_India":
                return article("A. Example is the current prime minister of India.", "Prime Minister of India")
            if req.url.host == "en.wikipedia.org" and req.url.path == "/wiki/Deaths_in_December_2026":
                return article("Example Name, an actor, died on December 4, 2026. "
                               "Another actor died on November 4, 2026.", "Deaths in December 2026")
            return httpx.Response(404)
        client = self.client(handler)
        for question, wanted in (("who's the prime minster of india", "Example is the current"),
                                 ("which actor died in December 2026", "December 4, 2026")):
            lookup, raw, evidence = await self.answer(client, build_search_request(question))
            self.assertIsNone(raw)
            self.assertEqual(lookup.outcome.results[0].coverage, "passage")
            self.assertIn(wanted, evidence)
            self.assertNotIn("November", evidence)

    async def test_estimate_must_be_for_named_player(self):
        from services.crawler import CrawledPage
        client = self.client(lambda r: httpx.Response(404))
        request = build_search_request("transfer price of Pau Cubarsi")
        base = SearchResult("Football", "https://example.org/football", "Profile")
        for body in ("Pau Cubarsí played on Sunday. Another player is worth €20m.",
                     "Pau Cubarsí and his teammates are worth a combined €80 million.",
                     "Playing next to Pau Cubarsí is the ultimate goal."):
            self.assertIsNone(client._merge_crawled_page(base, CrawledPage(base.url, text=body), request))
        page = CrawledPage(base.url, text="Pau Cubarsí has a market value of €20 million.")
        self.assertIn("€20 million", client._merge_crawled_page(base, page, request).content)

    async def test_player_price_tries_another_publisher_after_block_and_bad_match(self):
        def get(r):
            if r.url.host == "rasp.example" and "/link" not in r.url.path:
                return httpx.Response(200, json={"items": [
                    {"title": "Pau Cubarsi market value", "url": "https://blocked.example/details",
                     "snippet": "A market value for Pau Cubarsi is available today."},
                    {"title": "Pau Cubarsi profile", "url": "https://unrelated.example/story",
                     "snippet": "Pau Cubarsi was in the starting team on Sunday."},
                ]})
            if r.url.host == "blocked.example":
                return httpx.Response(403)
            if r.url.host == "unrelated.example":
                return article("Pau Cubarsí has a release clause of €500 million. His net worth is €50 million.")
            if r.url.host == "www.bing.com" and r.url.params.get("q") == "cubarsi market value":
                return httpx.Response(200, text=(
                    "<rss><channel><item><title>Players rise in market value</title>"
                    "<link>https://league.example/roundup</link><description>A market value update"
                    " for the league.</description></item></channel></rss>"
                ))
            if r.url.host == "league.example":
                return article("Pau Cubarsí has a market value of €42 million.", "Player market values")
            return httpx.Response(404)

        client = self.client(get, max_crawl_pages=4)
        question = "what's the market price of pau cubarsi"
        request = build_search_request(question)
        self.assertEqual(request.understanding.player, "pau cubarsi")
        lookup, raw, evidence = await self.answer(client, request)
        self.assertIsNone(raw)
        self.assertEqual(self.urls.count("https://blocked.example/details"), 1)
        self.assertIn("https://unrelated.example/story", self.urls)
        self.assertIn("€42 million", evidence)
        self.assertNotIn("€500 million", evidence)
        self.assertNotIn("€50 million", evidence)
        self.assertIn("league.example/roundup", lookup.resolve("Estimated at €42 million [1]."))
        self.assertEqual(build_search_request("market price of Bitcoin").intent, "market")
        product = build_search_request("market price of desk lamps", decision=Decision("product", "text", "desk lamps"))
        self.assertEqual(product.intent, "product")

    async def test_scenario_questions_retrieve_separate_abstracts_without_style_words(self):
        question = "concise no spin during nuclear winter will berries grow? How many ppl will die of famine"
        def get(r):
            if r.url.host != "api.openalex.org":
                return httpx.Response(403)
            query = r.url.params["search"]
            if "berries" in query:
                title, topic = "Berry growth in nuclear winter", "berries"
                text = "Some berries grow poorly in the nuclear winter simulation."
            elif "famine" in query:
                title, topic = "Famine model", "famine"
                text = "Famine during nuclear winter depends on model assumptions about food distribution."
            else:
                return httpx.Response(200, json={"results": []})
            return httpx.Response(200, json={"results": [{
                "title": title, "doi": "https://doi.org/study/" + topic,
                "abstract_inverted_index": {word: [i] for i, word in enumerate(text.split())},
            }]})

        request = build_search_request(question)
        self.assertEqual(request.entity, "nuclear winter")
        self.assertEqual(request, build_search_request(question, decision=Decision("study", "text", "nuclear winter")))
        client = self.client(get)
        lookup, raw, evidence = await self.answer(client, request)
        self.assertIsNone(raw)
        self.assertIn("Some berries grow poorly", evidence)
        self.assertIn("model assumptions", evidence)
        self.assertNotIn("concise", str(self.urls))
        self.assertEqual({r.coverage for r in lookup.outcome.results}, {"abstract"})
        self.assertFalse(any(r.crawled for r in lookup.outcome.results))
        self.assertIsNone(build_search_request("Stay offline. " + question, decision=Decision("study")))
        self.assertIsNone(build_search_request(question + " my token is 12345678", decision=Decision("study")))

    async def test_crawl_keeps_a_short_structured_offer_and_respects_denial(self):
        def get(r):
            markup = '<script type="application/ld+json">' + json.dumps({
                "@type": "Product", "name": "Orion lamp", "offers": {"price": 39, "priceCurrency": "USD"},
            }) + "</script>"
            return html(markup, "Access Denied" if r.url.path == "/blocked" else "Orion")

        client = self.client(get)
        urls = ["https://shop.example/lamp", "https://shop.example/blocked"]
        pages = await client.crawler.crawl_many(urls, deadline=asyncio.get_running_loop().time() + 4)
        self.assertEqual(list(pages), urls[:1])
        self.assertIn("Orion lamp: 39 USD", pages[urls[0]].text)

    async def test_study_outage_allows_background_without_unverified_numbers_or_links(self):
        question = "During a drought will oats grow? How much yield is lost?"
        request = build_search_request(question, decision=Decision("study", "text", "drought"))
        client = SimpleNamespace(search=AsyncMock(return_value=SearchOutcome("empty", (), question)))
        lookup, raw, _ = await self.answer(client, request)
        self.assertIsNone(raw)
        self.assertTrue(lookup.background_only)
        result = lookup.resolve("Growth depends on moisture. [1](https://example.net)")
        self.assertEqual(result, "Growth depends on moisture.")
        self.assertNotIn("43%", lookup.resolve("Losses will be 43%."))
        _, raw, _ = await self.answer(client, build_search_request("market price of Pau Cubarsi"))
        self.assertIn("verify", raw)

    async def test_news_citation_is_clickable_in_plain_fallback_without_duplicate_footer(self):
        url = "https://news.google.com/rss/articles/" + "a" * 235
        result = SearchResult("News", url, "Story", source="google_news_rss")
        resolved = resolve_search_citations("News [1]", SearchOutcome("ok", (result,), "world news today"))
        self.assertEqual(resolved.count(url), 1)
        msg = SimpleNamespace(message_id=1, reply_text=AsyncMock())
        await reply_plain_answer(msg, format_answer(resolved))
        self.assertNotIn("https:", msg.reply_text.await_args.args[0])
        self.assertEqual(msg.reply_text.await_args.kwargs["entities"][0].url, url)

    def client(self, handler, **options):
        self.urls = []
        async def read(request):
            self.urls.append(str(request.url))
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            return handler(request)
        http = httpx.AsyncClient(transport=httpx.MockTransport(read))
        crawler = WebCrawler(http_client=http, verify_dns=False)
        client = SearchClient(http_client=http, base_url="https://rasp.example", crawler=crawler,
                              deadline_seconds=8, enable_direct_crawl=True, enable_fallbacks=True, **options)
        self.addAsyncCleanup(client.close)
        return client

    async def answer(self, client, request):
        messages = [{"role": "system", "content": "Use evidence."}, {"role": "user", "content": request.query}]
        lookup = WebLookup(client, request, None)
        answer = await lookup.prefetch(messages)
        return lookup, answer, messages[-1]["content"]

    def test_resolution_and_scope(self):
        for text in ("Who scored the most?", "Who has scored the most goals individually?"):
            plan = plan_request(SimpleNamespace(), text, prior_messages=history("Barcelona position in LaLiga"))
            info = plan.search_request.understanding
            self.assertEqual((info.metric, info.entities), ("goals", ("La Liga",)))
            angles = plan_research_angles(plan.search_request)
            self.assertGreaterEqual(len({a.query for a in angles}), 3)
            self.assertFalse({"scoreboard", "standings"} & {a.kind for a in angles})
        cases = (("LaLiga standings", "What's the latest?", "La Liga"),
                 ("Compare React vs Vue", "Compare their performance.", "React"),
                 ("La Liga standings", "How many goals has Raphinha scored?", "La Liga"),
                 ("EPL standings", "Who scored the most?", "Premier League"))
        for prior, question, entity in cases:
            request = build_search_request(question, history(prior))
            self.assertIn(entity, request.understanding.entities)
        for prior in ("my password is 12345678", "Read https://private.example", "Native Telegram reply:\nLaLiga"):
            self.assertIsNone(build_search_request("Compare their performance.", history(prior)))
        self.assertEqual(build_search_request("LaLiga top scorres").understanding.metric, "goals")
        chain = history("Barcelona's position in LaLiga") + history("Who scored the most?")
        self.assertEqual(build_search_request("What's the latest?", chain).understanding.metric, "goals")
        self.assertEqual(publisher("https://a.news.site.co.uk/1"), publisher("https://b.site.co.uk/2"))
        self.assertNotEqual(publisher("https://a.co.uk"), publisher("https://b.co.uk"))

    async def test_goals_followup_named_player_conflict_and_wrong_season(self):
        for question, goals, offset in [
            ("Who has scored the most goals individually?", 15, 0),
            ("Who is currently the LaLiga top scorer?", 15, 0),
            ("How many goals has Raphinha scored?", 15, 0),
            ("La Liga top scorer", 18, 0), ("La Liga top scorer", 15, -1),
        ]:
            req = build_search_request(question, history("Barcelona position in LaLiga"))
            season = req.understanding.season
            def get(r):
                if r.url.host == "www.laliga.com":
                    data = {"season": season, "statsData": {"player_rankings": [
                        {"nickname": "Raphinha", "team": {"name": "Barcelona"},
                         "stats": [{"name": "total_goals", "stat": 15}]}]}}
                    payload = json.dumps({"props": {"pageProps": data}})
                    return html(f'<script id="__NEXT_DATA__">{payload}</script>')
                if r.url.host == "www.espn.com":
                    return html(table(("RK", "Name", "Team", "P", "G"), (1, "Raphinha", "Barcelona", 17, goals)),
                                f"Spanish LaLiga {season+offset} scoring")
                if r.url.host == "rasp.example":
                    return httpx.Response(200, json={"items": [
                        {"title": "Goal jokes", "url": "https://dictionary.example/goal", "snippet": "Define a goal"}]})
                return httpx.Response(404)
            lookup, answer, evidence = await self.answer(self.client(get), req)
            if goals == 15 and offset == 0:
                self.assertIn("Raphinha", answer)
                self.assertIn("15 goals", answer)
                self.assertIn("laliga.com", answer)
                self.assertIn("espn.com", answer)
                self.assertTrue(is_valid_rich_html(format_answer(answer)))
                self.assertEqual(len({publisher(r.url) for r in lookup.outcome.results}), 2)
                self.assertFalse(any("rasp.example" in url for url in self.urls))
            else:
                self.assertIsNone(answer)
                self.assertIn("Raphinha: 15", evidence)
                self.assertEqual("Raphinha: 18" in evidence, goals == 18)
                self.assertNotIn("jokes", evidence)
                self.assertEqual(len(lookup.outcome.results), 1 if offset else 2)

    async def test_completed_match_and_standings(self):
        day = datetime.now(timezone.utc) - timedelta(days=2)
        def get(r):
            if r.url.host == "www.laliga.com":
                return html(table(("DATE", "DATETIME", "MATCH", "COMPETITION"),
                                  (day.strftime("%d.%m.%Y"), "20:00", "FC Barcelona3 - 0Valencia", "LaLiga")),
                            "FC Barcelona Results")
            if "standings" in r.url.path and "esp.1" in r.url.path:
                return article('<a href="/soccer/team/_/id/83/barcelona">Barcelona</a>')
            if "results" in r.url.path:
                return html(table(("DATE", "MATCH", "RESULT", "COMPETITION", "", ""),
                                  (day.strftime("%a, %b %d"), "Barcelona", "3 - 0", "Valencia", "FT", "LaLiga")),
                            "Barcelona Results")
            if r.url.host == "www.espn.com" and "eng.1" in r.url.path:
                return html(table(("2026-27",), ("1 ARS Arsenal",), ("2 CHE Chelsea",)) +
                            table(("GP", "W", "D", "L", "F", "A", "GD", "P"),
                                  (3, 3, 0, 0, 6, 1, 5, 9), (3, 2, 1, 0, 4, 2, 2, 7)))
            return httpx.Response(404)
        client = self.client(get)
        lookup, answer, _ = await self.answer(client, build_search_request("Barcelona's latest match result"))
        self.assertIn("Barcelona 3, Valencia 0", answer)
        self.assertEqual(len(lookup.outcome.results), 2)
        for row in lookup.outcome.results:
            self.assertIn(row.url, answer)
        lookup, answer, _ = await self.answer(client, build_search_request("current Premier League standings"))
        self.assertIn("| 1 | Arsenal | 3 | 9 |", answer)
        self.assertIn("| 2 | Chelsea | 3 | 7 |", answer)
        self.assertIn(lookup.outcome.results[0].url, answer)

    async def test_research_quality_matrix(self):
        # Synthetic facts for recognition, extraction and attribution, never live accuracy claims.
        cases = [
            ("Latest developments in Ukraine peace talks", "Ukraine peace talks", "The parties met in Vienna."),
            ("What happened in the Osaka earthquake?", "Osaka earthquake", "Rail service resumed at noon."),
            ("Compare coverage of the Geneva summit from BBC and AP", "Geneva summit", "Delegates signed a declaration."),
            ("Explain Python 3.14 template strings", "Python 3.14 template strings", "Interpolation values stay separate."),
            ("Compare FastAPI vs Litestar", "FastAPI and Litestar", "Both frameworks use ASGI."),
            ("Retrieve the official Stripe API documentation", "Stripe API documentation", "The endpoint accepts POST."),
            ("Investigate the scientific claim that zinc prevents colds", "Zinc prevents colds study", "The trial found no benefit."),
            ("Find original research papers on perovskite cells", "Perovskite cells", "The sample reached 27% efficiency."),
            ("Compare studies on solar power", "Solar power", "Output varied with the panel angle."),
            ("Compare the specs of Pixel 9 and Pixel 10", "Pixel 9 and Pixel 10", "Both ship with OLED panels."),
            ("Find current prices for Pixel 9", "Pixel 9", "The listed price is $499."),
            ("What is the difference between Pixel 9 and Pixel 10?", "Pixel 9 and Pixel 10", "The processor changed."),
            ("Compare their performance.", "React Vue performance", "The measured latency was 23 ms."),
            ("What's the latest?", "Osaka earthquake", "Trains began running again."),
        ]
        for question, subject, fact in cases:
            with self.subTest(question=question):
                prior = "Compare React vs Vue" if "their" in question else "Osaka earthquake"
                req = build_search_request(question, history(prior))
                self.assertIsNotNone(req)
                hosts = ("bbc.com", "apnews.com") if "Geneva" in subject else (
                    ("docs.stripe.com", "guide.example") if "Stripe" in subject else ("journal.example", "agency.example"))
                def get(r):
                    host = r.url.host
                    if host == "rasp.example":
                        return httpx.Response(200, json={"items": [
                            {"title": subject, "url": f"https://{name}/story", "snippet": f"{subject}. {lead}"}
                            for name, lead in zip((*hosts, "junk.example"), (
                                "New release and primary evidence.", "Independent field reports from the trial.",
                                "Excellent details and analysis of the question."))]})
                    if host == "junk.example":
                        return article("Dictionary jokes and silly definitions. A vocabulary puzzle.")
                    if host in hosts:
                        lead = ("The research team published an updated analysis of" if host == hosts[0]
                                else "An independent journalist looked at the original records on")
                        if "papers" in question:
                            lead = ("Abstract. This experimental study measured" if host == hosts[0]
                                    else "Methods. A separate group independently characterized")
                        return article(f"{lead} {subject}. {fact}", subject)
                    return httpx.Response(404)
                lookup, answer, prompt = await self.answer(self.client(get), req)
                self.assertIsNone(answer)
                results = lookup.outcome.results
                self.assertEqual({publisher(r.url) for r in results}, {publisher("https://" + h) for h in hosts})
                self.assertTrue(all(r.crawled and fact in r.content for r in results))
                self.assertNotIn("Dictionary jokes", prompt)
                self.assertGreaterEqual(prompt.count(fact), 2)
                self.assertEqual(sum(url.endswith("/story") for url in self.urls), 3)
                # Deterministic extractive model stand-in reads from the supplied evidence only.
                claim = next(line for line in results[0].content.split(". ") if fact.rstrip(".") in line)
                final = lookup.resolve(claim + " [1] [2] [77] https://invented.example")
                self.assertIn(fact.rstrip("."), final)
                for row in results:
                    self.assertIn(row.url, final)
                self.assertNotIn("invented.example", final)
                self.assertTrue(is_valid_rich_html(format_answer(final)))

    async def test_direct_pages_and_reddit_never_use_discovery(self):
        for url, body in [
            ("https://www.bbc.com/news/articles/public", "Officials reopened the bridge."),
            ("https://github.com/example/project", "The repository includes a Python client."),
            ("https://docs.example/api/reference", "A cursor selects the next page."),
            ("https://www.reddit.com/r/python/comments/abc123/test/", "The author published benchmark data."),
        ]:
            with self.subTest(url=url):
                reddit = SimpleNamespace(enabled=True, fetch_document=AsyncMock(return_value=DocumentResult(
                    requested_url=url, final_url=url, reader="reddit_oauth", status="full", body=body, coverage="full")))
                client = self.client(lambda r: article(body), reddit_client=reddit)
                lookup, answer, prompt = await self.answer(client, build_search_request("Summarize " + url))
                self.assertIsNone(answer)
                self.assertIn(body, prompt)
                self.assertEqual(len(lookup.outcome.results), 1)
                self.assertTrue(lookup.outcome.results[0].crawled)
                self.assertIn(url, lookup.resolve(body + " [1]"))
                self.assertFalse(any("rasp.example" in u for u in self.urls))

    async def test_direct_failure_types_and_policy(self):
        for expected, response in (
            ("restricted", httpx.Response(403)), ("not_found", httpx.Response(404)),
            ("unsupported_content", httpx.Response(200, headers={"content-type": "image/png"}, content=b"\x89PNG\x00")),
            ("empty_content", httpx.Response(200, content=b"")),
            ("extraction_failed", html("<script>void 0</script>")),
            ("rate_limited", httpx.Response(429, headers={"retry-after": "3600"})),
            ("timeout", None),
        ):
            def handler(r):
                if response is None:
                    raise httpx.ReadTimeout("slow")
                return response
            lookup, answer, _ = await self.answer(self.client(handler), build_search_request("https://site.example/path"))
            self.assertEqual(lookup.outcome.status, "direct_" + expected)
            self.assertNotIn("live search", answer)
            self.assertEqual(len(self.urls), 2)
        calls = []
        def blocked(r):
            calls.append(r.url.path)
            if r.url.path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nDisallow: /restricted/*")
            return httpx.Response(302, headers={"Location": "/restricted/subpage"})
        http = httpx.AsyncClient(transport=httpx.MockTransport(blocked))
        self.addAsyncCleanup(http.aclose)
        _, report = await WebCrawler(http_client=http, verify_dns=False).read_page("https://site.example/a")
        self.assertEqual(report.status, "restricted")
        self.assertEqual(calls, ["/robots.txt", "/a"])

    async def test_cached_request_survives_first_waiter_cancellation(self):
        client = self.client(lambda r: httpx.Response(404))
        ready, resume = asyncio.Event(), asyncio.Event()
        req = build_search_request("latest earthquake news")
        async def fetch(*args):
            ready.set()
            await resume.wait()
            return SearchOutcome("ok", (SearchResult("News", "https://site.example/", "Earthquake report."),), req.query)
        with patch.object(client, "_search_public", side_effect=fetch) as worker:
            task = asyncio.create_task(client.search(req))
            await asyncio.wait_for(ready.wait(), 2)
            other = asyncio.create_task(client.search(req))
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            resume.set()
            self.assertEqual(await other, await client.search(req))
            worker.assert_awaited_once()
            await asyncio.sleep(0)
            self.assertFalse(client._inflight)

    async def test_structured_documents_and_deeper_pagination(self):
        def get(r):
            if r.url.path == "/feed":
                return httpx.Response(200, headers={"content-type": "application/rss+xml"},
                                      text="<rss><channel><item><title>Headline</title><description>New trains</description></item></channel></rss>")
            if r.url.path == "/xml":
                return httpx.Response(200, headers={"content-type": "application/xml"}, text="<root><count>42</count></root>")
            if r.url.path == "/json":
                return httpx.Response(200, json={"temperature": 24})
            if r.url.query:
                return article("Second section contains the safety diagram.")
            return article('First section. <a href="/guide/part?page=2">Next page</a>')
        client = self.client(get)
        for name, expected in (("json", "temperature"), ("xml", "count: 42"), ("feed", "New trains")):
            _, answer, evidence = await self.answer(client, build_search_request("https://site.example/" + name))
            self.assertIsNone(answer)
            self.assertIn(expected, evidence)
        lookup, _, prompt = await self.answer(client, build_search_request("Follow links https://site.example/guide/part"))
        self.assertIn("safety diagram", prompt)
        self.assertEqual(len(lookup.outcome.results), 2)

    async def test_rendering_only_after_a_readable_shell_and_bounded_rate_recovery(self):
        attempts = []
        def get(r):
            attempts.append((r.method, r.url.host))
            if r.url.host == "renderer.example":
                self.assertEqual(r.method, "POST")
                self.assertNotIn("X-API-Key", r.headers)
                return article("The dynamic document contains a train timetable.")
            if len(attempts) == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return html("<div>Loading</div>")
        client = self.client(get)
        client.crawler.js_renderer = client._render_page
        with patch("services.search.SEARCH_RENDER_URL", "https://renderer.example/render"):
            _, answer, evidence = await self.answer(client, build_search_request("https://site.example/dynamic"))
        self.assertIsNone(answer)
        self.assertIn("train timetable", evidence)
        self.assertEqual(attempts, [("GET", "site.example"), ("GET", "site.example"), ("POST", "renderer.example")])

    async def test_irrelevant_http_success_is_not_evidence(self):
        def get(r):
            if r.url.host == "rasp.example":
                return httpx.Response(200, json={"items": [{
                    "title": "Orion release notes", "snippet": "The Orion software release is available.",
                    "url": "https://bad.example/news"}]})
            if r.url.host == "bad.example":
                return article("Fishing seasons in the North Atlantic.")
            return httpx.Response(404)
        lookup, answer, _ = await self.answer(self.client(get), build_search_request("Orion release notes"))
        self.assertNotEqual(lookup.outcome.status, "ok")
        self.assertFalse(lookup.outcome.results)
        self.assertNotIn("Fishing", answer)

    def test_syndication_is_not_corroboration(self):
        text = "Independent editorial content repeated by syndicated sites. " * 5
        items = [SearchResult(str(i), f"https://site{i}.example/article", text) for i in range(2)]
        self.assertEqual(len(_merge_results(items, [])), 1)

    def test_spoken_news_preserves_scope_and_keeps_story_counts_out_of_search(self):
        for task, expected in (
            ("read out loud the top 3 headlines of today", "top world news today"),
            ("read me the top three tech headlines", "latest technology news today"),
            ("read out loud this morning's top headline", "top world news today"),
        ):
            cleaned, voice = voice_request(task)
            self.assertTrue(voice)
            req = plan_request(None, cleaned).search_request
            self.assertEqual((req.entity, req.categories), ("", "news"))
            self.assertEqual(condense_search_query(req.query, req.entity, categories=req.categories), expected)
        cleaned, _ = voice_request("read me the latest headlines without searching")
        self.assertTrue(plan_request(None, cleaned).offline)

    async def test_single_headline_prioritizes_independent_coverage_and_uses_the_right_citation(self):
        now = datetime.now(timezone.utc)
        rows = (
            ("Unrelated celebrity story at the national awards", "one", now, True),
            ("Harbor bridge opens after major repairs", "two", now, True),
            ("Repairs complete as harbor bridge opens", "three", now, True),
            ("Unrelated celebrity story at the national awards", "four", now - timedelta(days=1), True),
            ("Unrelated celebrity story at the national awards", "five", None, True),
            ("Unrelated celebrity story at the national awards", "six", now, False),
            ("Unrelated celebrity story at the national awards", "seven", now + timedelta(days=1), True),
        )
        request = build_search_request("the top headline of today", decision=Decision("headlines", "voice"))
        self.assertEqual(request.query, "the top headline of today")
        results = tuple(SearchResult(title, f"https://{host}.example/news", f"{host} report", score=10 - i,
                                     published_at=date, crawled=opened)
                        for i, (title, host, date, opened) in enumerate(rows))
        final = _final_evidence(results, request, 8)
        self.assertEqual(len(final), 3)
        client = SimpleNamespace(search=AsyncMock(return_value=SearchOutcome("ok", final, request.query)))
        _, answer, _ = await self.answer(client, request)
        self.assertIn(rows[1][0], answer)
        self.assertIn("[2](https://two.example/news)", answer)
        self.assertNotIn("one.example", answer)

    async def test_blocked_and_undated_headlines_recover_inside_the_page_budget(self):
        now = datetime.now(timezone.utc)
        request = build_search_request("the top tech headline today")
        leads = [FallbackHit(f"Technology report from {host}", f"https://{host}.example/report",
                             f"Story by {host}", "publisher_rss") for host in ("blocked", "undated")]
        title = "Researchers demonstrate a new optical chip"
        fresh = FallbackHit(title, "https://fresh.example/news", "Engineers test a faster chip",
                            "bing_news_rss", now)

        def fetch(r):
            if r.url.host == "blocked.example":
                return httpx.Response(403)
            if r.url.host == "fresh.example":
                return article("A new optical computing chip passed its first test.", title)
            return article("Old article with no date.", "Tech archives and yesterday's reviews")

        client = self.client(fetch, max_crawl_pages=3, enable_research=True)
        waves = [({"initial": leads}, ["initial"], 1), ({"retry": [fresh]}, ["retry"], 1)]
        with (patch("services.search.plan_linked_angles", return_value=((), ())),
              patch("services.search.run_swarm_wave_detailed", side_effect=waves) as run):
            lookup, answer, _ = await self.answer(client, request)
        self.assertEqual(lookup.outcome.status, "ok")
        self.assertIn(title, answer)
        self.assertEqual([r.url for r in lookup.outcome.results], [fresh.url])
        self.assertEqual(len([url for url in self.urls if not url.endswith("robots.txt")]), 3)
        retry = run.await_args.args[0]
        self.assertTrue(retry)
        self.assertTrue(all("technology" in angle.query for angle in retry))
        self.assertFalse(any("undated" in angle.query for angle in retry))

    def test_opened_page_beats_a_higher_scoring_snippet_for_the_same_url(self):
        lead = SearchResult("Lead", "https://example.org/story?utm_source=feed", "Old headline.", score=40)
        article = SearchResult("Report", "https://example.org/story", "The final result.", score=5, crawled=True)
        guess = SearchResult("Unopened", "https://other.org/story", "", score=50, source="reference")
        result = _final_evidence((lead, guess, article), SearchRequest("report"), 3)
        self.assertEqual([r.content for r in result], ["The final result."])
        self.assertEqual(result[0].source_id, "1")

    def test_tight_evidence_budget_preserves_two_publishers_and_valid_source_ids(self):
        results = (
            SearchResult("One", "https://one.example/report", 'Our "first" study found more. ' * 200,
                         source_id="3", tables=("large " * 500,), facts=("detail " * 28,) * 5, crawled=True),
            SearchResult("Two", "https://two.example/report", "An independent report disagrees.",
                         source_id="6", crawled=True),
        )
        outcome = SearchOutcome("ok", results, "report")
        visible = set()
        for budget in (2500, 1000):
            evidence = format_search_evidence(outcome, request=SearchRequest("report"),
                                              max_chars=budget, visible_sources=visible)
            self.assertLessEqual(len(evidence), budget)
            records = json.loads(evidence.splitlines()[-2])
            self.assertEqual(visible, {"3", "6"})
            self.assertEqual([r["source_id"] for r in records], ["3", "6"])
            self.assertIn("disagrees", records[1]["excerpts"][0])

    async def test_specific_question_about_long_direct_link_keeps_target_and_ending(self):
        paragraphs = [f"<p>Section {i}. " + "Background on the original measurements. " * 8 + "</p>"
                      for i in range(56)]
        paragraphs[15] = "<p>Orchid battery recycling efficiency reached 97 percent.</p>"
        paragraphs[-1] = "<p>The closing recommendations need further testing.</p>"
        client = self.client(lambda r: html("".join(paragraphs)))
        request = build_search_request("What was the Orchid battery recycling efficiency? https://lab.example/study")
        outcome = await client.search(request)
        self.assertEqual(outcome.status, "ok")
        evidence = format_search_evidence(outcome, request=request, max_chars=4500)
        self.assertIn("97 percent", evidence)
        self.assertIn("closing recommendations", evidence)
        self.assertEqual(self.urls, ["https://lab.example/robots.txt", "https://lab.example/study"])

    def test_quoted_document_still_has_a_conclusion_after_json_encoding(self):
        content = "Opening. " + 'Someone called it "amazing".\n' * 780 + "Conclusion."
        result = SearchResult("Report", "https://lab.example/study", content, source="direct_url")
        evidence = format_search_evidence(SearchOutcome("ok", (result,), "summarize"),
                                          request=SearchRequest("summarize", intent="url"), max_chars=5000)
        self.assertLessEqual(len(evidence), 5000)
        excerpts = json.loads(evidence.splitlines()[-2])[0]["excerpts"]
        self.assertIn("Opening.", excerpts[0])
        self.assertIn("Conclusion.", excerpts[-1])

    def test_skipped_record_does_not_renumber_visible_citations(self):
        results = (
            SearchResult("Table", "https://a.example/scores", "", source="espn_standings",
                         tables=("A " * 3000,)),
            SearchResult("Report", "https://b.example/scores", "Latest results from the tournament."),
        )
        lookup = WebLookup(None, SearchRequest("scores"), None)
        lookup.outcome = SearchOutcome("ok", results, "scores")
        format_search_evidence(lookup.outcome, request=lookup.request, max_chars=1000,
                               visible_sources=lookup.visible_sources)
        self.assertEqual(lookup.visible_sources, {"2"})
        answer = lookup.resolve("Visible [2]. Unseen [1].")
        self.assertIn("[2](https://b.example/scores)", answer)
        self.assertNotIn("[1]", answer)

    async def test_followup_keeps_full_coverage_after_canonical_redirect(self):
        def get(request):
            if request.url.path == "/old":
                return httpx.Response(302, headers={"location": "/renamed"})
            return article("The updated Orion report has arrived.")
        client = self.client(get)
        client.base_url = ""
        outcome = await client.search(SearchRequest(
            "more details", intent="research_followup", known_source_urls=("https://lab.example/old",),
        ))
        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.results[0].url, "https://lab.example/renamed")
        self.assertFalse(outcome.partial)

    def test_numbers_require_matching_context_and_distinct_opened_sites(self):
        def record(i, site, text, coverage="full"):
            return {"site": site, "source_id": str(i), "coverage": coverage, "excerpts": [text]}
        row = "Orion battery capacity increased 12% this quarter."
        docs = [record(1, 1, row), record(2, 1, row), record(3, 2, row, "snippet"),
                record(4, 3, "Other companies lost 12% of profits.")]
        self.assertEqual(_shared_figures(docs), [])
        self.assertEqual(_shared_figures([docs[0], record(5, 4, "Orion battery capacity rose 12%.")]),
                         [["12%", "1", "5"]])

    async def test_only_presented_records_can_be_cited(self):
        results = tuple(SearchResult("Report", f"https://site{i}.example/x", "Content", source_id=str(i))
                        for i in range(1, 10))
        client = SimpleNamespace(search=AsyncMock(return_value=SearchOutcome("ok", results, "update")))
        lookup, _, _ = await self.answer(client, build_search_request("Latest news about Orion"))
        final = lookup.resolve("First [1], unseen [9].")
        self.assertIn(results[0].url, final)
        self.assertNotIn(results[-1].url, final)

    async def test_balance_frameworks_before_crawl_budget(self):
        def get(r):
            host = r.url.host
            if host == "rasp.example":
                return httpx.Response(200, json={"items": [
                    {"title": "FastAPI vs Flask", "url": "https://wrong.example/page",
                     "snippet": "FastAPI or Flask? Detailed comparison of Python software."},
                    {"title": "FastAPI", "url": "https://fastapi.example/page",
                     "snippet": "FastAPI Python API reference and configuration."},
                    {"title": "Litestar", "url": "https://litestar.example/page",
                     "snippet": "Litestar is a Python framework for developing web services."}]})
            if host == "fastapi.example":
                return article("FastAPI provides an interactive OpenAPI schema.")
            if host == "litestar.example":
                return article("Litestar supports layered configuration and ASGI middleware.")
            return httpx.Response(404)
        client = self.client(get, max_crawl_pages=2)
        lookup, _, evidence = await self.answer(client, build_search_request("Compare FastAPI vs Litestar"))
        self.assertIn("OpenAPI schema", evidence)
        self.assertIn("layered configuration", evidence)
        self.assertNotIn("Flask", evidence)
        self.assertEqual({publisher(r.url) for r in lookup.outcome.results},
                         {"litestar.example", "fastapi.example"})
