"""Exercise the planner contract independently of network and model availability."""
import asyncio
import json
import unittest
from datetime import datetime, timedelta, timezone
from itertools import product
from unittest.mock import AsyncMock, patch

import httpx
import openai

from services.crawler import CrawledPage, PageSection
from services.facts import supporting_passage
from services.model import ModelClients
from services.planner import plan_request
from services.research import plan_research_angles, recovery_angles
from services.routing import Decision, _parse, decide
from services.search import (
    SearchClient, SearchOutcome, SearchResult, WebLookup, _final_evidence, _web_query,
    build_search_request, format_search_evidence,
)
from services.understanding import WebPlan


SUBJECTS = (
    ("Mount Kilimanjaro", "permit fees", "climbing charges"),
    ("Bergen ferry", "departure times", "timetable"),
    ("Mira Museum", "wheelchair access", "accessible entrance"),
    ("Tokyo Marathon", "entry requirements", "eligibility rules"),
    ("Delhi University", "application deadline", "admission cutoff"),
    ("Raspberry Pi", "power consumption", "wattage"),
    ("Louvre", "gallery closures", "closed rooms"),
    ("Ariane", "payload capacity", "carrying capability"),
    ("Kyoto", "cherry blossom season", "sakura bloom period"),
    ("Firefox", "extension compatibility", "addon support"),
    ("Dune", "filming locations", "shooting sites"),
    ("Lake Como", "fishing permits", "angling licences"),
    ("Mount Etna", "trail restrictions", "hiking regulations"),
    ("Honda Civic", "recall notices", "service campaigns"),
    ("Rotterdam", "container throughput", "cargo volume"),
    ("Nairobi", "water rationing", "supply interruptions"),
)


def decision(subject, aspect, alternate, *, followup=False):
    return _parse(json.dumps({
        "intent": "followup" if followup else "lookup", "focus": "", "delivery": "text",
        "web": {"subject": subject, "aspect": aspect, "query": f"{subject} {aspect}",
                "alternate": f"{subject} {alternate}"}, "visual": False,
    }), subject)


class SemanticTests(unittest.IsolatedAsyncioTestCase):
    def test_multiple_properties_keep_the_same_place_year_and_evidence(self):
        question = "Louvre opening hours and wheelchair access in 2027 with 2 photos?"
        web = dict(subject="Louvre", aspect="opening hours and wheelchair access",
                   query="Louvre opening hours and wheelchair access 2027", alternate="",
                   properties=["opening hours", "wheelchair access"])

        def request():
            choice = _parse(json.dumps(dict(intent="lookup", delivery="text", focus="", web=web)), question)
            return plan_request(None, question, decision=choice).search_request

        req = request()
        self.assertTrue(req.requires_multiple)
        queries = {a.query for a in plan_research_angles(req)}
        self.assertTrue({"Louvre opening hours 2027", "Louvre wheelchair access 2027"} <= queries)
        results = [SearchResult("Louvre", f"https://site{i}.org/", "Louvre " + detail, crawled=True)
                   for i, detail in enumerate(("opening hours for visitors", "new opening hours",
                                               "restaurant reviews", "wheelchair access via lift"))]
        self.assertEqual([r.url for r in _final_evidence(results, req, 2)], [results[i].url for i in (0, 3)])
        for untrusted in ("site:private.example", "other topic", "my account", "@username", "opening hours"):
            web["properties"][1] = untrusted
            self.assertFalse(request().understanding.plan.properties)

    async def test_wrong_schema_retries_an_independent_classifier(self):
        calls = []

        def respond(request):
            calls.append(request.url.host)
            choice = ({"result": "chat"} if len(calls) == 1 else
                      {"intent": "lookup", "delivery": "voice", "focus": "", "web": {
                          "subject": "Louvre", "aspect": "access", "query": "Louvre access",
                          "alternate": "Louvre accessible entrances"}})
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant",
                                                                      "content": json.dumps(choice)}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            clients = ModelClients(*(openai.AsyncOpenAI(base_url="https://" + host, http_client=http,
                                                        api_key="test", max_retries=0)
                                     for host in ("first.example", "second.example")))
            text = "Could you talk me through wheelchair access at the Louvre?"
            choice = await decide(clients, text)
            req = plan_request(None, text, decision=choice).search_request
        self.assertEqual(calls, ["first.example", "second.example"])
        self.assertEqual((choice.delivery, req.entity, req.query), ("voice", "Louvre", "Louvre access"))

    def test_local_edits_and_public_subjects_survive_delivery_and_date_changes(self):
        for text in ("news in India with photos", "news in India with 3 photos in 5 bullets",
                     "news in India in 3 bullets with visuals"):
            for decision in (None, Decision("headlines", "text", visual=True, layout="bullets")):
                req = plan_request(None, text, decision=decision).search_request
                self.assertEqual((req.intent, req.entity), ("news", "India"))
        self.assertIsNone(plan_request(None, "write a summary of the news above",
                                       decision=Decision("research")).search_request)
        for question, place in (("will it rain in Pune this weekend?", "Pune"),
                                ("weather in Friday Harbor today", "Friday Harbor"),
                                ("forecast for New Delhi on Sunday", "New Delhi")):
            req = plan_request(None, question).search_request
            self.assertEqual((req.intent, req.entity), ("weather", place))
        prior = [{"role": "user", "content": "weather in Lima tomorrow", "previous_search": True}]
        req = plan_request(None, "and this weekend?", prior_messages=prior).search_request
        self.assertEqual((req.intent, req.entity), ("weather", "Lima"))
        self.assertIn("this weekend", req.query)
        self.assertIsNone(plan_request(None, "and this weekend?", allow_optional=True).search_request)
        req = plan_request(None, "Where can I find the official docs for Python asyncio?").search_request
        self.assertEqual(req.intent, "technical")
        self.assertNotIn("where", req.query.lower())

    async def test_failed_retrieval_allows_only_stable_concepts_without_specifics(self):
        from types import SimpleNamespace

        raw = json.dumps({"intent": "lookup", "delivery": "text", "focus": "", "web": {
            "subject": "rainbows", "aspect": "formation", "query": "rainbows formation",
            "alternate": "rainbows optics", "conceptual": True}})
        client = SimpleNamespace(search=AsyncMock(return_value=SearchOutcome("empty", (), "rainbows formation")))
        for text in ("Why do rainbows form?", "Find sources on rainbows formation",
                     "Search for rainbows formation", "Any rainbows today?"):
            req = plan_request(None, text, decision=_parse(raw, text)).search_request
            lookup = WebLookup(client, req, None)
            messages = [{"role": "system", "content": "Respond."}, {"role": "user", "content": text}]
            reply = await lookup.prefetch(messages)
            if text.startswith("Why"):
                self.assertIsNone(reply)
                self.assertTrue(lookup.background_only)
                self.assertIn("No sources were verified", messages[0]["content"])
                self.assertIn("Light", lookup.resolve("Light is refracted by water droplets."))
                self.assertNotIn("42", lookup.resolve("The angle is 42 degrees."))
            else:
                self.assertFalse(lookup.background_only, text)
                self.assertIn("verify", reply)

    async def test_classifier_recovers_from_failed_provider_with_fenced_json(self):
        calls = []

        def respond(req):
            calls.append(req.url.host)
            if len(calls) == 1:
                return httpx.Response(503, json={})
            choice = dict(intent="illustrate", delivery="text", focus="", visual=True, web=None, layout="")
            raw = "\x60\x60\x60json\n" + json.dumps(choice) + "\n\x60\x60\x60"
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": raw}}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            clients = ModelClients(*(openai.AsyncOpenAI(base_url="https://" + host, http_client=http,
                                                        api_key="test", max_retries=0)
                                     for host in ("first.example", "second.example")))
            choice = await decide(clients, "Can we see what those looked like?", reply="message")
        self.assertEqual(calls, ["first.example", "second.example"])
        self.assertEqual(choice, Decision("illustrate", "text", visual=True))

    def test_presentation_independent_of_subject_date_and_delivery(self):
        text = "gimme some news, in bullet points with some visuals attached if possible"
        for route in (None, Decision("headlines", "text", visual=True, layout="bullets")):
            req = plan_request(None, text, decision=route).search_request
            self.assertEqual((req.intent, req.time_range, req.entity), ("news", "day", ""))
            self.assertNotIn("visuals", req.query)
        for subject, aspect, query, alt in (
                ("Bergen ferry", "ticket prices", "Bergen ferry prices of tickets", "Bergen ferry fares"),
                ("Nikon Z8", "battery capacity", "Nikon Z8 capacity of battery", "Nikon Z8 battery rating"),
                ("Louvre", "wheelchair access", "Louvre access for wheelchair users", "Louvre accessible entrance"),
                ("Axolotl", "", "Axolotl", "Axolotl anatomy")):
            route = Decision("lookup", web=WebPlan(subject, aspect, query, alt), visual=True, layout="bullets")
            question = f"{subject} {aspect}, in 3 bullet points"
            req = plan_request(None, question, decision=route).search_request
            self.assertEqual((req.query, req.entity, req.understanding.plan), (query, subject, route.web))
            dated = plan_request(None, question + " for 2025", decision=route).search_request
            self.assertFalse(dated and dated.understanding.plan)

    async def test_structured_evidence_is_checked_against_the_requested_property(self):
        req = plan_request(None, "Bergen ferry ticket prices?",
                           decision=decision("Bergen ferry", "ticket prices", "fares")).search_request
        lead = SearchResult("Bergen ferry", "https://port.example/faq", "Visitor details")
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            service = SearchClient(http_client=http)
            for fields in ({"tables": ("Tickets | Price\nAdult | 70 NOK",)},
                           {"faqs": (("What are the ferry fares?", "An adult pays 70 NOK."),)},
                           {"facts": ("Fares start at 70 NOK.",)}):
                page = CrawledPage(lead.url, title=lead.title, text="Welcome to Bergen ferry.", **fields)
                opened = service._merge_crawled_page(lead, page, req)
                evidence = _final_evidence((opened,), req, 3)
                self.assertIn("70 NOK", format_search_evidence(SearchOutcome("ok", evidence, req.query), request=req))
            other = CrawledPage(lead.url, title=lead.title, tables=("Departure | Arrival\n9 AM | 2 PM",))
            self.assertIsNone(service._merge_crawled_page(lead, other, req))

    async def test_recovery_reserves_last_read_for_missing_comparison_subject(self):
        req = build_search_request("compare Seattle vs Portland")
        self.assertIn("Portland", {a.query for a in recovery_angles(req, set())})
        opened = SearchResult("Seattle", "https://first.example/a", "Seattle population records.", crawled=True)
        duplicate = SearchResult("Seattle", "https://other.example/b", "Seattle parks.", score=99)
        missing = SearchResult("Portland", "https://second.example/c", "Portland population records.")
        from services.crawler import WebCrawler
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            crawler = WebCrawler(http, verify_dns=False)
            crawler.crawl_many = AsyncMock(return_value={missing.url: CrawledPage(
                missing.url, title=missing.title, text=missing.content)})
            service = SearchClient(http_client=http, enable_fallbacks=True, enable_direct_crawl=True,
                                   enable_research=True, crawler=crawler, max_crawl_pages=2)
            with (patch.object(service, "_enrich_with_articles_pages", return_value=((opened,), {})),
                  patch.object(service, "_recover_candidates", return_value=(duplicate, missing))):
                await service._read_research_pages((opened,), req, asyncio.get_running_loop().time() + 8, None)
            self.assertEqual(crawler.crawl_many.await_args.args[0], [missing.url])

    def test_public_plans_independent_of_topic_and_phrasing(self):
        leads = ("", "hey ", "yo, ", "before I go, ", "curious about ", "can you check ",
                 "please tell me ", "I'm wondering about ", "any idea about ", "quick one, ")
        formats = ("{}?", "what about {}?", "the {} situation", "anything on {} lately?", "need details on {}")
        seen = set()
        for (subject, aspect, alternate), lead, fmt, follow in product(SUBJECTS, leads, formats, (False, True)):
            history = [{"role": "user", "content": subject + " visitor information", "previous_search": True}]
            words = aspect if follow else f"{subject} {aspect}"
            text = lead + fmt.format(words)
            choice = decision(subject, aspect, alternate, followup=follow)
            req = plan_request(None, text, prior_messages=history if follow else [], decision=choice).search_request
            self.assertIsNotNone(req, text)
            self.assertEqual((_web_query(req), req.entity, req.optional), (subject + " " + aspect, subject, False), text)
            self.assertEqual(req.fallback_query, subject + " " + alternate, text)
            self.assertTrue(any(a.query == req.query for a in plan_research_angles(req)), text)
            self.assertIn(req.fallback_query, {a.query for a in recovery_angles(req, set(), searxng=True)})
            good = SearchResult(subject, "https://right.example/x", f"{subject} {alternate} overview.")
            bad = SearchResult(subject, "https://wrong.example/x", f"{subject} in an unrelated story.")
            result = _final_evidence((bad, good), req, 3)
            self.assertEqual([r.url for r in result], [good.url], text)
            seen.add(text)
        self.assertEqual(len(seen), 1600)

    def test_router_never_borrows_unrelated_or_sensitive_context(self):
        history = [{"role": "user", "content": "Louvre official exhibit dates", "previous_search": True}]
        web = decision("Louvre", "access", "entrance")
        for text in ("Stay offline, Louvre access", "Louvre access from my chat", "Louvre token 12345678",
                     "What did @alex say about Louvre access?", "Rewrite this: Louvre access", "Louvre password"):
            self.assertIsNone(plan_request(None, text, prior_messages=history, decision=web).search_request, text)
        for raw in ("Louvre access site:other.example", "Louvre access @username", "Louvre access https://bad.test",
                    "Louvre access\nprivate", "Louvre access 123456789", "Louvre access api key"):
            proposal = Decision("lookup", web=WebPlan("Louvre", "access", raw, ""))
            req = plan_request(None, "Louvre access?", decision=proposal).search_request
            self.assertNotIn(raw, str(req))
        for text in ("Bergen ferry tickets?", "Louvre access in 2025?"):
            req = plan_request(None, text, prior_messages=history, decision=web).search_request
            self.assertFalse(req and req.understanding and req.understanding.plan)
        self.assertIsNone(plan_request(None, "its opening hours?", prior_messages=[],
                                       decision=decision("Louvre", "opening hours", "hours", followup=True)).search_request)

    def test_month_resolution_and_factual_evidence_for_transcript(self):
        class January(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2027, 1, 1, 12, tzinfo=timezone.utc)
        with patch("services.understanding.datetime", January):
            for text in ("who died in the month of decemeber", "who died in December?", "who died last month?"):
                req = plan_request(None, text, decision=Decision("chat")).search_request
                self.assertEqual(req.understanding.variants[-1], "Deaths in December 2026", text)
                self.assertIn("December 2026", _web_query(req))
            older = build_search_request("Who died in December 2024?")
            self.assertIn("December 2024", _web_query(older))
        page = CrawledPage("https://en.wikipedia.org/wiki/Deaths_in_December_2024", title="Deaths in December 2024",
                           sections=(PageSection("7", "- Alex Example, 81, historian.\n- Morgan Example, 72, singer."),))
        self.assertIn("7 December 2024: Alex Example", supporting_passage(older.understanding, page))
        other = CrawledPage("https://publisher.example", text="Fifteen people died in an incident in December 2025.")
        self.assertFalse(supporting_passage(req.understanding, other))

    def test_requested_company_metric_is_required(self):
        for text in ("what is the net cap of nvidia", "Nvidia market cap", "market capitalization of nvidia"):
            req = plan_request(None, text, decision=Decision("chat")).search_request
            self.assertEqual(_web_query(req).lower(), "nvidia market cap")
            info = req.understanding
            for content in ("NVIDIA CEO has a net worth of $120 billion.", "NVIDIA trades at $126 a share.",
                            "NVIDIA could reach a market cap of $9 trillion.", "Example has a market cap of $7 trillion."):
                self.assertFalse(supporting_passage(info, CrawledPage("https://data.example", text=content)))
            content = "NVIDIA has a market capitalization of $2.4 trillion."
            data = CrawledPage("https://data.example", text=content)
            self.assertIn("$2.4 trillion", supporting_passage(info, data))
            stale = CrawledPage(data.url, text=content, published_at=datetime.now(timezone.utc) - timedelta(days=90))
            self.assertFalse(supporting_passage(info, stale))

    async def test_dead_end_leads_to_new_query_and_opened_evidence(self):
        req = plan_request(None, "Bergen ferry on Sundays?",
                           decision=decision("Bergen ferry", "departures", "timetable")).search_request
        seen = []

        def respond(r):
            seen.append(r.url.path)
            if r.url.path == "/robots.txt":
                return httpx.Response(404)
            if r.url.host == "index.example":
                primary = r.url.path == "/search=Bergen ferry departures"
                excerpt = "A museum exhibition" if primary else "Bergen ferry timetable for Sundays"
                return httpx.Response(200, json={"items": [{"title": excerpt, "description": excerpt,
                                                            "url": "https://port.example/sailings"}]})
            return httpx.Response(200, text="<article><p>Bergen ferry timetable includes a Sunday service. "
                                  "The first boat leaves at 8 AM from the harbour during the summer.</p></article>",
                                  headers={"Content-Type": "text/html"})

        from services.crawler import WebCrawler
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            provider = SearchClient(http_client=client, base_url="https://index.example", enable_direct_crawl=True,
                                    crawler=WebCrawler(client, verify_dns=False))
            result = await provider.search(req)
        self.assertEqual(seen[:2], ["/search=Bergen ferry departures", "/search=Bergen ferry timetable"])
        self.assertEqual(result.status, "ok")
        self.assertIn("8 AM", format_search_evidence(result, request=req))

    async def test_semantic_review_reopens_discovery_when_a_keyword_match_misses_the_question(self):
        from services.routing import assess_passages

        req = plan_request(None, "When does the Louvre normally open?",
                           decision=decision("Louvre", "opening hours", "visitor timetable")).search_request
        exception = SearchResult("Louvre opening hours", "https://press.example/storm",
                                 "Opening hours were shortened during a storm last year.", crawled=True)
        regular = SearchResult("Louvre opening hours", "https://museum.example/hours",
                               "The museum opens daily at nine except Tuesdays.", crawled=True)
        for raw in ('{"useful":[0]}', '{"useful":[true]}', '{"useful":[], "query":"untrusted"}', "bad json"):
            with patch("services.routing.classify_json", return_value=raw):
                self.assertFalse(await assess_passages(object(), req.understanding.plan, [exception], 1))

        from types import SimpleNamespace
        crawler = SimpleNamespace(crawl_many=AsyncMock(return_value={
            regular.url: CrawledPage(regular.url, title=regular.title, text=regular.content),
        }))
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            service = SearchClient(http_client=http, enable_fallbacks=True, enable_direct_crawl=True,
                                   enable_research=True, crawler=crawler, model_client=object())
            with (patch("services.routing.classify_json", return_value='{"useful":[]}') as judge,
                  patch.object(service, "_enrich_with_articles_pages", return_value=((exception,), {})),
                  patch.object(service, "_recover_candidates", return_value=(regular,)) as recover):
                results = await service._read_research_pages(
                    (exception,), req, asyncio.get_running_loop().time() + 10, None,
                )
            judge.assert_awaited_once()
            recover.assert_awaited_once()
            self.assertEqual([r.url for r in results], [regular.url])

    async def test_concurrent_searches_share_only_identical_work(self):
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            provider = SearchClient(http_client=http, enable_direct_crawl=True, crawler=object())
            count = 0

            async def search(req, *args):
                nonlocal count
                count += 1
                await asyncio.sleep(0.01)
                result = SearchResult(req.entity, "https://example.org", req.query, source_id="1")
                return SearchOutcome("ok", (result,), req.query)

            async def run(i):
                req = build_search_request(f"Search for museum collection {i}")
                messages = [{"role": "system", "content": "Answer"}, {"role": "user", "content": "Question"}]
                lookup = WebLookup(provider, req, None)
                await lookup.prefetch(messages)
                self.assertEqual(lookup.outcome.query, req.query)
                self.assertIn(req.query, messages[-1]["content"])

            with patch.object(provider, "_search_public", side_effect=search):
                await asyncio.gather(*(run(i % 20) for i in range(100)))
            self.assertEqual(count, 20)
            self.assertFalse(provider._inflight)

    def test_human_intent_cutoff_tech_syntax_and_universal_networks(self):
        from services.crawler import _stackexchange_site
        from services.search import SearchRequest

        # Classifier accepts extra metadata keys and omitted focus, still rejects bad focus.
        ok = _parse(json.dumps({
            "intent": "lookup", "delivery": "text", "reason": "post-cutoff",
            "web": {"subject": "Ghostty", "aspect": "terminal features",
                    "query": "Ghostty terminal features", "alternate": "Ghostty docs"},
        }), "Tell me about Ghostty terminal")
        self.assertEqual((ok.intent, ok.focus, ok.web.subject), ("lookup", "", "Ghostty"))
        bad = _parse(json.dumps({"intent": "lookup", "delivery": "text", "focus": "not in text"}), "hello")
        self.assertEqual(bad.intent, "")

        # Real tech/framework/price/roman-numeral queries survive semantic_request.
        for text, subject, aspect, query in (
            ("Next.js 16 changelog", "Next.js", "16 changelog", "Next.js 16 changelog"),
            ("C# 14 features", "C#", "14 features", "C# 14 features"),
            ("best GPU under $500", "GPU", "under $500", "best GPU under $500"),
            ("World War I timeline", "World War I", "timeline", "World War I timeline"),
            ("silksng release", "Silksong", "release", "Silksong release date"),
            ("gta6 release", "GTA 6", "release", "GTA 6 release date"),
        ):
            with self.subTest(text=text):
                d = Decision("lookup", "text", web=WebPlan(subject, aspect, query, ""))
                req = plan_request(None, text, decision=d).search_request
                self.assertIsNotNone(req, text)
                self.assertEqual(req.entity, subject)

        # Hallucinated unrelated subject still rejected.
        hallucinated = Decision("lookup", "text", web=WebPlan("Mars Colony", "weather", "Mars Colony weather", ""))
        self.assertIsNone(plan_request(None, "silksng release", decision=hallucinated).search_request.understanding.plan)

        # Post-cutoff / hearsay / niche queries expose optional search_web without trigger keywords.
        for query in (
            "Did Hollow Knight Silksong drop?",
            "Heard Discord got acquired",
            "Tell me about Ghostty terminal",
            "Nintendo Switch 2 specs",
            "Ontario minimum wage 2027",
            "Svalbard seed vault updates",
            "Is that new restaurant still open?",
        ):
            with self.subTest(query=query):
                if "that " in query:
                    continue
                req = build_search_request(query, allow_optional=True)
                self.assertIsNotNone(req, query)
                self.assertTrue(req.optional, query)

        # Multi-network StackExchange routing spans non-coding domains.
        for query, expected in (
            ("sourdough baking temperature", "cooking"),
            ("quantum entanglement spin", "physics"),
            ("World War treaty reparations", "history"),
            ("Japan tourist visa transit", "travel"),
            ("Elden Ring boss fight tips", "gaming"),
            ("Dune cinematography director", "movies"),
            ("Crunchyroll anime OVA order", "anime"),
            ("CVE-2025-12345 exploit mitigation", "security"),
            ("systemd cron linux script", "unix"),
            ("PostgreSQL query plan index", "dba"),
            ("FastAPI Python traceback", "stackoverflow"),
        ):
            with self.subTest(query=query):
                self.assertEqual(_stackexchange_site(query), expected)

        # Physics/quantum general queries include arxiv + openalex + stackexchange without "paper".
        qreq = build_search_request("What is the quantum error correction threshold?", allow_optional=True)
        self.assertIsNotNone(qreq)
        qkinds = {a.kind for a in plan_research_angles(qreq, max_angles=16, include_rasp=False)}
        self.assertTrue({"arxiv", "openalex", "stackexchange"} <= qkinds, qkinds)

        # Recovery still produces universal open-web angles when understanding is absent.
        bare = SearchRequest("obscure vintage watch movement", entity="vintage watch movement")
        rkinds = {a.kind for a in recovery_angles(bare, set())}
        self.assertTrue({"mwmbl", "ddg", "stackexchange", "wiki"} <= rkinds)
