"""Opt in public HTTP probe. Run from project root with python -B -m unittest discover -s tests -p benchmark.py."""
import asyncio
import re
import statistics
import time
import unittest
from collections import Counter

from services.crawler import WebCrawler
from services.formatting import format_answer
from services.messaging import is_valid_rich_html
from services.search import SearchClient, WebLookup, build_search_request
from services.understanding import publisher

CASES = (
    ("scorer", "Who has scored the most goals individually?", "Barcelona position in LaLiga",
     r"\d+ goals?", True),
    ("player", "How many goals has Raphinha scored in La Liga?", "", r"Raphinha.*\d+ goals?", True),
    ("result", "Barcelona's latest match result", "", r"Barcelona \d+", True),
    ("standings", "Current Premier League standings", "", r"\| 20 \|", True),
    ("api", "https://docs.python.org/3/library/asyncio-task.html", "", r"TaskGroup", False),
    ("repository", "https://github.com/encode/httpx", "", r"HTTP client", False),
    ("research", "Find original research papers on perovskite solar cells", "", r"perovskite", False),
    ("comparison", "Compare FastAPI vs Litestar", "", r"FastAPI|Litestar", False),
)


class TimedCrawler(WebCrawler):
    async def read_page(self, *args, **kwargs):
        start = time.perf_counter()
        page, report = await super().read_page(*args, **kwargs)
        self.times.append(time.perf_counter() - start)
        self.statuses[report.status] += 1
        return page, report


class PublicProbe(unittest.IsolatedAsyncioTestCase):
    async def test_public(self):
        asyncio.get_running_loop().set_debug(False)
        print("case cold_ms repeat_ms reads median_read_ms statuses publishers topic/results coverage rendered_answer")
        for name, query, prior, pattern, expects_answer in CASES:
            crawler = TimedCrawler()
            crawler.times, crawler.statuses = [], Counter()
            client = SearchClient(crawler=crawler, searxng_base_url="", deadline_seconds=16)
            try:
                start = time.perf_counter()
                req = build_search_request(query, [{"role": "user", "content": prior}])
                messages = [{"role": "system", "content": "Test."}, {"role": "user", "content": query}]
                lookup = WebLookup(client, req, None)
                answer = await lookup.prefetch(messages)
                results = lookup.outcome.results
                rendered = format_answer(answer) if answer else ""
                end = time.perf_counter()
                def relevant_result(r):
                    if name in {"scorer", "player"}:
                        return bool(r.sheet and r.sheet.rows and r.sheet.rows[0][0] in (answer or "")
                                    and f"{r.sheet.rows[0][1]} goals" in (answer or ""))
                    return bool(re.search(pattern, r.title + " " + r.content + " ".join(r.tables), re.I))
                relevant = sum(relevant_result(r) for r in results)
                coverage = "n/a"
                if name == "comparison":
                    coverage = sum(any(term.lower() in (r.title + " " + r.content).lower()
                                       for r in results) for term in req.understanding.entities)
                    coverage = f"{coverage}/2"
                domains = {publisher(r.url) for r in results}
                supported = bool(lookup.outcome.status == "ok" and rendered and is_valid_rich_html(rendered)
                                 and re.search(pattern, answer, re.I) and all(r.url in answer for r in results)
                                 and (name == "standings" or len(domains) >= 2))
                repeat = "direct"
                if not req.urls and results:
                    t = time.perf_counter()
                    await client.search(req)
                    repeat = f"{(time.perf_counter() - t)*1000:.2f}"
                print(name, round(1000*(end - start)), repeat, len(crawler.times),
                      round(1000*statistics.median(crawler.times)) if crawler.times else 0, dict(crawler.statuses),
                      len(domains), f"{relevant}/{len(results)}", coverage, supported if expects_answer else "needs_model")
            finally:
                await client.close()
                await crawler.close()
