import re
import unittest
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from urllib.parse import urlsplit

import httpx

from services.crawler import WebCrawler
from services.direct_urls import classify_page, classify_url, discover_articles_from_page
from services.search import (
    SearchClient,
    SearchRequest,
    format_search_evidence,
    resolve_search_citations,
)


def bbc_homepage_html():
    articles = [f"https://www.bbc.com/news/2026/12/27/story-{i}" for i in range(1, 9)]
    link_html = []
    for index, url in enumerate(articles, 1):
        link_html.append(f'<a href="{url}">Story {index}: Test headline {index}</a>')
    # Exact duplicate link of story 1.
    link_html.append(f'<a href="{articles[0]}">Story 1 duplicate link</a>')
    # Navigation, section, and irrelevant links.
    link_html.append('<a href="/news">News</a>')
    link_html.append('<a href="/">Home</a>')
    link_html.append('<a href="/about">About</a>')
    link_html.append('<a href="https://twitter.com/bbc">BBC on Twitter</a>')
    link_html.append('<a href="https://example.com/">Example</a>')
    body = "\n".join(link_html)
    return (
        "<html><head><title>BBC News</title></head><body>"
        "<div>The BBC homepage with breaking news, analysis and sport coverage.</div>"
        "<nav><a href='/news'>News</a><a href='/'>Home</a></nav>"
        f"<main>{body}</main>"
        "</body></html>"
    )


def bbc_article_html(index):
    title = f"Story {index}: Test headline {index}"
    body = (
        f"Story {index} reports details about the event. " * 3
        + f"Unique conclusion for story {index}."
    )
    return (
        f"<html><head><title>{title}</title></head><body>"
        f"<main><article><h1>{title}</h1><p>{body}</p></article></main>"
        "</body></html>"
    )


def bbc_handler(failing=()):
    calls = []

    def handler(request):
        url = str(request.url)
        calls.append(url)
        path = urlsplit(url).path
        if path in ("", "/"):
            return httpx.Response(200, headers={"content-type": "text/html"}, text=bbc_homepage_html())
        match = re.match(r"https://www\.bbc\.com/news/2026/12/27/story-(\d+)", url)
        if match:
            index = int(match.group(1))
            if index in failing:
                return httpx.Response(404)
            return httpx.Response(200, headers={"content-type": "text/html"}, text=bbc_article_html(index))
        return httpx.Response(404)

    return handler, calls


def make_client(max_crawl_pages=8, failing=()):
    handler, calls = bbc_handler(failing)
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    crawler = WebCrawler(http_client=http, verify_dns=False)
    client = SearchClient(
        api_key=None,
        http_client=http,
        crawler=crawler,
        enable_direct_crawl=True,
        enable_fallbacks=False,
        deadline_seconds=15.0,
        max_crawl_pages=max_crawl_pages,
    )
    return client, calls


def url_request(urls):
    return SearchRequest(
        query=" ".join(urls),
        categories="general",
        intent="url",
        entity="",
        urls=tuple(urls),
    )


class DirectUrlClassificationTests(unittest.TestCase):
    def test_classify_url_shapes(self):
        self.assertEqual(classify_url("https://www.bbc.com/"), "homepage")
        self.assertEqual(classify_url("https://www.bbc.com"), "homepage")
        self.assertEqual(classify_url("https://www.bbc.com/news"), "section")
        self.assertEqual(classify_url("https://www.bbc.com/news/2026/12/27/story-1"), "article")
        self.assertEqual(classify_url("https://www.bbc.com/about"), "section")

    def test_classify_page_refines_index_with_content(self):
        page = SimpleNamespace(word_count=200, sections=[SimpleNamespace(heading="One"), SimpleNamespace(heading="Two")])
        self.assertEqual(classify_page("https://www.bbc.com/news", page), "article")
        thin = SimpleNamespace(word_count=10, sections=[])
        self.assertEqual(classify_page("https://www.bbc.com/news", thin), "section")

    def test_discover_articles_from_page_filters_and_dedupes(self):
        fake = SimpleNamespace(links=(
            ("https://www.bbc.com/news", "News"),
            ("https://www.bbc.com/", "Home"),
            ("https://www.bbc.com/news/2026/12/27/story-1", "Story One"),
            ("https://www.bbc.com/news/2026/12/27/story-1", "Story One duplicate"),
            ("https://www.bbc.com/news/2026/12/27/story-1?id=42", "Story One with id"),
            ("https://twitter.com/bbc", "BBC on Twitter"),
            ("https://www.bbc.com/about", "About"),
        ))
        found = discover_articles_from_page("https://www.bbc.com/", fake)
        self.assertEqual([a.title for a in found], ["Story One", "Story One with id"])
        self.assertEqual(found[0].kind, "article")
        self.assertEqual(found[0].parent_url, "https://www.bbc.com/")

    def test_classify_url_matrix_docs_wiki_arxiv_github_pagination(self):
        cases = (
            ("https://example.com/", "homepage"),
            ("https://example.com/docs", "docs_index"),
            ("https://example.com/docs/", "docs_index"),
            ("https://example.com/docs/index.html", "docs_index"),
            ("https://example.com/v2/documentation/overview", "docs_index"),
            ("https://example.com/docs/tutorial/first-steps", "article"),
            ("https://example.com/docs/api/auth.html", "article"),
            ("https://en.wikipedia.org/wiki/Python", "article"),
            ("https://example.com/wiki", "section"),
            ("https://arxiv.org/list/cs.AI/recent", "listing"),
            ("https://arxiv.org/abs/2501.12345", "article"),
            ("https://github.com/owner/repo/issues", "section"),
            ("https://github.com/owner/repo/issues/42", "article"),
            ("https://example.com/news/page/2", "listing"),
            ("https://example.com/news?PAGE=2", "listing"),
            ("https://news.ycombinator.com/item?id=12345", "doc"),
            ("https://example.com/blog", "section"),
            ("https://example.com/sports", "section"),
            ("https://example.com/entertainment", "section"),
            ("https://xn--bcher-kva.example/artikel/test", "article"),
            ("https://example.com:bad/path", "doc"),
        )
        for url, expected in cases:
            with self.subTest(url=url):
                self.assertEqual(classify_url(url), expected)

    def test_discover_non_english_docs_canonical_base_and_pagination(self):
        from services.direct_urls import rank_discovered_articles

        fake = SimpleNamespace(links=(
            ("https://EXAMPLE.org", "Duplicate base"),
            ("https://example.org/docs/getting-started", "Getting Started Guide"),
            ("https://example.org/ja/news/tokyo-update", "東京の最新ニュース"),
            ("https://example.org/de/politik/wahl", "Élections München Analyse"),
            ("https://old.reddit.com/r/python/comments/abc/thread", "Old Reddit thread"),
            ("https://m.facebook.com/page/post", "Mobile Facebook post"),
            ("https://example.org/blog/page/2", "Next page >"),
        ))
        found = discover_articles_from_page("https://example.org/", fake, deeper=True)
        urls = [a.url for a in found]
        self.assertIn("https://example.org/docs/getting-started", urls)
        self.assertIn("https://example.org/ja/news/tokyo-update", urls)
        self.assertIn("https://example.org/de/politik/wahl", urls)
        self.assertIn("https://example.org/blog/page/2", urls)
        self.assertNotIn("https://EXAMPLE.org", urls)
        self.assertNotIn("https://old.reddit.com/r/python/comments/abc/thread", urls)
        self.assertNotIn("https://m.facebook.com/page/post", urls)

        ranked = rank_discovered_articles(found, request=SimpleNamespace(query="東京", entity="東京"))
        self.assertEqual(ranked[0].url, "https://example.org/ja/news/tokyo-update")
        self.assertEqual(len(rank_discovered_articles(found, request=None)), len(found))


class DirectUrlExplorationTests(IsolatedAsyncioTestCase):
    async def test_bbc_homepage_explores_articles_within_budget(self):
        client, calls = make_client(max_crawl_pages=8)
        try:
            outcome = await client.search(url_request(["https://www.bbc.com/"]))
            self.assertEqual(outcome.status, "ok")
            # Budget respected: exactly 8 total pages (homepage + 7 articles).
            articles = [r for r in outcome.results if r.parent_url]
            self.assertEqual(len(articles), 7)
            for index in range(1, 8):
                self.assertTrue(any(f"Unique conclusion for story {index}." in r.content for r in articles))
            # Same domain survives: no domain-based suppression.
            self.assertTrue(all(r.url.startswith("https://www.bbc.com/") for r in articles))
            # Duplicates, navigation, social, and irrelevant links are not opened.
            self.assertFalse(any("Twitter" in url for url in calls))
            self.assertFalse(any(url.endswith("/about") for url in calls))
            # One eligible article does not fit, so coverage is partial.
            self.assertTrue(outcome.partial)
        finally:
            await client.close()

    async def test_bbc_homepage_opens_all_articles_when_budget_allows(self):
        client, calls = make_client(max_crawl_pages=12)
        try:
            request = url_request(["https://www.bbc.com/"])
            outcome = await client.search(request)
            self.assertEqual(outcome.status, "ok")
            articles = [r for r in outcome.results if r.parent_url]
            self.assertEqual(len(articles), 8)
            self.assertFalse(outcome.partial)
            # Article body content reaches the model evidence.
            for index in range(1, 9):
                self.assertTrue(any(f"Unique conclusion for story {index}." in r.content for r in articles))
            evidence = format_search_evidence(outcome, request=request)
            self.assertIn("structured briefing", evidence)
            self.assertIn("The BBC homepage with breaking news", evidence)
            for index in range(1, 8):
                self.assertIn(f"Unique conclusion for story {index}.", evidence)
        finally:
            await client.close()

    async def test_failed_article_does_not_block_successful_articles(self):
        client, calls = make_client(max_crawl_pages=12, failing=(3,))
        try:
            outcome = await client.search(url_request(["https://www.bbc.com/"]))
            self.assertEqual(outcome.status, "ok")
            articles = [r for r in outcome.results if r.parent_url]
            self.assertEqual(len(articles), 7)
            self.assertFalse(any("Unique conclusion for story 3." in r.content for r in articles))
        finally:
            await client.close()

    async def test_ordinary_article_url_does_not_explore(self):
        client, calls = make_client(max_crawl_pages=8)
        try:
            outcome = await client.search(url_request(["https://www.bbc.com/news/2026/12/27/story-1"]))
            self.assertEqual(outcome.status, "ok")
            self.assertEqual(len(outcome.results), 1)
            self.assertEqual([url for url in calls if not url.endswith("/robots.txt")],
                             ["https://www.bbc.com/news/2026/12/27/story-1"])
            self.assertNotIn("https://www.bbc.com/news/2026/12/27/story-2", " ".join(calls))
        finally:
            await client.close()

    async def test_homepage_plus_direct_article_does_not_duplicate(self):
        client, calls = make_client(max_crawl_pages=12)
        try:
            request = url_request([
                "https://www.bbc.com/",
                "https://www.bbc.com/news/2026/12/27/story-1",
            ])
            outcome = await client.search(request)
            self.assertEqual(outcome.status, "ok")
            result_urls = [r.url for r in outcome.results]
            self.assertEqual(len(result_urls), len(set(result_urls)))
            for index in range(1, 9):
                self.assertIn(f"https://www.bbc.com/news/2026/12/27/story-{index}", result_urls)
        finally:
            await client.close()

    async def test_citations_resolve_to_correct_articles(self):
        client, _ = make_client(max_crawl_pages=12)
        try:
            outcome = await client.search(url_request(["https://www.bbc.com/"]))
            self.assertEqual(outcome.status, "ok")
            answer = "The first article says one thing [2] and the second says another [3]."
            resolved = resolve_search_citations(answer, outcome)
            urls = set(re.findall(r"\((https?://[^)]+)\)", resolved))
            self.assertEqual(
                urls,
                {outcome.results[1].url, outcome.results[2].url},
            )
        finally:
            await client.close()


if __name__ == "__main__":
    unittest.main()
