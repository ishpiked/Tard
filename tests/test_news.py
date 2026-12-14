import unittest
from datetime import datetime, timezone

from services.news import NewsClient, merge_news_results
from services.publishers import (
    PUBLISHERS,
    can_read_article,
    configured_publishers,
)
from services.reader import FetchFailure, Page
from services.search import SearchOutcome, SearchRequest, SearchResult


FEED_BODY = b"""<?xml version="1.0"?>
<rss version="2.0"><channel>
  <item>
    <title>World leaders reach an agreement</title>
    <link>https://www.cnn.com/world/example-story?utm_source=rss&amp;edition=world#top</link>
    <description>A brief publisher feed summary.</description>
    <pubDate>Tue, 14 Jul 2026 10:00:00 GMT</pubDate>
  </item>
  <item>
    <title>An undated story</title>
    <link>https://www.cnn.com/world/undated-story</link>
    <description>No source publication date is present.</description>
  </item>
</channel></rss>"""


class FakeFeedFetcher:
    def __init__(self, failures=()):
        self.failures = set(failures)
        self.calls = []

    async def __call__(self, url, *, deadline):
        self.calls.append(url)
        if "bbc" in url and "bbc" in self.failures:
            raise FetchFailure("blocked")
        return Page(
            url,
            FEED_BODY,
            content_type="application/rss+xml",
        )

    async def close(self):
        return None


def news_request(query="world news today"):
    return SearchRequest(
        query=query,
        categories="news",
        time_range="day",
        requires_multiple=True,
        intent="news",
    )


class NewsFeedTests(unittest.IsolatedAsyncioTestCase):
    def test_registry_records_all_requested_publishers_and_availability(self):
        self.assertEqual(len(PUBLISHERS), 12)
        al_jazeera = next(
            source for source in PUBLISHERS if source.key == "al_jazeera"
        )
        self.assertEqual(al_jazeera.availability, "blocked_by_policy")
        self.assertEqual(
            al_jazeera.feed_url,
            "https://www.aljazeera.com/xml/rss/all.xml",
        )
        self.assertTrue(all(source.topics for source in PUBLISHERS))
        self.assertFalse(can_read_article("https://www.bbc.com/news/story"))
        self.assertFalse(
            can_read_article("https://www.espn.com/soccer/match/story")
        )
        self.assertTrue(can_read_article("https://example.test/story"))

    def test_configured_feed_must_use_publishers_official_domain(self):
        with self.assertRaises(ValueError):
            configured_publishers({
                "cnn": "https://unrelated.example.test/rss.xml",
            })
        with self.assertRaises(ValueError):
            configured_publishers({
                "espn": (
                    "https://www.espn.com/apis/site/v2/sports/"
                    "soccer/esp.1/scoreboard"
                ),
            })

    async def test_blocked_verified_feed_is_not_polled_by_default(self):
        fetcher = FakeFeedFetcher()
        client = NewsClient(fetcher, feed_urls={})

        items = await client.headlines(news_request())

        self.assertEqual(items, ())
        self.assertEqual(fetcher.calls, [])
        await client.close()

    async def test_failed_publisher_does_not_block_healthy_feed(self):
        fetcher = FakeFeedFetcher(failures=("bbc",))
        client = NewsClient(
            fetcher,
            feed_urls={
                "bbc": "https://feeds.bbc.co.uk/news.xml",
                "cnn": "https://www.cnn.com/rss.xml",
            },
            cache_seconds=60,
            deadline_seconds=1,
        )

        items = await client.headlines(news_request())

        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].publisher, "CNN")
        self.assertEqual(
            items[0].url,
            "https://www.cnn.com/world/example-story?edition=world",
        )
        self.assertEqual(
            items[0].published_at,
            datetime(2026, 7, 14, 10, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(len(fetcher.calls), 2)
        await client.close()

    async def test_failed_feed_uses_backoff_without_blocking_healthy_cache(self):
        fetcher = FakeFeedFetcher(failures=("bbc",))
        client = NewsClient(
            fetcher,
            feed_urls={
                "bbc": "https://feeds.bbc.co.uk/news.xml",
                "cnn": "https://www.cnn.com/rss.xml",
            },
            cache_seconds=60,
            deadline_seconds=1,
        )

        await client.headlines(news_request())
        first_call_count = len(fetcher.calls)
        items = await client.headlines(news_request())

        self.assertEqual(first_call_count, 2)
        self.assertEqual(len(fetcher.calls), 2)
        self.assertEqual(len(items), 2)
        await client.close()

    def test_today_excludes_undated_and_out_of_window_stories(self):
        outcome = SearchOutcome(
            "ok",
            (
                SearchResult(
                    "Today's story",
                    "https://news.example.test/today",
                    "Verified feed item.",
                    published_at=datetime(
                        2026, 7, 14, 23, 30, tzinfo=timezone.utc
                    ),
                    publisher="Example News",
                ),
                SearchResult(
                    "Undated story",
                    "https://news.example.test/undated",
                    "The body mentions July 14, 2026.",
                ),
                SearchResult(
                    "Yesterday's story",
                    "https://news.example.test/yesterday",
                    "Not in the local date window.",
                    published_at=datetime(
                        2026, 7, 14, 1, 0, tzinfo=timezone.utc
                    ),
                ),
            ),
            "world news today",
        )

        merged = merge_news_results(
            outcome,
            (),
            news_request(),
            "America/Los_Angeles",
            datetime(2026, 7, 15, 2, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(len(merged.results), 1)
        self.assertEqual(merged.results[0].title, "Today's story")

    def test_syndicated_copies_are_deduplicated(self):
        outcome = SearchOutcome(
            "ok",
            (
                SearchResult(
                    "Studio announces a new anime series",
                    "https://publisher.example.test/original",
                    "The studio announced a new series.",
                    score=2.0,
                    published_at=datetime(
                        2026, 7, 14, 10, 0, tzinfo=timezone.utc
                    ),
                    publisher="Publisher",
                ),
            ),
            "latest anime news",
        )
        syndicated = SearchResult(
            "Studio announces a new anime series",
            "https://syndicator.example.test/copy",
            "A syndicated copy of the same headline.",
            score=1.0,
            published_at=datetime(
                2026, 7, 14, 11, 0, tzinfo=timezone.utc
            ),
            publisher="Syndicator",
        )
        request = SearchRequest(
            "latest anime news",
            categories="news",
            requires_multiple=True,
            intent="news",
        )

        merged = merge_news_results(
            outcome,
            (syndicated,),
            request,
            "UTC",
            datetime(2026, 7, 14, 12, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(len(merged.results), 1)
        self.assertEqual(
            merged.results[0].url,
            "https://publisher.example.test/original",
        )


if __name__ == "__main__":
    unittest.main()
