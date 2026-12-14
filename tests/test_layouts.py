import unittest
from datetime import date, datetime, timezone

from services.layouts import (
    ArticlePoint,
    ArticleSummary,
    ComparisonCell,
    ComparisonRow,
    CricketInnings,
    CricketScorecard,
    Match,
    MatchStatus,
    NewsItem,
    StandingsRow,
    normalize_forecast,
    render_article,
    render_cricket_scorecard,
    render_comparison,
    render_match,
    render_news,
    render_standings,
    render_weather,
)
from services.messaging import is_valid_rich_html, plain_text


class ResearchLayoutTests(unittest.TestCase):
    def setUp(self):
        self.sources = {
            "1": "https://weather.example.test/forecast",
            "2": "https://league.example.test/match",
            "3": "https://docs.example.test/article",
        }

    def test_forecast_keeps_unknown_values_distinct_from_zero(self):
        rows = normalize_forecast({
            "daily": {
                "time": ["2026-12-14", "2026-12-15"],
                "temperature_2m_min": [8, None],
                "temperature_2m_max": [20, 22],
                "precipitation_probability_max": [0, None],
            },
            "daily_units": {
                "temperature_2m_min": "°C",
                "temperature_2m_max": "°C",
                "precipitation_probability_max": "%",
            },
        })
        rendered = render_weather(
            "Delhi",
            "Asia/Kolkata",
            datetime(2026, 12, 14, 10, 30, tzinfo=timezone.utc),
            rows,
            "1",
            self.sources,
        )

        self.assertIn("0%", rendered)
        self.assertIn("Not available", rendered)
        self.assertIn("Delhi", rendered)
        self.assertTrue(is_valid_rich_html(rendered))

    def test_forecast_rejects_unsorted_dates_and_invalid_units(self):
        with self.assertRaises(ValueError):
            normalize_forecast({
                "daily": {"time": ["2026-12-15", "2026-12-14"]},
                "daily_units": {},
            })

        days = normalize_forecast({
            "daily": {
                "time": ["2026-12-14"],
                "temperature_2m_min": [8],
                "temperature_2m_max": [20],
                "precipitation_probability_max": [120],
            },
            "daily_units": {
                "temperature_2m_min": "K",
                "temperature_2m_max": "K",
                "precipitation_probability_max": "%",
            },
        })
        self.assertIsNone(days[0].low)
        self.assertIsNone(days[0].rain_chance)

    def test_sports_scorecard_does_not_infer_scheduled_or_delayed_scores(self):
        as_of = datetime(2026, 12, 14, 21, 57, tzinfo=timezone.utc)
        scheduled = render_match(
            Match(
                "Example League",
                "<Home>",
                "Away",
                MatchStatus.SCHEDULED,
                datetime(2026, 12, 15, 18, 0, tzinfo=timezone.utc),
                0,
                0,
                as_of,
                ("2",),
            ),
            "UTC",
            self.sources,
        )
        self.assertIn("&lt;Home&gt;", scheduled)
        self.assertIn("Not played", scheduled)
        self.assertTrue(is_valid_rich_html(scheduled))

        final = render_match(
            Match(
                "Example League",
                "Home",
                "Away",
                MatchStatus.FINAL,
                None,
                0,
                0,
                as_of,
                ("2",),
            ),
            "UTC",
            self.sources,
        )
        self.assertEqual(final.count("<td>0</td>"), 2)

        live = render_match(
            Match(
                "Example League",
                "Home",
                "Away",
                MatchStatus.LIVE,
                None,
                1,
                0,
                as_of,
                ("2",),
            ),
            "UTC",
            self.sources,
        )
        self.assertIn("feed may be delayed", live)

    def test_verified_match_renders_decoded_text_and_unique_source_link(self):
        rendered = render_match(
            Match(
                "Premier League",
                "It&#x27;s Arsenal &#x3C;b&#x3E;",
                "Chelsea",
                MatchStatus.FINAL,
                datetime(2026, 12, 14, 20, 0, tzinfo=timezone.utc),
                2,
                1,
                datetime(2026, 12, 14, 21, 0, tzinfo=timezone.utc),
                ("2", "2"),
            ),
            "Europe/London",
            self.sources,
        )
        readable = plain_text(rendered)

        self.assertIn("Premier League", readable)
        self.assertIn("It's Arsenal <b>", readable)
        self.assertIn("Final", readable)
        self.assertIn("20:00", readable)
        self.assertEqual(
            rendered.count('href="https://league.example.test/match"'),
            1,
        )
        self.assertIn("&lt;b&gt;", rendered)
        self.assertTrue(is_valid_rich_html(rendered))

    def test_news_does_not_infer_publication_date_from_summary(self):
        rendered = render_news(
            (
                NewsItem(
                    "Story",
                    "The event happened on 2026-12-14.",
                    None,
                    "3",
                ),
            ),
            self.sources,
        )
        self.assertIn("Publication date unverified", rendered)
        self.assertNotIn(">2026-12-14<", rendered)
        self.assertIn('href="https://docs.example.test/article"', rendered)
        self.assertTrue(is_valid_rich_html(rendered))

    def test_cricket_and_standings_keep_unknown_fields_unfilled(self):
        as_of = datetime(2026, 12, 14, 21, 57, tzinfo=timezone.utc)
        cricket = render_cricket_scorecard(
            CricketScorecard(
                "Example Cup",
                MatchStatus.LIVE,
                (
                    CricketInnings("Home", 156, 4, "18.2"),
                    CricketInnings("Away", None, None, None),
                ),
                as_of,
                ("2",),
                feed_is_live=False,
            ),
            "UTC",
            self.sources,
        )
        self.assertIn("156/4", cricket)
        self.assertIn("18.2", cricket)
        self.assertIn("Not available", cricket)
        self.assertIn("feed may be delayed", cricket)
        self.assertTrue(is_valid_rich_html(cricket))

        standings = render_standings(
            (StandingsRow(1, "<Home>", None, "2"),),
            self.sources,
        )
        self.assertIn("&lt;Home&gt;", standings)
        self.assertIn("Not available", standings)
        self.assertTrue(is_valid_rich_html(standings))

    def test_comparison_and_article_escape_content_and_validate_citations(self):
        comparison = render_comparison(
            ("<Option A>", "Option B"),
            (
                ComparisonRow(
                    "<Cost>",
                    (
                        ComparisonCell("$10", ("1",)),
                        ComparisonCell(None),
                    ),
                ),
            ),
            self.sources,
        )
        self.assertIn("&lt;Option A&gt;", comparison)
        self.assertIn("&lt;Cost&gt;", comparison)
        self.assertIn('href="https://weather.example.test/forecast"', comparison)
        self.assertIn("Not available", comparison)
        self.assertTrue(is_valid_rich_html(comparison))

        article = render_article(
            ArticleSummary(
                "A title",
                "A takeaway",
                (ArticlePoint("<A point>", "Section 2", "3"),),
            ),
            self.sources,
        )
        self.assertIn("&lt;A point&gt;", article)
        self.assertIn("Section 2", article)
        self.assertTrue(is_valid_rich_html(article))

        with self.assertRaises(ValueError):
            render_news(
                (NewsItem("Story", "Summary", date.today(), "9"),),
                self.sources,
            )
        with self.assertRaises(ValueError):
            render_comparison(
                ("A", "B", "C", "D"),
                (),
                self.sources,
            )


if __name__ == "__main__":
    unittest.main()
