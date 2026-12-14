import json
import unittest
from datetime import datetime, timedelta, timezone

from services.layouts import MatchStatus
from services.search import SearchOutcome, SearchResult
from services.sports import parse_scorecard_response


NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)


def match_payload(
    source_id,
    home,
    away,
    competition,
    event_date,
    kickoff,
    status,
    score,
    status_quote=None,
):
    status_quote = status_quote or status.title()
    text = (
        f"{home} {score} {away}. {competition}. "
        f"{status_quote} on {event_date}. Kickoff {kickoff}."
    )
    return (
        SearchResult(
            text,
            f"https://scores.example.test/{source_id}",
            text,
            source_id=source_id,
            kind="page",
            retrieved_at=NOW,
        ),
        {
            "home": home,
            "away": away,
            "competition": competition,
            "event_date": event_date,
            "kickoff": kickoff,
            "status": status,
            "home_score": int(score.split("-")[0]),
            "away_score": int(score.split("-")[1]),
            "source_id": source_id,
            "evidence": {
                "event": text,
                "teams": f"{home} {score} {away}",
                "competition": competition,
                "event_date": event_date,
                "kickoff": kickoff,
                "status": status_quote,
                "score": f"{home} {score} {away}",
            },
        },
    )


class SportsScorecardTests(unittest.TestCase):
    def test_latest_la_liga_filters_competition_before_sorting(self):
        cup_result, cup = match_payload(
            "1",
            "Barcelona",
            "Real Madrid",
            "Copa del Rey",
            "2026-12-12",
            "2026-12-12T20:00:00+01:00",
            "final",
            "3-0",
        )
        league_result, league = match_payload(
            "2",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-10",
            "2026-12-10T20:00:00+00:00",
            "final",
            "2-1",
        )
        outcome = SearchOutcome(
            "ok",
            (
                cup_result,
                league_result,
            ),
            "Barcelona latest completed La Liga match",
        )
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": "La Liga",
                "mode": "latest_final",
                "date_from": None,
                "date_to": None,
            },
            "matches": [cup, league],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona's latest completed La Liga match",
            outcome,
            "Europe/Madrid",
            NOW,
        )

        self.assertEqual(match.competition, "La Liga")
        self.assertEqual(match.home_score, 2)
        self.assertEqual(match.away_score, 1)
        self.assertEqual(match.status, MatchStatus.FINAL)
        self.assertEqual(match.source_ids, ("2",))
        self.assertEqual(
            match.kickoff.isoformat(),
            "2026-12-10T21:00:00+01:00",
        )

    def test_publication_date_cannot_replace_event_date(self):
        result, candidate = match_payload(
            "1",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-10",
            "2026-12-10T21:00:00+01:00",
            "final",
            "2-1",
        )
        result = SearchResult(
            result.title,
            result.url,
            result.content,
            source_id=result.source_id,
            published_at=datetime(2026, 12, 14, tzinfo=timezone.utc),
            kind=result.kind,
            retrieved_at=result.retrieved_at,
        )
        outcome = SearchOutcome("ok", (result,), "query")
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": "La Liga",
                "mode": "latest_final",
                "date_from": None,
                "date_to": None,
            },
            "matches": [candidate],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona's latest completed La Liga match",
            outcome,
            "Europe/Madrid",
            NOW,
        )

        self.assertEqual(match.competition, "La Liga")
        self.assertEqual(match.kickoff.date().isoformat(), "2026-12-10")

    def test_live_status_from_search_snippet_is_not_accepted(self):
        result, candidate = match_payload(
            "1",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-14",
            "2026-12-14T13:00:00+01:00",
            "live",
            "1-0",
            status_quote="Live",
        )
        result = SearchResult(
            result.title,
            result.url,
            result.content,
            source_id=result.source_id,
            kind="snippet",
            retrieved_at=NOW,
        )
        outcome = SearchOutcome("ok", (result,), "query")
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": "La Liga",
                "mode": "any",
                "date_from": None,
                "date_to": None,
            },
            "matches": [candidate],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona La Liga score",
            outcome,
            "UTC",
            NOW,
        )

        self.assertEqual(match.status, MatchStatus.UNKNOWN)
        self.assertIsNone(match.home_score)

    def test_stale_page_is_not_reported_as_live(self):
        result, candidate = match_payload(
            "1",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-14",
            "2026-12-14T13:00:00+01:00",
            "live",
            "1-0",
            status_quote="Live",
        )
        result = SearchResult(
            result.title,
            result.url,
            result.content,
            source_id=result.source_id,
            kind="page",
            retrieved_at=NOW - timedelta(minutes=6),
        )
        outcome = SearchOutcome("ok", (result,), "query")
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": "La Liga",
                "mode": "any",
                "date_from": None,
                "date_to": None,
            },
            "matches": [candidate],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona La Liga score",
            outcome,
            "UTC",
            NOW,
        )

        self.assertEqual(match.status, MatchStatus.UNKNOWN)

    def test_fresh_page_can_confirm_live_status(self):
        result, candidate = match_payload(
            "1",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-14",
            "2026-12-14T11:30:00+00:00",
            "live",
            "1-0",
            status_quote="Live",
        )
        outcome = SearchOutcome("ok", (result,), "query")
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": "La Liga",
                "mode": "any",
                "date_from": None,
                "date_to": None,
            },
            "matches": [candidate],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona La Liga score",
            outcome,
            "Europe/Madrid",
            NOW,
        )

        self.assertEqual(match.status, MatchStatus.LIVE)
        self.assertTrue(match.feed_is_live)
        self.assertEqual((match.home_score, match.away_score), (1, 0))

    def test_next_match_keeps_postponed_and_scheduled_distinct(self):
        postponed_result, postponed = match_payload(
            "1",
            "Barcelona",
            "Real Madrid",
            "La Liga",
            "2026-12-15",
            "2026-12-15T20:00:00+01:00",
            "postponed",
            "0-0",
            status_quote="Postponed",
        )
        scheduled_result, scheduled = match_payload(
            "2",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-16",
            "2026-12-16T21:00:00+01:00",
            "scheduled",
            "0-0",
            status_quote="Scheduled",
        )
        outcome = SearchOutcome(
            "ok",
            (postponed_result, scheduled_result),
            "Barcelona next match",
        )
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": None,
                "mode": "next",
                "date_from": None,
                "date_to": None,
            },
            "matches": [postponed, scheduled],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona next match",
            outcome,
            "Europe/Madrid",
            NOW,
        )

        self.assertEqual(match.status, MatchStatus.SCHEDULED)
        self.assertEqual(match.away, "Athletic Club")
        self.assertIsNone(match.home_score)
        self.assertIsNone(match.away_score)

    def test_postponed_status_is_preserved_when_requested(self):
        result, candidate = match_payload(
            "1",
            "Barcelona",
            "Real Madrid",
            "La Liga",
            "2026-12-15",
            "2026-12-15T20:00:00+01:00",
            "postponed",
            "0-0",
            status_quote="Postponed",
        )
        outcome = SearchOutcome("ok", (result,), "Barcelona match status")
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": None,
                "mode": "any",
                "date_from": None,
                "date_to": None,
            },
            "matches": [candidate],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona match status",
            outcome,
            "UTC",
            NOW,
        )

        self.assertEqual(match.status, MatchStatus.POSTPONED)
        self.assertIsNone(match.home_score)

    def test_unquoted_model_fields_are_not_treated_as_verified(self):
        result, candidate = match_payload(
            "1",
            "Barcelona",
            "Athletic Club",
            "La Liga",
            "2026-12-10",
            "2026-12-10T21:00:00+01:00",
            "final",
            "2-1",
        )
        candidate["evidence"]["score"] = "Barcelona 4-0 Athletic Club"
        outcome = SearchOutcome("ok", (result,), "query")
        payload = {
            "request": {
                "team": "Barcelona",
                "competition_filter": "La Liga",
                "mode": "latest_final",
                "date_from": None,
                "date_to": None,
            },
            "matches": [candidate],
        }

        match = parse_scorecard_response(
            json.dumps(payload),
            "Barcelona's latest completed La Liga match",
            outcome,
            "UTC",
            NOW,
        )

        self.assertEqual(match.status, MatchStatus.FINAL)
        self.assertIsNone(match.home_score)
        self.assertIsNone(match.away_score)


if __name__ == "__main__":
    unittest.main()
