import unittest
from datetime import datetime, timedelta, timezone

import httpx

from services.layouts import MatchStatus
from services.sports import FOOTBALL_DATA_BASE_URL, FootballDataClient


class FootballDataClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolves_team_from_list_and_selects_scheduled_fixture(self):
        now = datetime.now(timezone.utc)
        kickoff = (now + timedelta(days=2)).replace(
            microsecond=0,
        )
        previous_kickoff = (now - timedelta(days=2)).replace(
            microsecond=0,
        )
        requested = []

        def handler(request):
            requested.append(request)
            if request.url.path == "/v4/teams":
                return httpx.Response(
                    200,
                    json={
                        "teams": [{
                            "id": 81,
                            "name": "FC Barcelona",
                            "shortName": "Barcelona",
                            "tla": "FCB",
                        }],
                    },
                )
            return httpx.Response(
                200,
                json={
                    "matches": [
                        {
                            "competition": {"name": "Primera Division"},
                            "homeTeam": {"id": 81, "name": "FC Barcelona"},
                            "awayTeam": {"id": 86, "name": "Real Madrid CF"},
                            "utcDate": kickoff.isoformat(),
                            "status": "SCHEDULED",
                            "score": {
                                "fullTime": {"home": 0, "away": 0},
                            },
                        },
                        {
                            "competition": {"name": "Primera Division"},
                            "homeTeam": {"id": 81, "name": "FC Barcelona"},
                            "awayTeam": {"id": 86, "name": "Real Madrid CF"},
                            "utcDate": previous_kickoff.isoformat(),
                            "status": "FINISHED",
                            "score": {
                                "fullTime": {"home": 0, "away": 0},
                            },
                        },
                    ],
                },
            )

        client = httpx.AsyncClient(
            base_url=FOOTBALL_DATA_BASE_URL,
            transport=httpx.MockTransport(handler),
        )
        try:
            provider = FootballDataClient("test-key", client=client)
            outcome = await provider.scorecard(
                "Barcelona",
                "When is Barcelona's next match?",
            )
            latest = await provider.scorecard(
                "Barcelona",
                "Barcelona scorecard",
            )
        finally:
            await client.aclose()

        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.match.status, MatchStatus.SCHEDULED)
        self.assertFalse(outcome.match.feed_is_live)
        self.assertEqual(latest.match.status, MatchStatus.FINAL)
        self.assertEqual(
            (latest.match.home_score, latest.match.away_score),
            (0, 0),
        )
        self.assertEqual(
            outcome.source_url,
            f"{FOOTBALL_DATA_BASE_URL}/teams/81/matches",
        )
        self.assertEqual(
            [request.url.path for request in requested],
            [
                "/v4/teams",
                "/v4/teams/81/matches",
                "/v4/teams",
                "/v4/teams/81/matches",
            ],
        )
        self.assertNotIn("name", requested[0].url.params)


if __name__ == "__main__":
    unittest.main()
