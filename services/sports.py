import asyncio
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

from config.settings import (
    FOOTBALL_DATA_API_KEY,
    SPORTS_DEADLINE_SECONDS,
)
from services.layouts import Match, MatchStatus

FOOTBALL_DATA_BASE_URL = "https://api.football-data.org/v4"


@dataclass(frozen=True)
class FootballTeam:
    id: int
    name: str
    short_name: str
    tla: str


@dataclass(frozen=True)
class SportsOutcome:
    status: str
    match: Match | None = None
    candidates: tuple[str, ...] = ()
    source_url: str = ""


class SportsProviderError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__(status)


def _normalized_name(value):
    normalized = unicodedata.normalize("NFKD", value)
    ascii_name = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    return re.sub(r"[^a-z0-9]+", " ", ascii_name.casefold()).strip()


def _team_from_record(record):
    if not isinstance(record, dict):
        return None
    team_id = record.get("id")
    name = record.get("name")
    if (
        type(team_id) is not int
        or team_id <= 0
        or not isinstance(name, str)
        or not name.strip()
    ):
        return None
    short_name = record.get("shortName")
    tla = record.get("tla")
    return FootballTeam(
        team_id,
        name.strip(),
        short_name.strip() if isinstance(short_name, str) else "",
        tla.strip() if isinstance(tla, str) else "",
    )


def _select_team(query, records):
    teams = tuple(
        team
        for team in (_team_from_record(record) for record in records)
        if team is not None
    )
    if not teams:
        return "not_found", ()
    requested = _normalized_name(query)
    exact = tuple(
        team
        for team in teams
        if requested in {
            _normalized_name(team.name),
            _normalized_name(team.short_name),
            _normalized_name(team.tla),
        }
    )
    if len(exact) == 1:
        return "ok", exact
    if len(exact) > 1:
        return "ambiguous", tuple(team.name for team in exact[:4])

    partial = tuple(
        team
        for team in teams
        if requested
        and any(
            requested in _normalized_name(name)
            for name in (team.name, team.short_name, team.tla)
            if name
        )
    )
    if len(partial) == 1:
        return "ok", partial
    if partial:
        return "ambiguous", tuple(team.name for team in partial[:4])
    return "not_found", ()


def _parse_utc(value):
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(
            value[:-1] + "+00:00" if value.endswith("Z") else value
        )
    except ValueError:
        return None
    if parsed.utcoffset() is None:
        return None
    return parsed.astimezone(timezone.utc)


def _match_status(value):
    return {
        "SCHEDULED": MatchStatus.SCHEDULED,
        "TIMED": MatchStatus.SCHEDULED,
        "IN_PLAY": MatchStatus.LIVE,
        "PAUSED": MatchStatus.LIVE,
        "FINISHED": MatchStatus.FINAL,
        "POSTPONED": MatchStatus.POSTPONED,
    }.get(value, MatchStatus.UNKNOWN)


def _score_value(value):
    return value if type(value) is int and value >= 0 else None


def _match_from_record(record, team_id, retrieved_at):
    if not isinstance(record, dict):
        return None
    home = record.get("homeTeam")
    away = record.get("awayTeam")
    competition = record.get("competition")
    if not all(isinstance(value, dict) for value in (
        home,
        away,
        competition,
    )):
        return None
    if team_id not in {home.get("id"), away.get("id")}:
        return None
    home_name = home.get("name")
    away_name = away.get("name")
    competition_name = competition.get("name")
    kickoff = _parse_utc(record.get("utcDate"))
    status_value = record.get("status")
    if (
        not isinstance(home_name, str)
        or not home_name.strip()
        or not isinstance(away_name, str)
        or not away_name.strip()
        or not isinstance(competition_name, str)
        or not competition_name.strip()
        or kickoff is None
        or not isinstance(status_value, str)
    ):
        return None
    score = record.get("score")
    full_time = score.get("fullTime") if isinstance(score, dict) else None
    if not isinstance(full_time, dict):
        full_time = {}
    return Match(
        competition=competition_name.strip(),
        home=home_name.strip(),
        away=away_name.strip(),
        status=_match_status(status_value),
        kickoff=kickoff,
        home_score=_score_value(full_time.get("home")),
        away_score=_score_value(full_time.get("away")),
        as_of=retrieved_at,
        source_ids=("1",),
        feed_is_live=False,
    )


def _choose_match(matches, query, now):
    if not matches:
        return None
    normalized_query = query.casefold()
    if re.search(r"\b(?:last|previous|latest)\b", normalized_query):
        finished = [
            match for match in matches
            if match.status is MatchStatus.FINAL
        ]
        return max(finished, key=lambda match: match.kickoff) if finished else None
    if re.search(r"\b(?:next|upcoming)\b", normalized_query):
        upcoming = [
            match for match in matches
            if match.status is MatchStatus.SCHEDULED
            and match.kickoff >= now
        ]
        return min(upcoming, key=lambda match: match.kickoff) if upcoming else None

    live = [
        match for match in matches
        if match.status is MatchStatus.LIVE
    ]
    if live:
        return max(live, key=lambda match: match.kickoff)
    finished = [
        match for match in matches
        if match.status is MatchStatus.FINAL
    ]
    if finished:
        return max(finished, key=lambda match: match.kickoff)
    upcoming = [
        match for match in matches
        if match.status is MatchStatus.SCHEDULED
        and match.kickoff >= now
    ]
    return min(upcoming, key=lambda match: match.kickoff) if upcoming else None


def _provider_status(status_code):
    if status_code in {401, 403}:
        return "auth"
    if status_code == 429:
        return "rate_limited"
    if status_code >= 500:
        return "unavailable"
    return "invalid_data"


class FootballDataClient:
    def __init__(
        self,
        api_key,
        client=None,
        deadline_seconds=SPORTS_DEADLINE_SECONDS,
    ):
        if not api_key:
            raise ValueError("A football-data API key is required.")
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=FOOTBALL_DATA_BASE_URL,
            headers={"X-Auth-Token": api_key},
            timeout=deadline_seconds,
            follow_redirects=False,
            trust_env=False,
            limits=httpx.Limits(
                max_connections=4,
                max_keepalive_connections=2,
            ),
        )
        self.deadline_seconds = deadline_seconds

    async def close(self):
        if self._owns_client:
            await self._client.aclose()

    async def scorecard(self, team_name, query=""):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.deadline_seconds
        now = datetime.now(timezone.utc)
        try:
            team_payload = await self._get_json(
                "/teams",
                {},
                deadline,
            )
            team_records = team_payload.get("teams", [])
            if not isinstance(team_records, list):
                raise SportsProviderError("invalid_data")
            team_status, teams = _select_team(team_name, team_records)
            if team_status == "ambiguous":
                return SportsOutcome(
                    "ambiguous",
                    candidates=teams,
                )
            if team_status != "ok":
                return SportsOutcome("team_not_found")
            team = teams[0]
            date_from = (now.date() - timedelta(days=30)).isoformat()
            date_to = (now.date() + timedelta(days=31)).isoformat()
            path = f"/teams/{team.id}/matches"
            payload = await self._get_json(
                path,
                {
                    "dateFrom": date_from,
                    "dateTo": date_to,
                    "limit": 100,
                },
                deadline,
            )
            records = payload.get("matches", [])
            if not isinstance(records, list):
                raise SportsProviderError("invalid_data")
            retrieved_at = datetime.now(timezone.utc)
            matches = tuple(
                match
                for match in (
                    _match_from_record(record, team.id, retrieved_at)
                    for record in records
                )
                if match is not None
            )
            selected = _choose_match(matches, query, now)
            if selected is None:
                return SportsOutcome("no_fixture")
            return SportsOutcome(
                "ok",
                match=selected,
                source_url=f"{FOOTBALL_DATA_BASE_URL}{path}",
            )
        except SportsProviderError as error:
            return SportsOutcome(error.status)
        except httpx.TimeoutException:
            return SportsOutcome("timeout")
        except httpx.RequestError:
            return SportsOutcome("unavailable")

    async def _get_json(self, path, params, deadline):
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise SportsProviderError("timeout")
        response = await self._client.get(
            path,
            params=params,
            timeout=remaining,
        )
        if not 200 <= response.status_code < 300:
            raise SportsProviderError(
                _provider_status(response.status_code)
            )
        try:
            payload = response.json()
        except (ValueError, UnicodeError) as error:
            raise SportsProviderError("invalid_data") from error
        if not isinstance(payload, dict) or payload.get("error"):
            raise SportsProviderError("invalid_data")
        return payload


def create_sports_client():
    if not FOOTBALL_DATA_API_KEY:
        return None
    return FootballDataClient(FOOTBALL_DATA_API_KEY)
