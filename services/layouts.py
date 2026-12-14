import html
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from urllib.parse import urlsplit

from services.reader import validate_public_url


_SOURCE_ID = re.compile(r"[1-9][0-9]{0,5}")


class MatchStatus(str, Enum):
    SCHEDULED = "Scheduled"
    LIVE = "Live"
    FINAL = "Final"
    POSTPONED = "Postponed"
    UNKNOWN = "Status unverified"


@dataclass(frozen=True)
class WeatherDay:
    day: date
    low: float | None
    high: float | None
    rain_chance: float | None
    temperature_unit: str


@dataclass(frozen=True)
class Match:
    competition: str
    home: str
    away: str
    status: MatchStatus
    kickoff: datetime | None
    home_score: int | None
    away_score: int | None
    as_of: datetime
    source_ids: tuple[str, ...]
    feed_is_live: bool = False


@dataclass(frozen=True)
class CricketInnings:
    team: str
    runs: int | None
    wickets: int | None
    overs: str | None


@dataclass(frozen=True)
class CricketScorecard:
    competition: str
    status: MatchStatus
    innings: tuple[CricketInnings, ...]
    as_of: datetime
    source_ids: tuple[str, ...]
    feed_is_live: bool = False


@dataclass(frozen=True)
class StandingsRow:
    rank: int | None
    team: str
    points: int | None
    source_id: str


@dataclass(frozen=True)
class NewsItem:
    title: str
    summary: str
    published_at: date | datetime | None
    source_id: str
    publisher: str = ""


@dataclass(frozen=True)
class ComparisonCell:
    value: str | None
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComparisonRow:
    criterion: str
    values: tuple[ComparisonCell, ...]


@dataclass(frozen=True)
class ArticlePoint:
    text: str
    locator: str | None
    source_id: str


@dataclass(frozen=True)
class ArticleSummary:
    title: str
    takeaway: str
    points: tuple[ArticlePoint, ...]


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def normalize_forecast(payload, horizon=4):
    daily = payload.get("daily") if isinstance(payload, dict) else None
    units = payload.get("daily_units") if isinstance(payload, dict) else None
    if not isinstance(daily, dict) or not isinstance(units, dict):
        raise ValueError("Forecast response is missing daily fields.")
    dates = daily.get("time")
    if not isinstance(dates, list) or not 1 <= horizon <= 16:
        raise ValueError("Forecast dates or horizon are invalid.")

    low_key = "temperature_2m_min"
    high_key = "temperature_2m_max"
    rain_key = "precipitation_probability_max"
    unit = units.get(low_key)
    if unit not in {"°C", "°F"} or units.get(high_key) != unit:
        unit = ""

    def value_at(key, index):
        values = daily.get(key)
        if not isinstance(values, list) or index >= len(values):
            return None
        return _finite_number(values[index])

    result = []
    previous = None
    for index, raw_day in enumerate(dates[:horizon]):
        if not isinstance(raw_day, str):
            raise ValueError("Forecast contains an invalid date.")
        try:
            current = date.fromisoformat(raw_day)
        except ValueError as error:
            raise ValueError("Forecast contains an invalid date.") from error
        if previous is not None and current <= previous:
            raise ValueError("Forecast dates are duplicated or unsorted.")
        previous = current

        low = value_at(low_key, index) if unit else None
        high = value_at(high_key, index) if unit else None
        if low is not None and high is not None and low > high:
            low = None
            high = None
        rain = value_at(rain_key, index)
        if (
            rain is not None
            and (
                not 0 <= rain <= 100
                or units.get(rain_key) != "%"
            )
        ):
            rain = None
        result.append(
            WeatherDay(current, low, high, rain, unit)
        )
    return tuple(result)


def _escape_text(value):
    return html.escape(html.unescape(str(value)))


def _citation(source_id, sources):
    if not isinstance(source_id, str) or not _SOURCE_ID.fullmatch(source_id):
        raise ValueError("Invalid evidence source identifier.")
    url = sources.get(source_id)
    if validate_public_url(url) is None:
        raise ValueError("Citation does not identify a validated source.")
    return (
        f'<a href="{html.escape(url, quote=True)}">'
        f"[{source_id}]</a>"
    )


def _citations(source_ids, sources):
    if not source_ids:
        return ""
    links = []
    seen_urls = set()
    for source_id in source_ids:
        raw_url = sources.get(source_id)
        if validate_public_url(raw_url) is None:
            raise ValueError("Citation does not identify a validated source.")
        parsed = urlsplit(raw_url)
        key = (
            parsed.scheme.casefold(),
            parsed.netloc.casefold(),
            parsed.path,
            parsed.query,
        )
        if key in seen_urls:
            continue
        seen_urls.add(key)
        links.append(_citation(source_id, sources))
    return " " + " ".join(links)


def _table(headers, rows, raw_cells=()):
    if not 1 <= len(headers) <= 4:
        raise ValueError("Rich tables support one to four columns.")
    if any(len(row) != len(headers) for row in rows):
        raise ValueError("Table row width does not match its headers.")
    raw_cells = set(raw_cells)

    def cells(tag, values, row_index=None):
        return "".join(
            f"<{tag}>"
            f"{value if row_index is not None and (row_index, index) in raw_cells else _escape_text(value)}"
            f"</{tag}>"
            for index, value in enumerate(values)
        )

    return (
        "<table><tr>"
        + cells("th", headers)
        + "</tr>"
        + "".join(
            "<tr>"
            + cells("td", row, row_index)
            + "</tr>"
            for row_index, row in enumerate(rows)
        )
        + "</table>"
    )


def render_weather(
    location,
    timezone_label,
    retrieved_at,
    days,
    source_id,
    sources,
    location_source_id=None,
):
    if not timezone_label or not isinstance(retrieved_at, datetime):
        raise ValueError("Weather output needs a timezone and retrieval time.")
    if retrieved_at.utcoffset() is None:
        raise ValueError("Weather retrieval time must include a UTC offset.")
    if not days:
        raise ValueError("Weather output needs at least one forecast day.")

    rows = []
    for day in days:
        unit = day.temperature_unit
        low = _finite_number(day.low)
        high = _finite_number(day.high)
        rain = _finite_number(day.rain_chance)
        if (
            unit not in {"°C", "°F"}
            or low is None
            or high is None
            or low > high
        ):
            temperature = "Not available"
        else:
            temperature = f"{low:g} to {high:g} {unit}"
        rain_text = (
            f"{rain:g}%"
            if rain is not None and 0 <= rain <= 100
            else "Not available"
        )
        rows.append((day.day.isoformat(), temperature, rain_text))

    attribution = (
        "<br>Weather source:"
        + _citations((source_id,), sources)
    )
    if location_source_id is not None:
        attribution += (
            "<br>Location source:"
            f"{_citations((location_source_id,), sources)}"
        )
    return (
        f"<b>{_escape_text(location)}</b><br>"
        f"Local time: {_escape_text(timezone_label)}<br>"
        f"Forecast retrieved: "
        f"{_escape_text(retrieved_at.isoformat(timespec='minutes'))}"
        f"{attribution}"
        + _table(
            ("Date", "Low to high", "Rain chance"),
            rows,
        )
    )


def render_match(match, timezone_label, sources):
    if match.as_of.utcoffset() is None:
        raise ValueError("Match as-of time must include a UTC offset.")
    if not timezone_label:
        raise ValueError("Match output needs a timezone label.")
    kickoff = (
        match.kickoff.isoformat(timespec="minutes")
        if match.kickoff is not None
        and match.kickoff.utcoffset() is not None
        else "Not available"
    )
    if match.status in {MatchStatus.SCHEDULED, MatchStatus.POSTPONED}:
        home_score = away_score = "Not played"
    else:
        home_score = (
            str(match.home_score)
            if type(match.home_score) is int and match.home_score >= 0
            else "Not available"
        )
        away_score = (
            str(match.away_score)
            if type(match.away_score) is int and match.away_score >= 0
            else "Not available"
        )
    status = match.status.value
    if match.status is MatchStatus.LIVE and not match.feed_is_live:
        status = "Live, feed may be delayed"
    scorecard = _table(
        ("Team", "Goals"),
        ((match.home, home_score), (match.away, away_score)),
    )
    citations = _citations(match.source_ids, sources)
    return (
        f"<b>{_escape_text(match.competition)}</b><br>"
        f"{_escape_text(status)}<br>"
        f"Kickoff: {_escape_text(kickoff)} {_escape_text(timezone_label)}"
        f"<br>As of: "
        f"{_escape_text(match.as_of.isoformat(timespec='minutes'))}"
        f"<br>Source:{citations}{scorecard}"
    )


def render_cricket_scorecard(scorecard, timezone_label, sources):
    if scorecard.as_of.utcoffset() is None:
        raise ValueError("Cricket as-of time must include a UTC offset.")
    if not timezone_label:
        raise ValueError("Cricket output needs a timezone label.")
    if len(scorecard.innings) > 2:
        raise ValueError("Cricket scorecard accepts at most two innings.")
    rows = []
    for innings in scorecard.innings:
        if scorecard.status in {
            MatchStatus.SCHEDULED,
            MatchStatus.POSTPONED,
        }:
            runs = wickets = overs = "Not played"
        else:
            runs = (
                str(innings.runs)
                if type(innings.runs) is int and innings.runs >= 0
                else "Not available"
            )
            wickets = (
                str(innings.wickets)
                if type(innings.wickets) is int
                and 0 <= innings.wickets <= 10
                else "Not available"
            )
            overs = (
                innings.overs
                if isinstance(innings.overs, str)
                and re.fullmatch(r"\d+(?:\.\d{1,2})?", innings.overs)
                else "Not available"
            )
        rows.append(
            (innings.team, f"{runs}/{wickets}", overs)
        )
    status = scorecard.status.value
    if (
        scorecard.status is MatchStatus.LIVE
        and not scorecard.feed_is_live
    ):
        status = "Live, feed may be delayed"
    return (
        f"<b>{_escape_text(scorecard.competition)}</b><br>"
        f"{_escape_text(status)}<br>"
        f"As of: "
        f"{_escape_text(scorecard.as_of.isoformat(timespec='minutes'))} "
        f"{_escape_text(timezone_label)}"
        f"{_citations(scorecard.source_ids, sources)}"
        + _table(("Team", "Runs/Wickets", "Overs"), rows)
    )


def render_standings(rows, sources):
    if not rows:
        raise ValueError("Standings output needs verified rows.")
    table_rows = []
    raw_cells = set()
    for index, row in enumerate(rows):
        rank = (
            str(row.rank)
            if type(row.rank) is int and row.rank > 0
            else "Not available"
        )
        points = (
            str(row.points)
            if type(row.points) is int and row.points >= 0
            else "Not available"
        )
        team = (
            row.team.strip()
            if isinstance(row.team, str) and row.team.strip()
            else "Not available"
        )
        source = _citations((row.source_id,), sources)
        table_rows.append(
            (rank, _escape_text(team) + source, points)
        )
        if source:
            raw_cells.add((index, 1))
    return _table(("Rank", "Team", "Points"), table_rows, raw_cells)


def render_news(items, sources, expected_count=3):
    if not items:
        raise ValueError("News output needs verified items.")
    if expected_count < len(items):
        raise ValueError("News items exceed the requested story count.")
    blocks = []
    for item in items:
        title = _escape_text(item.title)
        summary = _escape_text(item.summary)
        if isinstance(item.published_at, datetime):
            published = (
                item.published_at.isoformat(timespec="minutes")
                if item.published_at.utcoffset() is not None
                else "Publication date unverified"
            )
        elif isinstance(item.published_at, date):
            published = item.published_at.isoformat()
        else:
            published = "Publication date unverified"
        publisher = (
            f"{_escape_text(item.publisher)}<br>"
            if item.publisher
            else ""
        )
        blocks.append(
            "<li>"
            f"<b>{title}</b><br>"
            f"{publisher}"
            f"{_escape_text(published)}<br>"
            f"{summary}"
            f"{_citations((item.source_id,), sources)}"
            "</li>"
        )
    note = ""
    if len(items) < expected_count:
        note = (
            "<p>Only "
            f"{len(items)} of {expected_count} requested stories had a "
            "source supplied publication date.</p>"
        )
    return note + "<ul>" + "".join(blocks) + "</ul>"


def render_comparison(options, rows, sources):
    if not 1 <= len(options) <= 3:
        raise ValueError("Comparisons support one to three options.")
    headers = ("Criterion", *options)
    table_rows = []
    raw_cells = set()
    for row in rows:
        if len(row.values) != len(options):
            raise ValueError("Comparison row has the wrong number of values.")
        values = []
        for column_index, cell in enumerate(row.values, start=1):
            value = (
                cell.value.strip()
                if isinstance(cell.value, str) and cell.value.strip()
                else "Not available"
            )
            values.append(
                value + _citations(cell.source_ids, sources)
            )
            if cell.source_ids:
                raw_cells.add((len(table_rows), column_index))
        table_rows.append((row.criterion, *values))
    return _table(headers, table_rows, raw_cells)


def render_article(summary, sources):
    if not summary.title.strip() or not summary.takeaway.strip():
        raise ValueError("Article summary needs a title and takeaway.")
    points = []
    for point in summary.points:
        locator = (
            f"<br>Section: {_escape_text(point.locator)}"
            if point.locator
            else ""
        )
        points.append(
            "<li>"
            f"{_escape_text(point.text)}{locator}"
            f"{_citations((point.source_id,), sources)}"
            "</li>"
        )
    return (
        f"<b>{_escape_text(summary.title)}</b><br>"
        f"{_escape_text(summary.takeaway)}"
        + ("<ul>" + "".join(points) + "</ul>" if points else "")
    )
