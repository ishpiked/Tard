"""Season checked player statistics from independent, structured publishers."""
import asyncio
import json
import re
from datetime import datetime, timezone
import unicodedata
from dataclasses import dataclass

from services.crawler import detect_sports_league, detect_sports_team

_LEAGUE = "https://www.laliga.com/en-GB/stats/laliga-easports/scorers"
_FEED = "https://www.espn.com/soccer/stats/_/league/{}/view/scoring"


@dataclass(frozen=True)
class Sheet:
    url: str
    source: str
    scope: str
    rows: tuple[tuple[str, int], ...]

    @property
    def leaders(self):
        return tuple((player, count) for player, count in self.rows if count == self.rows[0][1])

    @property
    def key(self):
        return sorted((_norm(player), count) for player, count in self.leaders)


def _norm(name):
    return " ".join("".join(c for c in unicodedata.normalize("NFKD", name.casefold())
                            if not unicodedata.combining(c)).split())


def _parse(text, official, league, team, profile):
    code = league[2]
    if official:
        script = re.search(r'<script\b[^>]*id="__NEXT_DATA__"[^>]*>(.+?)</script>', text, re.S)
        if not script:
            return None
        data = json.loads(script[1])["props"]["pageProps"]
        if int(data["season"]) != profile.season:
            return None
        rows = ((r["nickname"], r["team"]["name"], next(
            (x["stat"] for x in r["stats"] if x["name"] == "total_goals"), None))
                for r in data["statsData"]["player_rankings"])
        url = _LEAGUE
    else:
        page = text
        if not re.search(rf"\b{profile.season}\b", page.title):
            return None
        header = "| RK | Name | Team | P | " + ("G" if profile.metric == "goals" else "A") + " |"
        table = next((t for t in page.tables if t.startswith(header)), "")
        cells = ([col.strip() for col in row.strip("|").split("|")] for row in table.splitlines()[2:])
        rows = ((r[1], r[2], int(r[4])) for r in cells if len(r) == 5 and r[4].isdecimal())
        url = _FEED.format(code)
    matches = []
    for name, club, value in rows:
        if (not isinstance(name, str) or not re.fullmatch(r"[\w .’'\-]{2,80}", name)
                or not isinstance(value, (int, float)) or not 0 <= value <= 250 or int(value) != value):
            continue
        if team and _norm(team[0]) not in _norm(club):
            continue
        if profile.player and not set(_norm(profile.player).split()) <= set(_norm(name).split()):
            continue
        matches.append((name.strip(), int(value)))
    if not matches or (profile.player and len(matches) != 1):
        return None
    matches.sort(key=lambda r: -r[1])
    season = str(profile.season) if code == "usa.1" else f"{profile.season}/{(profile.season + 1) % 100:02d}"
    scope = f"{league[0]} {season}" + (f" for {team[0]}" if team else "")
    return Sheet(url, "league_statistics" if official else "espn_statistics", scope, tuple(matches[:20]))


async def sheets(crawler, request, deadline):
    info = request.understanding
    league = detect_sports_league(request.query)
    team = detect_sports_team(request.query)
    if not info or not info.metric or not league:
        return ()
    timeout = min(5, (deadline - asyncio.get_running_loop().time()) * 0.4)
    if timeout <= 0:
        return ()

    async def read(official):
        url = _LEAGUE if official else _FEED.format(league[2])
        if not official:
            page, _ = await crawler.read_page(url, deadline=deadline, cache=False)
            return _parse(page, False, league, team, info) if page else None
        if not await crawler.permitted(url, timeout):
            return None
        async with crawler.http_client.stream("GET", url, timeout=timeout, follow_redirects=False) as resp:
            if resp.status_code != 200:
                return None
            raw = bytearray()
            async for block in resp.aiter_bytes(65536):
                if len(raw) + len(block) > 3_000_000:
                    return None
                raw.extend(block)
        return await asyncio.to_thread(_parse, raw.decode("utf-8"), official, league, team, info)

    sources = [True, False] if league[2] == "esp.1" and info.metric == "goals" else [False]
    results = await asyncio.gather(*(asyncio.wait_for(read(s), timeout) for s in sources), return_exceptions=True)
    return tuple(sheet for sheet in results if isinstance(sheet, Sheet))


def supported_answer(profile, results):
    evidence = [r for r in results if r.sheet]
    if not profile or len(evidence) < 2 or profile.answer != "direct" or profile.task != "lookup":
        return None
    sheet = evidence[0].sheet
    if any(r.sheet.key != sheet.key or r.sheet.scope != sheet.scope for r in evidence[1:]):
        return None
    names = " and ".join(player for player, _ in sheet.leaders)
    total = sheet.rows[0][1]
    metric = profile.metric.rstrip("s") if total == 1 else profile.metric
    if profile.player:
        answer = f"{names} has {total} {metric} in {sheet.scope}."
    else:
        verb = "leads" if len(sheet.leaders) == 1 else "are tied at the top of"
        answer = f"{names} {verb} {sheet.scope} with {total} {metric}."
    return answer + " " + " ".join(f"[{r.source_id}]" for r in evidence)


async def latest_matches(crawler, request, deadline):
    """Discover team IDs from the league, then compare completed matches by date."""
    team = detect_sports_team(request.query)
    if not team or team[1] != "soccer" or re.search(
            r"\b(?:women|youth|u\d+|yesterday|against|vs|friendly|reserves|20\d\d)\b", request.query, re.I):
        return ()
    label, _, code = team
    league = detect_sports_league(request.query)
    now = datetime.now(timezone.utc)

    async def espn():
        directory = await crawler.fetch_page(f"https://www.espn.com/soccer/standings/_/league/{code}", deadline)
        if not directory:
            return
        for link, title in directory.links:
            match = re.match(r"https?://www\.espn\.com/soccer/team/_/id/(\d{1,10})(?:/|$)", link)
            if match and _norm(title) == _norm(label):
                url = f"https://www.espn.com/soccer/team/results/_/id/{match[1]}"
                break
        else:
            return
        page, _ = await crawler.read_page(url, deadline, cache=False)
        if not page or _norm(label) not in _norm(page.title):
            return
        for table in page.tables:
            if not table.startswith("| DATE | MATCH | RESULT | COMPETITION"):
                continue
            for row in table.splitlines()[2:]:
                cells = [c.strip() for c in row.strip("|").split("|")]
                if len(cells) != 6 or cells[4] != "FT":
                    continue
                day, home, score, away, _, competition = cells
                if league and league != detect_sports_league(competition):
                    continue
                if _norm(label) not in {_norm(home), _norm(away)}:
                    continue
                goals = re.fullmatch(r"(\d{1,2})\s*-\s*(\d{1,2})", score)
                if goals and re.fullmatch(r"[A-Za-z]{3}, [A-Za-z]{3} \d{1,2}", day):
                    return url, day, home, int(goals[1]), away, int(goals[2]), competition

    async def liga():
        if code != "esp.1":
            return
        slug = {"Barcelona": "fc-barcelona", "Real Madrid": "real-madrid"}.get(label)
        if not slug:
            return
        url = f"https://www.laliga.com/en-GB/clubs/{slug}/results"
        page, _ = await crawler.read_page(url, deadline, cache=False)
        if not page or _norm(label) not in _norm(page.title):
            return
        for table in page.tables:
            if not table.startswith("| DATE | DATETIME | MATCH | COMPETITION"):
                continue
            for row in table.splitlines()[2:]:
                cells = [c.strip() for c in row.strip("|").split("|")]
                if len(cells) < 4 or (league and detect_sports_league(cells[3]) != league):
                    continue
                goals = re.fullmatch(r"(.+?)(\d{1,2})\s*-\s*(\d{1,2})(.+)", cells[2])
                if not goals or _norm(label) not in _norm(cells[2]):
                    continue
                day = datetime.strptime(cells[0].split()[-1], "%d.%m.%Y").replace(tzinfo=timezone.utc)
                if 0 <= (now - day).days < 100:
                    return url, day.strftime("%d %B %Y"), goals[1].strip(), int(goals[2]), goals[4].strip(), int(goals[3]), cells[3]

    budget = min(6, (deadline - asyncio.get_running_loop().time()) * 0.5)
    values = await asyncio.gather(*(asyncio.wait_for(fn(), budget) for fn in (liga, espn)), return_exceptions=True)
    return tuple(v for v in values if isinstance(v, tuple) and
                 all(re.fullmatch(r"[\w '.,&()\-\u2019]{1,80}", v[i]) for i in (1, 2, 4, 6)))


def same_match(a, b):
    aliases = {
        "athletic bilbao": "athletic",
        "athletic club": "athletic",
        "atletico madrid": "atletico",
        "atletico de madrid": "atletico",
        "real betis balompie": "real betis",
        "man utd": "manchester united",
        "man city": "manchester city",
        "psg": "paris saint germain",
        "inter milan": "inter",
        "internazionale": "inter",
    }

    def club(value):
        cleaned = re.sub(r"\b(?:fc|cf|sc|ac|ud|cd|rcd|sd|afc)\b", "", _norm(value))
        cleaned = " ".join(cleaned.replace("-", " ").split())
        return aliases.get(cleaned, cleaned)
    try:
        day = datetime.strptime(a[1], "%d %B %Y")
        return (day.strftime("%a, %b %d").replace(" 0", " ") == b[1] and
                club(a[2]) == club(b[2]) and club(a[4]) == club(b[4]) and a[3:6:2] == b[3:6:2])
    except ValueError:
        return False
